//! The compiled core of Polis.
//!
//! Polis keeps its Python API and its rules (who may read what, trust, versions) in Python. What
//! moved here is the arithmetic a search repeats for every record: filters, BM25 and vector dot
//! products over the whole memory. The arrangement is PySpark's (Python in front, a compiled engine
//! holding the data behind), without its socket: the engine lives in the same process, a call
//! costs under a microsecond, and the long loops run with Python's global lock released, on every
//! core.
//!
//! The contract is *exact equality* with `polis/engram/index.py`: vectors are integers, BM25 adds
//! the same 64-bit floats in the same order, ties break the same way. `tests/engram/test_core.py`
//! holds both engines to it on random memories and queries.

mod embed;

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

const QSCALE: i16 = 1024;
const K1: f64 = 1.2;
const B: f64 = 0.75;
/// Below this many records one thread is faster than waking the others.
const PARALLEL_FROM: usize = 4096;

type Doc = u32;

#[derive(Default)]
struct Interner {
    ids: HashMap<String, u32>,
}

impl Interner {
    fn id(&mut self, s: &str) -> u32 {
        if let Some(&i) = self.ids.get(s) {
            return i;
        }
        let i = self.ids.len() as u32;
        self.ids.insert(s.to_owned(), i);
        i
    }
}

/// The records a filter names, sorted: a read-only sequence for Python, no copy into a list.
#[pyclass(frozen)]
struct Docs {
    v: Arc<Vec<Doc>>,
}

#[pymethods]
impl Docs {
    fn __len__(&self) -> usize {
        self.v.len()
    }
    fn __contains__(&self, d: i64) -> bool {
        d >= 0 && self.v.binary_search(&(d as Doc)).is_ok()
    }
    fn __getitem__(&self, i: isize) -> PyResult<Doc> {
        let n = self.v.len() as isize;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(PyIndexError::new_err("index out of range"));
        }
        Ok(self.v[j as usize])
    }
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self.tolist().into_pyobject(py)?.try_iter()?.into_any().unbind())
    }
    fn __reversed__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let v: Vec<Doc> = self.v.iter().rev().copied().collect();
        Ok(v.into_pyobject(py)?.try_iter()?.into_any().unbind())
    }
    /// How many of `docs` are in here.
    fn count(&self, docs: Vec<Doc>) -> usize {
        docs.iter().filter(|d| self.v.binary_search(d).is_ok()).count()
    }
    #[staticmethod]
    fn of(mut v: Vec<Doc>) -> Docs {
        v.sort_unstable();
        Docs { v: Arc::new(v) }
    }
    fn tolist(&self) -> Vec<Doc> {
        self.v.as_ref().clone()
    }
}

/// Which records may be returned: status byte, scope and kind, or a mask Python worked out.
#[pyclass(frozen)]
struct Filter {
    heads: bool,
    scopes: Option<Vec<bool>>,
    kinds: Option<Vec<bool>>,
    mask: Option<Vec<u8>>,
}

struct Ivf {
    centroids: Vec<i16>, // c * dim
    lists: Vec<Vec<Doc>>,
}

#[pyclass]
struct Core {
    dim: usize,
    rows: Vec<i16>, // value + QSCALE (0..=2048), one row per record
    present: Vec<u8>,
    head: Vec<u8>,
    scope: Vec<u32>,
    kind: Vec<u32>,
    dlen: Vec<f64>,
    scopes: Interner,
    kinds: Interner,
    by_scope: Vec<Vec<Doc>>, // arrival order, so sorted (removed records stay; status hides them)
    by_kind: Vec<Vec<Doc>>,
    post: HashMap<String, Vec<(Doc, f32)>>, // sorted by record; weights are multiples of 1/4, exact in f32
    ivf: Option<Ivf>,
}

/// The dot product of two rows. The query is a unit vector times 1,024 and a row is 0..=2048, so
/// `sum(|q|)` is at most `1024 * sqrt(dim)` and the sum fits an `i32` up to 1,048 dimensions even
/// if every component were at its limit; larger embeddings add up blocks of that size.
#[inline(always)]
fn dot_any(q: &[i16], row: &[i16]) -> i64 {
    q.chunks(1000).zip(row.chunks(1000)).map(|(a, b)| a.iter().zip(b).map(|(x, y)| *x as i32 * *y as i32).sum::<i32>() as i64).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(q: &[i16], row: &[i16]) -> i64 {
    dot_any(q, row)
}

#[inline]
fn dot(q: &[i16], row: &[i16]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has just said that it has AVX2; the function is the same safe code
        return unsafe { dot_avx2(q, row) };
    }
    dot_any(q, row)
}

/// Better first: higher score, then the older record.
#[inline]
fn better(a: &(i64, Doc), b: &(i64, Doc)) -> std::cmp::Ordering {
    b.0.cmp(&a.0).then(a.1.cmp(&b.1))
}

fn keep_best(v: &mut Vec<(i64, Doc)>, n: usize) {
    if v.len() > n {
        v.select_nth_unstable_by(n - 1, better);
        v.truncate(n);
    }
}

impl Core {
    fn n(&self) -> usize {
        self.present.len()
    }

    #[inline]
    fn ok(&self, f: &Filter, d: usize) -> bool {
        if let Some(m) = &f.mask {
            return m.get(d).copied().unwrap_or(0) != 0;
        }
        let st = if f.heads { self.head[d] } else { self.present[d] };
        st != 0
            && f.scopes.as_ref().map_or(true, |s| s.get(self.scope[d] as usize).copied().unwrap_or(false))
            && f.kinds.as_ref().map_or(true, |k| k.get(self.kind[d] as usize).copied().unwrap_or(false))
    }

    #[inline]
    fn row(&self, d: usize) -> &[i16] {
        &self.rows[d * self.dim..(d + 1) * self.dim]
    }

    /// The best `n` of the records `docs` (all of them pass, or `f` decides).
    fn top(&self, q: &[i16], docs: &[Doc], f: Option<&Filter>, n: usize) -> Vec<(i64, Doc)> {
        let scan = |part: &[Doc]| {
            let mut best: Vec<(i64, Doc)> = Vec::with_capacity(4 * n + 64);
            for &d in part {
                if f.map_or(true, |f| self.ok(f, d as usize)) {
                    best.push((dot(q, self.row(d as usize)), d));
                    if best.len() >= 4 * n + 64 {
                        keep_best(&mut best, n);
                    }
                }
            }
            keep_best(&mut best, n);
            best
        };
        if docs.len() < PARALLEL_FROM {
            return scan(docs);
        }
        let mut all: Vec<(i64, Doc)> = docs.par_chunks(2048).flat_map_iter(scan).collect();
        keep_best(&mut all, n);
        all
    }

    fn nearest(&self, q: &[i16]) -> Vec<usize> {
        let ivf = self.ivf.as_ref().unwrap();
        let c = ivf.lists.len();
        let s: Vec<i64> = (0..c).map(|i| dot(q, &ivf.centroids[i * self.dim..(i + 1) * self.dim])).collect();
        let mut o: Vec<usize> = (0..c).collect();
        o.sort_by(|&a, &b| s[b].cmp(&s[a]).then(a.cmp(&b)));
        o
    }

    fn assign(&self, d: usize) -> usize {
        let q: Vec<i16> = self.row(d).iter().map(|&u| u - QSCALE).collect();
        self.nearest_one(&q)
    }

    fn nearest_one(&self, q: &[i16]) -> usize {
        let ivf = self.ivf.as_ref().unwrap();
        let (mut best, mut at) = (i64::MIN, 0);
        for i in 0..ivf.lists.len() {
            let s = dot(q, &ivf.centroids[i * self.dim..(i + 1) * self.dim]);
            if s > best {
                best = s;
                at = i;
            }
        }
        at
    }

    /// A query row, and what its dot products with stored rows are too large by (rows are shifted).
    fn query(&self, qrow: &[u8]) -> PyResult<(Vec<i16>, i64)> {
        let q: Vec<i16> = row_of(qrow, self.dim)?.map(|u| u - QSCALE).collect();
        let corr = QSCALE as i64 * q.iter().map(|&x| x as i64).sum::<i64>();
        Ok((q, corr))
    }

    fn posting(&mut self, tok: String, d: Doc, f: f64) {
        let f = f as f32;
        let p = self.post.entry(tok).or_default();
        match p.last() {
            Some(&(last, _)) if last >= d => match p.binary_search_by_key(&d, |x| x.0) {
                Ok(i) => p[i].1 = f,
                Err(i) => p.insert(i, (d, f)),
            },
            _ => p.push((d, f)),
        }
    }
}

fn row_of(bytes: &[u8], dim: usize) -> PyResult<impl Iterator<Item = i16> + '_> {
    if bytes.len() != 2 * dim {
        return Err(PyValueError::new_err("a row has 2 bytes per dimension"));
    }
    Ok(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])))
}

#[pymethods]
impl Core {
    #[new]
    fn new(dim: usize) -> Self {
        Core {
            dim,
            rows: vec![],
            present: vec![],
            head: vec![],
            scope: vec![],
            kind: vec![],
            dlen: vec![],
            scopes: Interner::default(),
            kinds: Interner::default(),
            by_scope: vec![],
            by_kind: vec![],
            post: HashMap::new(),
            ivf: None,
        }
    }

    fn __len__(&self) -> usize {
        self.n()
    }

    /// Add a record: its vector row, scope, kind, BM25 length and term weights. Returns its number.
    fn add(&mut self, row: &[u8], scope: &str, kind: &str, dlen: f64, terms: Vec<(String, f64)>) -> PyResult<Doc> {
        let d = self.n() as Doc;
        let it = row_of(row, self.dim)?;
        self.rows.extend(it);
        let (s, k) = (self.scopes.id(scope), self.kinds.id(kind));
        if s as usize == self.by_scope.len() {
            self.by_scope.push(vec![]);
        }
        if k as usize == self.by_kind.len() {
            self.by_kind.push(vec![]);
        }
        self.by_scope[s as usize].push(d);
        self.by_kind[k as usize].push(d);
        self.scope.push(s);
        self.kind.push(k);
        self.present.push(1);
        self.head.push(1);
        self.dlen.push(dlen);
        for (t, f) in terms {
            self.posting(t, d, f);
        }
        if self.ivf.is_some() {
            let j = self.assign(d as usize);
            self.ivf.as_mut().unwrap().lists[j].push(d);
        }
        Ok(d)
    }

    fn set_head(&mut self, d: usize, v: u8) {
        self.head[d] = v;
    }

    fn remove(&mut self, d: Doc, terms: Vec<String>) {
        self.present[d as usize] = 0;
        self.head[d as usize] = 0;
        self.dlen[d as usize] = 0.0;
        for t in terms {
            if let Some(p) = self.post.get_mut(&t) {
                if let Ok(i) = p.binary_search_by_key(&d, |x| x.0) {
                    p.remove(i);
                }
                if p.is_empty() {
                    self.post.remove(&t);
                }
            }
        }
    }

    fn revive(&mut self, d: Doc, dlen: f64, terms: Vec<(String, f64)>) {
        self.present[d as usize] = 1;
        self.head[d as usize] = 1;
        self.dlen[d as usize] = dlen;
        for (t, f) in terms {
            self.posting(t, d, f);
        }
    }

    fn row_bytes<'py>(&self, py: Python<'py>, d: usize) -> Bound<'py, PyBytes> {
        let v: Vec<u8> = self.row(d).iter().flat_map(|u| u.to_le_bytes()).collect();
        PyBytes::new(py, &v)
    }

    // ---- terms ----

    fn terms(&self) -> Vec<String> {
        self.post.keys().cloned().collect()
    }

    fn n_terms(&self) -> usize {
        self.post.len()
    }

    fn postings(&self, term: &str) -> Option<Vec<(Doc, f64)>> {
        self.post.get(term).map(|p| p.iter().map(|&(d, x)| (d, x as f64)).collect())
    }

    fn doc_freq(&self, term: &str) -> usize {
        self.post.get(term).map_or(0, |p| p.len())
    }

    /// How many of `docs` carry each term (or how many records at all).
    fn doc_freqs(&self, terms: Vec<String>, docs: Option<&Docs>) -> Vec<usize> {
        terms
            .iter()
            .map(|t| match (self.post.get(t), docs) {
                (None, _) => 0,
                (Some(p), None) => p.len(),
                (Some(p), Some(r)) => {
                    if r.v.len() < p.len() {
                        r.v.iter().filter(|d| p.binary_search_by_key(*d, |x| x.0).is_ok()).count()
                    } else {
                        p.iter().filter(|x| r.v.binary_search(&x.0).is_ok()).count()
                    }
                }
            })
            .collect()
    }

    // ---- filters ----

    #[pyo3(signature = (heads, scopes=None, kinds=None, mask=None))]
    fn filter(&self, heads: bool, scopes: Option<Vec<String>>, kinds: Option<Vec<String>>, mask: Option<Vec<u8>>) -> Filter {
        let pick = |names: Vec<String>, i: &Interner| {
            let mut v = vec![false; i.ids.len()];
            for s in names {
                if let Some(&j) = i.ids.get(&s) {
                    v[j as usize] = true;
                }
            }
            v
        };
        Filter {
            heads,
            scopes: scopes.map(|s| pick(s, &self.scopes)),
            kinds: kinds.map(|k| pick(k, &self.kinds)),
            mask,
        }
    }

    /// The records a scope or kind filter names (Python has checked that they are few enough).
        fn restrict(&self, py: Python<'_>, f: &Filter, by_scope: bool) -> Docs {
        py.detach(|| {
            let (mask, lists) = if by_scope { (&f.scopes, &self.by_scope) } else { (&f.kinds, &self.by_kind) };
            let mut v: Vec<Doc> = vec![];
            if let Some(m) = mask {
                for (j, on) in m.iter().enumerate() {
                    if *on {
                        v.extend(lists[j].iter().copied().filter(|&d| self.ok(f, d as usize)));
                    }
                }
            }
            v.sort_unstable();
            Docs { v: Arc::new(v) }
        })
    }

    fn passes(&self, f: &Filter, d: usize) -> bool {
        d < self.n() && self.ok(f, d)
    }

    // ---- BM25 ----

    /// Top `n` (record, score). With `docs` the statistics are over them (when `scoped`), as in Python.
    #[pyo3(signature = (terms, n, f, docs, n_present, lex_total, scoped))]
    #[allow(clippy::too_many_arguments)]
    fn lexical(&self, py: Python<'_>, terms: Vec<String>, n: usize, f: &Filter, docs: Option<&Docs>, n_present: usize,
               lex_total: f64, scoped: bool) -> Vec<(Doc, f64)> {
        py.detach(|| {
            let k1b = K1 * (1.0 - B);
            let mut acc: Vec<f64>;
            let mut touched: Vec<Doc> = vec![];
            let mut seen: Vec<bool>;
            if let Some(r) = docs {
                let r = r.v.as_slice();
                let ps: Vec<&Vec<(Doc, f32)>> = terms.iter().filter_map(|t| self.post.get(t)).collect();
                if ps.is_empty() || r.is_empty() {
                    return vec![];
                }
                let n_docs = if scoped { r.len() } else { n_present } as f64;
                let mut avgdl = if scoped {
                    r.iter().map(|&d| self.dlen[d as usize]).sum::<f64>() / r.len() as f64
                } else {
                    lex_total / (n_present.max(1)) as f64
                };
                if avgdl <= 0.0 {
                    avgdl = 1.0;
                }
                let kb = K1 * B / avgdl;
                acc = vec![0.0; r.len()];
                seen = vec![false; r.len()];
                for p in ps {
                    // positions in r of the records that carry the term
                    let mut hits: Vec<(usize, f64)> = vec![];
                    if p.len() < r.len() {
                        for &(d, x) in p {
                            if let Ok(i) = r.binary_search(&d) {
                                hits.push((i, x as f64));
                            }
                        }
                    } else {
                        for (i, d) in r.iter().enumerate() {
                            if let Ok(j) = p.binary_search_by_key(d, |x| x.0) {
                                hits.push((i, p[j].1 as f64));
                            }
                        }
                    }
                    if hits.is_empty() {
                        continue;
                    }
                    let df = if scoped { hits.len() } else { p.len() } as f64;
                    let idf = (1.0 + (n_docs - df + 0.5) / (df + 0.5)).ln();
                    for (i, x) in hits {
                        acc[i] += idf * x * (K1 + 1.0) / (x + k1b + kb * self.dlen[r[i] as usize]);
                        if !seen[i] {
                            seen[i] = true;
                            touched.push(i as Doc);
                        }
                    }
                }
                let mut out: Vec<(Doc, f64)> = touched.iter().map(|&i| (r[i as usize], acc[i as usize])).collect();
                finish(&mut out, n);
                return out;
            }
            let n_docs = n_present as f64;
            let mut avgdl = if n_present > 0 { lex_total / n_docs } else { 1.0 };
            if avgdl <= 0.0 {
                avgdl = 1.0;
            }
            let kb = K1 * B / avgdl;
            let mut ps: Vec<(usize, &String, &Vec<(Doc, f32)>)> =
                terms.iter().filter_map(|t| self.post.get(t).map(|p| (p.len(), t, p))).collect();
            ps.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            let big = 5000usize.max(n_present / 10);
            acc = vec![0.0; self.n()];
            seen = vec![false; self.n()];
            for (df, _, p) in ps {
                let dff = df as f64;
                let idf = (1.0 + (n_docs - dff + 0.5) / (dff + 0.5)).ln();
                if df > big && !touched.is_empty() {
                    for &d in &touched {
                        if let Ok(j) = p.binary_search_by_key(&d, |x| x.0) {
                            let x = p[j].1 as f64;
                            acc[d as usize] += idf * x * (K1 + 1.0) / (x + k1b + kb * self.dlen[d as usize]);
                        }
                    }
                } else {
                    for &(d, x) in p {
                        let (i, x) = (d as usize, x as f64);
                        acc[i] += idf * x * (K1 + 1.0) / (x + k1b + kb * self.dlen[i]);
                        if !seen[i] {
                            seen[i] = true;
                            touched.push(d);
                        }
                    }
                }
            }
            let mut out: Vec<(Doc, f64)> =
                touched.iter().filter(|&&d| self.ok(f, d as usize)).map(|&d| (d, acc[d as usize])).collect();
            finish(&mut out, n);
            out
        })
    }

    // ---- vectors ----

    /// Top `n` (record, dot product) for a query row, over `docs`, the IVF lists or everything.
    #[pyo3(signature = (qrow, n, f, docs, probe_min, target, exact))]
    #[allow(clippy::too_many_arguments)]
    fn vector(&self, py: Python<'_>, qrow: &[u8], n: usize, f: &Filter, docs: Option<&Docs>, probe_min: usize,
              target: usize, exact: bool) -> PyResult<Vec<(Doc, i64)>> {
        let (q, corr) = self.query(qrow)?;
        if n == 0 {
            return Ok(vec![]);
        }
        Ok(py.detach(|| {
            let mut best: Vec<(i64, Doc)>;
            if let Some(r) = docs {
                best = self.top(&q, &r.v, None, n);
            } else if let Some(ivf) = &self.ivf {
                best = vec![];
                let mut scored = 0;
                for (probed, j) in self.nearest(&q).into_iter().enumerate() {
                    if !exact && probed >= probe_min && scored >= target && best.len() >= n {
                        break;
                    }
                    scored += ivf.lists[j].len();
                    best.extend(self.top(&q, &ivf.lists[j], Some(f), n));
                    keep_best(&mut best, n);
                }
            } else {
                let all: Vec<Doc> = (0..self.n() as Doc).collect();
                best = self.top(&q, &all, Some(f), n);
            }
            best.sort_by(better);
            best.into_iter().map(|(s, d)| (d, s - corr)).collect()
        }))
    }

    /// The best `n` of one IVF list, and the lists nearest to a query first: for filters that only
    /// Python can decide.
    fn vector_list(&self, py: Python<'_>, qrow: &[u8], n: usize, f: &Filter, list: usize) -> PyResult<Vec<(Doc, i64)>> {
        let (q, corr) = self.query(qrow)?;
        let lists = self.ivf.as_ref().map(|i| &i.lists).filter(|l| list < l.len());
        let Some(lists) = lists else { return Err(PyIndexError::new_err("no such list")) };
        Ok(py.detach(|| {
            let mut best = self.top(&q, &lists[list], Some(f), n);
            best.sort_by(better);
            best.into_iter().map(|(s, d)| (d, s - corr)).collect()
        }))
    }

    fn nearest_lists(&self, qrow: &[u8]) -> PyResult<Vec<usize>> {
        let (q, _) = self.query(qrow)?;
        Ok(if self.ivf.is_some() { self.nearest(&q) } else { vec![] })
    }

    /// Fill an empty core from a snapshot's arrays: `docs` / `tfs` are the postings of `terms`,
    /// `counts` of them each.
    #[allow(clippy::too_many_arguments)]
    fn load(&mut self, rows: &[u8], scopes: Vec<String>, kinds: Vec<String>, head: &[u8], dlen: Vec<f64>,
            terms: Vec<String>, counts: Vec<u32>, docs: Vec<Doc>, tfs: Vec<f32>) -> PyResult<()> {
        let n = scopes.len();
        if self.n() > 0 {
            return Err(PyValueError::new_err("the core is not empty"));
        }
        if rows.len() != 2 * self.dim * n || kinds.len() != n || head.len() != n || dlen.len() != n
            || counts.len() != terms.len() || docs.len() != tfs.len()
            || counts.iter().map(|&c| c as usize).sum::<usize>() != docs.len()
            || docs.iter().any(|&d| d as usize >= n) {
            return Err(PyValueError::new_err("snapshot arrays do not fit together"));
        }
        self.rows = rows.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        for (d, (s, k)) in scopes.iter().zip(&kinds).enumerate() {
            let (s, k) = (self.scopes.id(s), self.kinds.id(k));
            if s as usize == self.by_scope.len() {
                self.by_scope.push(vec![]);
            }
            if k as usize == self.by_kind.len() {
                self.by_kind.push(vec![]);
            }
            self.by_scope[s as usize].push(d as Doc);
            self.by_kind[k as usize].push(d as Doc);
            self.scope.push(s);
            self.kind.push(k);
        }
        self.present = vec![1; n];
        self.head = head.to_vec();
        self.dlen = dlen;
        let mut at = 0;
        for (t, c) in terms.into_iter().zip(counts) {
            let end = at + c as usize;
            let mut p: Vec<(Doc, f32)> = docs[at..end].iter().copied().zip(tfs[at..end].iter().copied()).collect();
            p.sort_unstable_by_key(|x| x.0);
            if !p.is_empty() {
                self.post.insert(t, p);
            }
            at = end;
        }
        Ok(())
    }

    /// Split the records into lists, one per centroid row (trained in Python).
    fn set_ivf(&mut self, py: Python<'_>, centroids: Vec<Vec<u8>>, docs: Vec<Doc>) -> PyResult<()> {
        let mut c: Vec<i16> = Vec::with_capacity(centroids.len() * self.dim);
        for r in &centroids {
            c.extend(row_of(r, self.dim)?);
        }
        self.ivf = Some(Ivf { centroids: c, lists: vec![vec![]; centroids.len()] });
        let to: Vec<usize> = {
            let me = &*self;
            py.detach(|| docs.par_iter().map(|&d| me.assign(d as usize)).collect())
        };
        let lists = &mut self.ivf.as_mut().unwrap().lists;
        for (d, j) in docs.into_iter().zip(to) {
            lists[j].push(d);
        }
        Ok(())
    }

    fn set_ivf_lists(&mut self, centroids: Vec<Vec<u8>>, lists: Vec<Vec<Doc>>) -> PyResult<()> {
        let mut c: Vec<i16> = Vec::with_capacity(centroids.len() * self.dim);
        for r in &centroids {
            c.extend(row_of(r, self.dim)?);
        }
        self.ivf = Some(Ivf { centroids: c, lists });
        Ok(())
    }

    fn ivf_sizes(&self) -> Vec<usize> {
        self.ivf.as_ref().map_or(vec![], |i| i.lists.iter().map(|l| l.len()).collect())
    }

    fn ivf_lists(&self) -> Option<Vec<Vec<Doc>>> {
        self.ivf.as_ref().map(|i| i.lists.clone())
    }

    /// The nearest centroid of each record, for one round of k-means.
    fn assign_to(&self, py: Python<'_>, centroids: Vec<Vec<u8>>, docs: Vec<Doc>) -> PyResult<Vec<usize>> {
        let mut c: Vec<i16> = Vec::with_capacity(centroids.len() * self.dim);
        for r in &centroids {
            c.extend(row_of(r, self.dim)?);
        }
        let k = centroids.len();
        Ok(py.detach(|| {
            docs.par_iter()
                .map(|&d| {
                    let q: Vec<i16> = self.row(d as usize).iter().map(|&u| u - QSCALE).collect();
                    let (mut best, mut at) = (i64::MIN, 0);
                    for i in 0..k {
                        let s = dot(&q, &c[i * self.dim..(i + 1) * self.dim]);
                        if s > best {
                            best = s;
                            at = i;
                        }
                    }
                    at
                })
                .collect()
        }))
    }

    /// Per-dimension sums of some rows (a k-means centroid before scaling).
    fn row_sums(&self, docs: Vec<Doc>) -> Vec<u64> {
        let mut s = vec![0u64; self.dim];
        for d in docs {
            for (a, b) in s.iter_mut().zip(self.row(d as usize)) {
                *a += *b as u64; // never negative
            }
        }
        s
    }
}

/// Sort by score (best first, ties to the older record) and keep `n`.
fn finish(v: &mut Vec<(Doc, f64)>, n: usize) {
    let cmp = |a: &(Doc, f64), b: &(Doc, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if n == 0 {
        v.clear();
        return;
    }
    if v.len() > n {
        v.select_nth_unstable_by(n - 1, cmp);
        v.truncate(n);
    }
    v.sort_by(cmp);
}

#[pymodule]
fn polis_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add_class::<Docs>()?;
    m.add_class::<Filter>()?;
    m.add_class::<embed::Hashing>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
