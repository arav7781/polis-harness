//! `HashingEmbedder` (polis/engram/embed.py) in Rust: the same features, hashes, weights and
//! order of additions, so the quantised rows are byte for byte the Python ones.

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::HashMap;

const UNIGRAM: f64 = 1.0;
const BIGRAM: f64 = 0.6;
const TRIGRAM: f64 = 0.9;
const QSCALE: f64 = 1024.0;

#[pyclass]
pub struct Hashing {
    dim: usize,
    cache: usize,
    trigram_buckets: usize,
    /// Python 3.12 and later add floats with a running correction (Neumaier); 3.11 does not.
    corrected: bool,
    words: HashMap<String, Box<[(u32, f64)]>>,
    bigrams: HashMap<String, (u32, f64)>,
    // the vector being built: value per bucket, and the buckets in the order they were first touched
    acc: Vec<f64>,
    seen: Vec<bool>,
    order: Vec<u32>,
}

fn buckets(tag: &str, feature: &str, dim: usize, n: usize, mut to: impl FnMut(u32, f64)) {
    let mut h = Blake2bVar::new(8 * n).expect("at most 64 bytes");
    h.update(tag.as_bytes());
    h.update(feature.as_bytes());
    let mut out = [0u8; 64];
    h.finalize_variable(&mut out[..8 * n]).expect("the size asked for");
    for b in out[..8 * n].chunks_exact(8) {
        let v = u64::from_le_bytes(b.try_into().unwrap());
        to((v % dim as u64) as u32, if v >> 63 == 0 { 1.0 } else { -1.0 });
    }
}

fn damp(count: u32) -> f64 {
    if count > 1 { 1.0 + (count as f64).ln() } else { 1.0 }
}

/// How often each item occurs, in order of first occurrence.
fn counts(items: Vec<String>) -> Vec<(String, u32)> {
    let mut at: HashMap<String, usize> = HashMap::with_capacity(items.len());
    let mut out: Vec<(String, u32)> = Vec::with_capacity(items.len());
    for s in items {
        if let Some(&i) = at.get(&s) {
            out[i].1 += 1;
        } else {
            at.insert(s.clone(), out.len());
            out.push((s, 1));
        }
    }
    out
}

impl Hashing {
    fn add(&mut self, b: u32, v: f64) {
        let i = b as usize;
        if !self.seen[i] {
            self.seen[i] = true;
            self.order.push(b);
        }
        self.acc[i] += v;
    }

    fn word(&self, word: &str) -> Box<[(u32, f64)]> {
        let mut acc: Vec<(u32, f64)> = vec![];
        let mut put = |b: u32, v: f64| match acc.iter_mut().find(|x| x.0 == b) {
            Some(x) => x.1 += v,
            None => acc.push((b, v)),
        };
        let w = UNIGRAM * (1.0 / 2f64.sqrt());
        buckets("w:", word, self.dim, 2, |b, s| put(b, s * w));
        let padded: Vec<char> = std::iter::once('<').chain(word.chars()).chain(std::iter::once('>')).collect();
        if padded.len() >= 3 {
            let nb = self.trigram_buckets;
            let w = TRIGRAM / (((padded.len() - 2) * nb) as f64).sqrt();
            for g in padded.windows(3) {
                let g: String = g.iter().collect();
                buckets("c:", &g, self.dim, nb, |b, s| put(b, s * w));
            }
        }
        acc.sort_unstable_by_key(|x| x.0);
        acc.into_boxed_slice()
    }

    fn norm(&self) -> f64 {
        let (mut sum, mut c) = (0.0f64, 0.0f64);
        for &b in &self.order {
            let v = self.acc[b as usize] * self.acc[b as usize];
            let t = sum + v;
            if self.corrected {
                c += if sum.abs() >= v.abs() { (sum - t) + v } else { (v - t) + sum };
            }
            sum = t;
        }
        (sum + c).sqrt()
    }
}

#[pymethods]
impl Hashing {
    #[new]
    fn new(dim: usize, cache: usize, trigram_buckets: usize, corrected: bool) -> PyResult<Self> {
        if dim < 1 || trigram_buckets < 1 || trigram_buckets > 8 {
            return Err(pyo3::exceptions::PyValueError::new_err("dim must be positive and trigram_buckets 1 to 8"));
        }
        Ok(Hashing { dim, cache, trigram_buckets, corrected, words: HashMap::new(), bigrams: HashMap::new(),
                     acc: vec![0.0; dim], seen: vec![false; dim], order: vec![] })
    }

    /// The quantised row (value * 1024 + 1024, 16 bits a dimension) of a tokenized text. `weights`
    /// scales each word's features, for a query.
    fn row<'py>(&mut self, py: Python<'py>, toks: Vec<String>, weights: Option<HashMap<String, f64>>) -> Bound<'py, PyBytes> {
        let weigh = |w: &str| weights.as_ref().map_or(1.0, |m| m.get(w).copied().unwrap_or(1.0));
        let pairs: Vec<String> = toks.windows(2).map(|p| format!("{} {}", p[0], p[1])).collect();
        for (word, c) in counts(toks) {
            let mut tf = damp(c);
            if weights.is_some() {
                tf *= weigh(&word);
            }
            if !self.words.contains_key(&word) {
                let f = self.word(&word);
                if self.words.len() >= self.cache {
                    self.words.clear();
                }
                self.words.insert(word.clone(), f);
            }
            let feats = std::mem::take(self.words.get_mut(&word).unwrap());
            for &(b, v) in feats.iter() {
                self.add(b, tf * v);
            }
            *self.words.get_mut(&word).unwrap() = feats;
        }
        for (g, c) in counts(pairs) {
            let mut w = damp(c) * BIGRAM;
            if weights.is_some() {
                let (a, b) = g.split_once(' ').unwrap();
                w *= (weigh(a).max(0.0) * weigh(b).max(0.0)).sqrt();
            }
            let (b, sign) = match self.bigrams.get(&g) {
                Some(&hit) => hit,
                None => {
                    let mut hit = (0, 0.0);
                    buckets("b:", &g, self.dim, 1, |b, s| hit = (b, s));
                    if self.bigrams.len() >= 4 * self.cache {
                        self.bigrams.clear();
                    }
                    self.bigrams.insert(g, hit);
                    hit
                }
            };
            self.add(b, sign * w);
        }
        let n = self.norm();
        let mut row = vec![QSCALE as u16; self.dim];
        for &b in &self.order {
            let i = b as usize;
            if n > 0.0 {
                let x = self.acc[i] * (1.0 / n);
                // the two roundings of index.py: a query's (_qvec) and a record's (_embed_rows)
                let u = if weights.is_some() { x * QSCALE + QSCALE + 0.5 } else { x * QSCALE + (QSCALE + 0.5) };
                row[i] = u as u16;
            }
            self.acc[i] = 0.0;
            self.seen[i] = false;
        }
        self.order.clear();
        let bytes: Vec<u8> = row.iter().flat_map(|u| u.to_le_bytes()).collect();
        PyBytes::new(py, &bytes)
    }
}
