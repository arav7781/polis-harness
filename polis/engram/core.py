"""The compiled core of Engram's index, and the switch that picks it.

:class:`CoreIndex` is :class:`~polis.engram.index.MemoryIndex` with its storage
and its inner loops in Rust (``rust/polis-core``, imported as ``polis_core``):
postings, vectors, record status, BM25, dot products, IVF lists, scope / kind
filters and the hashing embedder. Everything that is a *rule* stays in Python and is inherited:
tokenizing, weights, fusion, priors, versions, snapshots' format, the graph.

The arrangement is PySpark's: a Python API in front of a compiled engine that
holds the data. PySpark talks to its JVM over a socket and pays for every
value that crosses it; this core lives in the same process, so a call costs
about a microsecond, and its loops run on every CPU with Python's global lock
released.

Results are **identical** to the pure-Python index, not merely close: vectors
are integers, BM25 adds the same 64-bit floats in the same order, and ties
break the same way. ``tests/engram/test_core.py`` holds both to that.

The core is optional. :func:`default_index` returns the compiled index when
``polis_core`` is installed and the Python one otherwise; set ``POLIS_CORE`` to
``python`` to force the latter or to ``rust`` to fail loudly when the core is
missing. Snapshots written by either load in the other.
"""

from __future__ import annotations

import math
import os
import sys
from array import array
from typing import Any, Iterable, Optional, Sequence

from .embed import HashingEmbedder
from .index import DIRECT_LIMIT, QSCALE, MemoryIndex, _quantise_dense, tokenize
from .model import Query, Record

try:
    import polis_core as _core
except ImportError:
    _core = None

#: the core reads rows as little-endian 16-bit integers straight from Python's arrays
AVAILABLE = _core is not None and sys.byteorder == "little"


class _Postings:
    """The core's postings, read like the Python index's ``{term: {docno: weight}}``."""

    def __init__(self, core):
        self._core = core

    def __len__(self) -> int:
        return self._core.n_terms()

    def __iter__(self):
        return iter(self._core.terms())

    def get(self, term: str, default=None):
        p = self._core.postings(term)
        return default if p is None else dict(p)

    def items(self):
        for t in self._core.terms():
            yield t, self.get(t, {})


class _Rows:
    """The core's vectors, read like the Python index's list of ``array('H')``."""

    def __init__(self, core):
        self._core = core

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, dn: int) -> array:
        return array("H", self._core.row_bytes(dn))


class _QRow:
    """A query vector already in the core's row form."""

    __slots__ = ("row", "nz")

    def __init__(self, row: bytes, blank: bytes):
        self.row = row
        self.nz = row != blank


class _List:
    __slots__ = ("docnos",)

    def __init__(self, docnos: list[int]):
        self.docnos = docnos

    def __len__(self) -> int:
        return len(self.docnos)


class _CoreIVF:
    """What the rest of the index reads of an IVF whose lists are in the core."""

    def __init__(self, core, centroids: list[array], trained_n: int):
        self._core = core
        self.centroids = centroids
        self.trained_n = trained_n

    @property
    def lists(self) -> list[_List]:
        return [_List(d) for d in self._core.ivf_lists() or ()]


class _Pass:
    """``ok(docno)`` that also carries the core's own version of the filter.
    ``exact`` says that the core can decide it alone."""

    __slots__ = ("ok", "native", "exact")

    def __init__(self, ok, native, exact: bool):
        self.ok, self.native, self.exact = ok, native, exact

    def __call__(self, dn: int) -> bool:
        return self.ok(dn)


class CoreIndex(MemoryIndex):
    """:class:`MemoryIndex` on the compiled core. Same arguments, same results."""

    backend = "rust"

    def __init__(self, *args, **kw):
        if not AVAILABLE:
            raise RuntimeError("the compiled core is not installed: pip install ./rust/polis-core "
                               "(it needs a Rust toolchain), or use MemoryIndex")
        super().__init__(*args, **kw)
        self._c = _core.Core(self.dim)
        self._post = _Postings(self._c)
        self._rows = _Rows(self._c)
        self._flat = None
        # the hashing embedder has a compiled twin; a subclass or any other embedder runs as it is
        emb = self.embedder
        self._hash = _core.Hashing(emb.dim, emb.cache_size, emb.trigram_buckets, sys.version_info >= (3, 12)) \
            if type(emb) is HashingEmbedder else None
        self._blank = array("H", [QSCALE] * self.dim).tobytes()

    def _embed_rows(self, texts: list[str]):
        if self._hash is None:
            return super()._embed_rows(texts)
        return [self._hash.row(tokenize(t), None) for t in texts], [None] * len(texts)

    def _qvec(self, text: str, restrict=None):
        if self._hash is None:
            return super()._qvec(text, restrict)
        toks = tokenize(text)
        weights = self._idf_weights(toks, restrict) if toks and self.vector_idf else None
        return _QRow(self._hash.row(toks, weights), self._blank)

    # ---- storage ----------------------------------------------------------------
    def _store(self, dn: int, rec: Record, tf: dict[str, float], length: float, row, nz) -> None:
        self._dlen.append(length)
        self._c.add(bytes(row), rec.scope, rec.kind, length, list(tf.items()))

    def _unpost(self, dn: int, terms: Iterable[str]) -> None:
        self._dlen[dn] = 0.0
        self._c.remove(dn, list(terms))

    def _repost(self, dn: int, tf: dict[str, float], length: float) -> None:
        self._dlen[dn] = length
        self._c.revive(dn, length, list(tf.items()))

    def _set_head(self, dn: int, on: int) -> None:
        self._head[dn] = on
        self._c.set_head(dn, on)

    def _restore(self, dlen: list[float], rows: array, posts, ivf) -> None:
        self._dlen.extend(dlen)
        docs, tfs = array("I"), array("f")
        for _, d, f in posts:
            docs.extend(d)
            tfs.extend(f)
        self._c.load(rows.tobytes(), [r.scope for r in self._recs], [r.kind for r in self._recs], bytes(self._head),
                     dlen, [t for t, _, _ in posts], [len(d) for _, d, _ in posts], docs, tfs)
        if ivf is not None:
            cents, buckets, trained_n = ivf
            self._c.set_ivf_lists([c.tobytes() for c in cents], buckets)
            self._ivf = _CoreIVF(self._c, cents, trained_n)

    def doc_freq(self, term: str) -> int:
        with self._lock:
            return self._c.doc_freq(term)

    # ---- ANN --------------------------------------------------------------------
    def build_ann(self) -> None:
        """The same k-means as the Python index, with the distances in Rust."""
        with self._lock:
            live = [dn for dn in range(len(self._recs)) if self._present[dn]]
            if len(live) < 2:
                return
            c = max(4, int(math.sqrt(len(live))))
            want = min(len(live), c * self.sample_per_centroid)
            step = len(live) / want
            sample = [live[int(i * step)] for i in range(want)]
            cstep = len(sample) / c
            cents = [self._c.row_bytes(sample[int(i * cstep)]) for i in range(c)]
            for _ in range(self.kmeans_iters):
                members: list[list[int]] = [[] for _ in range(c)]
                for dn, j in zip(sample, self._c.assign_to(cents, sample)):
                    members[j].append(dn)
                new, used = [], set()
                for j in range(c):
                    if members[j]:
                        m = len(members[j])
                        new.append(_quantise_dense([(s / m) - QSCALE for s in self._c.row_sums(members[j])]).tobytes())
                    else:
                        k = (j * 7919) % len(sample)
                        while sample[k] in used:
                            k = (k + 1) % len(sample)
                        used.add(sample[k])
                        new.append(self._c.row_bytes(sample[k]))
                cents = new
            self._c.set_ivf(cents, live)
            self._ivf = _CoreIVF(self._c, [array("H", b) for b in cents], len(self._recs))

    # ---- filters ----------------------------------------------------------------
    def _filter(self, q: Query):
        """The core decides status, scope and kind; a filter on entities, keys
        or time is Python's, over the records the core (or an index) names."""
        heads = not q.include_superseded and not q.as_of_hlc
        scopes = sorted(set(q.scopes)) if q.scopes is not None else None
        kinds = sorted(set(q.kinds)) if q.kinds is not None else None
        native = self._c.filter(heads, scopes, kinds)
        exact = not (q.entities or q.key_prefix is not None or q.as_of_hlc or q.since_hlc)
        if exact:
            source = self._narrowest(scopes, kinds, None, None)
            restrict = self._c.restrict(native, source[0] == "scopes") if source is not None else None
            return _Pass(lambda dn: self._c.passes(native, dn), native, True), restrict
        ok, restrict = super()._filter(q)
        return _Pass(ok, native, False), (_core.Docs.of(restrict) if restrict is not None else None)

    @staticmethod
    def _count_in(docs: Sequence[int], restrict) -> int:
        return restrict.count(list(docs))

    def _idf_weights(self, toks: Sequence[str], restrict=None) -> dict[str, float]:
        scoped = restrict is not None and self.scoped_idf
        n = len(restrict) if scoped else self._n_present
        top = math.log(1.0 + (n + 0.5) / 0.5)
        terms = list(set(toks))
        dfs = self._c.doc_freqs(terms, restrict if scoped else None)
        return {t: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) if df else top for t, df in zip(terms, dfs)}

    # ---- scorers ----------------------------------------------------------------
    def _lexical(self, toks: list[str], n: int, ok: _Pass, restrict) -> list[tuple[int, float]]:
        if not toks or self._n_present <= 0:
            return []
        toks = list(dict.fromkeys(toks))

        def best(m: int) -> list[tuple[int, float]]:
            return self._c.lexical(toks, m, ok.native, restrict, self._n_present, self._lex_total, self.scoped_idf)

        return best(n) if restrict is not None or ok.exact else self._first(best, n, ok)

    @staticmethod
    def _first(best, n: int, ok) -> list[tuple[int, Any]]:
        """The first ``n`` of a ranking that pass a filter only Python can
        decide: ask for more of the ranking until there are enough."""
        m = 4 * n
        while True:
            got = best(m)
            out = [x for x in got if ok(x[0])]
            if len(out) >= n or len(got) < m:
                return out[:n]
            m *= 4

    def _vector(self, qv, n: int, ok: _Pass, restrict, exact: bool = False) -> list[tuple[int, float]]:
        if not qv.nz or n <= 0:
            return []
        row = qv.row if isinstance(qv, _QRow) else array("H", [v + QSCALE for v in qv.full]).tobytes()
        target = max(1, int(self.probe_fraction * self._n_present))
        direct = restrict is not None and (len(restrict) <= DIRECT_LIMIT or self._ivf is None)
        if direct or ok.exact:
            out = self._c.vector(row, n, ok.native, restrict if direct else None, self.probe_min, target, exact)
        elif self._ivf is None:
            out = self._first(lambda m: self._c.vector(row, m, ok.native, None, 0, 0, True), n, ok)
        else:
            out, scored = [], 0
            sizes = self._c.ivf_sizes()
            for probed, j in enumerate(self._c.nearest_lists(row)):
                if not exact and probed >= self.probe_min and scored >= target and len(out) >= n:
                    break
                scored += sizes[j]
                out += self._first(lambda m: self._c.vector_list(row, m, ok.native, j), n, ok)
                out.sort(key=lambda x: (-x[1], x[0]))
                del out[n:]
        scale = float(QSCALE * QSCALE)
        return [(dn, s / scale) for dn, s in out]


def default_index(**kw) -> MemoryIndex:
    """The index an engine uses when it is given none: compiled if it can be
    (see ``POLIS_CORE`` in the module docstring), else pure Python."""
    want = os.environ.get("POLIS_CORE", "auto").strip().lower() or "auto"
    if want not in ("auto", "rust", "python"):
        raise ValueError(f"POLIS_CORE={want!r}: use auto, rust or python")
    if want == "rust" or (want == "auto" and AVAILABLE):
        return CoreIndex(**kw)
    return MemoryIndex(**kw)


__all__ = ["AVAILABLE", "CoreIndex", "default_index"]
