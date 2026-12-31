"""Engram's searchable view of the log: hybrid lexical + vector + graph index.

:class:`MemoryIndex` implements :class:`polis.engram.model.Index`. The engine
mirrors every commit into it (``add``, ``supersede``, ``remove``) and asks it
``search`` and ``neighbours``. It is a *view*: everything in it can be rebuilt
from the log, so it lives in memory and favours speed over durability.

What it keeps
=============

* **Records** by a dense internal number (``docno``) in arrival order, with
  two status bytes: *present* (not removed) and *head* (present and, for a
  keyed record, the current version of its ``(scope, key)``).
* **BM25** inverted index over :meth:`Record.text`, tokenized like
  :func:`polis.lex.search.tokenize` (lowercase, split on non-alphanumerics).
  Each word also adds a lighter ``~stem`` term (:func:`stem`, weight
  :data:`STEM_WEIGHT`), so ``cancelled`` meets ``cancellation`` while an
  exact match still scores higher. Entity names count double: the tokens of
  ``supplier:27AAB`` after the colon are added with weight
  :data:`ENTITY_WEIGHT`.
* **Vectors** from an :class:`~polis.engram.model.Embedder` (default
  :class:`~polis.engram.embed.HashingEmbedder`), quantised to integers and
  stored *packed*: for a group of ``n`` records, dimension ``d`` is one Python
  integer whose 32-bit lanes hold the ``n`` values. The dot product of a
  query with all ``n`` records is then ``sum(q[d] * column[d])`` over the
  query's non-zero dimensions, done by CPython's big-integer arithmetic in C
  (one multiply-add per dimension, not per record), and unpacked with
  :mod:`array`. Integer arithmetic makes the scores exact and identical on
  every machine. Below ``ann_threshold`` records every vector is scored
  (exact search). Beyond it the vectors are split into an **IVF** index:
  spherical k-means centroids (trained on a sample) and one packed list per
  centroid; a query scores the centroids, then probes the nearest lists
  until it has looked at ``probe_fraction`` of the records (at least
  ``probe_min`` lists and until it has ``N`` results that pass the
  filters), so cost grows with the probed share, not with N. The IVF is
  retrained when the index has grown eightfold since the last training.
  Memory is about 2.3 KB of vectors per record at 384 dimensions (a 16-bit
  row plus its 32-bit packed lanes).
* **Entities** (normalised lower case; ``Link(rel, "entity:x")`` counts too),
  **scopes**, **kinds**, **keys** (sorted, for ``key_prefix``), key chains
  (for ``as_of`` heads) and the **link graph** (links and parents, both ways).

How ``search`` scores
=====================

Candidates come from the BM25 top ``N``, the vector top ``N``
(``N = max(50, 4k)``), records carrying a query entity (``q.entities`` or an
entity whose name appears in the query text) and records under
``q.key_prefix``. With no text, entity or key the query is a *browse*: the
newest records that pass the filters. Every candidate passes the filters
first. A candidate's **relevance** is::

    content = w_lexical * rrf(BM25 rank) * bm25 / best bm25
            + w_vector  * rrf(vector rank) * (cos - median cos) / (best cos - median cos)
                                            * min(1, best cos / vector_saturation)
            + w_time    * [the query names a month / year and valid_from falls in it]
            + w_key     * [key matches q.key_prefix]          (+ w_base for a browse)
    rel = content * (1 + w_entity * E) + w_entity_floor * E

where ``E`` is the information-weighted share of the query's entities the
record carries: an entity passed in ``q.entities`` counts 1, an entity whose
name appears in the query text counts ``log(N / n_e) / log(N)`` over the
``N`` records being ranked (1 for an entity on one record, near 0 for a
speaker who said half of a conversation). So a named entity *re-ranks* what
the text matched, strongly when the name is rare, and past the content
matches puts the entity's other records ahead of unrelated ones; it can no
longer lift a frequent speaker's every line above a better content match,
which is what made questions with a false premise (the wrong speaker named)
fail. A query with no text (an entity lookup) scores ``E``.

``rrf(r) = (rrf_k + 1) / (rrf_k + r)`` (reciprocal-rank fusion scaled so
rank 1 gives 1.0; tied scores share a rank; a record missing from a list
gets 0 for it; medians and bests are over the candidate list). Plain RRF
ignores *how much* better rank 1 is; weighting each rank by its list's
confidence lets one decisive exact match (a rare id that BM25 is sure about)
beat many vague matches that both lists rank moderately, and keeps a flat,
undecided vector list (common words, everything ~equally similar) from
drowning a sharp lexical one. ``w_vector`` is 1.0 with a learned embedder
but :data:`HASHING_VECTOR_WEIGHT` (0.1) with the default hashing embedder,
which is mostly a word-form channel: it should rescue what BM25 misses
(inflections, misspellings, through shared 3-grams), not outvote it. The
query's words are IDF-weighted in the vector channel (see ``_qvec``).

When a filter names the records being ranked (one scope or a scope chain,
small enough to enumerate), BM25's IDF and average length are computed over
those records, not the whole store: a word that is everywhere in this
conversation says little here even if it is rare elsewhere.

The tunables chosen on data (``w_entity`` 4.0, ``w_entity_floor`` 0.6,
``w_time`` 0.3, hashing ``w_vector`` 0.1) were picked on 3 of the 10 LoCoMo
conversations and checked on the other 7; see docs/bench/MEMORY.md.

A candidate's **prior** is a weighted mean in ``[0, 1]`` of recency (``0.5 ** (age / half_life)``
on HLC milliseconds, measured from the newest record or ``q.as_of_hlc``),
importance, trust (``trust[id]``, else ``record.confidence``) and scope
proximity (``1 - distance / len(chain)`` with the chain ``q.chain``, else
``q.scopes``, innermost first, so a task record beats the same text in
``org``; an empty ``q.chain`` makes it the same for every record). The score is::

    score = rel * (prior_floor + (1 - prior_floor) * prior)

so priors re-rank relevant records but cannot lift an irrelevant one.
``Hit.why`` splits the score into one additive contribution per signal
(``lexical``, ``vector``, ``entity``, ``time``, ``key``, ``base``, ``recency``,
``importance``, ``trust``, ``scope``); they sum to ``Hit.score``.

Filters: ``scopes`` (record scope in the list), ``kinds``, ``entities``
(any), ``key_prefix``, ``as_of_hlc`` (inclusive: and a keyed record must be
the head *as of* that time), ``since_hlc`` (exclusive). Superseded versions
are hidden unless ``q.include_superseded``.

BM25 is exact except for one shortcut: a term in more than a tenth of the
records (and at least 5,000) only re-scores records that rarer query terms
already found, so a query of common words stays cheap.

Every public method takes one re-entrant lock, so the index is safe to share
between threads.
"""

from __future__ import annotations

import bisect
import heapq
import json
import math
import re
import threading
import zlib
from array import array
from operator import mul
from typing import Any, Iterable, Optional, Sequence

from .embed import HashingEmbedder
from .model import HLC, Embedder, Hit, Query, Record

# -- tunables -------------------------------------------------------------------

K1 = 1.2
B = 0.75
ENTITY_WEIGHT = 2.0          # tf weight of entity-name tokens in BM25
KEY_WEIGHT = 1.5             # tf weight of key tokens (Record.text() puts the key first)
STEM_WEIGHT = 0.5            # tf weight of the extra "~stem" term of each word

DEFAULT_WEIGHTS: dict[str, float] = {
    # relevance (added up)
    "lexical": 1.0, "vector": 1.0, "entity": 4.0, "entity_floor": 0.6, "key": 0.4, "base": 0.5,
    "time": 0.3,
    # priors (weighted mean in [0, 1])
    "recency": 0.25, "importance": 0.2, "trust": 0.3, "scope": 0.25,
}
PRIORS = ("recency", "importance", "trust", "scope")
#: vector weight used with the default HashingEmbedder unless ``weights`` sets one
HASHING_VECTOR_WEIGHT = 0.1

SNAPSHOT_FORMAT = 1          # bump when the snapshot layout or the stored per-record state changes
_SNAP_MAGIC = b"ENGIDX\x00\x01"


def _snap_sections(data: bytes) -> Optional[list[bytes]]:
    """Split snapshot bytes into sections, checking the magic and the CRC."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < len(_SNAP_MAGIC) + 4 \
            or not data.startswith(_SNAP_MAGIC):
        return None
    body = bytes(data[len(_SNAP_MAGIC):-4])
    if zlib.crc32(body) != int.from_bytes(data[-4:], "little"):
        return None
    out, at = [], 0
    while at < len(body):
        if at + 8 > len(body):
            return None
        ln = int.from_bytes(body[at:at + 8], "little")
        at += 8
        if at + ln > len(body):
            return None
        out.append(body[at:at + ln])
        at += ln
    return out


DIRECT_LIMIT = 2048          # filters narrower than this score their records one by one
QSCALE = 1024                # vector quantisation: value v -> round(v * QSCALE)
_LANE_BIAS = 1 << 31         # every packed lane holds score + 2**31, so lanes are unsigned
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase ``text`` and split on every non-alphanumeric character."""
    return _TOKEN.findall((text or "").lower())


_SUFFIXES = ("ations", "ation", "ings", "ing", "ments", "ment", "edly", "ed", "ies", "es", "s", "ly")
_STEMS: dict[str, str] = {}


def stem(tok: str) -> str:
    """A deliberately light suffix stripper for BM25's extra stem terms:
    ``cancelled``, ``cancellation`` -> ``cancell``; ``suppliers`` ->
    ``supplier``; ``delayed``, ``delaying``, ``delays`` -> ``delay``. Returns
    "" for short or non-alphabetic tokens (ids, numbers), which only match
    exactly."""
    out = _STEMS.get(tok)
    if out is not None:
        return out
    out = ""
    if len(tok) > 4 and tok.isalpha():
        out = tok
        for suf in _SUFFIXES:
            if not tok.endswith(suf) or len(tok) - len(suf) < 3:
                continue
            base = tok[:-len(suf)]
            if suf == "ies":
                base += "y"
            elif suf == "es" and not base.endswith(("s", "x", "z", "ch", "sh")):
                base = tok[:-1]                      # "invoices" -> "invoice"
            elif suf == "s" and tok.endswith(("ss", "us", "is")):
                continue
            # stopped -> stopp -> stop (but keep ll/ss/zz: cancell, process)
            if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "aeioulsz":
                base = base[:-1]
            out = base
            break
    if len(_STEMS) < 500_000:
        _STEMS[tok] = out
    return out


def query_terms(toks: Sequence[str]) -> list[str]:
    """BM25 terms of a query: its tokens, then their ``~stem`` terms."""
    out = list(dict.fromkeys(toks))
    for t in list(out):
        st = stem(t)
        if st:
            out.append("~" + st)
    return list(dict.fromkeys(out))


def norm_entity(e: str) -> str:
    """Entities compare case-insensitively: ``"Supplier:27AAB "`` -> ``"supplier:27aab"``."""
    return (e or "").strip().lower()


def entity_tail_tokens(e: str) -> list[str]:
    """The name part of an entity, tokenized: ``supplier:27aab`` -> ``["27aab"]``."""
    tail = e.split(":", 1)[1] if ":" in e else e
    return tokenize(tail)


# -- packed integer vectors --------------------------------------------------------

_OFFSETS: dict[int, int] = {}


def _offset(n: int) -> int:
    """An integer with ``2**31`` in each of its ``n`` 32-bit lanes."""
    off = _OFFSETS.get(n)
    if off is None:
        off = int.from_bytes(b"\x00\x00\x00\x80" * n, "little")
        if len(_OFFSETS) < 4096:
            _OFFSETS[n] = off
    return off


def _pack(rows: Sequence[array], dim: int) -> list[int]:
    """Columns of a group of quantised rows: ``cols[d]`` has row ``i``'s value
    of dimension ``d`` in 32-bit lane ``i``."""
    a16 = array("H")
    a16.frombytes(b"".join(r.tobytes() for r in rows))
    a32 = array("I", a16)
    return [int.from_bytes(a32[d::dim].tobytes(), "little") for d in range(dim)]


def _lanes(total: int, n: int) -> array:
    out = array("I")
    out.frombytes(total.to_bytes(4 * n, "little"))
    return out


class _QVec:
    """A query vector in the forms the scorers need."""

    __slots__ = ("full", "nz", "corr")

    def __init__(self, vals: Sequence[int]):
        self.full = list(vals)                                  # for per-row dot products
        self.nz = [(d, v) for d, v in enumerate(vals) if v]     # for packed columns
        # rows store value + QSCALE; subtracting this gives the true dot product
        self.corr = QSCALE * sum(vals)

    def cos(self, lane: int) -> float:
        return (lane - _LANE_BIAS - self.corr) / float(QSCALE * QSCALE)


class _TopN:
    """Keeps the ``n`` best (lane, docno) pairs that pass ``ok``; ties go to the
    lower docno (the older record), so results are deterministic."""

    __slots__ = ("n", "ok", "heap", "scored")

    def __init__(self, n: int, ok):
        self.n = n
        self.ok = ok
        self.heap: list[tuple[int, int]] = []     # (lane, -docno), min-heap = worst first
        self.scored = 0

    def full(self) -> bool:
        return len(self.heap) >= self.n

    def offer(self, lane: int, dn: int) -> None:
        h = self.heap
        if len(h) >= self.n and (lane, -dn) <= h[0]:
            return
        if not self.ok(dn):
            return
        if len(h) < self.n:
            heapq.heappush(h, (lane, -dn))
        else:
            heapq.heapreplace(h, (lane, -dn))

    def offer_lanes(self, lanes: array, docnos: list[int], start: int) -> None:
        """Offer a packed chunk's scores; ``docnos[start + i]`` owns lane ``i``."""
        self.scored += len(lanes)
        h = self.heap
        if len(h) >= self.n:
            thr = h[0][0]
            idx = [i for i, s in enumerate(lanes) if s >= thr]
            if not idx:
                return
            order = sorted(idx, key=lanes.__getitem__, reverse=True)
        else:
            # heap not full yet: look at the best few first, and only sort
            # the whole chunk if the filter rejected too many of them
            m = max(4 * self.n, 64)
            if len(lanes) > 2 * m:
                order = heapq.nlargest(m, range(len(lanes)), key=lanes.__getitem__)
                if self._take(order, lanes, docnos, start) or (len(h) >= self.n and lanes[order[-1]] < h[0][0]):
                    return
                done = set(order)
                order = sorted((i for i in range(len(lanes)) if i not in done),
                               key=lanes.__getitem__, reverse=True)
            else:
                order = sorted(range(len(lanes)), key=lanes.__getitem__, reverse=True)
        self._take(order, lanes, docnos, start)

    def _take(self, order, lanes: array, docnos: list[int], start: int) -> bool:
        """Offer lanes in descending order; True once the rest cannot qualify."""
        h = self.heap
        for i in order:
            lane = lanes[i]
            if len(h) >= self.n and lane < h[0][0]:
                return True
            self.offer(lane, docnos[start + i])
        return False

    def result(self) -> list[tuple[int, int]]:
        """(docno, lane) best first."""
        return [(-nd, lane) for lane, nd in sorted(self.heap, reverse=True)]


class _Group:
    """A set of records whose vectors are scored together: sealed packed
    chunks plus a short unpacked tail. Chunks are merged by shifting packed
    integers (cheap), log-structured: when ``fan`` chunks of one size sit at
    the end they become one."""

    __slots__ = ("docnos", "chunks", "sealed", "seal", "fan")

    def __init__(self, seal: int = 256, fan: int = 4):
        self.docnos: list[int] = []
        self.chunks: list[list] = []     # [start, n, cols]
        self.sealed = 0                  # docnos[:sealed] are in chunks
        self.seal = seal
        self.fan = fan

    def __len__(self) -> int:
        return len(self.docnos)

    def add(self, dn: int, rows: list, dim: int) -> None:
        self.docnos.append(dn)
        if len(self.docnos) - self.sealed >= self.seal:
            self._seal_tail(rows, dim)

    def bulk(self, dns: Sequence[int], rows: list, dim: int) -> None:
        """Add many records and pack them as one chunk."""
        if not dns:
            return
        start = len(self.docnos)
        self.docnos.extend(dns)
        if self.sealed == start:
            self.chunks.append([start, len(dns), _pack([rows[d] for d in dns], dim)])
            self.sealed = len(self.docnos)
        elif len(self.docnos) - self.sealed >= self.seal:
            self._seal_tail(rows, dim)

    def _seal_tail(self, rows: list, dim: int) -> None:
        start = self.sealed
        dns = self.docnos[start:]
        self.chunks.append([start, len(dns), _pack([rows[d] for d in dns], dim)])
        self.sealed = len(self.docnos)
        fan = self.fan
        while len(self.chunks) >= fan and len({c[1] for c in self.chunks[-fan:]}) == 1:
            group = self.chunks[-fan:]
            del self.chunks[-fan:]
            cols = list(group[0][2])
            shift = 32 * group[0][1]
            for c in group[1:]:
                for d in range(dim):
                    cols[d] += c[2][d] << shift
                shift += 32 * c[1]
            self.chunks.append([group[0][0], sum(c[1] for c in group), cols])

    def score(self, qv: _QVec, rows: list, top: _TopN) -> None:
        nz = qv.nz
        for start, n, cols in self.chunks:
            total = _offset(n)
            for d, v in nz:
                total += v * cols[d]
            top.offer_lanes(_lanes(total, n), self.docnos, start)
        full = qv.full
        for dn in self.docnos[self.sealed:]:
            top.scored += 1
            top.offer(sum(map(mul, full, rows[dn])) + _LANE_BIAS, dn)


def _score_rows(qv: _QVec, dns: Sequence[int], rows: list, top: _TopN) -> None:
    """Exactly score an arbitrary (small) set of records, one dot product each."""
    full = qv.full
    for dn in dns:
        top.scored += 1
        top.offer(sum(map(mul, full, rows[dn])) + _LANE_BIAS, dn)


class _IVF:
    """Inverted-file ANN over the packed vectors (see the module docstring)."""

    def __init__(self, centroids: list[array], dim: int):
        self.dim = dim
        self.centroids = centroids
        self.ccols = _pack(centroids, dim)
        self.lists = [_Group(seal=32, fan=4) for _ in centroids]
        self.trained_n = 0

    def nearest(self, qv: _QVec) -> list[int]:
        """Centroid numbers, nearest first."""
        n = len(self.centroids)
        total = _offset(n)
        for d, v in qv.nz:
            total += v * self.ccols[d]
        lanes = _lanes(total, n)
        return sorted(range(n), key=lambda i: (-lanes[i], i))

    def assign(self, nz: Sequence[tuple[int, int]]) -> int:
        """The nearest centroid of a vector given as its non-zero (dim, value)
        pairs (ties go to the lower centroid number)."""
        n = len(self.centroids)
        total = _offset(n)
        ccols = self.ccols
        for d, v in nz:
            total += v * ccols[d]
        lanes = _lanes(total, n)
        return lanes.index(max(lanes))


def _row_qvec(row: array) -> _QVec:
    return _QVec([u - QSCALE for u in row])


def _row_nz(row: array) -> list[tuple[int, int]]:
    """Non-zero (dim, value) pairs of a stored row."""
    return [(d, u - QSCALE) for d, u in enumerate(row) if u != QSCALE]


def _quantise_dense(vec: Sequence[float]) -> array:
    """Unit vector -> unsigned row (value * QSCALE + QSCALE, rounded)."""
    n = math.sqrt(sum(x * x for x in vec))
    s = (QSCALE / n) if n > 0 else 0.0
    return array("H", [min(2 * QSCALE, max(0, int(x * s + QSCALE + 0.5))) for x in vec])


def _ranks(scores: Sequence[float]) -> list[int]:
    """Competition ranks of scores sorted best first: ties share a rank
    (``[9, 7, 7, 3] -> [1, 2, 2, 4]``), so equal records fuse equally."""
    out, prev, rank = [], None, 0
    for i, s in enumerate(scores, 1):
        if s != prev:
            rank, prev = i, s
        out.append(rank)
    return out


# -- temporal cues ----------------------------------------------------------------

_MONTHS = {m: i + 1 for i, m in enumerate(("january february march april may june july august september "
                                            "october november december").split())}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items()) if m != "may"})
_MONTHS["sept"] = 9


def query_time(toks: Sequence[str]) -> Optional[tuple[Optional[int], Optional[int]]]:
    """(year, month) the query names, either may be None; None if it names
    neither. ``may`` and ``march`` count as months only next to a number
    ("may 2023", "8 may"), not as verbs."""
    year = month = None
    for i, t in enumerate(toks):
        if t.isdigit() and len(t) == 4 and 1900 <= int(t) <= 2200:
            year = int(t)
        m = _MONTHS.get(t)
        if m is not None:
            if t in ("may", "march", "mar"):
                near = toks[max(0, i - 1):i] + toks[i + 1:i + 2]
                if not any(x.isdigit() for x in near):
                    continue
            month = m
    if year is None and month is None:
        return None
    return year, month


def time_matches(when: tuple[Optional[int], Optional[int]], ts: float) -> bool:
    """Whether a unix time falls in the (year, month) a query named."""
    import datetime as _dt
    try:
        d = _dt.datetime.fromtimestamp(float(ts), _dt.timezone.utc)
    except (OverflowError, OSError, ValueError):
        return False
    year, month = when
    return (year is None or d.year == year) and (month is None or d.month == month)


# -- the index --------------------------------------------------------------------

class MemoryIndex:
    """In-memory hybrid index over Engram records (see the module docstring).

    ``embedder``: any :class:`~polis.engram.model.Embedder` (default
    ``HashingEmbedder(384)``). ``ann_threshold``: number of records beyond
    which vector search switches from exact to IVF. ``half_life_days``:
    recency half-life. ``weights``: overrides of :data:`DEFAULT_WEIGHTS`.
    ``probe_fraction`` / ``probe_min``: how much of the IVF a query scores.

    :class:`polis.engram.core.CoreIndex` is this index with its storage and
    inner loops compiled; it returns the same results."""

    backend = "python"

    def __init__(self, embedder: Optional[Embedder] = None, ann_threshold: int = 20000, *,
                 half_life_days: float = 7.0, weights: Optional[dict] = None, rrf_k: int = 20,
                 prior_floor: float = 0.4, probe_fraction: float = 0.15, probe_min: int = 6,
                 sample_per_centroid: int = 24, kmeans_iters: int = 5, vector_saturation: float = 0.35):
        self.embedder = embedder or HashingEmbedder()
        self.dim = int(self.embedder.dim)
        self.ann_threshold = int(ann_threshold)
        self.half_life_ms = max(1.0, half_life_days * 86_400_000.0)
        self.weights = dict(DEFAULT_WEIGHTS)
        if isinstance(self.embedder, HashingEmbedder):
            self.weights["vector"] = HASHING_VECTOR_WEIGHT
        if weights:
            unknown = set(weights) - set(DEFAULT_WEIGHTS)
            if unknown:
                raise ValueError(f"unknown weights {sorted(unknown)}")
            self.weights.update(weights)
        self.rrf_k = rrf_k
        self.vector_saturation = vector_saturation
        #: IDF and average length over the ranked records when a filter names them (see _lexical)
        self.scoped_idf = True
        #: weigh a mentioned entity by its information content (see _entity_weights)
        self.entity_ic = True
        self.entity_mode = "mul"
        #: weigh query words by IDF in the vector channel (see _qvec)
        self.vector_idf = True
        self.prior_floor = prior_floor
        self.probe_fraction = probe_fraction
        self.probe_min = probe_min
        self.sample_per_centroid = sample_per_centroid
        self.kmeans_iters = kmeans_iters
        self._sparse = getattr(self.embedder, "embed_sparse", None)
        try:
            import inspect
            self._sparse_weights = self._sparse is not None and "weights" in inspect.signature(self._sparse).parameters
        except (TypeError, ValueError):
            self._sparse_weights = False
        self._lock = threading.RLock()

        # records and status
        self._recs: list[Record] = []
        self._ord: dict[str, int] = {}
        self._present = bytearray()
        self._head = bytearray()
        self._ms: list[int] = []
        self._ents: list[tuple[str, ...]] = []
        self._n_present = 0
        self._max_ms = 0
        # lexical
        self._post: dict[str, dict[int, float]] = {}
        self._dlen: list[float] = []
        self._lex_total = 0.0
        # vectors
        self._rows: list[array] = []
        self._flat: Optional[_Group] = _Group(seal=256, fan=4)
        self._ivf: Optional[_IVF] = None
        # secondary indexes
        self._by_scope: dict[str, set[int]] = {}
        self._by_kind: dict[str, set[int]] = {}
        self._by_entity: dict[str, list[int]] = {}
        self._ent_tail: dict[str, list[tuple[str, frozenset]]] = {}   # first tail token -> entities
        self._keys: list[str] = []                                    # sorted distinct keys
        self._by_key: dict[str, list[int]] = {}
        self._chains: dict[tuple[str, str], list[int]] = {}
        self._heads: dict[tuple[str, str], int] = {}
        # graph
        self._out: list[tuple[str, ...]] = []
        self._in: dict[str, list[int]] = {}

    # ---- the Index protocol: writes --------------------------------------------
    def __len__(self) -> int:
        with self._lock:
            return self._n_present

    def add(self, rec: Record) -> None:
        """Index ``rec`` and make it current: a keyed record becomes the head of
        its (scope, key), demoting the previous head. Adding a record that is
        already indexed only makes it the head again (the engine does this
        when a newer version is removed)."""
        self.add_many([rec])

    def add_many(self, recs: Iterable[Record]) -> None:
        """``add`` for many records (embeds them in one batch)."""
        recs = [r for r in recs if not r.tombstone]
        with self._lock:
            fresh: list[Record] = []
            seen: set[str] = set()
            for r in recs:
                dn = self._ord.get(r.id)
                if dn is not None and self._present[dn]:
                    self._make_head(dn)
                elif r.id not in seen:
                    seen.add(r.id)
                    fresh.append(r)
            if not fresh:
                return
            rows, nzs = self._embed_rows([r.text() for r in fresh])
            for r, row, nz in zip(fresh, rows, nzs):
                self._insert(r, row, nz)

    def supersede(self, old_id: str, new: Record) -> None:
        """``new`` is the head of the key now; ``old_id`` stays indexed (for
        ``include_superseded`` and ``as_of``) but is no longer searchable."""
        with self._lock:
            if new.id not in self._ord or not self._present[self._ord[new.id]]:
                self.add(new)
            ndn = self._ord[new.id]
            odn = self._ord.get(old_id)
            if odn is not None and odn != ndn:
                self._set_head(odn, 0)
            self._make_head(ndn)

    def remove(self, record_id: str) -> None:
        """Take a record out (tombstoned or expired). Its id is kept so the
        graph stays consistent, but it never matches again unless re-added."""
        with self._lock:
            dn = self._ord.get(record_id)
            if dn is None or not self._present[dn]:
                return
            rec = self._recs[dn]
            self._present[dn] = 0
            self._head[dn] = 0
            self._n_present -= 1
            tf, length = self._tf(rec)
            self._unpost(dn, tf)
            self._lex_total -= length
            s = self._by_scope.get(rec.scope)
            if s is not None:
                s.discard(dn)
            k = self._by_kind.get(rec.kind)
            if k is not None:
                k.discard(dn)
            if rec.key is not None:
                ck = (rec.scope, rec.key)
                if self._heads.get(ck) == dn:
                    del self._heads[ck]

    # ---- internals: writes ----------------------------------------------------
    def _embed_rows(self, texts: list[str]) -> tuple[list[array], list[list[tuple[int, int]]]]:
        """Embed and quantise. Each row holds ``round(v * QSCALE) + QSCALE``
        per dimension (0..2048, so it fits an unsigned 16-bit array); the
        second list has each row's non-zero (dim, round(v * QSCALE)) pairs."""
        if self._sparse is not None:
            out, nzs = [], []
            base = array("H", [QSCALE]) * self.dim
            bias = QSCALE + 0.5
            for t in texts:
                row = array("H", base)
                nz = []
                # |x| <= 1 for a unit vector, so int() lands in 0..2048 without clamping
                for d, x in self._sparse(t).items():
                    u = int(x * QSCALE + bias)
                    row[d] = u
                    if u != QSCALE:
                        nz.append((d, u - QSCALE))
                out.append(row)
                nzs.append(nz)
            return out, nzs
        vecs = self.embedder.embed(texts)
        if len(vecs) != len(texts):
            raise ValueError("embedder returned the wrong number of vectors")
        out = []
        for v in vecs:
            if len(v) != self.dim:
                raise ValueError(f"embedder returned {len(v)} dimensions, expected {self.dim}")
            out.append(_quantise_dense(v))
        return out, [_row_nz(r) for r in out]

    def _qvec(self, text: str, restrict=None) -> _QVec:
        """The query's vector. With a sparse embedder that takes word weights
        (the hashing one) and ``vector_idf`` on, each query word is weighted
        by its IDF over the records being ranked, so the vector channel stops
        matching on "what", "did" and "the" and matches rare words, and their
        misspellings and inflections through the shared 3-grams."""
        if self.vector_idf and self._sparse is not None and self._sparse_weights:
            toks = tokenize(text)
            if toks:
                wts = self._idf_weights(toks, restrict)
                vec = self._sparse(text, weights=wts)
                row = array("H", [QSCALE]) * self.dim
                for d, x in vec.items():
                    row[d] = int(x * QSCALE + QSCALE + 0.5)
                return _row_qvec(row)
        rows, _ = self._embed_rows([text])
        return _row_qvec(rows[0])

    def _idf_weights(self, toks: Sequence[str], restrict=None) -> dict[str, float]:
        """IDF of each token over the ranked records (``restrict``) or the store;
        a token in no record gets the largest IDF (it may be a misspelling
        that only the 3-grams can match)."""
        post = self._post
        if restrict is not None and self.scoped_idf:
            n = len(restrict)
            rset = None
        else:
            n = self._n_present
        out: dict[str, float] = {}
        top = math.log(1.0 + (n + 0.5) / 0.5)
        for t in set(toks):
            p = post.get(t)
            if not p:
                out[t] = top
                continue
            if restrict is not None and self.scoped_idf:
                if rset is None:
                    rset = set(restrict)
                df = sum(1 for d in p if d in rset) if len(p) < n else sum(1 for d in restrict if d in p)
            else:
                df = len(p)
            out[t] = math.log(1.0 + (n - df + 0.5) / (df + 0.5)) if df else top
        return out

    def _entity_weights(self, q: Query, toks: list[str], restrict) -> dict[str, float]:
        """Query entities and how much each one tells: entities passed in
        ``q.entities`` count fully; an entity *mentioned* in the query text
        counts by its information content among the ranked records,
        ``log(N / n_e) / log(N)`` (1 for an entity on one record, 0 for one on
        every record). A speaker who said half of a conversation is a weak
        cue; a supplier id on three records of a million is a strong one.
        Entities on none of the ranked records are dropped."""
        out = {norm_entity(e): 1.0 for e in q.entities}
        out.pop("", None)
        for e in self._mentioned_entities(toks):
            if e in out:
                continue
            if not self.entity_ic:
                out[e] = 1.0
                continue
            lst = self._by_entity.get(e, ())
            if restrict is not None:
                n_e = self._count_in(lst, restrict)
                n = len(restrict)
            else:
                n_e = sum(1 for d in lst if self._present[d])
                n = self._n_present
            if n_e <= 0:
                continue
            out[e] = 1.0 if n <= 1 else min(1.0, max(0.0, math.log(n / n_e) / math.log(n)))
        return out

    @staticmethod
    def _count_in(docs: Sequence[int], restrict) -> int:
        """How many of ``docs`` are among the ranked records."""
        rset = set(restrict)
        return sum(1 for d in docs if d in rset)

    def _tf(self, rec: Record) -> tuple[dict[str, float], float]:
        tf: dict[str, float] = {}
        length = 0.0
        key_toks = tokenize(rec.key or "")
        for tok in key_toks:
            tf[tok] = tf.get(tok, 0.0) + KEY_WEIGHT
            length += KEY_WEIGHT
        # Record.text() starts with the key; count the rest as body
        body = rec.text()
        if rec.key and body.startswith(rec.key):
            body = body[len(rec.key):]
        for tok in tokenize(body):
            tf[tok] = tf.get(tok, 0.0) + 1.0
            length += 1.0
        for e in self._entities_of(rec):
            for tok in entity_tail_tokens(e):
                tf[tok] = tf.get(tok, 0.0) + ENTITY_WEIGHT
                length += ENTITY_WEIGHT
        # word stems as extra, lighter terms (not counted in the length)
        for tok, f in list(tf.items()):
            st = stem(tok)
            if st:
                k = "~" + st
                tf[k] = tf.get(k, 0.0) + STEM_WEIGHT * f
        return tf, length

    @staticmethod
    def _entities_of(rec: Record) -> tuple[str, ...]:
        ents = [norm_entity(e) for e in rec.entities]
        for link in rec.links:
            if link.target.startswith("entity:"):
                ents.append(norm_entity(link.target[len("entity:"):]))
        seen: dict[str, None] = {}
        for e in ents:
            if e:
                seen.setdefault(e, None)
        return tuple(seen)

    def _insert(self, rec: Record, row: array, nz: list[tuple[int, int]]) -> None:
        dn = self._ord.get(rec.id)
        if dn is not None:
            # removed earlier and now re-added: revive in place
            self._revive(dn, rec)
            return
        dn = len(self._recs)
        self._ord[rec.id] = dn
        self._recs.append(rec)
        self._present.append(1)
        self._head.append(1)
        self._n_present += 1
        tf, length = self._tf(rec)
        self._lex_total += length
        self._store(dn, rec, tf, length, row, nz)
        self._insert_meta(dn, rec)
        if rec.key is not None:
            self._make_head(dn)
        if self._ivf is None and len(self._recs) > self.ann_threshold:
            self.build_ann()
        elif self._ivf is not None and len(self._recs) >= 8 * self._ivf.trained_n:
            self.build_ann()

    def _store(self, dn: int, rec: Record, tf: dict[str, float], length: float, row: array,
               nz: list[tuple[int, int]]) -> None:
        """Keep a new record's postings, length and vector. This, ``_unpost``,
        ``_repost``, ``_set_head``, ``_restore`` and the scorers (``_lexical``,
        ``_vector``) are what a compiled core replaces (polis/engram/core.py)."""
        post = self._post
        for tok, f in tf.items():
            p = post.get(tok)
            if p is None:
                post[tok] = {dn: f}
            else:
                p[dn] = f
        self._dlen.append(length)
        self._rows.append(row)
        if self._ivf is not None:
            self._ivf.lists[self._ivf.assign(nz)].add(dn, self._rows, self.dim)
        else:
            self._flat.add(dn, self._rows, self.dim)

    def _unpost(self, dn: int, terms: Iterable[str]) -> None:
        """Drop a removed record's postings and length."""
        for tok in terms:
            p = self._post.get(tok)
            if p is not None:
                p.pop(dn, None)
                if not p:
                    del self._post[tok]
        self._dlen[dn] = 0.0

    def _repost(self, dn: int, tf: dict[str, float], length: float) -> None:
        for tok, f in tf.items():
            self._post.setdefault(tok, {})[dn] = f
        self._dlen[dn] = length

    def _set_head(self, dn: int, on: int) -> None:
        self._head[dn] = on

    def _insert_meta(self, dn: int, rec: Record) -> None:
        """Everything about a new docno that is cheap to derive from the record
        alone (no tokenizing, no embedding): time, entities, scope / kind /
        key / chain indexes and the link graph. Shared by ``_insert`` and
        snapshot loading."""
        try:
            ms = HLC.millis(rec.hlc)
        except (ValueError, AttributeError):
            ms = int(rec.committed_at * 1000)
        self._ms.append(ms)
        if ms > self._max_ms:
            self._max_ms = ms
        ents = self._entities_of(rec)
        self._ents.append(ents)
        # secondary indexes
        self._by_scope.setdefault(rec.scope, set()).add(dn)
        self._by_kind.setdefault(rec.kind, set()).add(dn)
        for e in ents:
            lst = self._by_entity.get(e)
            if lst is None:
                self._by_entity[e] = [dn]
                toks = entity_tail_tokens(e)
                if toks:
                    self._ent_tail.setdefault(toks[0], []).append((e, frozenset(toks)))
            else:
                lst.append(dn)
        if rec.key is not None:
            lst = self._by_key.get(rec.key)
            if lst is None:
                self._by_key[rec.key] = [dn]
                bisect.insort(self._keys, rec.key)
            else:
                lst.append(dn)
            self._chains.setdefault((rec.scope, rec.key), []).append(dn)
        # graph
        out = tuple(dict.fromkeys([l.target for l in rec.links if not l.target.startswith("entity:")]
                                  + list(rec.parents)))
        self._out.append(out)
        for t in out:
            self._in.setdefault(t, []).append(dn)

    def _revive(self, dn: int, rec: Record) -> None:
        self._present[dn] = 1
        self._head[dn] = 1
        self._n_present += 1
        tf, length = self._tf(rec)
        self._repost(dn, tf, length)
        self._lex_total += length
        self._by_scope.setdefault(rec.scope, set()).add(dn)
        self._by_kind.setdefault(rec.kind, set()).add(dn)
        if rec.key is not None:
            self._make_head(dn)

    def _make_head(self, dn: int) -> None:
        rec = self._recs[dn]
        self._set_head(dn, 1)
        if rec.key is None:
            return
        ck = (rec.scope, rec.key)
        cur = self._heads.get(ck)
        if cur is not None and cur != dn:
            self._set_head(cur, 0)
        self._heads[ck] = dn

    # ---- ANN -------------------------------------------------------------------
    def build_ann(self) -> None:
        """(Re)build the IVF index now: spherical k-means on a sample, then
        assign every present record to its nearest centroid. Called
        automatically past ``ann_threshold`` (and again when the index has
        grown eightfold since the last build)."""
        with self._lock:
            live = [dn for dn in range(len(self._recs)) if self._present[dn]]
            if len(live) < 2:
                return
            c = max(4, int(math.sqrt(len(live))))
            want = min(len(live), c * self.sample_per_centroid)
            step = len(live) / want
            sample = [live[int(i * step)] for i in range(want)]
            sample_nz = [_row_nz(self._rows[dn]) for dn in sample]
            # deterministic seeds spread over the sample
            cstep = len(sample) / c
            cents = [array("H", self._rows[sample[int(i * cstep)]]) for i in range(c)]
            ivf = _IVF(cents, self.dim)
            for _ in range(self.kmeans_iters):
                members: list[list[int]] = [[] for _ in range(c)]
                for i, nz in enumerate(sample_nz):
                    members[ivf.assign(nz)].append(sample[i])
                new = []
                used = set()
                for j in range(c):
                    if members[j]:
                        new.append(self._centroid([self._rows[dn] for dn in members[j]]))
                    else:
                        # re-seed an empty cluster with an unused sample point
                        k = (j * 7919) % len(sample)
                        while sample[k] in used:
                            k = (k + 1) % len(sample)
                        used.add(sample[k])
                        new.append(array("H", self._rows[sample[k]]))
                ivf = _IVF(new, self.dim)
            buckets: list[list[int]] = [[] for _ in range(c)]
            for dn in live:
                buckets[ivf.assign(_row_nz(self._rows[dn]))].append(dn)
            for j, dns in enumerate(buckets):
                ivf.lists[j].bulk(dns, self._rows, self.dim)
            ivf.trained_n = len(self._recs)
            self._ivf = ivf
            self._flat = None

    def _centroid(self, rows: list[array]) -> array:
        m = len(rows)
        sums = [sum(col) for col in zip(*rows)]
        vec = [(s / m) - QSCALE for s in sums]
        return _quantise_dense(vec)

    # ---- reads -------------------------------------------------------------------
    def doc_freq(self, term: str) -> int:
        """Number of indexed records whose BM25 terms include ``term`` (a token
        as :func:`tokenize` makes it). Lets callers drop common words from a
        long query before searching."""
        with self._lock:
            p = self._post.get(term)
            return len(p) if p else 0

    def get(self, record_id: str) -> Optional[Record]:
        with self._lock:
            dn = self._ord.get(record_id)
            return self._recs[dn] if dn is not None else None

    def is_head(self, record_id: str) -> bool:
        with self._lock:
            dn = self._ord.get(record_id)
            return bool(dn is not None and self._head[dn])

    def stats(self) -> dict:
        with self._lock:
            out = {"backend": self.backend, "records": len(self._recs), "present": self._n_present, "tokens": len(self._post),
                   "entities": len(self._by_entity), "keys": len(self._keys), "ann": self._ivf is not None}
            if self._ivf is not None:
                sizes = [len(g) for g in self._ivf.lists]
                out.update(lists=len(sizes), largest_list=max(sizes), smallest_list=min(sizes))
            return out

    def _filter(self, q: Query):
        """``ok(docno)`` for ``q``'s filters, plus a small explicit candidate
        list when an index narrows the filter down cheaply (else None)."""
        recs, ents_of = self._recs, self._ents
        use_head = not q.include_superseded and not q.as_of_hlc
        status = self._head if use_head else self._present
        scopes = set(q.scopes) if q.scopes is not None else None
        kinds = set(q.kinds) if q.kinds is not None else None
        qents = {norm_entity(e) for e in q.entities} if q.entities else None
        prefix = q.key_prefix
        as_of, since = q.as_of_hlc, q.since_hlc
        check_as_of_head = bool(as_of) and not q.include_superseded
        head_cache: dict[tuple[str, str], Optional[int]] = {}

        def head_as_of(dn: int, rec: Record) -> bool:
            ck = (rec.scope, rec.key)
            if ck not in head_cache:
                best, best_key = None, None
                for d in self._chains.get(ck, ()):
                    r = recs[d]
                    if self._present[d] and r.hlc <= as_of:
                        k = (r.version, r.hlc, d)
                        if best_key is None or k > best_key:
                            best, best_key = d, k
                head_cache[ck] = best
            return head_cache[ck] == dn

        def ok(dn: int) -> bool:
            if not status[dn]:
                return False
            r = recs[dn]
            if scopes is not None and r.scope not in scopes:
                return False
            if kinds is not None and r.kind not in kinds:
                return False
            if prefix is not None and not (r.key is not None and r.key.startswith(prefix)):
                return False
            if qents is not None and not qents.intersection(ents_of[dn]):
                return False
            if since and not r.hlc > since:
                return False
            if as_of:
                if r.hlc > as_of:
                    return False
                if check_as_of_head and r.key is not None and not head_as_of(dn, r):
                    return False
            return True

        restrict = None
        source = self._narrowest(scopes, kinds, qents, prefix)
        if source is not None:
            restrict = sorted(dn for dn in self._enumerate(source) if ok(dn))
        return ok, restrict

    def _narrowest(self, scopes, kinds, qents, prefix) -> Optional[tuple[str, Any]]:
        """The most selective index that can enumerate a filter, as
        ``(which, names)``, or None when none is narrow enough to be worth it."""
        sources: list[tuple[int, Any]] = []
        if scopes is not None:
            sources.append((sum(len(self._by_scope.get(s, ())) for s in scopes), ("scopes", scopes)))
        if kinds is not None:
            sources.append((sum(len(self._by_kind.get(k, ())) for k in kinds), ("kinds", kinds)))
        if qents is not None:
            sources.append((sum(len(self._by_entity.get(e, ())) for e in qents), ("entities", qents)))
        if prefix is not None:
            ks = self._keys_with_prefix(prefix, limit=None)
            sources.append((sum(len(self._by_key[k]) for k in ks), ("keys", ks)))
        if not sources:
            return None
        size, source = min(sources, key=lambda s: s[0])
        return source if size <= max(4096, len(self._recs) // 20) else None

    def _enumerate(self, source: tuple[str, Any]) -> set[int]:
        which, names = source
        index = {"scopes": self._by_scope, "kinds": self._by_kind, "entities": self._by_entity,
                 "keys": self._by_key}[which]
        out: set[int] = set()
        for name in names:
            out.update(index.get(name, ()))
        return out

    def _keys_with_prefix(self, prefix: str, limit: Optional[int] = 2000) -> list[str]:
        i = bisect.bisect_left(self._keys, prefix)
        out = []
        while i < len(self._keys) and self._keys[i].startswith(prefix):
            out.append(self._keys[i])
            i += 1
            if limit is not None and len(out) >= limit:
                break
        return out

    def _lexical(self, toks: list[str], n: int, ok, restrict) -> list[tuple[int, float]]:
        """BM25 top ``n`` (docno, score) among records passing ``ok``."""
        if not toks or self._n_present <= 0:
            return []
        post = self._post
        dlen = self._dlen
        acc: dict[int, float] = {}
        k1b = K1 * (1.0 - B)
        if restrict is not None:
            # The filter names the documents being ranked (one scope, a scope
            # chain), so IDF and the average length are taken over them, not
            # over the whole store: a word that is everywhere in this
            # conversation (a speaker's name) says little here, even if it is
            # rare in the store. Tokens in no ranked document score nothing.
            plist = [(t, post[t]) for t in dict.fromkeys(toks) if t in post]
            if not plist or not restrict:
                return []
            n_docs = len(restrict) if self.scoped_idf else self._n_present
            avgdl = (sum(dlen[dn] for dn in restrict) / len(restrict)) if self.scoped_idf else \
                (self._lex_total / max(1, self._n_present))
            if avgdl <= 0:
                avgdl = 1.0
            kb = K1 * B / avgdl
            cols = []
            rset = None
            for t, p in plist:
                if len(p) < len(restrict):
                    if rset is None:
                        rset = set(restrict)
                    hits = [(dn, f) for dn, f in p.items() if dn in rset]
                else:
                    hits = [(dn, p[dn]) for dn in restrict if dn in p]
                if not hits:
                    continue
                df = len(hits) if self.scoped_idf else len(p)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                cols.append((idf, hits))
            for idf, hits in cols:
                for dn, f in hits:
                    acc[dn] = acc.get(dn, 0.0) + idf * f * (K1 + 1.0) / (f + k1b + kb * dlen[dn])
        else:
            n_docs = self._n_present
            avgdl = (self._lex_total / n_docs) if n_docs else 1.0
            if avgdl <= 0:
                avgdl = 1.0
            kb = K1 * B / avgdl
            terms = []
            for t in dict.fromkeys(toks):
                p = post.get(t)
                if p:
                    idf = math.log(1.0 + (n_docs - len(p) + 0.5) / (len(p) + 0.5))
                    terms.append((len(p), t, p, idf))
            if not terms:
                return []
            terms.sort()
            # very common terms only re-score documents already found by rarer ones
            big = max(5000, n_docs // 10)
            for df, _, p, idf in terms:
                if df > big and acc:
                    for dn in acc:
                        f = p.get(dn)
                        if f:
                            acc[dn] += idf * f * (K1 + 1.0) / (f + k1b + kb * dlen[dn])
                else:
                    get = acc.get
                    for dn, f in p.items():
                        acc[dn] = get(dn, 0.0) + idf * f * (K1 + 1.0) / (f + k1b + kb * dlen[dn])
        out: list[tuple[int, float]] = []
        for dn, s in sorted(acc.items(), key=lambda kv: (-kv[1], kv[0])):
            if restrict is not None or ok(dn):
                out.append((dn, s))
                if len(out) >= n:
                    break
        return out

    def _vector(self, qv: _QVec, n: int, ok, restrict, exact: bool = False) -> list[tuple[int, float]]:
        """Vector top ``n`` (docno, cosine) among records passing ``ok``."""
        if not qv.nz:
            return []
        top = _TopN(n, ok)
        rows = self._rows
        if restrict is not None and len(restrict) <= DIRECT_LIMIT:
            _score_rows(qv, restrict, rows, top)
        elif self._ivf is None:
            self._flat.score(qv, rows, top)
        else:
            ivf = self._ivf
            target = max(1, int(self.probe_fraction * self._n_present))
            for probed, j in enumerate(ivf.nearest(qv)):
                if not exact and probed >= self.probe_min and top.scored >= target and top.full():
                    break
                ivf.lists[j].score(qv, rows, top)
        return [(dn, qv.cos(lane)) for dn, lane in top.result()]

    def lexical_search(self, q: Query, n: Optional[int] = None) -> list[tuple[Record, float]]:
        """BM25 alone (with ``q``'s filters): (record, score) best first."""
        with self._lock:
            ok, restrict = self._filter(q)
            res = self._lexical(query_terms(tokenize(q.text)), n or q.k, ok, restrict)
            return [(self._recs[dn], s) for dn, s in res]

    def vector_search(self, q: Query, n: Optional[int] = None, exact: bool = False) -> list[tuple[Record, float]]:
        """Vector similarity alone (with ``q``'s filters): (record, cosine)
        best first. ``exact=True`` scores every record even when the IVF
        index is active (the ground truth for measuring ANN recall)."""
        with self._lock:
            ok, restrict = self._filter(q)
            res = self._vector(self._qvec(q.text), n or q.k, ok, restrict, exact=exact)
            return [(self._recs[dn], s) for dn, s in res]

    def _vec_conf(self, c: float, vec: list[tuple[int, float]]) -> float:
        """How much a cosine ``c`` from the vector list ``vec`` (best first)
        should count, in [0, 1]: its height above the list's median relative
        to the best, scaled down when even the best match is weak
        (below ``vector_saturation``). A flat list (every candidate about as
        similar as the next, typical when the query's words are common)
        therefore carries little weight, and a list with one clear winner
        carries a lot."""
        if c <= 0:
            return 0.0
        top = vec[0][1]
        med = vec[len(vec) // 2][1] if len(vec) >= 8 else 0.0
        x = 1.0 if top <= med else max(0.0, (c - med) / (top - med))
        return x * min(1.0, top / self.vector_saturation)

    def _mentioned_entities(self, toks: list[str]) -> set[str]:
        tokset = set(toks)
        out = set()
        for t in tokset:
            for e, need in self._ent_tail.get(t, ()):
                if need <= tokset:
                    out.add(e)
        return out

    def search(self, q: Query, trust: Optional[dict] = None) -> list[Hit]:
        """Hybrid search (see the module docstring). Returns the best ``q.k``."""
        with self._lock:
            if q.k <= 0 or self._n_present == 0:
                return []
            w = self.weights
            ok, restrict = self._filter(q)
            toks = tokenize(q.text)
            n_cand = max(50, 4 * q.k)
            ent_w = self._entity_weights(q, toks, restrict)
            qents = set(ent_w)
            ent_norm = len(qents) or 1
            when = query_time(toks) if w.get("time") else None

            rk = self.rrf_k
            lex_part: dict[int, float] = {}
            vec_part: dict[int, float] = {}
            if toks:
                lex = self._lexical(query_terms(toks), n_cand, ok, restrict)
                top = lex[0][1] if lex else 1.0
                for (dn, s), r in zip(lex, _ranks([s for _, s in lex])):
                    lex_part[dn] = w["lexical"] * (rk + 1) / (rk + r) * (s / top)
                qv = self._qvec(q.text, restrict)
                vec = self._vector(qv, n_cand, ok, restrict)
                for (dn, c), r in zip(vec, _ranks([c for _, c in vec])):
                    conf = self._vec_conf(c, vec)
                    if conf > 0:
                        vec_part[dn] = w["vector"] * (rk + 1) / (rk + r) * conf
            cands: dict[int, None] = dict.fromkeys(lex_part)
            cands.update(dict.fromkeys(vec_part))
            # entity candidates: newest first, a bounded number per entity
            for e in sorted(qents):
                if ent_w[e] <= 0:
                    continue
                taken = 0
                for dn in reversed(self._by_entity.get(e, ())):
                    if dn not in cands and ok(dn):
                        cands[dn] = None
                        taken += 1
                        if taken >= 200:
                            break
            key_match = q.key_prefix is not None
            if key_match:
                taken = 0
                for key in self._keys_with_prefix(q.key_prefix):
                    for dn in self._by_key[key]:
                        if dn not in cands and ok(dn):
                            cands[dn] = None
                            taken += 1
                    if taken >= 1000:
                        break
            browse = not toks and not qents and not key_match
            if browse:
                src = reversed(restrict) if restrict is not None else range(len(self._recs) - 1, -1, -1)
                looked = 0
                for dn in src:
                    looked += 1
                    if restrict is not None or ok(dn):
                        cands[dn] = None
                        if len(cands) >= n_cand:
                            break
                    if looked >= 50_000:
                        break

            now_ms = HLC.millis(q.as_of_hlc) if q.as_of_hlc else self._max_ms
            chain_src = q.chain if getattr(q, "chain", None) is not None else q.scopes
            chain_pos: dict[str, int] = {}
            if chain_src:
                for i, sc in enumerate(chain_src):
                    chain_pos.setdefault(sc, i)
            chain_len = len(chain_src) if chain_src else 0
            prior_w = {p: w[p] for p in PRIORS}
            prior_sum = sum(prior_w.values()) or 1.0
            floor = self.prior_floor
            hits: list[Hit] = []
            for dn in cands:
                rec = self._recs[dn]
                why: dict[str, float] = {}
                rel_parts: dict[str, float] = {}
                if dn in lex_part:
                    rel_parts["lexical"] = lex_part[dn]
                if dn in vec_part:
                    rel_parts["vector"] = vec_part[dn]
                if qents:
                    carried = [ent_w[e] for e in qents.intersection(self._ents[dn])]
                    # the strongest named entity the record is about, or the share of all
                    # of them if that is larger (see the module docstring: "aspects")
                    share = max(max(carried), sum(carried) / ent_norm) if carried else 0.0
                    if share > 0:
                        if self.entity_mode == "mul" and toks:
                            # a name in the query re-ranks what its text matched;
                            # it never lifts a record that matched nothing
                            base = sum(rel_parts.values())
                            ent = base * w["entity"] * share if base > 0 else 0.0
                            # and a small floor, so that past the content matches the
                            # named entity's other records come before unrelated ones
                            ent += w["entity_floor"] * share
                            if ent > 0:
                                rel_parts["entity"] = ent
                        elif self.entity_mode == "mul":
                            rel_parts["entity"] = share          # an entity lookup (no text)
                        else:
                            rel_parts["entity"] = w["entity"] * share
                if when is not None and rec.valid_from is not None and rel_parts and time_matches(when, rec.valid_from):
                    rel_parts["time"] = w["time"]
                if key_match and rec.key is not None and rec.key.startswith(q.key_prefix):
                    rel_parts["key"] = w["key"]
                if browse:
                    rel_parts["base"] = w["base"]
                rel = sum(rel_parts.values())
                if rel <= 0:
                    continue
                age = max(0, now_ms - self._ms[dn])
                t = trust.get(rec.id, rec.confidence) if trust else rec.confidence
                vals = {
                    "recency": 0.5 ** (age / self.half_life_ms),
                    "importance": min(1.0, max(0.0, rec.importance)),
                    "trust": min(1.0, max(0.0, float(t))),
                    "scope": (1.0 - chain_pos[rec.scope] / chain_len) if rec.scope in chain_pos else 1.0,
                }
                for name, part in rel_parts.items():
                    why[name] = part * floor
                for p in PRIORS:
                    why[p] = rel * (1.0 - floor) * prior_w[p] * vals[p] / prior_sum
                hits.append(Hit(record=rec, score=sum(why.values()), why=why))
            hits.sort(key=lambda h: (-h.score, h.record.id))
            return hits[:q.k]

    def neighbours(self, record_id: str, depth: int = 1, limit: int = 500,
                   per_entity: int = 50) -> list[str]:
        """Record ids reachable from ``record_id`` in up to ``depth`` hops over
        links and parents (both directions) and shared entities (the newest
        ``per_entity`` records of each entity), nearest first. Only present
        records are returned; the start record is not."""
        with self._lock:
            start = self._ord.get(record_id)
            if start is None:
                return []
            seen = {start}
            out: list[str] = []
            frontier = [start]
            for _ in range(max(0, depth)):
                nxt: list[int] = []
                for dn in frontier:
                    near: list[int] = []
                    for t in self._out[dn]:
                        d = self._ord.get(t)
                        if d is not None:
                            near.append(d)
                    near.extend(self._in.get(self._recs[dn].id, ()))
                    for e in self._ents[dn]:
                        near.extend(self._by_entity.get(e, ())[-per_entity:])
                    for d in sorted(set(near)):
                        if d in seen:
                            continue
                        seen.add(d)
                        nxt.append(d)
                        if self._present[d]:
                            out.append(self._recs[d].id)
                            if len(out) >= limit:
                                return out
                frontier = nxt
                if not frontier:
                    break
            return out

    # ---- snapshots -----------------------------------------------------------------
    def fingerprint(self) -> Optional[dict]:
        """What a snapshot must have been written with to be loadable here:
        the snapshot format, how records are tokenized and weighted into
        postings, and the embedder (class, dimension and its own fingerprint).
        None when the embedder cannot say what it is (a callable without a
        ``fingerprint``): then snapshots are neither written nor loaded."""
        emb = self.embedder
        efp = getattr(emb, "fingerprint", None)
        if callable(efp):
            efp = efp()
        if efp is None:
            return None
        return {"format": SNAPSHOT_FORMAT, "tf": [KEY_WEIGHT, ENTITY_WEIGHT, STEM_WEIGHT, list(_SUFFIXES),
                                                   _TOKEN.pattern], "qscale": QSCALE, "dim": self.dim,
                "embedder": efp}

    def snapshot(self, meta: Optional[dict] = None) -> bytes:
        """The index as bytes (see :meth:`load_snapshot`). Only present records
        are written, renumbered in arrival order, so a snapshot is also a
        compaction of removed ones. ``meta`` (JSON) is stored alongside: the
        engine records which log positions the snapshot covers."""
        fp = self.fingerprint()
        if fp is None:
            raise ValueError("this index's embedder has no fingerprint; it cannot be snapshotted")
        with self._lock:
            live = [dn for dn in range(len(self._recs)) if self._present[dn]]
            remap = {dn: i for i, dn in enumerate(live)}
            n = len(live)
            ids = [self._recs[dn].id for dn in live]
            head = bytes(self._head[dn] for dn in live)
            dlen = array("f", [self._dlen[dn] for dn in live])
            terms: list[str] = []
            counts = array("I")
            docs = array("I")
            tfs = array("f")
            for t, p in self._post.items():
                pairs = [(remap[d], f) for d, f in p.items() if d in remap]
                if not pairs:
                    continue
                terms.append(t)
                counts.append(len(pairs))
                docs.extend(d for d, _ in pairs)
                tfs.extend(f for _, f in pairs)
            rows = array("H")
            for dn in live:
                rows.extend(self._rows[dn])
            ivf = None
            members = array("I")
            cents = array("H")
            if self._ivf is not None:
                for c in self._ivf.centroids:
                    cents.extend(c)
                where = {}
                for j, g in enumerate(self._ivf.lists):
                    for d in g.docnos:
                        if d in remap:
                            where[remap[d]] = j
                members = array("I", [where.get(i, 0) for i in range(n)])
                ivf = {"centroids": len(self._ivf.centroids), "trained_n": self._ivf.trained_n}
            header = {"fingerprint": fp, "n": n, "ids": ids, "terms": terms, "lex_total": sum(dlen),
                      "ivf": ivf, "meta": meta or {}}
        sections = [json.dumps(header, separators=(",", ":")).encode(), head, dlen.tobytes(), counts.tobytes(),
                    docs.tobytes(), tfs.tobytes(), zlib.compress(rows.tobytes(), 1), cents.tobytes(),
                    members.tobytes()]
        body = b"".join(len(x).to_bytes(8, "little") + x for x in sections)
        return _SNAP_MAGIC + body + zlib.crc32(body).to_bytes(4, "little")

    @staticmethod
    def snapshot_meta(data: bytes) -> Optional[dict]:
        """The header of a snapshot (fingerprint, n, meta; no ids), or None if
        ``data`` is not an intact snapshot."""
        sections = _snap_sections(data)
        if sections is None:
            return None
        try:
            h = json.loads(sections[0])
        except ValueError:
            return None
        h.pop("ids", None)
        h.pop("terms", None)
        return h

    def load_snapshot(self, data: bytes, records: dict) -> Optional[dict]:
        """Fill this (empty) index from :meth:`snapshot` bytes. ``records`` maps
        record id -> :class:`Record` (the engine has them from its log
        replay); a snapshotted id missing there (compacted away since) is left
        out. Returns the snapshot's ``meta``, or None (index untouched) if the
        bytes are damaged, were written with another fingerprint, or the index
        is not empty."""
        sections = _snap_sections(data)
        if sections is None or len(sections) != 9:
            return None
        try:
            h = json.loads(sections[0])
        except ValueError:
            return None
        if h.get("fingerprint") != self.fingerprint():
            return None
        n, dim = int(h["n"]), self.dim
        ids: list[str] = h["ids"]
        head = sections[1]
        dlen = array("f")
        dlen.frombytes(sections[2])
        counts, docs, tfs = array("I"), array("I"), array("f")
        counts.frombytes(sections[3])
        docs.frombytes(sections[4])
        tfs.frombytes(sections[5])
        rows_all = array("H")
        rows_all.frombytes(zlib.decompress(sections[6]))
        cents = array("H")
        cents.frombytes(sections[7])
        members = array("I")
        members.frombytes(sections[8])
        if (len(ids) != n or len(head) != n or len(dlen) != n or len(rows_all) != n * dim
                or len(counts) != len(h["terms"]) or len(docs) != len(tfs) or sum(counts) != len(docs)):
            return None
        with self._lock:
            if self._recs:
                return None
            keep = [i for i, rid in enumerate(ids) if rid in records]
            full = len(keep) == n
            remap = None if full else {old: new for new, old in enumerate(keep)}
            for new_dn, old in enumerate(keep):
                rec = records[ids[old]]
                self._ord[rec.id] = new_dn
                self._recs.append(rec)
                self._present.append(1)
                self._head.append(head[old])
                self._insert_meta(new_dn, rec)
                if rec.key is not None and head[old]:
                    self._heads[(rec.scope, rec.key)] = new_dn
            self._n_present = len(keep)
            self._lex_total = float(sum(dlen[old] for old in keep))
            terms, posts, at = h["terms"], [], 0
            for t, c in zip(terms, counts):
                d, f = docs[at:at + c], tfs[at:at + c]
                at += c
                if not full:
                    pairs = [(remap[x], y) for x, y in zip(d, f) if x in remap]
                    d, f = array("I", [x for x, _ in pairs]), array("f", [y for _, y in pairs])
                if d:
                    posts.append((t, d, f))
            if not full:
                rows_all = array("H", b"".join(rows_all[i * dim:(i + 1) * dim].tobytes() for i in keep))
            ivf = None
            if h.get("ivf"):
                nc = int(h["ivf"]["centroids"])
                buckets: list[list[int]] = [[] for _ in range(nc)]
                for new_dn, old in enumerate(keep):
                    buckets[members[old]].append(new_dn)
                ivf = ([cents[j * dim:(j + 1) * dim] for j in range(nc)], buckets, int(h["ivf"]["trained_n"]))
            self._restore([dlen[old] for old in keep], rows_all, posts, ivf)
            if ivf is None and len(self._recs) > self.ann_threshold:
                self.build_ann()
        return h.get("meta") or {}

    def _restore(self, dlen: list[float], rows: array, posts: list[tuple[str, array, array]], ivf) -> None:
        """Take over a snapshot's lengths, vectors, postings (term, records,
        weights) and IVF lists (centroids, members, trained_n); the records
        themselves are in place already."""
        dim = self.dim
        self._dlen.extend(dlen)
        self._rows.extend(rows[i * dim:(i + 1) * dim] for i in range(len(dlen)))
        for t, d, f in posts:
            self._post[t] = dict(zip(d, f))
        if ivf is not None:
            cents, buckets, trained_n = ivf
            self._ivf = _IVF(cents, dim)
            for j, dns in enumerate(buckets):
                self._ivf.lists[j].bulk(dns, self._rows, dim)
            self._ivf.trained_n = trained_n
            self._flat = None
        else:
            self._flat = _Group(seal=256, fan=4)
            self._flat.bulk(list(range(len(dlen))), self._rows, dim)

    def prune(self, drop) -> int:
        """Remove every present record for which ``drop(record)`` is true (the
        engine passes "expired"); returns how many."""
        with self._lock:
            gone = [self._recs[dn].id for dn in range(len(self._recs)) if self._present[dn] and drop(self._recs[dn])]
            for rid in gone:
                self.remove(rid)
            return len(gone)

    def canonical_state(self) -> dict:
        """The searchable state keyed by record id, independent of arrival order
        (what a snapshot reload must reproduce exactly): present and head ids,
        postings, lengths, vectors and the entity / scope / key indexes."""
        with self._lock:
            live = [dn for dn in range(len(self._recs)) if self._present[dn]]
            rid = {dn: self._recs[dn].id for dn in live}
            post = {}
            for t, p in self._post.items():
                q = {rid[d]: round(f, 6) for d, f in p.items() if d in rid}
                if q:
                    post[t] = q
            return {"present": sorted(rid.values()),
                    "head": sorted(rid[dn] for dn in live if self._head[dn]),
                    "heads": sorted((ck, rid[dn]) for ck, dn in self._heads.items() if dn in rid),
                    "postings": post,
                    "dlen": {rid[dn]: round(self._dlen[dn], 6) for dn in live},
                    "rows": {rid[dn]: self._rows[dn].tobytes() for dn in live},
                    "entities": {e: sorted(rid[d] for d in lst if d in rid) for e, lst in self._by_entity.items()
                                 if any(d in rid for d in lst)},
                    "scopes": {sc: sorted(rid[d] for d in st if d in rid) for sc, st in self._by_scope.items()
                               if any(d in rid for d in st)},
                    "lex_total": round(sum(self._dlen[dn] for dn in live), 3)}

    def close(self) -> None:
        """Nothing to release (in-memory); present for the engine's shutdown."""


__all__ = ["MemoryIndex", "DEFAULT_WEIGHTS", "HASHING_VECTOR_WEIGHT", "tokenize", "stem", "query_terms", "norm_entity"]
