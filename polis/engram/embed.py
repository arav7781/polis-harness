"""Embedders for Engram: text -> unit vectors, with no model and no network.

The index (:mod:`polis.engram.index`) needs *some* vector for every record so
that recall can find paraphrases that share no exact word with the query.
:class:`HashingEmbedder` gives a deterministic one from feature hashing:

=====================  =========================================  ===========
feature                example for ``"late invoices"``            weight
=====================  =========================================  ===========
word unigram           ``late``, ``invoices``                     1.0
word bigram            ``late invoices``                          0.6
character 3-gram       ``<la lat ate te> <in inv ... es>``        0.9 / sqrt(n)
=====================  =========================================  ===========

where ``n`` is the number of 3-grams of that word, so every word's 3-grams
together weigh about as much as the word itself. The 3-grams are what make
``invoice``, ``invoices`` and ``invoicing`` land close together although the
words differ (BM25, which matches whole words, cannot do that).

Each feature is hashed with BLAKE2b (fixed, unlike Python's salted
``hash``) to a bucket and a sign (+1/-1), so collisions cancel out on average
instead of piling up. A word's unigram, the strongest feature, goes to two
buckets at weight ``1/sqrt(2)`` each, so one unlucky collision between two
words moves a cosine half as much (3-grams are many and light, and average
out on their own). Counts are damped with sublinear term
frequency ``1 + ln(tf)`` (per word and per bigram), and the result is L2
normalised, so the dot product of two vectors is their cosine. The same text
gives the same vector on every machine and every run.

:class:`CallableEmbedder` wraps any ``fn(texts) -> vectors`` (an embedding API
or a local model) behind the same :class:`~polis.engram.model.Embedder`
protocol, so a learned model can replace the hashing one without touching the
index. Nothing in the tests calls it with a real service.
"""

from __future__ import annotations

import math
import re
import hashlib
import threading
from typing import Callable, Optional, Sequence

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

UNIGRAM_WEIGHT = 1.0
BIGRAM_WEIGHT = 0.6
TRIGRAM_WEIGHT = 0.9        # spread over a word's 3-grams: each gets TRIGRAM_WEIGHT / sqrt(n)
_SPREAD = 1.0 / math.sqrt(2.0)   # a word's unigram goes to two buckets at this weight each
EMBED_VERSION = 1                # bump when the features or hashing change (invalidates index snapshots)


def tokenize(text: str) -> list[str]:
    """Lowercase ``text`` and split it on every non-alphanumeric character
    (the same rule as :func:`polis.lex.search.tokenize`)."""
    return _TOKEN.findall((text or "").lower())


def _buckets(feature: str, dim: int, n: int = 1) -> list[tuple[int, float]]:
    """Hash a feature string to ``n`` (bucket, sign) pairs with BLAKE2b.

    Spreading a feature over two buckets (weight ``1/sqrt(2)`` each) halves
    the damage any single collision does, which matters at small ``dim``."""
    # BLAKE2b, not CRC-32: CRC is linear, so similar strings modulo a small
    # dim collide far more often than chance
    h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8 * n).digest()
    out = []
    for i in range(n):
        v = int.from_bytes(h[8 * i:8 * i + 8], "little")
        out.append((v % dim, 1.0 if (v >> 63) == 0 else -1.0))
    return out


def l2_normalise(vec: list[float]) -> list[float]:
    """Return ``vec`` scaled to unit length (a zero vector stays zero)."""
    n = math.sqrt(sum(x * x for x in vec))
    if n <= 0.0:
        return vec
    inv = 1.0 / n
    return [x * inv for x in vec]


class HashingEmbedder:
    """Deterministic feature-hashing embedder (see the module docstring).

    ``dim`` is the vector length. ``trigram_buckets=2`` spreads 3-grams over
    two buckets as well (a little better at small ``dim``, ~30% slower). Word
    features are cached (the vocabulary is
    much smaller than the corpus), which keeps embedding at a few tens of
    microseconds for a short record; the cache is dropped when it passes
    ``cache_size`` words (bigram buckets are cached too, up to four times
    as many). Thread-safe: the word cache is guarded by a lock; the bigram
    cache only ever maps a string to its one fixed value, so a race can at
    worst compute it twice."""

    def __init__(self, dim: int = 384, cache_size: int = 200_000, trigram_buckets: int = 1):
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.cache_size = cache_size
        self.trigram_buckets = max(1, int(trigram_buckets))
        self._words: dict[str, tuple[tuple[int, float], ...]] = {}
        self._bigrams: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    # ---- features ---------------------------------------------------------------
    def _word_features(self, word: str) -> tuple[tuple[int, float], ...]:
        """(bucket, signed weight) pairs for one word: its unigram plus its
        character 3-grams, merged per bucket. Cached."""
        feats = self._words.get(word)
        if feats is not None:
            return feats
        acc: dict[int, float] = {}
        w = UNIGRAM_WEIGHT * _SPREAD
        for b, s in _buckets("w:" + word, self.dim, 2):
            acc[b] = acc.get(b, 0.0) + s * w
        padded = "<" + word + ">"
        grams = [padded[i:i + 3] for i in range(len(padded) - 2)]
        if grams:
            nb = self.trigram_buckets
            w = TRIGRAM_WEIGHT / math.sqrt(len(grams) * nb)
            for g in grams:
                for b, s in _buckets("c:" + g, self.dim, nb):
                    acc[b] = acc.get(b, 0.0) + s * w
        feats = tuple(sorted(acc.items()))
        with self._lock:
            if len(self._words) >= self.cache_size:
                self._words.clear()
            self._words[word] = feats
        return feats

    def embed_sparse(self, text: str, weights: Optional[dict] = None) -> dict[int, float]:
        """The unit vector of one text as ``{bucket: value}`` (only non-zero
        buckets). Short texts touch ~100 of the 384 buckets, so this form is
        cheaper for the index to quantise than the dense list.

        ``weights`` (word -> factor, default 1) scales each word's features
        (a bigram by the geometric mean of its two words). The index passes
        IDF weights for a *query*, so the cosine counts a rare word's (and
        its 3-grams') overlap far more than "what" or "did"; records are
        embedded unweighted."""
        toks = tokenize(text)
        acc: dict[int, float] = {}
        if not toks:
            return acc
        counts: dict[str, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        get = acc.get
        for word, c in counts.items():
            tf = 1.0 + math.log(c) if c > 1 else 1.0
            if weights is not None:
                tf *= weights.get(word, 1.0)
            for b, v in self._word_features(word):
                acc[b] = get(b, 0.0) + tf * v
        bigrams: dict[str, int] = {}
        for a, b in zip(toks, toks[1:]):
            g = a + " " + b
            bigrams[g] = bigrams.get(g, 0) + 1
        cache = self._bigrams
        for g, c in bigrams.items():
            w = (1.0 + math.log(c) if c > 1 else 1.0) * BIGRAM_WEIGHT
            if weights is not None:
                a, b = g.split(" ", 1)
                w *= math.sqrt(max(0.0, weights.get(a, 1.0)) * max(0.0, weights.get(b, 1.0)))
            hit = cache.get(g)
            if hit is None:
                hit = _buckets("b:" + g, self.dim)[0]
                if len(cache) >= 4 * self.cache_size:
                    cache.clear()
                cache[g] = hit
            i, sign = hit
            acc[i] = get(i, 0.0) + sign * w
        n = math.sqrt(sum(x * x for x in acc.values()))
        if n <= 0.0:
            return {}
        inv = 1.0 / n
        return {i: x * inv for i, x in acc.items() if x}

    def fingerprint(self) -> dict:
        """Everything that decides this embedder's vectors (index snapshots
        written with another fingerprint are not loaded)."""
        return {"class": "HashingEmbedder", "version": EMBED_VERSION, "dim": self.dim,
                "trigram_buckets": self.trigram_buckets,
                "weights": [UNIGRAM_WEIGHT, BIGRAM_WEIGHT, TRIGRAM_WEIGHT]}

    def embed_one(self, text: str) -> list[float]:
        """The unit vector of one text (dense)."""
        vec = [0.0] * self.dim
        for i, x in self.embed_sparse(text).items():
            vec[i] = x
        return vec

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Unit vectors for ``texts``, in order (the Embedder protocol)."""
        return [self.embed_one(t) for t in texts]


class CallableEmbedder:
    """Adapt any ``fn(texts) -> list of vectors`` to the Embedder protocol.

    ``fn`` might call an embedding API or a local model. ``fingerprint``
    names the model (e.g. ``"bge-small-en-v1.5"``) so index snapshots can be
    reused across restarts; without it every open re-embeds. Texts are sent in
    batches of ``batch_size``; every vector must have ``dim`` entries, and is
    L2 normalised unless ``normalise=False`` (the index assumes unit
    vectors, so leave it on unless ``fn`` already returns them)."""

    def __init__(self, fn: Callable[[Sequence[str]], Sequence[Sequence[float]]], dim: int,
                 batch_size: int = 64, normalise: bool = True, fingerprint: Optional[str] = None):
        if dim < 1:
            raise ValueError("dim must be positive")
        self.fn = fn
        self._fingerprint = fingerprint
        self.dim = dim
        self.batch_size = max(1, batch_size)
        self.normalise = normalise

    def fingerprint(self) -> Optional[dict]:
        """``{"callable": fingerprint, dim, normalise}`` when a ``fingerprint``
        (for example the model's name and version) was given, else None: the
        index cannot tell whether two functions embed alike, so without one
        it neither writes nor loads snapshots."""
        if self._fingerprint is None:
            return None
        return {"class": "CallableEmbedder", "callable": str(self._fingerprint), "dim": self.dim,
                "normalise": self.normalise}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            vecs = list(self.fn(batch))
            if len(vecs) != len(batch):
                raise ValueError(f"embedding function returned {len(vecs)} vectors for {len(batch)} texts")
            for v in vecs:
                v = [float(x) for x in v]
                if len(v) != self.dim:
                    raise ValueError(f"embedding has {len(v)} dimensions, expected {self.dim}")
                out.append(l2_normalise(v) if self.normalise else v)
        return out


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of two vectors (0.0 if either is zero)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


__all__ = ["HashingEmbedder", "CallableEmbedder", "tokenize", "cosine", "l2_normalise"]
