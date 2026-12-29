"""Lex search: a small, dependency-free BM25 ranker for definitions.

A definition is indexed as a bag of weighted tokens drawn from four fields:

====================  ======
field                 weight
====================  ======
``key``               2
``title``             2
``synonyms``          3
``body``              1
====================  ======

A token's term frequency in a document is the sum of the weights of the
fields it occurs in (once per occurrence), and the document length is the sum
of all weighted occurrences. The tokenizer lowercases and splits on anything
that is not a letter or a digit, so ``/`` and ``_`` separate words:
``"gst/itc_eligible"`` gives ``["gst", "itc", "eligible"]``.

The final score of a hit is::

    bm25(query, doc) * TIER_BOOST[tier] * outcome_boost(outcome_score)

with ``TIER_BOOST = {governed: 1.5, verified: 1.2, learned: 1.0}`` and
``outcome_boost(s) = 1 + 0.2 * tanh(s)``, where ``s`` is the normalised
outcome score from :meth:`polis.lex.store.LexStore.scores` (in ``(-1, 1)``),
so a definition that tasks have trusted and passed with ranks up to ~15%
higher and one that keeps failing ranks up to ~15% lower.

The SQL side (which documents match, collection statistics, filters) lives
in :mod:`polis.lex.store`; this module holds only the pure functions, so it
can be tested without a database.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Mapping

from .model import Definition

FIELD_WEIGHTS: dict[str, float] = {"key": 2.0, "title": 2.0, "synonyms": 3.0, "body": 1.0}
TIER_BOOST: dict[str, float] = {"governed": 1.5, "verified": 1.2, "learned": 1.0}
K1 = 1.2
B = 0.75

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase ``text`` and split it on every non-alphanumeric character
    (including ``/`` and ``_``)."""
    return _TOKEN.findall((text or "").lower())


def term_frequencies(defn: Definition) -> tuple[dict[str, float], float]:
    """Weighted term frequencies of a definition and its weighted length."""
    tf: dict[str, float] = {}
    fields: list[tuple[str, str]] = [("key", defn.key), ("title", defn.title), ("body", defn.body)]
    fields += [("synonyms", s) for s in defn.synonyms or []]
    length = 0.0
    for name, text in fields:
        w = FIELD_WEIGHTS[name]
        for tok in tokenize(text):
            tf[tok] = tf.get(tok, 0.0) + w
            length += w
    return tf, length


def idf(n_docs: int, df: int) -> float:
    """BM25 inverse document frequency (the non-negative "plus one" form)."""
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def bm25(query_tokens: Iterable[str], doc_tf: Mapping[str, float], doc_len: float,
         df: Mapping[str, int], n_docs: int, avgdl: float,
         k1: float = K1, b: float = B) -> float:
    """BM25 of one document for the (de-duplicated) query tokens."""
    if n_docs <= 0:
        return 0.0
    avgdl = avgdl if avgdl > 0 else 1.0
    score = 0.0
    for tok in set(query_tokens):
        f = doc_tf.get(tok, 0.0)
        if f <= 0:
            continue
        norm = f + k1 * (1.0 - b + b * doc_len / avgdl)
        score += idf(n_docs, df.get(tok, 0)) * f * (k1 + 1.0) / norm
    return score


def tier_boost(tier: str) -> float:
    return TIER_BOOST.get(tier, 1.0)


def outcome_boost(score: float) -> float:
    """``1 + 0.2 * tanh(score)``."""
    return 1.0 + 0.2 * math.tanh(score)


def final_score(base: float, tier: str, outcome_score: float) -> float:
    return base * tier_boost(tier) * outcome_boost(outcome_score)
