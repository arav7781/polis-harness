"""Tests for Lex search: tokenizer, BM25 pieces and LexStore.search ranking."""

from __future__ import annotations

import math

import pytest

from polis.lex import search as S
from polis.lex.model import Definition
from polis.lex.store import LexStore


def mk(key: str, title: str = "", body: str = "", synonyms=(), **kw) -> Definition:
    kw.setdefault("kind", "term")
    kw.setdefault("spec", {"meaning": title})
    kw.setdefault("status", "active")
    return Definition(key=key, title=title, body=body, synonyms=list(synonyms), **kw)


@pytest.fixture
def lex(store):
    return LexStore(store)


def test_tokenize():
    assert S.tokenize("gst/itc_eligible") == ["gst", "itc", "eligible"]
    assert S.tokenize("Late-Filing, GSTR-2B (2024)!") == ["late", "filing", "gstr", "2b", "2024"]
    assert S.tokenize("") == []


def test_term_frequencies_weights():
    d = mk("x/vendor", title="Vendor", body="vendor supplier", synonyms=["supplier"])
    tf, length = S.term_frequencies(d)
    assert tf["vendor"] == 2 + 2 + 1      # key, title, body
    assert tf["supplier"] == 3 + 1        # synonym, body
    assert tf["x"] == 2
    assert length == sum(tf.values())


def test_bm25_and_boosts():
    assert S.idf(10, 1) > S.idf(10, 5) > 0
    assert S.bm25(["a"], {"a": 1.0}, 1.0, {"a": 1}, 0, 1.0) == 0.0
    assert S.bm25(["a", "a"], {"a": 1.0}, 1.0, {"a": 1}, 2, 1.0) == S.bm25(["a"], {"a": 1.0}, 1.0, {"a": 1}, 2, 1.0)
    assert S.outcome_boost(0) == 1.0
    assert S.outcome_boost(10) == pytest.approx(1 + 0.2 * math.tanh(10))
    assert S.final_score(1.0, "governed", 0) == 1.5
    assert S.final_score(1.0, "verified", 0) == 1.2
    assert S.final_score(1.0, "learned", 0) == 1.0


def test_synonym_hit_beats_body_hit(lex):
    lex.put(mk("gst/itc", title="Input tax credit", synonyms=["ITC", "creditable tax"]), 0, "a")
    lex.put(mk("gst/notes", title="Filing notes",
               body="Some general notes that mention creditable things once among many words"), 0, "a")
    lex.put(mk("gst/other", title="Unrelated"), 0, "a")
    hits = lex.search("creditable")
    assert [d.key for d, _ in hits] == ["gst/itc", "gst/notes"]
    assert hits[0][1] > hits[1][1] > 0


def test_governed_beats_learned(lex):
    lex.put(mk("a/late_learned", title="Late filing", tier="learned"), 0, "a")
    lex.put(mk("b/late_governed", title="Late filing", tier="governed"), 0, "a")
    hits = lex.search("late filing")
    assert [d.key for d, _ in hits] == ["b/late_governed", "a/late_learned"]
    assert hits[0][1] == pytest.approx(hits[1][1] * 1.5)
    assert [d.key for d, _ in lex.search("late filing", min_tier="verified")] == ["b/late_governed"]


def test_outcome_boost_changes_rank(lex):
    lex.put(mk("a/x", title="Match rule"), 0, "a")
    lex.put(mk("b/x", title="Match rule"), 0, "a")
    for i in range(5):
        lex.record_use(f"t{i}", "w", "b/x", 1)
        lex.record_outcome(f"t{i}", True)
    lex.record_use("bad", "w", "a/x", 1)
    lex.record_outcome("bad", False)
    hits = lex.search("match")
    assert [d.key for d, _ in hits] == ["b/x", "a/x"]


def test_filters_and_inactive(lex):
    lex.put(mk("gst/rate", title="Tax rate", kind="fact", spec={"value": 0.18}), 0, "a")
    lex.put(mk("hr/rate", title="Pay rate"), 0, "a")
    lex.put(mk("gst/draft_rate", title="Draft rate", status="proposed"), 0, "a")
    assert {d.key for d, _ in lex.search("rate")} == {"gst/rate", "hr/rate"}
    assert [d.key for d, _ in lex.search("rate", domain="hr")] == ["hr/rate"]
    assert [d.key for d, _ in lex.search("rate", kinds=["fact"])] == ["gst/rate"]
    assert lex.search("rate", kinds=[]) == []
    assert "gst/draft_rate" in {d.key for d, _ in lex.search("rate", include_inactive=True)}
    assert lex.search("") == [] and lex.search("rate", k=0) == []
    assert len(lex.search("rate", k=1)) == 1
    with pytest.raises(ValueError):
        lex.search("rate", min_tier="gold")


def test_inactive_returns_one_version_per_key(lex):
    lex.put(mk("gst/x", title="Alpha"), 0, "a")
    lex.put(mk("gst/x", title="Alpha alpha", status="proposed"), 1, "a")
    hits = lex.search("alpha", include_inactive=True)
    assert len(hits) == 1
    hits = lex.search("alpha")
    assert [(d.version, d.status) for d, _ in hits] == [(1, "active")]
