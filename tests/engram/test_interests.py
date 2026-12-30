"""Tests of standing queries (polis.engram.interests)."""

from __future__ import annotations

import random
import time

import pytest

from polis.engram.interests import Interests, terms
from polis.engram.model import Actor, Record

from .fakes import FakeEngram


def rec(text, scope="task:t1", kind="episodic", writer="w", entities=()):
    return Record.build(scope=scope, kind=kind, content=text, writer=writer, hlc="000000000000001.000000.x",
                        entities=tuple(entities))


def test_terms():
    assert terms("The GSTR-2B for supplier/27AAB is late!") == frozenset({"gstr-2b", "supplier/27aab", "late"})


def test_register_match_and_filters():
    ix = Interests()
    i1 = ix.register("a1", "late gstr-1 filing", min_score=0.6)
    i2 = ix.register("a2", "", entities=["supplier:S9"])
    i3 = ix.register("a3", "credit note", scopes=["run:"], kinds=["semantic"], min_score=1.0)
    ix.register("a4", "credit note approval", min_score=1.0)

    hits = ix.on_record(rec("Supplier S9 is late with GSTR-1 filing", entities=["supplier:S9"]))
    assert {(a, i) for a, i, _ in hits} == {("a1", i1), ("a2", i2)}
    assert ix.on_record(rec("credit note issued", scope="run:r1", kind="semantic"))[0][:2] == ("a3", i3)
    assert ix.on_record(rec("credit note issued", scope="task:t1", kind="semantic")) == []   # scope filter
    assert ix.on_record(rec("credit note issued", scope="run:r1", kind="episodic")) == []    # kind filter
    assert ix.on_record(rec("late gstr-1 filing", writer="a1")) == []                       # own write
    assert ix.inbox("a1").delivered == 1
    d = ix.inbox("a2").drain()
    assert len(d) == 1 and d[0].interest_id == i2 and d[0].score == 1.0 and "S9" in d[0].record.content
    assert ix.inbox("a2").drain() == []

    assert ix.unregister(i1) and not ix.unregister(i1)
    assert ix.on_record(rec("late gstr-1 filing again")) == []
    with pytest.raises(ValueError):
        ix.register("a5", "the of and")


def test_one_delivery_per_agent_and_bounded_inbox():
    ix = Interests(inbox_size=3)
    ix.register("a", "invoice mismatch")
    ix.register("a", "invoice")
    for i in range(10):
        ix.on_record(rec(f"invoice mismatch number {i}"))
    box = ix.inbox("a")
    assert len(box) == 3 and box.delivered == 10 and box.dropped == 7
    got = box.drain(2)
    assert [d.record.content for d in got] == ["invoice mismatch number 7", "invoice mismatch number 8"]
    assert len(box.drain(10)) == 1


def test_system_and_tombstone_records_are_not_pushed():
    ix = Interests()
    ix.register("a", "outcome pass")
    assert ix.on_record(rec("outcome pass", scope="org", entities=["engram:outcome"])) == []
    t = Record.build(scope="task:t1", kind="episodic", content="outcome pass", writer="w", hlc="1", tombstone=True)
    assert ix.on_record(t) == []


def test_prefix_filter_is_exact():
    """The prefix-filtered index finds exactly what brute force finds."""
    rnd = random.Random(7)
    vocab = [f"w{i}" for i in range(300)] + ["supplier", "invoice", "gst"]
    ix = Interests()
    for n in range(800):
        words = rnd.sample(vocab, rnd.randint(1, 5)) + (["supplier"] if n % 2 else [])
        ents = [f"e:{rnd.randrange(50)}"] if n % 5 == 0 else []
        ix.register(f"a{n}", " ".join(words), entities=ents, min_score=rnd.choice([0.3, 0.5, 0.67, 1.0]))
    for m in range(300):
        r = rec(" ".join(rnd.sample(vocab, 8)), writer="writer", entities=[f"e:{rnd.randrange(50)}"])
        fast = {(a, i) for a, i, _ in ix.match(r)}
        rt, re_ = terms(r.text()), frozenset(r.entities)
        slow = {(it.agent_id, it.id) for it in ix._interests.values() if ix.score(it, rt, re_) >= it.min_score}
        assert fast == slow


def test_cost_scales_with_matches_not_interests():
    """10,000 interests x 20,000 records: brute force would be 200,000,000
    comparisons. Every interest and every record also shares one very common
    term ("supplier"), which prefix filtering keeps out of the index."""
    rnd = random.Random(42)
    vocab = [f"topic{i}" for i in range(5000)]
    ix = Interests(inbox_size=50)
    for n in range(10_000):
        ix.register(f"agent{n}", "supplier " + " ".join(rnd.sample(vocab, 3)), min_score=0.75)
    t0 = time.perf_counter()
    matches = 0
    for m in range(20_000):
        text = "supplier filing " + " ".join(rnd.sample(vocab, 6))
        matches += len(ix.on_record(rec(text, writer="w")))
    elapsed = time.perf_counter() - t0
    cost = ix.stats["postings"] + ix.stats["checks"]
    naive = 10_000 * 20_000
    assert ix.stats["records"] == 20_000
    assert matches > 0 and ix.stats["matches"] == matches
    assert cost < naive / 100, cost            # under 1% of brute force (about 0.5% here)
    # each interest needs 3 of its 4 terms, so it is posted under only 2 terms, the rarest ones
    assert all(len(it.posted_terms) == 2 for it in ix._interests.values())
    assert len(ix._by_term.get("supplier", ())) <= 1      # only the very first interest, when it was rare
    assert elapsed < 15


def test_hot_terms_are_rebalanced():
    """Interests posted under a term while it tied for rarest move off it
    once it turns out to be common."""
    ix = Interests(hot_postings=100)
    first = [ix.register(f"a{i}", "hot zebra", min_score=1.0) for i in range(99)]
    assert all(ix.get(i).posted_terms == ("hot",) for i in first)        # ties break lexically
    assert ix.stats["rebalances"] == 0 and len(ix._by_term["hot"]) == 99
    last = ix.register("b", "hot alpha", min_score=1.0)                  # "hot" is now in 100 interests
    assert ix.stats["rebalances"] == 1 and ix.get(last).posted_terms == ("alpha",)
    assert "hot" not in ix._by_term and all(ix.get(i).posted_terms == ("zebra",) for i in first)
    assert len(ix.match(rec("hot zebra today", writer="w"))) == 99
    assert [a for a, _, _ in ix.match(rec("alpha hot", writer="w"))] == ["b"]


def test_attach_feeds_from_engine_subscription():
    eng = FakeEngram()
    ix = Interests(eng)
    ix.register("watcher", "gstin cancelled")
    feed = eng.subscribe()
    w = Actor("writer")
    eng.remember(w, "task:t1", "episodic", "supplier GSTIN cancelled last week")
    eng.remember(w, "task:t1", "episodic", "unrelated chatter")
    assert ix.attach(feed, timeout=0.01) == 2           # ends on the first empty wait
    assert [d.record.content for d in ix.inbox("watcher").drain()] == ["supplier GSTIN cancelled last week"]

    # plain iterables of records or dicts work too
    r = eng.remember(w, "task:t2", "episodic", "GSTIN cancelled for S2")
    assert ix.attach([r.to_dict(), None, r]) == 1
    assert len(ix.inbox("watcher")) == 1


def test_background_thread():
    eng = FakeEngram()
    ix = Interests(eng)
    ix.register("watcher", "refund approved")
    th, stop = ix.attach_engine(timeout=0.01)
    eng.remember(Actor("w"), "run:r1", "episodic", "refund approved for INV-7")
    deadline = time.time() + 5
    while not len(ix.inbox("watcher")) and time.time() < deadline:
        time.sleep(0.01)
    stop.set()
    th.join(2)
    assert not th.is_alive()
    assert ix.inbox("watcher").drain()[0].record.content == "refund approved for INV-7"
    with pytest.raises(RuntimeError):
        Interests().attach_engine()
