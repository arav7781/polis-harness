"""Tests of crash handoff capsules (polis.engram.capsule) against FakeEngram."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from polis.engram.capsule import (CAPSULE_KEY, Capsule, Pins, close_item, load_capsule, make_capsule,
                                  open_item, open_items, restore_context, save_capsule, sign, verify_capsule)
from polis.engram.consolidate import Consolidator, estimate_tokens
from polis.engram.model import Actor, Fenced, Query
from polis.identity import new_key, pub_bytes

from .fakes import FakeEngram

STEWARD = Actor("steward")


def setup_world():
    eng = FakeEngram()
    a = Actor("a1", epoch=1, task="t1", run="r1", team="recon")
    for i in range(5):
        eng.remember(Actor(f"o{i}"), "org", "semantic", {"value": f"org policy {i}"}, key=f"policy/{i}",
                     importance=0.8)
    eng.remember(Actor("b1"), "run:r1", "semantic", {"value": "deadline is Nov 20"}, key="run/deadline",
                 importance=0.9)
    facts = [eng.remember(a, "task:t1", "semantic", {"value": f"invoice INV-{i} total {i * 100}"},
                          key=f"inv/{i}", importance=0.6) for i in range(5)]
    for i in range(300):
        eng.remember(a, "task:t1", "episodic", f"step {i}: compared line items of INV-{i % 5} batch {i}",
                     importance=0.3)
    eng.remember(a, "task:t1", "working", {"text": "scratch: next check INV-4 vs GSTR-2B"}, importance=0.5)
    con = Consolidator(eng, digest_tokens=200, parent_of={"task:t1": "run:r1", "run:r1": "team:recon"})
    con.consolidate_tree(["org", "team:recon"], STEWARD)
    return eng, a, facts, con


def test_make_capsule_contents_and_budget():
    eng, a, facts, con = setup_world()
    q = open_item(eng, a, "task:t1", "Is INV-3 a duplicate of INV-1?", importance=0.7)
    done = open_item(eng, a, "task:t1", "Fetch GSTR-2B for October")
    close_item(eng, a, "task:t1", done.id, "fetched")
    assert [r.id for r in open_items(eng, ["task:t1"])] == [q.id]

    pins = Pins(eng)
    pins.read(facts[2].id)
    pins.pin(facts[4])
    cap = make_capsule(eng, a, "t1", a.chain().scopes, recall_query="INV-3 duplicate", budget_tokens=1200,
                       pins=pins)
    assert cap.agent_id == "a1" and cap.task_id == "t1" and cap.epoch == 1
    assert [d["scope"] for d in cap.digests] == ["task:t1", "run:r1", "team:recon", "org"]
    assert [e["id"] for e in cap.open_items] == [q.id]
    assert cap.pins == (facts[2].id, facts[4].id)
    assert {e["id"] for e in cap.pinned} == {facts[2].id, facts[4].id}
    assert any("INV-3" in e["text"] for e in cap.recall)
    # latest records first under budget, shown oldest first, nothing beyond the budget
    assert cap.records and cap.records[-1]["hlc"] > cap.records[0]["hlc"]
    assert any("scratch" in e["text"] for e in cap.records)
    assert "step 0:" not in json.dumps(cap.records)            # oldest steps did not fit
    assert cap.tokens <= 1200
    assert estimate_tokens(restore_context(cap)) <= 1200 + 120   # + headings
    assert cap.intact()


def test_sign_verify_and_tamper():
    eng, a, facts, _ = setup_world()
    key = new_key()
    cap = sign(make_capsule(eng, a, "t1", a.chain().scopes), key.sign)
    assert verify_capsule(cap, pub_bytes(key))
    assert not verify_capsule(cap, pub_bytes(new_key()))
    bad = replace(cap, records=cap.records[:-1])
    assert not bad.intact() and not verify_capsule(bad, pub_bytes(key))
    assert not verify_capsule(replace(cap, sig=None), pub_bytes(key))
    assert not verify_capsule(replace(cap, sig="zz"), pub_bytes(key))


def test_crash_handoff_successor_gets_identical_context():
    eng, a, facts, con = setup_world()
    key = new_key()
    pins = Pins(eng)
    pins.read(facts[1].id)
    open_item(eng, a, "task:t1", "Need supplier confirmation for INV-1")
    cap = sign(make_capsule(eng, a, "t1", a.chain().scopes, recall_query="INV-1", pins=pins), key.sign)
    rec = save_capsule(eng, a, cap)
    assert rec.scope == "task:t1" and rec.key == CAPSULE_KEY and rec.kind == "working" and rec.version == 1
    before = restore_context(cap)

    # the agent crashes; more noise arrives; a successor at a new epoch takes over
    for i in range(20):
        eng.remember(Actor("other"), "task:t1", "episodic", f"late noise {i}")
    succ = Actor("a1", epoch=2, task="t1", run="r1", team="recon")
    loaded = load_capsule(eng, "t1")
    assert loaded == cap
    assert verify_capsule(loaded, pub_bytes(key))
    after = restore_context(loaded)
    assert after == before
    assert "Need supplier confirmation for INV-1" in after and "deadline is Nov 20" in after
    assert "org policy" in after and "late noise" not in after

    # the successor finishes and saves its own capsule on top
    cap2 = make_capsule(eng, succ, "t1", succ.chain().scopes, pins=loaded.pins)
    assert save_capsule(eng, succ, cap2).version == 2
    assert load_capsule(eng, "t1").epoch == 2
    assert load_capsule(eng, "missing") is None


def test_capsule_roundtrips_through_json():
    eng, a, facts, _ = setup_world()
    cap = make_capsule(eng, a, "t1", a.chain().scopes, pins=[facts[0].id])
    again = Capsule.from_dict(json.loads(json.dumps(cap.to_dict())))
    assert again == cap and again.intact() and restore_context(again) == restore_context(cap)


def test_zombie_capsule_is_fenced():
    eng, a, _, _ = setup_world()
    cap = make_capsule(eng, a, "t1", a.chain().scopes)
    save_capsule(eng, a, cap, fence=5)
    with pytest.raises(Fenced):
        save_capsule(eng, a, cap, fence=4)
    assert load_capsule(eng, "t1") == cap


def test_pins_feed_outcomes():
    eng = FakeEngram()
    r1 = eng.remember(Actor("x"), "task:p", "semantic", {"value": 1}, key="a", confidence=0.5)
    r2 = eng.remember(Actor("x"), "task:p", "semantic", {"value": 2}, key="b", confidence=0.5)
    pins = Pins(eng)
    pins.pin(r1.id)
    pins.pin(r1)
    pins.pin_hits(eng.search(Actor("x"), Query(text="2", k=5)))
    assert pins.ids()[0] == r1.id and len(pins) == len(set(pins.ids()))
    pins.report(passed=True, task_id="p")
    assert eng.trust(r1.id) > 0.5
    pins.clear()
    assert pins.ids() == []
    assert r2.id not in pins
    pins.report(passed=False)                   # nothing pinned: no-op
    assert eng.trust(r1.id) > 0.5
