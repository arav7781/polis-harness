"""Tests for polis.lex.store.LexStore: CAS, immutability, lifecycle, usage,
outcomes, lineage, export/import, concurrency and persistence."""

from __future__ import annotations

import sqlite3
import sys
import threading
import types

import pytest

from polis.lex.model import Definition, Example, Source
from polis.lex.store import EXPORT_FORMAT, LexStore
from polis.memory import Conflict
from polis.store import Store


def mk(key: str = "gst/itc_eligible", title: str = "ITC eligible", **kw) -> Definition:
    kw.setdefault("kind", "function")
    kw.setdefault("spec", {"params": ["x"], "expr": "x > 0"})
    return Definition(key=key, title=title, **kw)


@pytest.fixture
def lex(store):
    return LexStore(store)


def test_put_assigns_versions_and_cas(lex, clock):
    d1 = lex.put(mk(), 0, "a1")
    assert (d1.version, d1.author, d1.created_at) == (1, "a1", clock.t)
    clock.advance(1)
    d2 = lex.put(mk(body="v2"), 1, "a2")
    assert d2.version == 2
    with pytest.raises(Conflict) as ei:
        lex.put(mk(body="stale"), 1, "a3")
    cur = ei.value.current
    assert cur.version == 2 and cur.value["body"] == "v2"
    with pytest.raises(Conflict) as ei:
        lex.put(mk(key="gst/new"), 3, "a3")
    assert ei.value.current is None
    assert [d.version for d in lex.history("gst/itc_eligible")] == [1, 2]


def test_two_writers_same_expected_version(lex):
    lex.put(mk(), 0, "a")
    lex.put(mk(body="writer A"), 1, "A")
    with pytest.raises(Conflict):
        lex.put(mk(body="writer B"), 1, "B")
    assert lex.latest("gst/itc_eligible").body == "writer A"


def test_validation(lex):
    with pytest.raises(ValueError):
        lex.put(mk(key="nodomain"), 0, "a")
    with pytest.raises(ValueError):
        lex.put(mk(kind="bogus"), 0, "a")
    with pytest.raises(ValueError):
        lex.put(mk(tier="platinum"), 0, "a")
    d = lex.put(mk(), 0, "a")
    with pytest.raises(ValueError):
        lex.set_state(d.key, 1, status="published")
    with pytest.raises(KeyError):
        lex.set_state(d.key, 9, status="active")


def test_immutability_triggers(lex, store):
    lex.put(mk(), 0, "a")
    conn = store._conn()
    for sql in ("UPDATE lex_defs SET json='{}'", "DELETE FROM lex_defs",
                "UPDATE lex_reviews SET actor='x'", "DELETE FROM lex_reviews",
                "UPDATE lex_terms SET tf=0"):
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)
    assert lex.latest("gst/itc_eligible").title == "ITC eligible"


def test_get_status_version_and_as_of(lex, clock):
    lex.put(mk(status="active", body="one"), 0, "a")          # t0
    t0 = clock.t
    clock.advance(10)
    lex.put(mk(status="proposed", body="two"), 1, "a")         # t0+10
    assert lex.get("gst/itc_eligible").version == 1             # active only
    assert lex.get("gst/itc_eligible", status=None).version == 2
    assert lex.get("gst/itc_eligible", version=2).body == "two"  # explicit version ignores status
    assert lex.get("gst/itc_eligible", version=2, status="active") is None
    assert lex.get("gst/itc_eligible", as_of=t0 + 5, status=None).version == 1
    assert lex.get("gst/itc_eligible", as_of=t0 - 1, status=None) is None
    assert lex.get("gst/missing") is None
    assert lex.latest("gst/itc_eligible").status == "proposed"


def test_activation_deprecates_previous(lex):
    lex.put(mk(status="active", tier="governed"), 0, "a")
    lex.put(mk(body="better"), 1, "a")
    d = lex.set_state("gst/itc_eligible", 2, status="active", tier="governed", actor="human:s", note="ok")
    assert d.status == "active" and d.tier == "governed"
    states = {h.version: h.status for h in lex.history("gst/itc_eligible")}
    assert states == {1: "deprecated", 2: "active"}
    actions = [(r["version"], r["action"]) for r in lex.reviews("gst/itc_eligible")]
    assert actions == [(1, "put"), (2, "put"), (2, "state"), (1, "deprecate")]
    # putting a new active version also deprecates
    lex.put(mk(status="active", body="v3"), 2, "a")
    assert [h.status for h in lex.history("gst/itc_eligible")] == ["deprecated", "deprecated", "active"]
    # tier-only change keeps status
    d = lex.set_state("gst/itc_eligible", 3, tier="verified")
    assert (d.status, d.tier) == ("active", "verified")


def test_list_latest_per_key(lex):
    lex.put(mk("gst/a", status="active", tier="governed"), 0, "x")
    lex.put(mk("gst/a", status="proposed"), 1, "x")
    lex.put(mk("gst/b", kind="fact", spec={"value": 3}, status="active"), 0, "x")
    lex.put(mk("hr/c", status="draft"), 0, "x")
    assert [d.ref for d in lex.list()] == ["gst/a@2", "gst/b@1", "hr/c@1"]
    assert [d.ref for d in lex.list(status="active")] == ["gst/a@1", "gst/b@1"]
    assert [d.ref for d in lex.list(domain="gst", kind="fact")] == ["gst/b@1"]
    assert [d.ref for d in lex.list(tier="governed")] == ["gst/a@1"]


def test_usage_outcomes_feedback_scores(lex):
    lex.put(mk(status="active"), 0, "a")
    lex.put(mk(status="proposed"), 1, "a")
    assert lex.record_use("t1", "w1", "gst/itc_eligible", 1, "check")
    assert not lex.record_use("t1", "w1", "gst/itc_eligible", 1, "again")  # deduplicated
    lex.record_use("t2", "w2", "gst/itc_eligible", 1)
    lex.record_use("t3", "w2", "gst/itc_eligible", 2)
    assert len(lex.uses(key="gst/itc_eligible")) == 3
    assert [u["task_id"] for u in lex.uses(task_id="t1")] == ["t1"]
    assert lex.record_outcome("t1", True) == ["gst/itc_eligible@1"]
    lex.record_outcome("t2", True)
    lex.record_outcome("t2", False)            # second verdict replaces the first
    lex.record_outcome("t3", True)
    lex.record_feedback("gst/itc_eligible", 1, "w1", False)
    lex.record_feedback("gst/itc_eligible", 1, "w1", True)   # latest per agent counts
    lex.record_feedback("gst/itc_eligible", 1, "w2", True)
    s1 = lex.scores("gst/itc_eligible", 1)
    assert {k: s1[k] for k in ("uses", "passed", "failed", "useful", "not_useful")} == \
        {"uses": 2, "passed": 1, "failed": 1, "useful": 2, "not_useful": 0}
    assert s1["score"] == pytest.approx((0 + 0.5 * 2) / (2 + 0.5 * 2 + 1))
    sall = lex.scores("gst/itc_eligible")
    assert (sall["uses"], sall["passed"], sall["failed"]) == (3, 2, 1)
    empty = lex.scores("gst/none")
    assert empty["score"] == 0 and empty["uses"] == 0


def test_pins_and_resolver(lex, monkeypatch):
    lex.put(mk("gst/rate", kind="fact", spec={"value": 0.18}, status="active"), 0, "a")
    lex.put(mk("gst/rate", kind="fact", spec={"value": 0.28}, status="proposed"), 1, "a")
    lex.put(mk("gst/tax", spec={"params": ["amt"], "expr": "amt * use('gst/rate')"},
               depends_on=["gst/rate"], status="active"), 0, "a")
    assert lex.pins(["gst/rate", "gst/tax", "gst/none"]) == {"gst/rate": 1, "gst/tax": 1}

    calls = []

    def evaluate_definition(defn, env, resolver=None):  # stand-in for runtime.py
        calls.append((defn.ref, env))
        return env["amt"] * resolver("gst/rate", [])

    fake = types.ModuleType("polis.lex.runtime")
    fake.evaluate_definition = evaluate_definition
    monkeypatch.setitem(sys.modules, "polis.lex.runtime", fake)

    r = lex.resolver()
    assert r("gst/tax", [100]) == pytest.approx(18.0)
    assert calls == [("gst/tax@1", {"amt": 100})]
    assert r.used == {"gst/tax": 1, "gst/rate": 1}
    r2 = lex.resolver({"gst/rate": 2})
    assert r2("gst/tax", [100]) == pytest.approx(28.0)
    with pytest.raises(Exception):
        r("gst/missing", [])
    with pytest.raises(Exception):
        r("gst/tax", [1, 2])   # wrong arity


def test_lineage(lex):
    lex.put(mk("gst/rate", kind="fact", spec={"value": 0.18}, status="active",
               sources=[Source("doc", "cgst-act.pdf", "s.9")]), 0, "a")
    lex.put(mk("gst/tax", spec={"params": ["amt"], "expr": "amt * use('gst/rate')"},
               depends_on=["gst/rate"], status="active"), 0, "a")
    lex.record_use("t9", "w", "gst/rate", 1)
    lin = lex.lineage("gst/rate")
    assert lin["definition"] == "gst/rate@1"
    assert lin["sources"] == [{"kind": "doc", "ref": "cgst-act.pdf", "note": "s.9"}]
    assert lin["used_by"] == ["gst/tax@1"]
    assert lin["tasks"] == ["t9"]
    assert lin["reviews"][0]["action"] == "put"
    lt = lex.lineage("gst/tax")
    assert lt["depends_on"] == [{"key": "gst/rate", "version": 1}]
    assert lex.lineage("gst/none") is None


def test_export_import_round_trip(lex, tmp_path):
    lex.put(mk("gst/a", status="active", tier="governed",
               examples=[Example("pos", {"x": 1}, True)], synonyms=["eligible itc"]), 0, "a")
    lex.put(mk("gst/b", kind="fact", spec={"value": 1}, status="active"), 0, "a")
    lex.put(mk("gst/c", status="proposed"), 0, "a")
    lex.put(mk("hr/d", status="active"), 0, "a")
    data = lex.export(domain="gst")
    assert data["format"] == EXPORT_FORMAT
    assert sorted(d["key"] for d in data["definitions"]) == ["gst/a", "gst/b"]
    assert [d["key"] for d in lex.export(domain="gst", governed_only=True)["definitions"]] == ["gst/a"]

    other = LexStore(Store(str(tmp_path / "other.db")))
    assert other.import_(data, "importer", tier=None) == 2
    a = other.get("gst/a")
    assert (a.status, a.tier, a.examples[0].expect, a.synonyms) == ("active", "governed", True, ["eligible itc"])
    assert other.import_(data, "importer") == 0          # identical content: skipped
    assert other.latest("gst/a").version == 1
    data["definitions"][0]["body"] = "changed"
    assert other.import_(data, "importer", status="proposed", tier="learned") == 1
    assert other.latest("gst/a").version == 2 and other.get("gst/a").version == 1
    with pytest.raises(ValueError):
        other.import_({"format": "other"}, "x")


def test_concurrency(tmp_path):
    path = str(tmp_path / "c.db")
    lex = LexStore(Store(path))
    errors: list[BaseException] = []

    def put_key(i: int) -> None:
        try:
            lex.put(mk(f"d/k{i}"), 0, f"a{i}")
        except BaseException as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=put_key, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(lex.list(domain="d")) == 20

    for rnd in range(3):
        wins, losses = [], []
        barrier = threading.Barrier(5)

        def race(i: int) -> None:
            barrier.wait()
            try:
                wins.append(lex.put(mk("d/hot", body=f"r{rnd}w{i}"), rnd, f"w{i}"))
            except Conflict:
                losses.append(i)

        ts = [threading.Thread(target=race, args=(i,)) for i in range(5)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert len(wins) == 1 and len(losses) == 4
        assert wins[0].version == rnd + 1
    assert [d.version for d in lex.history("d/hot")] == [1, 2, 3]


def test_persistence_across_reopen(tmp_path):
    path = str(tmp_path / "p.db")
    s1 = Store(path)
    lex = LexStore(s1)
    lex.put(mk(status="active", synonyms=["input credit"]), 0, "a")
    lex.record_use("t1", "w", "gst/itc_eligible", 1)
    lex.record_outcome("t1", True)
    s1.close()
    lex2 = LexStore(Store(path))
    d = lex2.get("gst/itc_eligible")
    assert d.version == 1 and d.synonyms == ["input credit"]
    assert lex2.scores("gst/itc_eligible")["passed"] == 1
    assert lex2.search("input credit")[0][0].key == "gst/itc_eligible"
