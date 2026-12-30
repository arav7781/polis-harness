"""Model-based test of the Engram engine (polis.engram.engine).

A hypothesis state machine runs random sequences of ``remember`` (compare-
and-set, LWW, counter and observed-remove-set keys, unkeyed fenced writes,
working memory with a TTL), ``forget``, clock advances, ``compact``, clean
reopens and crashes against an Engram over a ``MemoryBackend``, and the same
sequence against a tiny reference model written from the documented
semantics (docs/ENGRAM.md), not from the engine's code. After every step
``head``, ``value``, ``history``, ``head(as_of_hlc=...)``, ``fence_of`` and
the CAS / fencing / merge-mode errors must agree with the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import hypothesis.strategies as st
import pytest
from hypothesis import note
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from polis.engram.engine import Engram
from polis.engram.model import Actor, Conflict, Fenced
from polis.engram.storage import MemoryBackend, ShardedLogStore

SCOPES = ("team:a", "team:b", "org")
MODES = {"cas": None, "lww": "lww", "cnt": "counter", "set": "set"}
KEYS = [f"{m}{i}" for m in MODES for i in (1, 2)]
TASKS = ("t1", "t2")
WRITERS = ("w1", "w2")
ELEMS = ("x", "y", "z")


@dataclass
class MRec:
    id: str
    hlc: str
    version: int
    content: Any
    committed_at: float
    ttl: Optional[float] = None
    fence: Optional[int] = None
    adds: tuple = ()
    removes: tuple = ()
    observed: frozenset = frozenset()


@dataclass
class MKey:
    mode: Optional[str]
    chain: list = field(default_factory=list)


class Clock:
    def __init__(self):
        self.t = 1_700_000_000.0

    def __call__(self) -> float:
        return self.t


class EngramModel(RuleBasedStateMachine):
    @initialize()
    def setup(self):
        self.clock = Clock()
        self.backend = MemoryBackend()
        self.eng = self._open()
        self.keys: dict[tuple[str, str], MKey] = {}
        self.forgotten: set[str] = set()
        self.fences: dict[str, int] = {}
        self.hlcs: list[str] = []
        self.ids: list[str] = []

    def _open(self) -> Engram:
        store = ShardedLogStore(self.backend, shards=4, durability="sync", flush_records=7, compact_records=5)
        return Engram(store, clock=self.clock)

    # -- the model's notion of visibility (docs/ENGRAM.md, "Visibility") --
    def _visible(self, r: MRec) -> bool:
        if r.id in self.forgotten:
            return False
        return r.ttl is None or r.committed_at + r.ttl > self.clock.t

    def _vis(self, mk: MKey, as_of: Optional[str] = None) -> list[MRec]:
        return [r for r in mk.chain if self._visible(r) and (as_of is None or r.hlc <= as_of)]

    def _head(self, mk: MKey, as_of: Optional[str] = None) -> Optional[MRec]:
        vis = self._vis(mk, as_of)
        if not vis:
            return None
        if mk.mode == "lww":
            return max(vis, key=lambda r: (r.hlc, r.id))
        return vis[-1]

    def _set_value(self, mk: MKey, as_of: Optional[str] = None) -> list:
        vis = self._vis(mk, as_of)
        out = set()
        for e in ELEMS:
            for r in vis:
                if e in r.adds and not any(e in q.removes and r.id in q.observed for q in vis):
                    out.add(e)
        return sorted(out)

    def _value(self, mk: MKey, as_of: Optional[str] = None) -> Any:
        if mk.mode == "counter":
            return sum(r.content for r in self._vis(mk, as_of))
        if mk.mode == "set":
            return self._set_value(mk, as_of)
        h = self._head(mk, as_of)
        return h.content if h is not None else None

    def _record(self, mk: MKey, rec, **extra) -> None:
        mr = MRec(rec.id, rec.hlc, rec.version, rec.content, rec.committed_at, rec.ttl, rec.fence, **extra)
        mk.chain.append(mr)
        self.hlcs.append(rec.hlc)
        self.ids.append(rec.id)

    # -- writes --
    @rule(scope=st.sampled_from(SCOPES), key=st.sampled_from([k for k in KEYS if k.startswith("cas")]),
          content=st.integers(0, 3), stale=st.booleans(), ttl=st.sampled_from([None, None, 1.0, 5.0]),
          writer=st.sampled_from(WRITERS))
    def remember_cas(self, scope, key, content, stale, ttl, writer):
        mk = self.keys.setdefault((scope, key), MKey(None))
        head = self._head(mk)
        cur = head.version if head is not None else 0
        expected = cur + 1 if stale else cur
        actor = Actor(writer)
        if stale:
            with pytest.raises(Conflict) as ei:
                self.eng.remember(actor, scope, "semantic", content, key=key, expected=expected, ttl=ttl)
            got = ei.value.current
            assert (got.id if got else None) == (head.id if head else None)
            return
        rec = self.eng.remember(actor, scope, "semantic", content, key=key, expected=expected, ttl=ttl)
        want_version = (mk.chain[-1].version if mk.chain else 0) + 1
        assert rec.version == want_version
        assert rec.replaces == (head.id if head else None)
        self._record(mk, rec)

    @rule(scope=st.sampled_from(SCOPES), key=st.sampled_from([k for k in KEYS if k.startswith("lww")]),
          content=st.integers(0, 3), ttl=st.sampled_from([None, None, 1.0]), writer=st.sampled_from(WRITERS))
    def remember_lww(self, scope, key, content, ttl, writer):
        mk = self.keys.setdefault((scope, key), MKey("lww"))
        rec = self.eng.remember(Actor(writer), scope, "semantic", content, key=key, merge="lww", ttl=ttl)
        self._record(mk, rec)

    @rule(scope=st.sampled_from(SCOPES), key=st.sampled_from([k for k in KEYS if k.startswith("cnt")]),
          delta=st.integers(-5, 5), ttl=st.sampled_from([None, None, 1.0]))
    def remember_counter(self, scope, key, delta, ttl):
        mk = self.keys.setdefault((scope, key), MKey("counter"))
        rec = self.eng.remember(Actor("w1"), scope, "semantic", delta, key=key, merge="counter", ttl=ttl)
        self._record(mk, rec)

    @rule(scope=st.sampled_from(SCOPES), key=st.sampled_from([k for k in KEYS if k.startswith("set")]),
          adds=st.lists(st.sampled_from(ELEMS), max_size=2, unique=True),
          removes=st.lists(st.sampled_from(ELEMS), max_size=2, unique=True))
    def remember_set(self, scope, key, adds, removes):
        mk = self.keys.setdefault((scope, key), MKey("set"))
        vis = self._vis(mk)
        # the adds the writer observed for its removes: every live tag of those elements
        observed = frozenset(r.id for r in vis for e in removes
                             if e in r.adds and not any(e in q.removes and r.id in q.observed for q in vis))
        rec = self.eng.remember(Actor("w1"), scope, "semantic", {"add": adds, "remove": removes},
                                key=key, merge="set")
        assert set(rec.content["observed"]) == set(observed)
        self._record(mk, rec, adds=tuple(adds), removes=tuple(removes), observed=observed)

    @precondition(lambda self: any(mk.chain for mk in self.keys.values()))
    @rule(data=st.data())
    def wrong_mode(self, data):
        ck = data.draw(st.sampled_from(sorted(c for c, mk in self.keys.items() if mk.chain)))
        mode = self.keys[ck].mode
        other = data.draw(st.sampled_from([m for m in ("lww", "counter") if m != mode]))
        with pytest.raises(ValueError):
            self.eng.remember(Actor("w1"), ck[0], "semantic", 1, key=ck[1], merge=other)

    @rule(task=st.sampled_from(TASKS), fence=st.integers(0, 6), ttl=st.sampled_from([None, 1.0]),
          scope=st.sampled_from(SCOPES))
    def remember_fenced(self, task, fence, ttl, scope):
        cur = self.fences.get(task)
        kind = "working" if ttl is not None else "episodic"
        if cur is not None and fence < cur:
            with pytest.raises(Fenced):
                self.eng.remember(Actor("w1"), scope, kind, "note", task_id=task, fence=fence, ttl=ttl)
            return
        rec = self.eng.remember(Actor("w1"), scope, kind, "note", task_id=task, fence=fence, ttl=ttl)
        self.fences[task] = fence if cur is None else max(cur, fence)
        self.ids.append(rec.id)
        self.hlcs.append(rec.hlc)

    @precondition(lambda self: any(mk.chain for mk in self.keys.values()))
    @rule(data=st.data())
    def forget(self, data):
        cands = [r.id for mk in self.keys.values() for r in mk.chain if r.id not in self.forgotten]
        if not cands:
            return
        rid = data.draw(st.sampled_from(cands))
        tomb = self.eng.forget(Actor("w1"), rid, "test")
        assert tomb.tombstone
        assert self.eng.is_forgotten(rid)
        self.forgotten.add(rid)

    # -- time and maintenance --
    @rule(dt=st.sampled_from([0.0, 0.5, 1.5, 6.0]))
    def advance(self, dt):
        self.clock.t += dt

    @rule()
    def compact(self):
        self.eng.compact()
        # compaction drops expired working memory from the log and the catalog
        now = self.clock.t
        for mk in self.keys.values():
            mk.chain = [r for r in mk.chain
                        if r.fence is not None or r.ttl is None or r.committed_at + r.ttl > now]

    @rule()
    def reopen(self):
        before = self.eng.stats()
        scopes = self.eng.scopes()
        self.eng.close()
        self.eng = self._open()
        after = self.eng.stats()
        # the catalog's counters are a view of the log: a rebuild must agree
        assert after["records"] == before["records"]
        assert after["by_kind"] == before["by_kind"]
        assert [(s["scope"], s["records"]) for s in self.eng.scopes()] == \
            [(s["scope"], s["records"]) for s in scopes if s["records"] or s["last_hlc"] is None]

    @rule()
    def crash(self):
        # durability="sync": a power cut after any acknowledged write loses nothing
        for sh in self.eng.store._shards:
            with sh._lock:
                sh._closed = True
        self.backend.crash(keep_unsynced=7)
        self.eng = self._open()

    # -- invariants --
    @invariant()
    def agrees_with_model(self):
        if not hasattr(self, "eng"):
            return
        probe = self.hlcs[len(self.hlcs) // 2] if self.hlcs else None
        for (scope, key), mk in self.keys.items():
            head = self.eng.head(scope, key)
            want = self._head(mk)
            note(f"{scope}/{key}: head {head and head.id} want {want and want.id}")
            assert (head.id if head else None) == (want.id if want else None), (scope, key)
            if want is not None:
                assert head.version == want.version and head.content == want.content
            assert self.eng.value(scope, key) == self._value(mk) or (not mk.chain and
                                                                    self.eng.value(scope, key) is None)
            hist = [r.id for r in self.eng.history(scope, key)]
            assert hist == [r.id for r in mk.chain if r.id not in self.forgotten]
            if probe is not None:
                h2 = self.eng.head(scope, key, as_of_hlc=probe)
                w2 = self._head(mk, probe)
                assert (h2.id if h2 else None) == (w2.id if w2 else None)
                if mk.chain:
                    assert self.eng.value(scope, key, as_of_hlc=probe) == self._value(mk, probe)
        for t in TASKS:
            assert self.eng.fence_of(t) == self.fences.get(t), f"fence of {t}"
        # every write the engine acknowledged is still readable by id (the log keeps forgotten ones too),
        # except expired working memory that compaction dropped
        for rid in self.ids[-5:]:
            got = self.eng.get(rid)
            if got is None:
                dropped = all(r.id != rid for mk in self.keys.values() for r in mk.chain)
                assert dropped, f"{rid} lost"

    def teardown(self):
        if hasattr(self, "eng"):
            self.eng.close()


TestEngramModel = EngramModel.TestCase


def test_fence_survives_compaction_and_restart():
    """Regression (found by EngramModel): compaction dropped expired working
    memory that carried a task's highest fence, so after a restart a stale
    fence was accepted again."""
    clock = Clock()
    be = MemoryBackend()
    eng = Engram(ShardedLogStore(be, shards=2, durability="sync"), clock=clock)
    a = Actor("w1")
    eng.remember(a, "task:t1", "working", "scratch", task_id="t1", fence=5, ttl=1.0)
    clock.t += 2
    eng.compact()
    eng.close()
    eng = Engram(ShardedLogStore(be, shards=2, durability="sync"), clock=clock)
    assert eng.fence_of("t1") == 5
    with pytest.raises(Fenced):
        eng.remember(a, "task:t1", "episodic", "stale", task_id="t1", fence=3)
    eng.close()
