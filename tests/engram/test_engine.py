"""Tests of the Engram engine (polis.engram.engine) over in-memory fakes.

The fakes below follow the ``LogStore`` and ``Index`` contracts in
polis/engram/model.py exactly, so these tests do not depend on the real
storage or index modules. "Reopening" builds a new engine over the same fake
store data, which is how a restart looks to the engine.
"""

import asyncio
import queue
import random
import threading
import time

import pytest

from polis.engram import crdt
from polis.engram.access import AccessPolicy
from polis.engram.engine import Engram, shard_for, verify_record
from polis.engram.model import (HLC, Actor, Conflict, Denied, EngramLike, Fenced, Hit, Index, LogStore, Query,
                                Record)
from polis.identity import new_key, pub_bytes


# -- fakes ----------------------------------------------------------------------------

class FakeStore:
    """Dict-backed LogStore. ``data`` can be shared to simulate a restart."""

    def __init__(self, shards=4, data=None, clock=time.time):
        self.shards = shards
        self.data = data if data is not None else {s: [] for s in range(shards)}
        self.clock = clock
        self.lock = threading.Lock()
        self.appends = 0

    def append(self, shard, records):
        with self.lock:
            log = self.data[shard]
            out = []
            for d in records:
                d = dict(d)
                d["seq"] = (log[-1]["seq"] if log else 0) + 1
                d["committed_at"] = d.get("committed_at") or self.clock()
                log.append(d)
                out.append(dict(d))
            self.appends += 1
            return out

    def get(self, shard, record_id):
        with self.lock:
            for d in self.data[shard]:
                if d["id"] == record_id:
                    return dict(d)
        return None

    def scan(self, shard, since_seq=0):
        with self.lock:
            rows = [dict(d) for d in self.data[shard] if d["seq"] > since_seq]
        return iter(rows)

    def by_key(self, shard, scope, key):
        with self.lock:
            return [dict(d) for d in self.data[shard] if d["scope"] == scope and d["key"] == key]

    def last_seq(self, shard):
        with self.lock:
            return self.data[shard][-1]["seq"] if self.data[shard] else 0

    def compact(self, shard, drop=None):
        with self.lock:
            before = len(self.data[shard])
            if drop is not None:
                self.data[shard] = [d for d in self.data[shard] if not drop(d)]
            return {"before": before, "after": len(self.data[shard])}

    def flush(self):
        pass

    def close(self):
        pass


class FakeIndex:
    """Word-overlap Index that records the calls it gets."""

    def __init__(self):
        self.recs = {}
        self.superseded = set()
        self.calls = []

    def add(self, rec):
        self.calls.append(("add", rec.id))
        self.recs[rec.id] = rec
        self.superseded.discard(rec.id)

    def supersede(self, old_id, new):
        self.calls.append(("supersede", old_id, new.id))
        self.superseded.add(old_id)
        self.recs[new.id] = new

    def remove(self, record_id):
        self.calls.append(("remove", record_id))
        self.recs.pop(record_id, None)

    def search(self, q, trust=None):
        trust = trust or {}
        words = set(q.text.lower().split())
        hits = []
        for r in self.recs.values():
            if r.id in self.superseded and not q.include_superseded:
                continue
            if q.scopes is not None and r.scope not in q.scopes:
                continue
            if q.kinds and r.kind not in q.kinds:
                continue
            overlap = len(words & set(r.text().lower().split()))
            if words and not overlap:
                continue
            hits.append(Hit(r, overlap * trust.get(r.id, r.confidence)))
        hits.sort(key=lambda h: -h.score)
        return hits[: q.k]

    def neighbours(self, record_id, depth=1):
        return []

    def __len__(self):
        return len(self.recs)


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(clock):
    return FakeStore(shards=4, clock=clock)


@pytest.fixture
def eng(store, clock):
    e = Engram(store, index=FakeIndex(), clock=clock)
    yield e
    e.close()


def reopen(store, clock, **kw):
    return Engram(FakeStore(store.shards, data=store.data, clock=clock), index=FakeIndex(), clock=clock, **kw)


ROOT = Actor("root")                                  # default caps: mem:*
WORKER = Actor("w1", caps=frozenset(), task="t1", run="r1", team="recon")


def test_fakes_follow_the_contracts(store, eng):
    assert isinstance(store, LogStore)
    assert isinstance(FakeIndex(), Index)
    assert isinstance(eng, EngramLike)
    assert eng.search(ROOT, Query(text="x", scopes=[])) == []


# -- compare-and-set --------------------------------------------------------------------

def test_cas_conflict_history_and_time_travel(eng):
    r1 = eng.remember(ROOT, "org", "semantic", "pending", key="supplier/27AAB/status", expected=0)
    assert (r1.version, r1.replaces) == (1, None)
    r2 = eng.remember(ROOT, "org", "semantic", "active", key="supplier/27AAB/status", expected=1)
    assert (r2.version, r2.replaces) == (2, r1.id)
    with pytest.raises(Conflict) as ei:
        eng.remember(ROOT, "org", "semantic", "stale", key="supplier/27AAB/status", expected=1)
    assert ei.value.current.id == r2.id and ei.value.current.content == "active"
    with pytest.raises(Conflict) as ei:
        eng.remember(ROOT, "org", "semantic", "dup", key="supplier/27AAB/status", expected=0)
    assert ei.value.current.version == 2
    assert [r.version for r in eng.history("org", "supplier/27AAB/status")] == [1, 2]
    assert eng.head("org", "supplier/27AAB/status").id == r2.id
    assert eng.head("org", "supplier/27AAB/status", as_of_hlc=r1.hlc).id == r1.id
    assert eng.head("org", "nope") is None
    assert eng.value("org", "supplier/27AAB/status") == "active"
    # scan shows only the head unless asked
    assert [r.id for r in eng.scan("org")] == [r2.id]
    assert [r.id for r in eng.scan("org", include_superseded=True)] == [r1.id, r2.id]
    assert [r.id for r in eng.scan("org", as_of_hlc=r1.hlc)] == [r1.id]
    # the index saw the head move
    assert ("supersede", r1.id, r2.id) in eng.index.calls


def test_blind_write_needs_cap_and_modes_are_fixed(eng):
    nocap = Actor("w", caps=frozenset())
    with pytest.raises(ValueError, match="expected"):
        eng.remember(nocap, "agent:w", "semantic", 1, key="k")
    eng.remember(ROOT, "agent:w", "semantic", 1, key="k")             # mem:* covers mem:blind
    with pytest.raises(ValueError, match="merge mode"):
        eng.remember(ROOT, "agent:w", "semantic", 1, key="k", merge="counter")
    with pytest.raises(ValueError):
        eng.remember(ROOT, "agent:w", "nonsense", 1)
    with pytest.raises(ValueError):
        eng.remember(ROOT, "bogus:x", "semantic", 1)
    with pytest.raises(ValueError):
        eng.remember(ROOT, "org", "semantic", "x", merge="lww")         # merge needs a key
    with pytest.raises(ValueError):
        eng.remember(ROOT, "org", "semantic", "x", key="c", merge="counter")   # delta must be a number


def test_200_threads_hammering_one_cas_key(eng):
    key = "hot/counter"
    eng.remember(ROOT, "org", "semantic", {"n": 0}, key=key, expected=0)
    per_thread = 2
    successes = []
    conflicts = [0]
    lock = threading.Lock()
    start = threading.Barrier(200)

    def worker(i):
        start.wait()
        done = 0
        while done < per_thread:
            h = eng.head("org", key)
            try:
                r = eng.remember(Actor(f"a{i}"), "org", "semantic", {"n": h.content["n"] + 1},
                                 key=key, expected=h.version)
            except Conflict:
                with lock:
                    conflicts[0] += 1
                continue
            done += 1
            with lock:
                successes.append(r.version)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(200)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    head = eng.head("org", key)
    assert len(successes) == 200 * per_thread
    assert head.version == 1 + len(successes)
    assert head.content["n"] == len(successes)                   # no lost update
    assert sorted(successes) == list(range(2, 2 + len(successes)))  # every version issued once
    vs = [r.version for r in eng.history("org", key)]
    assert vs == list(range(1, len(vs) + 1))


# -- conflict-free keys --------------------------------------------------------------------

def _remote(node, t, content, key="price", merge="lww", scope="org"):
    return Record.build(scope=scope, kind="semantic", content=content, writer=f"agent-{node}",
                        hlc=HLC.fmt(t, 0, node), key=key, merge=merge)


def test_lww_converges_under_shuffled_delivery(clock):
    recs = [_remote(f"n{i % 3}", 1_800_000_000_000 + (i // 2), f"v{i}") for i in range(20)]
    engines = []
    rnd = random.Random(3)
    for seed in range(3):
        e = Engram(FakeStore(4, clock=clock), clock=clock, node=f"local{seed}")
        order = recs[:]
        rnd.shuffle(order)
        for r in order:
            e.ingest(r)
        e.ingest(order[0])                                   # idempotent
        engines.append(e)
    want = crdt.lww_head(recs)
    for e in engines:
        assert e.head("org", "price").id == want.id
        assert e.value("org", "price") == want.content
        assert len(e.history("org", "price")) == 20
    # local writes after a merge win because the HLC observed the remote clocks
    w = engines[0].remember(ROOT, "org", "semantic", "local", key="price", merge="lww")
    assert w.hlc > want.hlc and engines[0].value("org", "price") == "local"
    with pytest.raises(ValueError):
        engines[0].ingest(Record.build(scope="org", kind="semantic", content=1, writer="x",
                                       hlc=HLC.fmt(1, 0, "x"), key="cas"))


def test_counter_and_set(eng):
    ts = [threading.Thread(target=lambda: [eng.remember(ROOT, "run:r1", "semantic", 1, key="seen",
                                                        merge="counter") for _ in range(10)])
          for _ in range(20)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    eng.remember(ROOT, "run:r1", "semantic", -0.5, key="seen", merge="counter")
    assert eng.value("run:r1", "seen") == 199.5
    assert eng.head("run:r1", "seen").version == 201

    s = ("run:r1", "suppliers")
    a1 = eng.remember(ROOT, *s[:1], "semantic", {"add": ["x", "y"]}, key=s[1], merge="set")
    assert eng.value(*s) == ["x", "y"]
    # a writer that has not seen a later add removes x: it observed only a1's tag
    stale_remove = {"remove": ["x"], "observed": [a1.id]}
    a2 = eng.remember(ROOT, "run:r1", "semantic", {"add": ["x", "z"]}, key="suppliers", merge="set")
    eng.remember(ROOT, "run:r1", "semantic", stale_remove, key="suppliers", merge="set")
    assert eng.value(*s) == ["x", "y", "z"]                          # concurrent add wins
    r = eng.remember(ROOT, "run:r1", "semantic", {"remove": ["x"]}, key="suppliers", merge="set")
    assert sorted(r.content["observed"]) == sorted([a2.id])         # engine recorded what it saw
    assert eng.value(*s) == ["y", "z"]


# -- fencing -------------------------------------------------------------------------------------

def test_fencing_refuses_lower_fence_and_survives_reopen(eng, store, clock):
    eng.remember(ROOT, "task:t1", "episodic", "step 1", task_id="t1", fence=3)
    eng.remember(ROOT, "task:t1", "episodic", "step 2", task_id="t1", fence=5)
    eng.remember(ROOT, "task:t1", "episodic", "step 3", task_id="t1", fence=5)   # equal is fine
    with pytest.raises(Fenced):
        eng.remember(ROOT, "task:t1", "episodic", "zombie", task_id="t1", fence=4)
    eng.remember(ROOT, "task:t2", "episodic", "other task", task_id="t2", fence=1)
    e2 = reopen(store, clock)
    assert e2.fence_of("t1") == 5
    with pytest.raises(Fenced):
        e2.remember(ROOT, "task:t1", "episodic", "zombie again", task_id="t1", fence=4)

    seen = []

    def board_check(actor, task_id, fence):
        seen.append((actor.agent_id, task_id, fence))
        if fence < 10:
            raise PermissionError("lease lost")

    e3 = reopen(store, clock, fence_check=board_check)
    with pytest.raises(PermissionError):
        e3.remember(ROOT, "task:t1", "episodic", "x", task_id="t1", fence=6)
    e3.remember(ROOT, "task:t1", "episodic", "x", task_id="t1", fence=11)
    assert seen == [("root", "t1", 6), ("root", "t1", 11)]


# -- signatures ----------------------------------------------------------------------------------

def test_signatures_verify(eng):
    key, other = new_key(), new_key()
    a = Actor("signer", sign=key.sign)
    r = eng.remember(a, "agent:signer", "episodic", "I saw invoice INV-9")
    assert r.sig and verify_record(r, pub_bytes(key)) and eng.verify(eng.get(r.id), pub_bytes(key))
    assert not verify_record(r, pub_bytes(other))
    from dataclasses import replace
    assert not verify_record(replace(r, content="I saw invoice INV-10"), pub_bytes(key))
    assert not verify_record(eng.remember(ROOT, "org", "episodic", "unsigned"), pub_bytes(key))


# -- forgetting and expiry -------------------------------------------------------------------------

def test_forget_hides_everywhere_and_is_never_resurrected(eng, store, clock):
    v1 = eng.remember(ROOT, "org", "semantic", "alpha secret", key="k", expected=0)
    v2 = eng.remember(ROOT, "org", "semantic", "beta secret", key="k", expected=1)
    note = eng.remember(ROOT, "org", "episodic", "gamma secret")
    assert {h.record.id for h in eng.search(ROOT, Query(text="secret"))} == {v2.id, note.id}
    t = eng.forget(ROOT, v2.id, reason="wrong")
    assert t.tombstone and t.parents == (v2.id,)
    assert eng.forget(ROOT, v2.id).id == t.id                       # idempotent
    eng.forget(ROOT, note.id)
    assert eng.head("org", "k").id == v1.id                         # the older version is the head again
    assert eng.get(v2.id).content == "beta secret" and eng.is_forgotten(v2.id)
    assert [r.id for r in eng.scan("org", include_superseded=True)] == [v1.id]
    assert [h.record.id for h in eng.search(ROOT, Query(text="secret"))] == [v1.id]
    with pytest.raises(ValueError):
        eng.forget(ROOT, t.id)

    e2 = reopen(store, clock)
    assert e2.is_forgotten(v2.id) and e2.head("org", "k").id == v1.id
    assert note.id not in {h.record.id for h in e2.search(ROOT, Query(text="secret"))}
    assert e2.ingest(e2.get(note.id)) is None                       # replaying it does not bring it back
    e2.compact()
    assert e2.get(t.id) is not None                                 # tombstones survive compaction
    assert reopen(store, clock).is_forgotten(note.id)


def test_working_memory_ttl(eng, store, clock):
    w = eng.remember(ROOT, "task:t1", "working", "scratch plan", ttl=60)
    keep = eng.remember(ROOT, "task:t1", "episodic", "durable plan")
    assert {h.record.id for h in eng.search(ROOT, Query(text="plan"))} == {w.id, keep.id}
    clock.advance(61)
    assert [r.id for r in eng.scan("task:")] == [keep.id]
    assert [h.record.id for h in eng.search(ROOT, Query(text="plan"))] == [keep.id]
    assert ("remove", w.id) in eng.index.calls
    out = eng.compact()
    assert out["dropped_expired"] == 1
    assert eng.get(w.id) is None and eng.stats()["records"] == 1
    assert reopen(store, clock).stats()["records"] == 1


# -- change feed ------------------------------------------------------------------------------------

def test_subscribe_prefix_replay_and_slow_listener(eng):
    early = eng.remember(ROOT, "task:t1", "episodic", "before subscribing")
    sub = eng.subscribe("task:")
    replay = eng.subscribe("task:", since_hlc="0")
    slow = eng.subscribe("", maxsize=5)                 # nobody reads it
    eng.remember(ROOT, "org", "episodic", "not for task listeners")
    r = eng.remember(ROOT, "task:t2", "episodic", "for task listeners")
    assert sub.get(timeout=1).id == r.id
    with pytest.raises(queue.Empty):
        sub.get(timeout=0.01)
    assert [replay.get(timeout=1).id for _ in range(2)] == [early.id, r.id]

    t0 = time.perf_counter()
    for i in range(500):
        eng.remember(ROOT, "agent:x", "episodic", f"burst {i}")
    assert time.perf_counter() - t0 < 5                 # writers never wait for the listener
    assert len(slow) == 5 and slow.dropped == 2 + 500 - 5
    assert slow.get(timeout=1).content == "burst 495"   # drop-oldest

    async def consume():
        got = []
        async for rec in sub:
            got.append(rec.content)
            if len(got) == 2:
                break
        return got

    eng.remember(ROOT, "task:t3", "episodic", "async 1")
    eng.remember(ROOT, "task:t3", "episodic", "async 2")
    assert asyncio.run(consume()) == ["async 1", "async 2"]
    sub.close()
    eng.remember(ROOT, "task:t3", "episodic", "after close")
    assert len(sub) == 0


# -- access ---------------------------------------------------------------------------------------

def test_access_policy_enforced(store, clock):
    eng = Engram(store, index=FakeIndex(), access=AccessPolicy(), clock=clock)
    eng.remember(WORKER, "task:t1", "episodic", "invoice found")
    eng.remember(WORKER, "agent:w1", "working", "invoice scratch")
    with pytest.raises(Denied):
        eng.remember(WORKER, "org", "semantic", "invoice fact")
    with pytest.raises(Denied):
        eng.remember(WORKER, "task:t2", "episodic", "invoice elsewhere")
    secret = eng.remember(ROOT, "task:t2", "episodic", "invoice hidden")
    eng.remember(ROOT, "org", "semantic", "invoice policy")
    seen = {h.record.content for h in eng.search(WORKER, Query(text="invoice"))}
    assert seen == {"invoice found", "invoice scratch", "invoice policy"}
    with pytest.raises(Denied):
        eng.search(WORKER, Query(text="invoice", scopes=["task:t2"]))
    with pytest.raises(Denied):
        eng.forget(WORKER, secret.id)
    assert eng.search(ROOT, Query(text="invoice", scopes=["task:t2"]))[0].record.id == secret.id


# -- trust ---------------------------------------------------------------------------------------

def test_trust_moves_with_outcomes_and_persists(eng, store, clock):
    good = eng.remember(ROOT, "org", "semantic", "rate is 18%", confidence=0.6)
    bad = eng.remember(ROOT, "org", "semantic", "rate is 12%", confidence=0.6)
    assert eng.trust(good.id) == pytest.approx(0.6)
    for _ in range(3):
        eng.record_outcome([good.id], passed=True, task_id="t1")
        eng.record_outcome([bad.id, bad.id], passed=False, task_id="t1")
    tg, tb = eng.trust(good.id), eng.trust(bad.id)
    assert tg == pytest.approx((1.2 + 3) / 5) and tb == pytest.approx(1.2 / 5)
    assert eng.trust("m_missing") == 0.0
    assert eng.trust_map()[good.id] == pytest.approx(tg)
    hits = eng.search(ROOT, Query(text="rate is"))
    assert hits[0].record.id == good.id                     # trust feeds ranking via the index

    # an independent writer writing the same content to the same key corroborates it
    k1 = eng.remember(Actor("a1"), "org", "semantic", "open", key="door", expected=0, confidence=0.5)
    k2 = eng.remember(Actor("a2"), "org", "semantic", "open", key="door", expected=1, confidence=0.5)
    assert eng.trust(k1.id) > 0.5 and eng.trust(k2.id) > 0.5
    eng.corroborate(bad.id, by="a3")
    tb2 = eng.trust(bad.id)
    assert tb2 > tb

    e2 = reopen(store, clock)
    assert e2.trust(good.id) == pytest.approx(tg)
    assert e2.trust(bad.id) == pytest.approx(tb2)
    assert e2.trust(k1.id) == pytest.approx(eng.trust(k1.id))


# -- catalog, shards and stats ----------------------------------------------------------------------

def test_shards_stats_scopes_and_reopen(eng, store, clock):
    for i in range(30):
        eng.remember(Actor(f"a{i % 3}"), f"task:t{i % 5}", "episodic", f"note {i}")
    eng.remember(ROOT, "org", "semantic", 1, key="k", expected=0)
    for i in range(5):
        s = f"task:t{i}"
        assert {r.shard for r in eng.scan(s)} == {shard_for(s, store.shards)}
    st = eng.stats()
    assert st["records"] == 31 and st["shards"] == 4 and st["scopes"] == 6
    assert st["by_kind"] == {"episodic": 30, "semantic": 1} and st["writers"] == 4
    sc = {d["scope"]: d for d in eng.scopes()}
    assert sc["task:t0"]["records"] == 6 and sc["task:t0"]["last_hlc"]
    hlcs = [r.hlc for r in eng.scan("")]
    assert hlcs == sorted(hlcs) and len(hlcs) == 31
    assert [r.content for r in eng.scan("task:t1", since_hlc=hlcs[10])] == ["note 11", "note 16", "note 21",
                                                                           "note 26"]

    e2 = reopen(store, clock)
    assert e2.stats()["records"] == 31 and len(e2.index) == 31   # empty index refilled from the log
    assert e2.head("org", "k").version == 1
    r = e2.remember(ROOT, "org", "semantic", 2, key="k", expected=1)
    assert r.hlc > max(hlcs) and r.version == 2
    e2.close()
    with pytest.raises(Exception):
        e2.remember(ROOT, "org", "episodic", "closed")


def test_engine_without_index_searches_naively(store, clock):
    e = Engram(store, clock=clock)
    e.remember(ROOT, "org", "procedural", "retry the GST portal after login")
    e.remember(ROOT, "org", "episodic", "lunch")
    hits = e.search(ROOT, Query(text="gst portal", kinds=["procedural"]))
    assert len(hits) == 1 and hits[0].why["lexical"] == 1.0


def test_present_value_apis_claims_current_refuted(eng, store, clock):
    """What a reader may show as the present value: claims across scopes, the
    current head, and what the verifier has refuted."""
    a1 = eng.remember(ROOT, "run:a", "semantic", "v1", key="part/p1/price", expected=0)
    a2 = eng.remember(ROOT, "run:a", "semantic", "v2", key="part/p1/price", expected=1)
    b1 = eng.remember(ROOT, "run:b", "semantic", "wrong", key="part/p1/price", expected=0)
    note = eng.remember(ROOT, "task:t1", "episodic", "filed v1")
    assert eng.key_of(a1.id) == ("run:a", "part/p1/price") and eng.key_of(note.id) is None
    assert {r.id for r in eng.claims("part/p1/price")} == {a2.id, b1.id}
    assert eng.claims("nope") == []
    assert not eng.current(a1.id) and eng.current(a2.id) and eng.current(note.id)
    assert eng.evidence(b1.id) == (0.0, 0.0, 0.0) and not eng.refuted(b1.id)
    eng.record_outcome([b1.id], passed=False, task_id="tb")
    assert eng.refuted(b1.id) and eng.evidence(b1.id)[1] == 1
    eng.record_outcome([b1.id], passed=True, task_id="tb2")
    assert not eng.refuted(b1.id)                          # one pass, one fail: unresolved
    eng.forget(ROOT, note.id)
    assert not eng.current(note.id)
    e2 = reopen(store, clock)
    assert {r.id for r in e2.claims("part/p1/price")} == {a2.id, b1.id}
    assert not e2.current(a1.id) and e2.key_of(a2.id) == ("run:a", "part/p1/price")
