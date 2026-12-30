"""The engine's write path under group commit (polis.engram.engine over the
real ShardedLogStore): the sequencing lock is released before the fsync, so
writers of one shard share fsyncs, while compare-and-set stays exact and no
reader sees a record before it is durable."""

import threading
import time

import pytest

from polis.engram import Actor, Engram, Query
from polis.engram.index import MemoryIndex
from polis.engram.model import Conflict
from polis.engram.storage import MemoryBackend, ShardedLogStore
from polis.engram.storage.shard import StorageError

A = Actor(agent_id="w1")
B = Actor(agent_id="w2")


class GatedBackend(MemoryBackend):
    """WAL fsyncs block while the gate is closed (``hold()``), and can be made to fail."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()
        self.fail = False
        self.wal_syncs = 0

    def hold(self):
        self.gate.clear()

    def release(self):
        self.gate.set()

    def sync(self, name):
        if name.endswith("wal.log"):
            assert self.gate.wait(10), "gate never opened"
            if self.fail:
                raise OSError("simulated fsync failure")
            self.wal_syncs += 1
        super().sync(name)


def engine(be, shards=1, **kw):
    return Engram(ShardedLogStore(be, shards=shards, durability="group", group_ms=1.0), index=MemoryIndex(), **kw)


def _wait(pred, timeout=5.0):
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.002)


def test_readers_never_see_a_record_before_it_is_durable():
    be = GatedBackend()
    eng = engine(be)
    eng.remember(A, "team:a", "semantic", "v1", key="k", expected=0)
    be.hold()
    done = threading.Event()
    th = threading.Thread(target=lambda: (eng.remember(A, "team:a", "semantic", "v2 rotated", key="k",
                                                       expected=1), done.set()))
    th.start()
    _wait(lambda: eng._hidden)                      # sequenced, waiting for its fsync
    assert not done.is_set()
    assert eng.head("team:a", "k").content == "v1"
    assert eng.value("team:a", "k") == "v1"
    assert [r.content for r in eng.history("team:a", "k")] == ["v1"]
    assert [r.content for r in eng.scan("team")] == ["v1"]
    assert [h.record.content for h in eng.search(A, Query(text="rotated"))] == []
    be.release()
    th.join(5)
    assert done.is_set()
    assert eng.head("team:a", "k").content == "v2 rotated"
    assert [h.record.content for h in eng.search(A, Query(text="rotated"))] == ["v2 rotated"]
    eng.close()


def test_a_writer_reads_its_own_write_when_remember_returns():
    eng = engine(MemoryBackend(), shards=4)
    sub = eng.subscribe("team")
    errors = []

    def work(t):
        try:
            for j in range(30):
                r = eng.remember(A, f"team:t{t}", "semantic", f"fact {t} {j}", key="k", expected=j)
                assert eng.head(f"team:t{t}", "k").id == r.id
                assert any(h.record.id == r.id for h in eng.search(A, Query(text=f"fact {t} {j}",
                                                                             scopes=[f"team:t{t}"], k=5)))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ths = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert not errors, errors[0]
    assert len(sub) == 240
    eng.close()


def test_concurrent_writers_of_one_shard_share_fsyncs_and_cas_stays_exact():
    be = GatedBackend()
    eng = engine(be, shards=1)
    eng.remember(A, "org", "semantic", 0, key="ctr", expected=0)
    n_threads, per = 16, 12
    barrier = threading.Barrier(n_threads)
    wins = []
    lock = threading.Lock()

    def work(t):
        barrier.wait()
        for j in range(per):
            eng.remember(A, f"agent:w{t}", "episodic", f"note {t} {j}")
            while True:                              # a CAS increment loop
                h = eng.head("org", "ctr")
                try:
                    r = eng.remember(B, "org", "semantic", h.content + 1, key="ctr", expected=h.version)
                except Conflict as c:
                    assert c.current is None or eng.head("org", "ctr").version >= c.current.version
                    continue
                with lock:
                    wins.append(r.version)
                break

    syncs0 = be.wal_syncs
    ths = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    writes = n_threads * per * 2
    assert eng.value("org", "ctr") == n_threads * per          # no lost or doubled increment
    assert sorted(wins) == list(range(2, n_threads * per + 2))  # every version won exactly once
    assert be.wal_syncs - syncs0 < writes                      # fsyncs were shared
    eng.close()


def test_conflict_with_an_in_flight_head_carries_a_visible_head():
    be = GatedBackend()
    eng = engine(be)
    eng.remember(A, "team:a", "semantic", "v1", key="k", expected=0)
    be.hold()
    th = threading.Thread(target=lambda: eng.remember(A, "team:a", "semantic", "v2", key="k", expected=1))
    th.start()
    _wait(lambda: eng._hidden)
    got = {}

    def loser():
        try:
            eng.remember(B, "team:a", "semantic", "v2b", key="k", expected=1)
        except Conflict as c:
            got["c"] = c

    th2 = threading.Thread(target=loser)
    th2.start()
    time.sleep(0.05)
    assert "c" not in got                 # waits for the in-flight head rather than exposing it
    be.release()
    th.join(5)
    th2.join(5)
    c = got["c"]
    assert c.current.content == "v2" and eng.head("team:a", "k").id == c.current.id
    eng.close()


def test_fsync_failure_keeps_the_record_invisible_and_the_shard_refuses_writes():
    be = GatedBackend()
    eng = engine(be)
    eng.remember(A, "team:a", "semantic", "v1", key="k", expected=0)
    be.fail = True
    with pytest.raises(StorageError):
        eng.remember(A, "team:a", "semantic", "v2", key="k", expected=1)
    assert eng.head("team:a", "k").content == "v1"
    with pytest.raises(StorageError):
        eng.remember(A, "team:a", "semantic", "v3", key="k", expected=1)
    assert eng.head("team:a", "k").content == "v1"


def test_subscribe_with_replay_while_writes_are_in_flight_delivers_each_record_once():
    be = GatedBackend()
    eng = engine(be, shards=2)
    first = eng.remember(A, "team:a", "episodic", "before")
    be.hold()
    ths = [threading.Thread(target=eng.remember, args=(A, f"team:t{i}", "episodic", f"in flight {i}"))
           for i in range(6)]
    for th in ths:
        th.start()
    _wait(lambda: len(eng._hidden) >= 1)
    got = {}
    sth = threading.Thread(target=lambda: got.setdefault("sub", eng.subscribe("team", since_hlc="")))
    sth.start()
    time.sleep(0.05)
    be.release()
    sth.join(5)
    for th in ths:
        th.join(5)
    eng.remember(A, "team:a", "episodic", "after")
    sub = got["sub"]
    seen = []
    while True:
        try:
            seen.append(sub.get(timeout=0.2).content)
        except Exception:  # noqa: BLE001 - queue.Empty
            break
    assert sorted(seen) == sorted(["before", "after"] + [f"in flight {i}" for i in range(6)])
    assert first.content == "before"
    eng.close()
