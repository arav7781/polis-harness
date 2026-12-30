"""Index snapshots: Engram.open loads the persisted index and replays only the
log's tail, and the result must equal a full re-index of the same log."""

import random

import pytest

from polis.engram import Actor, Engram, Query
from polis.engram.engine import SNAPSHOT_NAME
from polis.engram.index import MemoryIndex
from polis.engram.storage import LocalBackend, MemoryBackend, ShardedLogStore

A = Actor(agent_id="w1")
B = Actor(agent_id="w2")
WORDS = ("supplier invoice cancelled delayed shipment audit ledger refund contract renewal vendor "
         "payment overdue customs warehouse forecast quota budget").split()


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


def open_engine(be, clock, **kw):
    return Engram(ShardedLogStore(be, shards=4, durability="none", flush_records=64), index=MemoryIndex(),
                  clock=clock, **kw)


def write_mix(eng, rng, clock, n, tag):
    """Unkeyed notes, CAS keys, LWW keys, working memory with a TTL and forgets."""
    ids = []
    for i in range(n):
        clock.t += 1
        scope = f"team:t{rng.randrange(5)}"
        text = " ".join(rng.choice(WORDS) for _ in range(8)) + f" {tag}{i}"
        r = rng.random()
        if r < 0.45:
            rec = eng.remember(A, scope, "episodic", text, entities=(f"vendor:v{rng.randrange(7)}",))
        elif r < 0.65:
            key = f"k{rng.randrange(6)}"
            h = eng.head(scope, key)
            rec = eng.remember(A, scope, "semantic", text, key=key, expected=h.version if h else 0)
        elif r < 0.8:
            rec = eng.remember(rng.choice((A, B)), scope, "semantic", text, key=f"l{rng.randrange(4)}", merge="lww")
        elif r < 0.9:
            rec = eng.remember(A, scope, "working", text, ttl=rng.choice((5, 50, 5000)))
        else:
            if ids:
                victim = rng.choice(ids)
                if not eng.is_forgotten(victim) and not eng.get(victim).tombstone:
                    eng.forget(A, victim)
            continue
        ids.append(rec.id)
    return ids


def queries(rng):
    return [" ".join(rng.sample(WORDS, 3)) for _ in range(25)] + ["vendor v3 invoice", "audit"]


def results(eng):
    rng = random.Random(9)
    out = []
    for q in queries(rng):
        for scopes in (None, ["team:t1"], ["team:t2", "team:t0"]):
            hits = eng.search(A, Query(text=q, scopes=scopes, k=10))
            out.append([(h.record.id, round(h.score, 9)) for h in hits])
    return out


@pytest.mark.parametrize("backend", ["memory", "local"])
def test_snapshot_plus_tail_equals_a_full_reindex(tmp_path, backend):
    clock = Clock()
    be = MemoryBackend() if backend == "memory" else LocalBackend(str(tmp_path / "s"))
    rng = random.Random(1)
    eng = open_engine(be, clock)
    write_mix(eng, rng, clock, 400, "a")
    info = eng.checkpoint()
    assert info and info["records"] > 0 and be.exists(SNAPSHOT_NAME)
    assert eng.checkpoint() == {"unchanged": True}
    write_mix(eng, rng, clock, 150, "b")           # the tail: written after the snapshot
    clock.t += 60                                   # some working memory expires
    eng.store.close()                               # a crash: no engine close, no new snapshot

    warm = open_engine(be, clock)
    assert warm.open_info["index"] == "snapshot" and warm.open_info["tail_records"] > 0
    state_warm, res_warm = warm.index.canonical_state(), results(warm)
    warm.store.close()

    be.delete(SNAPSHOT_NAME)
    cold = open_engine(be, clock)
    assert cold.open_info["index"] == "reindex"
    assert cold.index.canonical_state() == state_warm
    assert results(cold) == res_warm
    cold.store.close()


def test_close_writes_a_snapshot_and_reopen_replays_nothing(tmp_path):
    clock = Clock()
    be = LocalBackend(str(tmp_path / "s"))
    eng = open_engine(be, clock)
    write_mix(eng, random.Random(2), clock, 200, "a")
    before = results(eng)
    eng.close()
    eng2 = open_engine(be, clock)
    assert eng2.open_info["index"] == "snapshot" and eng2.open_info["tail_records"] == 0
    assert results(eng2) == before
    # new writes after the reopen are indexed as usual and survive the next reopen
    r = eng2.remember(A, "team:t1", "episodic", "zebra crossing permit")
    assert eng2.search(A, Query(text="zebra"))[0].record.id == r.id
    eng2.close()
    eng3 = open_engine(be, clock)
    assert eng3.search(A, Query(text="zebra"))[0].record.id == r.id
    eng3.close()


def test_damaged_stale_or_foreign_snapshots_fall_back_to_reindex(tmp_path):
    clock = Clock()
    be = MemoryBackend()
    eng = open_engine(be, clock)
    write_mix(eng, random.Random(3), clock, 120, "a")
    eng.checkpoint()
    good = be.read(SNAPSHOT_NAME)
    eng.store.close()

    be.write_atomic(SNAPSHOT_NAME, good[:-10] + b"x" * 10)          # damaged: CRC fails
    e = open_engine(be, clock)
    assert e.open_info["index"] == "reindex"
    ref = e.index.canonical_state()
    e.store.close()

    from polis.engram.embed import HashingEmbedder
    be.write_atomic(SNAPSHOT_NAME, good)
    e = Engram(ShardedLogStore(be, shards=4, durability="none", flush_records=64),
               index=MemoryIndex(HashingEmbedder(dim=128)), clock=clock)           # another fingerprint
    assert e.open_info["index"] == "reindex"
    e.store.close()

    e = open_engine(be, clock, snapshots=False)
    assert e.open_info["index"] == "reindex" and e.checkpoint() is None
    e.store.close()

    e = open_engine(be, clock)
    assert e.open_info["index"] == "snapshot" and e.index.canonical_state() == ref
    e.store.close()


def test_compaction_writes_a_snapshot_that_skips_dropped_records(tmp_path):
    clock = Clock()
    be = LocalBackend(str(tmp_path / "s"))
    eng = open_engine(be, clock)
    write_mix(eng, random.Random(4), clock, 300, "a")
    eng.checkpoint()                    # contains working memory that will be compacted away
    clock.t += 10_000
    out = eng.compact()
    # nothing new was indexed, so the snapshot stands; its dropped records are skipped on load
    assert out["dropped_expired"] > 0 and out["snapshot"] == {"unchanged": True}
    eng.remember(A, "team:t1", "episodic", "one more after compaction")
    clock.t += 10_000
    out = eng.compact()
    assert out["snapshot"]["records"] > 0
    ref = eng.index.canonical_state()
    eng.store.close()
    e = open_engine(be, clock)
    assert e.open_info["index"] == "snapshot"
    assert e.index.canonical_state() == ref
    e.store.close()


def test_geometric_checkpointing_on_a_durable_backend(tmp_path):
    clock = Clock()
    be = LocalBackend(str(tmp_path / "s"))
    eng = open_engine(be, clock, snapshot_every=50)
    for i in range(400):
        clock.t += 1
        eng.remember(A, f"team:t{i % 3}", "episodic", f"note {i} {WORDS[i % len(WORDS)]}")
    # snapshots at about 50, 100, 200, 400 records: doubling, not every 50
    assert 3 <= eng.snapshots_written <= 5
    eng.store.close()
    e = open_engine(be, clock)
    assert e.open_info["index"] == "snapshot" and e.open_info["tail_records"] < 220
    e.store.close()
