"""Property tests for the Engram storage engine (polis.engram.storage).

A hypothesis state machine drives a :class:`ShardedLogStore` over a
:class:`MemoryBackend` with any sequence of appends, flushes, compactions,
syncs, clean reopens, crashes (``MemoryBackend.crash``, optionally keeping a
torn prefix of the unsynced bytes) and garbage written past the end of a WAL.
After every step it checks the store against a plain list of the records
that were acknowledged:

* ``"sync"`` and ``"group"``: every acknowledged record survives every crash;
* ``"none"``: a crash keeps the durable records plus a whole-batch prefix of
  the rest (an append batch is atomic), never a torn or invented record;
* ``scan`` is in seq order, seqs are assigned without gaps and never reused
  (not even after compaction drops the newest record);
* ``get`` and ``by_key`` agree with the model.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import hypothesis.strategies as st
from hypothesis import given, note
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from polis.engram.storage import FakeObjectClient, LocalBackend, MemoryBackend, ObjectBackend, ShardedLogStore
from polis.engram.storage import framing

SHARDS = 2
SCOPES = ("team:a", "team:b", "org")
KEYS = (None, "k1", "k2")


def _open(backend, durability):
    # tiny thresholds so a short run crosses memtable flushes and multi-segment compactions
    return ShardedLogStore(backend, shards=SHARDS, durability=durability, flush_records=5, group_ms=0.0,
                           compact_records=4)


def _abandon(store):
    """Drop a store without closing it (closing would flush). Stops the group
    flusher threads so a long hypothesis run does not leak them."""
    for sh in store._shards:
        with sh._lock:
            sh._closed = True
            sh._work.notify_all()


batch_st = st.lists(st.tuples(st.sampled_from(SCOPES), st.sampled_from(KEYS), st.booleans()),
                    min_size=1, max_size=3)


class StorageMachine(RuleBasedStateMachine):
    durability = "sync"

    @initialize()
    def setup(self):
        self.backend = MemoryBackend()
        self.store = _open(self.backend, self.durability)
        self.n = 0
        # per shard: records known durable, and (none mode) batches not yet synced
        self.durable: list[list[dict]] = [[] for _ in range(SHARDS)]
        self.pending: list[list[list[dict]]] = [[] for _ in range(SHARDS)]
        self.max_seq = [0] * SHARDS         # highest seq ever assigned in the shard

    # -- helpers --
    def _all(self, s):
        return self.durable[s] + [r for b in self.pending[s] for r in b]

    def _settle(self, s):
        """Everything appended so far is durable (synced, flushed or closed)."""
        for b in self.pending[s]:
            self.durable[s].extend(b)
        self.pending[s] = []

    def _settle_if_synced(self, s):
        if self.backend.unsynced(f"shard-{s:02d}/wal.log") == 0:
            self._settle(s)

    # -- rules --
    @rule(shard=st.integers(0, SHARDS - 1), batch=batch_st)
    def append(self, shard, batch):
        recs = []
        for scope, key, droppable in batch:
            self.n += 1
            recs.append({"id": f"r{self.n}", "scope": scope, "key": key, "hlc": f"{self.n:015d}",
                         "content": {"n": self.n, "drop": droppable}})
        out = self.store.append(shard, recs)
        seqs = [r["seq"] for r in out]
        assert seqs == list(range(self.max_seq[shard] + 1, self.max_seq[shard] + 1 + len(recs))), seqs
        assert all(r["shard"] == shard for r in out)
        self.max_seq[shard] = seqs[-1]
        if self.durability == "none":
            self.pending[shard].append(out)
            self._settle_if_synced(shard)
        else:
            self.durable[shard].extend(out)

    @rule()
    def flush(self):
        self.store.flush()
        for s in range(SHARDS):
            self._settle(s)

    @rule()
    def sync(self):
        self.store.sync()
        for s in range(SHARDS):
            self._settle(s)

    @rule(shard=st.integers(0, SHARDS - 1), drop=st.booleans())
    def compact(self, shard, drop):
        pred = (lambda d: d["content"]["drop"]) if drop else None
        stats = self.store.compact(shard, pred)
        self._settle(shard)
        if drop:
            before = len(self.durable[shard])
            self.durable[shard] = [r for r in self.durable[shard] if not r["content"]["drop"]]
            assert stats["dropped"] == before - len(self.durable[shard])
        assert self.store.shard(shard).verify() == len(self.durable[shard])

    @rule()
    def reopen(self):
        self.store.close()
        for s in range(SHARDS):
            self._settle(s)
        self.store = _open(self.backend, self.durability)

    @rule(keep=st.integers(0, 64))
    def crash(self, keep):
        _abandon(self.store)
        self.backend.crash(keep_unsynced=keep)
        self.store = _open(self.backend, self.durability)
        for s in range(SHARDS):
            got = list(self.store.scan(s))
            if self.durability == "none":
                n_durable = len(self.durable[s])
                assert [r["id"] for r in got[:n_durable]] == [r["id"] for r in self.durable[s]]
                rest = got[n_durable:]
                # what survived of the unsynced tail is a whole-batch prefix
                prefix, i = [], 0
                for b in self.pending[s]:
                    if i + len(b) <= len(rest) and [r["id"] for r in rest[i:i + len(b)]] == [r["id"] for r in b]:
                        prefix.extend(b)
                        i += len(b)
                    else:
                        break
                assert i == len(rest), f"torn batch visible after crash: {[r['id'] for r in rest]}"
                self.durable[s] = self.durable[s] + prefix
                self.pending[s] = []
            # seqs are never reused: the next append continues after the
            # highest seq that survived in the log or the MANIFEST
            self.max_seq[s] = self.store.shard(s)._next_seq - 1
            survivors = {r["id"] for r in self.durable[s]}
            assert self.max_seq[s] >= max((r["seq"] for r in self.durable[s]), default=0)
            assert {r["id"] for r in got} == survivors

    @precondition(lambda self: self.durability == "none")
    @rule(shard=st.integers(0, SHARDS - 1), junk=st.binary(min_size=1, max_size=40))
    def garbage_tail(self, shard, junk):
        """Random bytes land after the last WAL frame (a torn sector), then the
        machine loses power keeping them."""
        name = f"shard-{shard:02d}/wal.log"
        _abandon(self.store)
        self.backend.files.setdefault(name, bytearray()).extend(junk)
        self.backend.synced.setdefault(name, 0)
        self.backend.crash(keep_unsynced=10_000)
        self.store = _open(self.backend, self.durability)
        for s in range(SHARDS):
            # crash() kept every unsynced byte, so every whole pending batch survives
            self._settle(s)
            self.max_seq[s] = self.store.shard(s)._next_seq - 1

    # -- invariants --
    @invariant()
    def matches_model(self):
        if not hasattr(self, "store"):
            return
        for s in range(SHARDS):
            want = self.durable[s] if self.durability != "none" else self._all(s)
            got = list(self.store.scan(s))
            note(f"shard {s}: got {[r['id'] for r in got]}")
            assert [(r["id"], r["seq"], r["content"]) for r in got] == \
                [(r["id"], r["seq"], r["content"]) for r in want]
            seqs = [r["seq"] for r in got]
            assert seqs == sorted(set(seqs))
            # the highest acknowledged seq, even when compaction dropped that record
            assert self.store.last_seq(s) == self.max_seq[s]
            # scan(since) is a suffix
            if got:
                mid = got[len(got) // 2]["seq"]
                assert [r["id"] for r in self.store.scan(s, mid)] == [r["id"] for r in got if r["seq"] > mid]
            for r in want[-3:]:
                g = self.store.get(s, r["id"])
                assert g is not None and g["seq"] == r["seq"] and g["content"] == r["content"]
            for scope in SCOPES:
                for key in KEYS[1:]:
                    chain = [r["id"] for r in self.store.by_key(s, scope, key)]
                    assert chain == [r["id"] for r in want if r["scope"] == scope and r["key"] == key]

    def teardown(self):
        if hasattr(self, "store"):
            self.store.close()


class SyncStorage(StorageMachine):
    durability = "sync"


class GroupStorage(StorageMachine):
    durability = "group"


class NoneStorage(StorageMachine):
    durability = "none"


TestStorageSync = SyncStorage.TestCase
TestStorageGroup = GroupStorage.TestCase
TestStorageNone = NoneStorage.TestCase


# -- the same contract on real files and on object storage (no crash simulation) --

ops_st = st.lists(st.one_of(
    st.tuples(st.just("append"), st.integers(0, SHARDS - 1), batch_st),
    st.tuples(st.just("flush")), st.tuples(st.just("compact"), st.integers(0, SHARDS - 1)),
    st.tuples(st.just("reopen"))), min_size=1, max_size=25)


@given(ops=ops_st, kind=st.sampled_from(["local", "object"]))
def test_reopen_round_trip_on_disk_and_object_storage(ops, kind):
    root = tempfile.mkdtemp(prefix="polis-prop-")
    client = FakeObjectClient()

    def backend():
        if kind == "local":
            return LocalBackend(os.path.join(root, "store"))
        # a fresh cache dir each time: a new process mounting the bucket
        return ObjectBackend(client, "pfx", os.path.join(root, f"cache-{len(os.listdir(root))}"),
                             wal=LocalBackend(os.path.join(root, "wal")))

    try:
        store = _open(backend(), "sync")
        want: list[list[str]] = [[] for _ in range(SHARDS)]
        n = 0
        for op in ops:
            if op[0] == "append":
                recs = []
                for scope, key, _ in op[2]:
                    n += 1
                    recs.append({"id": f"r{n}", "scope": scope, "key": key, "content": n})
                store.append(op[1], recs)
                want[op[1]].extend(r["id"] for r in recs)
            elif op[0] == "flush":
                store.flush()
            elif op[0] == "compact":
                store.compact(op[1], lambda d: d["content"] % 3 == 0)
                want[op[1]] = [i for i in want[op[1]] if int(i[1:]) % 3 != 0]
            else:
                store.close()
                store = _open(backend(), "sync")
            for s in range(SHARDS):
                assert [r["id"] for r in store.scan(s)] == want[s]
        store.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


@given(payloads=st.lists(st.binary(min_size=1, max_size=64), min_size=1, max_size=8),
       cut=st.integers(0, 10_000), flip=st.integers(0, 10_000))
def test_frame_reader_stops_at_first_torn_or_corrupt_frame(payloads, cut, flip):
    """read_frames never returns a frame that was not written, and the good
    prefix it reports is exactly the frames before the damage."""
    import json as _json
    objs = [{"p": p.hex()} for p in payloads]
    frames = [framing.encode_json(o) for o in objs]
    data = bytearray(b"".join(frames))
    cut = cut % (len(data) + 1)
    data = data[:cut]
    if data:
        data[flip % len(data)] ^= 0xFF
    got, good = framing.read_frames(bytes(data))
    vals = [v for _, v in got]
    assert vals == objs[:len(vals)], "a frame the writer never wrote came back"
    assert good == sum(len(f) for f in frames[:len(vals)])
    assert all(isinstance(_json.dumps(v), str) for v in vals)
