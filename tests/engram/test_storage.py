"""Tests for the Engram storage engine (polis.engram.storage).

Covers: round trips through append/get/scan/by_key across memtable flushes
and segments; crash recovery (MemoryBackend.crash, torn WAL tails at every
byte offset on disk); atomic multi-record appends; group commit; compaction;
object storage through a fake client; the SigV4 signer against AWS's
published examples; and a quick throughput check.
"""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from polis.engram.model import LogStore, Record
from polis.engram.storage import (Bloom, CorruptSegment, FakeObjectClient, LocalBackend, MemoryBackend,
                                  ObjectBackend, S3Client, Segment, ShardedLogStore, SigV4, StorageError,
                                  backend_for, open_store)
from polis.engram.storage import framing
from polis.engram.storage.s3 import EMPTY_SHA256


def rec(i: int, scope: str = "org", key=None, kind: str = "semantic", content=None) -> dict:
    return Record.build(scope=scope, kind=kind, content=content if content is not None else f"fact {i}",
                        writer=f"agent-{i % 7}", hlc=f"{1_000_000 + i:015d}.000000.n0", key=key).to_dict()


def tiny(i: int) -> dict:
    """A minimal record dict (the store only needs an id), for byte-level tests."""
    return {"id": f"m_{i:04d}", "scope": "org", "key": None, "hlc": f"{i:015d}.000000.n"}


def make_backend(kind: str, tmp_path):
    return MemoryBackend() if kind == "mem" else LocalBackend(str(tmp_path / "store"))


# -- framing ---------------------------------------------------------------------

def test_framing_stops_at_torn_or_corrupt_frame():
    good = framing.encode_json({"a": 1}) + framing.encode_json([1, 2, 3])
    frames, n = framing.read_frames(good)
    assert [f[1] for f in frames] == [{"a": 1}, [1, 2, 3]] and n == len(good)
    # torn: a partial third frame
    third = framing.encode_json({"b": "x" * 20})
    for cut in range(len(third)):
        frames, n = framing.read_frames(good + third[:cut])
        assert len(frames) == 2 and n == len(good)
    # corrupt CRC
    bad = bytearray(good + third)
    bad[len(good) + framing.HEADER_SIZE + 2] ^= 0xFF
    assert framing.read_frames(bytes(bad))[1] == len(good)
    # a zero-filled tail (what some file systems show after a crash) is not a frame
    assert framing.read_frames(good + b"\0" * 64)[1] == len(good)
    with pytest.raises(framing.FrameError):
        framing.decode(third[:-1])


# -- round trip ------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["mem", "local"])
def test_round_trip_across_flushes_and_reopen(kind, tmp_path):
    be = make_backend(kind, tmp_path)
    store = ShardedLogStore(be, shards=3, durability="none", flush_records=7)
    assert isinstance(store, LogStore)
    expected = {s: [] for s in range(3)}
    i = 0
    for n in range(40):
        shard = n % 3
        batch = [rec(i + j, key=f"k{(i + j) % 4}") for j in range(1 + n % 4)]
        i += len(batch)
        out = store.append(shard, batch)
        assert [o["id"] for o in out] == [b["id"] for b in batch]
        assert all(o["shard"] == shard and o["committed_at"] > 0 for o in out)
        expected[shard].extend(out)

    def check(st):
        for s in range(3):
            seqs = [r["seq"] for r in st.scan(s)]
            assert seqs == list(range(1, len(expected[s]) + 1)), "seq must be gap-free per shard"
            assert st.last_seq(s) == len(expected[s])
            assert [r["id"] for r in st.scan(s, since_seq=5)] == [r["id"] for r in expected[s][5:]]
            for r in expected[s]:
                assert st.get(s, r["id"]) == r
            for k in range(4):
                chain = st.by_key(s, "org", f"k{k}")
                assert chain == [r for r in expected[s] if r["key"] == f"k{k}"]
            assert st.get(s, "m_missing") is None
            assert st.by_key(s, "org", "nope") == []
        assert any(st.shard(s).stats()["segments"] > 1 for s in range(3)), "should span several segments"

    check(store)
    store.close()
    store2 = ShardedLogStore(make_backend(kind, tmp_path) if kind == "local" else be, shards=3,
                             durability="none", flush_records=7)
    check(store2)
    assert store2.verify() == sum(store2.shard(s).stats()["segment_records"] for s in range(3))
    # a later append continues the sequence
    assert store2.append(0, [rec(9999)])[0]["seq"] == len(expected[0]) + 1
    store2.close()
    with pytest.raises(ValueError):
        ShardedLogStore(be if kind == "mem" else make_backend(kind, tmp_path), shards=5)


def test_returned_dicts_are_copies_and_engine_clock_is_kept():
    store = ShardedLogStore(MemoryBackend(), shards=1, durability="none")
    r = rec(1)
    r["committed_at"] = 123.5
    out = store.append(0, [r])[0]
    assert out["committed_at"] == 123.5 and r["seq"] == 0 and out["seq"] == 1
    out["content"] = "changed"
    got = store.get(0, r["id"])
    assert got["content"] == "fact 1"
    got["parents"].append("x")
    assert store.get(0, r["id"])["parents"] == []
    with pytest.raises(ValueError):
        store.append(0, [{"no": "id"}])
    with pytest.raises(IndexError):
        store.get(3, "x")
    assert store.append(0, []) == []
    store.close()
    with pytest.raises(StorageError):
        store.append(0, [rec(2)])


# -- crash recovery --------------------------------------------------------------------

def test_crash_loses_only_unsynced_batches():
    be = MemoryBackend()
    store = ShardedLogStore(be, shards=2, durability="none", flush_records=1000)
    a = store.append(0, [rec(i) for i in range(5)])
    b = store.append(1, [rec(100 + i) for i in range(3)])
    store.sync()                                  # A and B are durable now
    c = store.append(0, [rec(200 + i) for i in range(4)])
    store.append(1, [rec(300)])
    assert be.unsynced("shard-00/wal.log") > 0
    be.crash()
    store2 = ShardedLogStore(be, shards=2, durability="none", flush_records=1000)
    assert [r["id"] for r in store2.scan(0)] == [r["id"] for r in a]
    assert [r["id"] for r in store2.scan(1)] == [r["id"] for r in b]
    assert all(store2.get(0, r["id"]) is None for r in c)
    # seq numbering continues from what survived
    assert store2.append(0, [rec(400)])[0]["seq"] == 6


def test_crash_mid_batch_is_all_or_nothing_at_every_byte():
    """A torn multi-record batch: whatever prefix of its bytes survives, the
    batch is either wholly there (all bytes survived) or wholly absent."""
    def scenario():
        be = MemoryBackend()
        st = ShardedLogStore(be, shards=1, durability="none", clock=lambda: 1000.0)
        st.append(0, [tiny(1), tiny(2)])
        st.sync()
        return be, st

    be, st = scenario()
    st.append(0, [tiny(10 + j) for j in range(3)])
    frame_len = be.unsynced("shard-00/wal.log")
    for keep in range(frame_len + 1):
        be, st = scenario()
        st.append(0, [tiny(10 + j) for j in range(3)])
        be.crash(keep_unsynced=keep)
        st2 = ShardedLogStore(be, shards=1, durability="none")
        ids = [r["id"] for r in st2.scan(0)]
        if keep == frame_len:
            assert ids == ["m_0001", "m_0002", "m_0010", "m_0011", "m_0012"]
        else:
            assert ids == ["m_0001", "m_0002"], f"keep={keep}"
            # the torn tail was cut off, so new batches land after the good prefix
            st2.append(0, [tiny(99)])
            assert [r["id"] for r in ShardedLogStore(be, shards=1, durability="none").scan(0)][-1] == "m_0099"


def test_torn_wal_tail_at_every_offset_on_disk(tmp_path):
    src = tmp_path / "src"
    store = ShardedLogStore(LocalBackend(str(src)), shards=1, durability="sync")
    store.append(0, [tiny(1)])
    store.append(0, [tiny(2), tiny(3)])
    good_len = store.shard(0).stats()["wal_bytes"]
    store.append(0, [tiny(4), tiny(5)])                # the batch we will tear
    wal = (src / "shard-00" / "wal.log").read_bytes()
    header = (src / "ENGRAM").read_bytes()
    assert len(wal) > good_len
    # do not close: closing would flush the memtable into a segment
    for cut in range(good_len, len(wal)):
        d = tmp_path / f"c{cut}"
        (d / "shard-00").mkdir(parents=True)
        (d / "ENGRAM").write_bytes(header)
        (d / "shard-00" / "wal.log").write_bytes(wal[:cut])
        st = ShardedLogStore(LocalBackend(str(d)), shards=1, durability="sync")
        assert [r["id"] for r in st.scan(0)] == ["m_0001", "m_0002", "m_0003"], f"cut={cut}"
        assert st.get(0, "m_0004") is None and st.last_seq(0) == 3
        assert os.path.getsize(d / "shard-00" / "wal.log") == good_len, "torn tail must be truncated"
        st.backend.close()
    # after recovery, writing goes on cleanly and survives another reopen
    d = tmp_path / f"c{good_len + 5}"
    st = ShardedLogStore(LocalBackend(str(d)), shards=1, durability="sync")
    st.append(0, [tiny(6)])
    st.backend.close()
    st = ShardedLogStore(LocalBackend(str(d)), shards=1, durability="sync")
    assert [r["seq"] for r in st.scan(0)] == [1, 2, 3, 4]
    assert st.get(0, "m_0006")["seq"] == 4
    # a flipped bit inside the last frame is treated the same as a tear
    bad = bytearray(wal)
    bad[good_len + 20] ^= 0x01
    d = tmp_path / "flip"
    (d / "shard-00").mkdir(parents=True)
    (d / "ENGRAM").write_bytes(header)
    (d / "shard-00" / "wal.log").write_bytes(bytes(bad))
    st = ShardedLogStore(LocalBackend(str(d)), shards=1, durability="sync")
    assert st.last_seq(0) == 3


def test_large_batch_is_atomic():
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="none")
    st.append(0, [rec(i) for i in range(50)])
    be.crash(keep_unsynced=be.unsynced("shard-00/wal.log") // 2)
    assert list(ShardedLogStore(be, shards=1, durability="none").scan(0)) == []


def test_recovery_after_crash_between_manifest_and_wal_truncate():
    """Records already flushed to a segment and still in the WAL are not doubled."""
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="sync", flush_records=1000)
    st.append(0, [rec(i) for i in range(5)])
    wal = bytes(be.files["shard-00/wal.log"])
    st.flush()                                    # segment + manifest written, WAL truncated
    be.files["shard-00/wal.log"] = bytearray(wal)  # pretend the truncate never happened
    be.synced["shard-00/wal.log"] = len(wal)
    st2 = ShardedLogStore(be, shards=1, durability="sync")
    assert [r["seq"] for r in st2.scan(0)] == [1, 2, 3, 4, 5]
    assert st2.append(0, [rec(9)])[0]["seq"] == 6


def test_orphan_segments_are_removed_on_open():
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="none", flush_records=3)
    st.append(0, [rec(i) for i in range(3)])      # one live segment
    Segment.write(be, "shard-00/seg-000000000004-000000000009.eng",
                  [(4, "m_x", "org", None, None, framing.dumps({"id": "m_x", "seq": 4}))])
    ShardedLogStore(be, shards=1, durability="none", flush_records=3)
    segs = [n for n in be.list("shard-00/") if n.endswith(".eng")]
    assert segs == ["shard-00/seg-000000000001-000000000003.eng"]


# -- group commit ----------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["mem", "local"])
def test_group_commit_batches_fsyncs_and_loses_nothing_acknowledged(kind, tmp_path):
    be = make_backend(kind, tmp_path)
    store = ShardedLogStore(be, shards=2, durability="group", group_ms=2.0, flush_records=100_000)
    acked: list[tuple[int, str]] = []
    lock = threading.Lock()
    threads, per = 32, 40

    def writer(t):
        for i in range(per):
            shard = t % 2
            out = store.append(shard, [rec(t * 1000 + i, scope=f"task:t{t}")])
            with lock:
                acked.append((shard, out[0]["id"]))

    fs0 = be.fsyncs
    ws = [threading.Thread(target=writer, args=(t,)) for t in range(threads)]
    for w in ws:
        w.start()
    for w in ws:
        w.join()
    appends = threads * per
    wal_syncs = store.stats()["wal_syncs"]
    assert len(acked) == appends
    assert wal_syncs <= appends / 4, f"{wal_syncs} fsyncs for {appends} appends"
    assert be.fsyncs - fs0 <= appends / 4
    if kind == "mem":
        be.crash()       # power cut: everything acknowledged must already be synced
        store2 = ShardedLogStore(be, shards=2, durability="group")
    else:
        store.close()
        store2 = ShardedLogStore(LocalBackend(str(tmp_path / "store")), shards=2, durability="group")
    for s in range(2):
        seqs = [r["seq"] for r in store2.scan(s)]
        assert seqs == list(range(1, len(seqs) + 1))
    for shard, rid in acked:
        assert store2.get(shard, rid) is not None
    assert sum(store2.last_seq(s) for s in range(2)) == appends
    store2.close()


class _GatedBackend(MemoryBackend):
    """A MemoryBackend whose WAL fsync blocks until the test opens the gate."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()

    def sync(self, name):
        if name.endswith("wal.log"):
            self.gate.wait(5)
        super().sync(name)


def test_group_commit_reads_see_only_durable_records():
    be = _GatedBackend()
    st = ShardedLogStore(be, shards=1, durability="group", group_ms=50.0)
    r = rec(1)
    done = threading.Event()
    th = threading.Thread(target=lambda: (st.append(0, [r]), done.set()))
    th.start()
    time.sleep(0.01)
    assert not done.is_set()
    assert st.get(0, r["id"]) is None and st.last_seq(0) == 0   # written, not yet fsynced
    be.gate.set()
    th.join()
    assert st.get(0, r["id"])["seq"] == 1 and st.last_seq(0) == 1
    st.close()


def test_group_commit_lone_writer_is_not_delayed_and_concurrent_writers_share_fsyncs():
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="group", group_ms=50.0)
    t0 = time.perf_counter()
    for i in range(20):
        st.append(0, [rec(i)])
    assert time.perf_counter() - t0 < 0.5          # 20 x 50 ms if a lone writer waited a window
    syncs0 = st.stats()["wal_syncs"]
    barrier = threading.Barrier(16)

    def work(t):
        barrier.wait()
        for j in range(10):
            st.append(0, [rec(1000 + 100 * t + j)])

    ths = [threading.Thread(target=work, args=(t,)) for t in range(16)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert st.stats()["wal_syncs"] - syncs0 < 160   # fewer fsyncs than appends: they were grouped
    assert st.last_seq(0) == 180
    st.close()


def test_append_nowait_hides_records_until_the_ticket_is_durable():
    be = _GatedBackend()
    st = ShardedLogStore(be, shards=1, durability="group")
    out, ticket = st.append_nowait(0, [rec(1), rec(2)])
    assert [r["seq"] for r in out] == [1, 2] and ticket is not None
    assert st.last_seq(0) == 0 and st.get(0, out[0]["id"]) is None
    be.gate.set()
    st.wait_durable(0, ticket)
    st.wait_durable(0, ticket)                     # waiting twice is fine
    assert st.last_seq(0) == 2 and st.get(0, out[1]["id"])["seq"] == 2
    st.close()


# -- compaction ------------------------------------------------------------------------

def test_compaction_drops_selected_and_keeps_the_rest(tmp_path):
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="none", flush_records=10, compact_records=25)
    all_recs = []
    for i in range(95):
        kind = "working" if i % 3 == 0 else "semantic"
        all_recs += st.append(0, [rec(i, key=f"k{i % 5}", kind=kind)])
    assert st.shard(0).stats()["segments"] == 9     # plus 5 records in the memtable
    it = st.scan(0)
    first = next(it)                               # an open reader pins the old segments
    stats = st.compact(0, drop=lambda d: d["kind"] == "working")
    kept = [r for r in all_recs if r["kind"] != "working"]
    assert stats["dropped"] == 32 and stats["records_in"] == 95 and stats["records_out"] == len(kept)
    assert stats["segments_in"] == 10 and stats["segments_out"] == 3
    # the open iterator still reads the old (now retired) segments in full
    assert 1 + sum(1 for _ in it) == 95 and first["seq"] == 1
    names = [n for n in be.list("shard-00/") if n.endswith(".eng")]
    assert len(names) == 3, "replaced segments are deleted once no reader holds them"

    def check(s):
        for r in all_recs:
            got = s.get(0, r["id"])
            assert (got == r) if r["kind"] != "working" else got is None
        for k in range(5):
            assert s.by_key(0, "org", f"k{k}") == [r for r in kept if r["key"] == f"k{k}"]
        assert [r["id"] for r in s.scan(0)] == [r["id"] for r in kept]

    check(st)
    check(ShardedLogStore(be, shards=1, durability="none", flush_records=10))
    # compacting away the newest records must not let their seqs be reused
    st.compact(0, drop=lambda d: d["seq"] >= 90)
    assert st.append(0, [rec(500)])[0]["seq"] == 96
    # nothing to drop in a single segment: no rewrite
    st.flush()
    st.compact(0)
    assert st.compact(0)["rewritten"] is False


# -- segments and bloom filters ---------------------------------------------------------

def test_reads_by_id_use_bloom_and_index_not_scans():
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="none", flush_records=50)
    recs = [r for i in range(1000) for r in st.append(0, [rec(i)])]
    shard = st.shard(0)
    assert len(shard.segments) == 20
    reads0 = be.reads
    target = recs[333]
    assert st.get(0, target["id"]) == target
    loads = sum(s.index_loads for s in shard.segments)
    assert loads <= 2, "only the segment holding the record (plus rare false positives) loads its index"
    assert be.reads - reads0 <= 4
    reads0 = be.reads
    assert st.get(0, "m_" + "f" * 32) is None
    assert be.reads - reads0 <= 2
    # bloom filters have no false negatives
    b = Bloom.for_count(500)
    for r in recs[:500]:
        b.add(r["id"])
    assert all(r["id"] in b for r in recs[:500])
    fp = sum(1 for r in recs[500:] if r["id"] in b)
    assert fp < 25


def test_segment_verify_detects_corruption():
    be = MemoryBackend()
    st = ShardedLogStore(be, shards=1, durability="none", flush_records=10)
    st.append(0, [rec(i) for i in range(10)])
    seg = st.shard(0).segments[0]
    assert seg.verify() == 10
    be.files[seg.name][40] ^= 0xFF
    with pytest.raises(CorruptSegment):
        seg.verify()
    fresh = Segment.open(be, seg.name)
    with pytest.raises(CorruptSegment):
        list(fresh.iter_records())


# -- object storage --------------------------------------------------------------------

def test_object_backend_ships_segments_and_a_second_reader_mounts_them(tmp_path):
    client = FakeObjectClient()
    be1 = ObjectBackend(client, "engram/prod", str(tmp_path / "cache1"))
    st = ShardedLogStore(be1, shards=2, durability="group", flush_records=20)
    written = {0: [], 1: []}
    for i in range(70):
        written[i % 2] += st.append(i % 2, [rec(i, key=f"k{i % 3}")])
    st.flush()
    st.append(0, [rec(999)])                       # only in the local WAL
    keys = client.objects.keys()
    assert "engram/prod/ENGRAM" in keys and "engram/prod/shard-00/MANIFEST" in keys
    assert any(k.startswith("engram/prod/shard-01/seg-") and k.endswith(".eng") for k in keys)
    assert not any("wal" in k for k in keys), "the WAL never goes to the bucket"

    reader = ShardedLogStore(ObjectBackend(client, "engram/prod", str(tmp_path / "cache2")), shards=2,
                             durability="none")
    for s in (0, 1):
        assert [r["id"] for r in reader.scan(s)] == [r["id"] for r in written[s]]
        for r in written[s]:
            assert reader.get(s, r["id"]) == r
        assert reader.by_key(s, "org", "k1") == [r for r in written[s] if r["key"] == "k1"]
    gets = client.calls["get"]
    reader.get(0, written[0][3]["id"])
    assert client.calls["get"] == gets, "segments are cached locally after the first read"

    # the writer itself, reopened on its own cache dir, also recovers its WAL tail
    st2 = ShardedLogStore(ObjectBackend(client, "engram/prod", str(tmp_path / "cache1")), shards=2,
                          durability="group", flush_records=20)
    assert st2.last_seq(0) == len(written[0]) + 1
    assert st2.compact(1, drop=lambda d: d["key"] == "k0")["dropped"] > 0
    st2.close()
    assert ShardedLogStore(ObjectBackend(client, "engram/prod", str(tmp_path / "cache3")), shards=2,
                           durability="none").by_key(1, "org", "k0") == []


# -- S3 signing and client (no network) ----------------------------------------------------

AWS_KEY, AWS_SECRET = "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


def test_sigv4_matches_aws_get_object_example():
    """The GET Object example from AWS's "Signature Version 4: header-based
    auth" documentation (examplebucket, test.txt, Range bytes=0-9)."""
    signer = SigV4(AWS_KEY, AWS_SECRET, "us-east-1", "s3")
    out = signer.sign("GET", "https://examplebucket.s3.amazonaws.com/test.txt", {"Range": "bytes=0-9"},
                      EMPTY_SHA256, amz_date="20130524T000000Z")
    assert out["canonical_request"] == "\n".join([
        "GET", "/test.txt", "",
        "host:examplebucket.s3.amazonaws.com", "range:bytes=0-9",
        f"x-amz-content-sha256:{EMPTY_SHA256}", "x-amz-date:20130524T000000Z", "",
        "host;range;x-amz-content-sha256;x-amz-date", EMPTY_SHA256])
    assert out["string_to_sign"] == "\n".join([
        "AWS4-HMAC-SHA256", "20130524T000000Z", "20130524/us-east-1/s3/aws4_request",
        "7344ae5b7ee6c3e7e6b0fe0640412a37625d1fbfff95c48bbb2dc43964946972"])
    assert out["signature"] == "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    assert out["headers"]["Authorization"] == (
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")


def test_sigv4_matches_aws_list_objects_example():
    signer = SigV4(AWS_KEY, AWS_SECRET)
    out = signer.sign("GET", "https://examplebucket.s3.amazonaws.com/?max-keys=2&prefix=J", {}, EMPTY_SHA256,
                      amz_date="20130524T000000Z")
    assert out["canonical_request"].split("\n")[2] == "max-keys=2&prefix=J"
    assert out["signature"] == "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"


class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_s3_client_builds_signed_path_style_requests_without_network():
    seen = []
    pages = [b"""<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
        <Contents><Key>p/a.eng</Key></Contents><IsTruncated>true</IsTruncated>
        <NextContinuationToken>tok/1</NextContinuationToken></ListBucketResult>""",
             b"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
        <Contents><Key>p/b.eng</Key></Contents><IsTruncated>false</IsTruncated></ListBucketResult>"""]

    def opener(req, timeout):
        seen.append(req)
        if req.get_method() == "GET" and "list-type" in req.full_url:
            return _Resp(pages.pop(0))
        return _Resp(b"0123456789")

    c = S3Client("http://minio.local:9000", "bucket", AWS_KEY, AWS_SECRET, "eu-west-1", opener=opener,
                 clock=lambda: 1369353600.0)
    c.put_object("p/seg 1.eng", b"hello")
    assert c.get_object("p/x", (2, 3)) == b"0123456789"
    assert c.list_objects("p/") == ["p/a.eng", "p/b.eng"]
    put, get, l1, l2 = seen
    assert put.full_url == "http://minio.local:9000/bucket/p/seg%201.eng" and put.data == b"hello"
    hdr = {k.lower(): v for k, v in put.header_items()}
    assert hdr["x-amz-date"] == "20130524T000000Z"
    assert hdr["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/eu-west-1/s3/")
    import hashlib
    assert hdr["x-amz-content-sha256"] == hashlib.sha256(b"hello").hexdigest()
    assert {k.lower(): v for k, v in get.header_items()}["range"] == "bytes=2-4"
    assert "continuation-token=tok%2F1" in l2.full_url


def test_open_store_urls(tmp_path, monkeypatch):
    a = open_store("mem://shared-test", shards=2, durability="none")
    a.append(1, [rec(1)])
    a.flush()
    b = open_store("mem://shared-test", shards=2, durability="none")
    assert b.last_seq(1) == 1
    assert isinstance(open_store("mem://", shards=1).backend, MemoryBackend)
    p = open_store(str(tmp_path / "x"), shards=1, durability="none")
    assert isinstance(p.backend, LocalBackend)
    p.close()
    f = open_store(f"file://{tmp_path / 'y'}", shards=1)
    assert f.backend.root == str(tmp_path / "y")
    f.close()
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    with pytest.raises(ValueError):
        backend_for("s3://bucket/pre")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", AWS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", AWS_SECRET)
    be = backend_for(f"s3://bucket/engram/prod?endpoint=http://localhost:9000&region=eu-west-1"
                     f"&cache={tmp_path / 'c'}")
    assert isinstance(be, ObjectBackend) and be.prefix == "engram/prod"
    assert be.client.endpoint == "http://localhost:9000" and be.client.signer.region == "eu-west-1"
    assert backend_for("s3://bkt").client.endpoint == "https://s3.us-east-1.amazonaws.com"


# -- quick benchmark ---------------------------------------------------------------------

def _rate(store, threads, per, recs):
    def w(t):
        for i in range(per):
            store.append((t * 7 + i) % store.shards, [recs[t * per + i]])
    ws = [threading.Thread(target=w, args=(t,)) for t in range(threads)]
    t0 = time.perf_counter()
    for x in ws:
        x.start()
    for x in ws:
        x.join()
    return threads * per / (time.perf_counter() - t0)


def test_quick_benchmark(tmp_path):
    """Not a hard performance gate: sanity bounds only, numbers printed (-s)."""
    recs = [rec(i, scope=f"task:t{i % 50}") for i in range(12_000)]
    none = ShardedLogStore(LocalBackend(str(tmp_path / "none")), shards=16, durability="none")
    r_none = _rate(none, 8, 1000, recs)
    group = ShardedLogStore(LocalBackend(str(tmp_path / "group")), shards=16, durability="group")
    r_group = _rate(group, 64, 60, recs[8000:])
    t0 = time.perf_counter()
    ids = [r["id"] for r in recs[:8000]]
    none.flush()
    hit = sum(1 for i, rid in enumerate(ids) if any(none.get(s, rid) for s in ((i // 1000 * 7 + i % 1000) % 16,)))
    r_get = len(ids) / (time.perf_counter() - t0)
    print(f"\nengram storage: none {r_none:,.0f} appends/s (8 threads), group {r_group:,.0f} appends/s "
          f"(64 threads, {group.stats()['wal_syncs']} fsyncs for 3840 appends), get {r_get:,.0f}/s")
    assert hit == len(ids)
    assert r_none > 3000 and r_group > 500 and r_get > 3000
    none.close()
    group.close()
