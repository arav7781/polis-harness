"""Immutable segment files: a shard's flushed records, sorted by seq.

Layout of ``seg-<first>-<last>[.g<gen>].eng``::

    b"ENGSEG01"                                  8-byte magic
    frame(record) * count                        one frame per record, seq order
    frame(meta)                                  small: always loaded on open
    frame(index)                                 larger: loaded on first lookup
    trailer: <u64 meta_off><u32 meta_len><u64 index_off><u32 index_len> b"ENGTAIL1"

``meta`` holds the record count, first/last seq, min/max HLC and two bloom
filters (record ids, and ``scope\\x1fkey`` pairs). ``index`` holds
``ids`` (id -> [offset, length]), ``keys`` (scope\\x1fkey -> [[offset,
length], ...]) and ``seqs`` ([[seq, offset, length], ...]).

Opening a segment costs two small reads (trailer, meta). A lookup by id
first asks the in-memory bloom filter; only on a hit is the index read
(once, then cached) and then exactly one record frame. So with many
segments a ``get`` touches only the segment that has the record, plus the
rare false positive (about 1% at 10 bits per id).

Frames carry CRCs, so a record read by offset is verified on every read;
:meth:`Segment.verify` checks the whole file.
"""

from __future__ import annotations

import base64
import bisect
import hashlib
import json
import struct
import threading
from typing import Any, Iterator, Optional, Sequence

from . import framing
from .backends import Backend

MAGIC = b"ENGSEG01"
TAIL_MAGIC = b"ENGTAIL1"
TRAILER = struct.Struct("<QIQI8s")
READ_CHUNK = 4 << 20        # sequential scans read up to 4 MiB at a time


class CorruptSegment(Exception):
    """A segment file failed a structural or checksum check."""


def segment_name(first: int, last: int, gen: Optional[int] = None) -> str:
    """``seg-000000000001-000000004096.eng`` (``.g<gen>`` for compaction output)."""
    base = f"seg-{first:012d}-{last:012d}"
    return f"{base}.g{gen}.eng" if gen is not None else f"{base}.eng"


def key_token(scope: str, key: str) -> str:
    return f"{scope}\x1f{key}"


# -- bloom filter --------------------------------------------------------------

class Bloom:
    """Bloom filter with double hashing over one BLAKE2b digest."""

    def __init__(self, m: int, k: int, bits: Optional[bytearray] = None):
        self.m = max(8, m)
        self.k = max(1, k)
        self.bits = bits if bits is not None else bytearray((self.m + 7) // 8)

    @classmethod
    def for_count(cls, n: int, bits_per_item: int = 10) -> "Bloom":
        return cls(max(64, n * bits_per_item), 7)

    @staticmethod
    def hashes(item: str) -> tuple[int, int]:
        d = hashlib.blake2b(item.encode(), digest_size=16).digest()
        return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1

    def add(self, item: str) -> None:
        h1, h2 = self.hashes(item)
        for i in range(self.k):
            b = (h1 + i * h2) % self.m
            self.bits[b >> 3] |= 1 << (b & 7)

    def contains_h(self, h: tuple[int, int]) -> bool:
        h1, h2 = h
        bits, m = self.bits, self.m
        for i in range(self.k):
            b = (h1 + i * h2) % m
            if not bits[b >> 3] & (1 << (b & 7)):
                return False
        return True

    def __contains__(self, item: str) -> bool:
        return self.contains_h(self.hashes(item))

    def to_dict(self) -> dict:
        return {"m": self.m, "k": self.k, "bits": base64.b64encode(bytes(self.bits)).decode()}

    @classmethod
    def from_dict(cls, d: dict) -> "Bloom":
        return cls(d["m"], d["k"], bytearray(base64.b64decode(d["bits"])))


# -- segments ------------------------------------------------------------------

#: what the writer takes per record: (seq, id, scope, key, hlc, compact JSON bytes)
Entry = tuple[int, str, str, Optional[str], Optional[str], bytes]


class Segment:
    """A read handle on one segment file. Thread-safe."""

    def __init__(self, backend: Backend, name: str, meta: dict, index: Optional[dict], size: int,
                 index_at: tuple[int, int]):
        self.backend = backend
        self.name = name
        self.meta = meta
        self.first_seq: int = meta["first_seq"]
        self.last_seq: int = meta["last_seq"]
        self.count: int = meta["count"]
        self.min_hlc: Optional[str] = meta.get("min_hlc")
        self.max_hlc: Optional[str] = meta.get("max_hlc")
        self.size = size
        self.id_bloom = Bloom.from_dict(meta["id_bloom"])
        self.key_bloom = Bloom.from_dict(meta["key_bloom"])
        self._index = index
        self._index_at = index_at
        self._seq_list: Optional[list[int]] = None
        self._lock = threading.Lock()
        self.index_loads = 0

    # ---- writing ----
    @classmethod
    def write(cls, backend: Backend, name: str, entries: Sequence[Entry]) -> "Segment":
        """Build a segment from ``entries`` (in seq order), store it with
        ``write_atomic`` and return a handle with its index already loaded."""
        if not entries:
            raise ValueError("a segment needs at least one record")
        buf = bytearray(MAGIC)
        ids: dict[str, list[int]] = {}
        keys: dict[str, list[list[int]]] = {}
        seqs: list[list[int]] = []
        id_bloom = Bloom.for_count(len(entries))
        key_bloom = Bloom.for_count(len(entries))
        hlcs = [e[4] for e in entries if e[4]]
        prev = 0
        for seq, rid, scope, key, _hlc, payload in entries:
            if seq <= prev:
                raise ValueError("segment entries must be in increasing seq order")
            prev = seq
            off = len(buf)
            buf += framing.encode(payload)
            n = len(buf) - off
            ids[rid] = [off, n]               # a repeated id: the later (higher seq) copy wins
            id_bloom.add(rid)
            if key is not None:
                tok = key_token(scope, key)
                keys.setdefault(tok, []).append([off, n])
                key_bloom.add(tok)
            seqs.append([seq, off, n])
        meta = {"format": 1, "count": len(entries), "first_seq": entries[0][0], "last_seq": entries[-1][0],
                "min_hlc": min(hlcs) if hlcs else None, "max_hlc": max(hlcs) if hlcs else None,
                "id_bloom": id_bloom.to_dict(), "key_bloom": key_bloom.to_dict()}
        index = {"ids": ids, "keys": keys, "seqs": seqs}
        meta_off = len(buf)
        buf += framing.encode_json(meta)
        index_off = len(buf)
        buf += framing.encode_json(index)
        buf += TRAILER.pack(meta_off, index_off - meta_off, index_off, len(buf) - index_off, TAIL_MAGIC)
        backend.write_atomic(name, bytes(buf))
        return cls(backend, name, meta, index, len(buf), (index_off, len(buf) - TRAILER.size - index_off))

    # ---- opening ----
    @classmethod
    def open(cls, backend: Backend, name: str) -> "Segment":
        size = backend.size(name)
        if size < len(MAGIC) + TRAILER.size:
            raise CorruptSegment(f"{name}: too short ({size} bytes)")
        tail = backend.read_range(name, size - TRAILER.size, TRAILER.size)
        meta_off, meta_len, index_off, index_len, magic = TRAILER.unpack(tail)
        if magic != TAIL_MAGIC or meta_off + meta_len != index_off or index_off + index_len + TRAILER.size != size:
            raise CorruptSegment(f"{name}: bad trailer")
        try:
            meta = framing.decode(backend.read_range(name, meta_off, meta_len))
        except framing.FrameError as e:
            raise CorruptSegment(f"{name}: meta: {e}") from None
        return cls(backend, name, meta, None, size, (index_off, index_len))

    def index(self) -> dict:
        """The id/key/seq index, read on first use and cached."""
        idx = self._index
        if idx is not None:
            return idx
        with self._lock:
            if self._index is None:
                off, n = self._index_at
                try:
                    self._index = framing.decode(self.backend.read_range(self.name, off, n))
                except framing.FrameError as e:
                    raise CorruptSegment(f"{self.name}: index: {e}") from None
                self.index_loads += 1
            return self._index

    def drop_index(self) -> None:
        """Forget the cached index (memory pressure); it reloads on demand."""
        with self._lock:
            self._index = None
            self._seq_list = None

    # ---- reads ----
    def _read_frame(self, off: int, n: int) -> dict:
        try:
            return framing.decode(self.backend.read_range(self.name, off, n))
        except framing.FrameError as e:
            raise CorruptSegment(f"{self.name}@{off}: {e}") from None

    def may_have_id(self, h: tuple[int, int]) -> bool:
        return self.id_bloom.contains_h(h)

    def may_have_key(self, h: tuple[int, int]) -> bool:
        return self.key_bloom.contains_h(h)

    def get(self, record_id: str) -> Optional[dict]:
        at = self.index()["ids"].get(record_id)
        return self._read_frame(*at) if at else None

    def by_key(self, scope: str, key: str) -> list[dict]:
        return [self._read_frame(off, n) for off, n in self.index()["keys"].get(key_token(scope, key), ())]

    def _seqs(self) -> tuple[list, list[int]]:
        seqs = self.index()["seqs"]
        if self._seq_list is None:
            self._seq_list = [s[0] for s in seqs]
        return seqs, self._seq_list

    def iter_raw(self, since_seq: int = 0) -> Iterator[tuple[int, bytes]]:
        """Yield ``(seq, payload_bytes)`` for records with seq > ``since_seq``,
        reading the file in large sequential chunks."""
        if since_seq >= self.last_seq:
            return
        seqs, seq_list = self._seqs()
        i = bisect.bisect_right(seq_list, since_seq)
        while i < len(seqs):
            # one chunk: consecutive frames up to READ_CHUNK bytes (at least one)
            start = seqs[i][1]
            j = i + 1
            while j < len(seqs) and seqs[j][1] + seqs[j][2] - start <= READ_CHUNK:
                j += 1
            end = seqs[j - 1][1] + seqs[j - 1][2]
            data = self.backend.read_range(self.name, start, end - start)
            for seq, off, n in seqs[i:j]:
                got = framing.check(data, off - start)
                if got is None or got[1] != off - start + n:
                    raise CorruptSegment(f"{self.name}@{off}: torn or corrupt record frame")
                yield seq, got[0]
            i = j

    def iter_records(self, since_seq: int = 0) -> Iterator[dict]:
        for _seq, payload in self.iter_raw(since_seq):
            yield json.loads(payload)

    def verify(self) -> int:
        """Check every frame's CRC, the record count and seq order. Returns
        the number of records; raises :class:`CorruptSegment`."""
        data = self.backend.read(self.name)
        if not data.startswith(MAGIC):
            raise CorruptSegment(f"{self.name}: bad magic")
        if len(data) < len(MAGIC) + TRAILER.size:
            raise CorruptSegment(f"{self.name}: too short")
        meta_off, meta_len, index_off, index_len, magic = TRAILER.unpack_from(data, len(data) - TRAILER.size)
        if magic != TAIL_MAGIC:
            raise CorruptSegment(f"{self.name}: bad trailer")
        try:
            framing.decode(data[meta_off:meta_off + meta_len])
            framing.decode(data[index_off:index_off + index_len])
        except framing.FrameError as e:
            raise CorruptSegment(f"{self.name}: footer: {e}") from None
        n, prev, pos = 0, 0, len(MAGIC)
        for off, nxt, payload in framing.iter_frames(data, len(MAGIC)):
            if off >= meta_off:
                break
            seq = json.loads(payload).get("seq", 0)
            if seq <= prev:
                raise CorruptSegment(f"{self.name}@{off}: seq {seq} after {prev}")
            prev, pos, n = seq, nxt, n + 1
        if pos != meta_off or n != self.count:
            raise CorruptSegment(f"{self.name}: {n} good records before offset {pos}, "
                                 f"expected {self.count} before {meta_off}")
        return n

    def __repr__(self) -> str:
        return f"Segment({self.name}, {self.count} records, seq {self.first_seq}..{self.last_seq})"
