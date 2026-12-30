"""One shard of the Engram log: WAL + memtable + segments + MANIFEST.

Files, under the shard's prefix (``shard-XX/``):

* ``wal.log`` - one frame per :meth:`Shard.append` call, holding the JSON
  list of that call's records. A batch is one frame with one CRC, so after
  a crash it is either wholly present or wholly absent: that is what makes
  a multi-record append atomic.
* ``seg-<first>-<last>[.g<gen>].eng`` - immutable sorted runs (see
  :mod:`.segment`).
* ``MANIFEST`` - JSON, replaced atomically: the live segments, ``last_seq``
  (the highest seq ever stored in a segment, kept even if compaction drops
  that record, so seqs are never reused) and a generation counter.

Write path (:meth:`Shard.append`), under the shard lock:

1. assign gap-free ``seq`` numbers (continuing from the last one) and
   ``committed_at``; encode each record once as compact JSON;
2. append one WAL frame;
3. insert into the memtable (indexes by id and by (scope, key));
4. make it durable according to ``durability``:

   * ``"sync"`` - fsync the WAL before returning;
   * ``"group"`` - a background flusher thread fsyncs the WAL, covering
     every append made before the fsync started. ``append`` releases the
     lock and waits until its bytes are covered, so concurrent appenders
     share one fsync. When the previous fsync covered more than one append
     (there is concurrency), the flusher first waits ``group_ms`` so more
     appends join; a lone writer is never delayed. :meth:`Shard.append_nowait`
     returns before the fsync with a ticket, and :meth:`Shard.wait_durable`
     waits for it, so a caller can sequence under its own lock and wait
     outside it;
   * ``"none"`` - never fsync the WAL (tests, scratch stores). Segments and
     the MANIFEST are still written atomically and durably.

5. when the memtable reaches ``flush_records``, write it as a new segment,
   replace the MANIFEST, then truncate the WAL to zero.

Visibility: readers see a record only once it is durable by the shard's
mode (in ``"group"`` mode, once its fsync has happened). So a reader never
acts on a record that a crash could take back, and ``last_seq`` is the
highest acknowledged seq.

Recovery (on construction): read the MANIFEST, open its segments, delete
segment files it does not list (left by a crash mid-flush or
mid-compaction; skipped on shared object storage), replay WAL batches with
seqs above the MANIFEST's ``last_seq``, and truncate the WAL at the first
torn or corrupt frame (or a batch whose seqs do not continue the sequence).

Reads hold the shard lock only to look at the memtable and pick candidate
segments, which they *pin*; segment I/O happens outside the lock. A
compaction that replaces a pinned segment defers deleting its file until
the last pin is released.

Durability failures are sticky: if an fsync fails, the shard refuses
further writes (the kernel may have dropped the dirty pages, so retrying
the fsync could falsely report success).
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from typing import Callable, Iterator, Optional, Sequence

from . import framing
from .backends import Backend
from .segment import Bloom, Entry, Segment, key_token, segment_name

DURABILITY = ("sync", "group", "none")


class StorageError(Exception):
    """The shard cannot accept writes (closed, or a durability failure)."""


class Ticket:
    """What :meth:`Shard.append_nowait` hands back in ``group`` mode: the WAL
    position the append must reach durability at, its last seq, and the lock
    the flusher releases once it has."""

    __slots__ = ("target", "last_seq", "waiter", "done")

    def __init__(self, target: int, last_seq: int, waiter: threading.Lock):
        self.target = target
        self.last_seq = last_seq
        self.waiter = waiter
        self.done = False


class Shard:
    def __init__(self, backend: Backend, index: int = 0, prefix: str = "", durability: str = "group",
                 flush_records: int = 4096, group_ms: float = 2.0, clock: Callable[[], float] = time.time,
                 compact_records: int = 65536):
        if durability not in DURABILITY:
            raise ValueError(f"durability must be one of {DURABILITY}")
        if prefix and not prefix.endswith("/"):
            prefix += "/"
        self.backend = backend
        self.index = index
        self.prefix = prefix
        self.durability = durability
        self.flush_records = max(1, int(flush_records))
        self.group_ms = max(0.0, float(group_ms))
        self.compact_records = max(1, int(compact_records))
        self.clock = clock
        self.wal_name = prefix + "wal.log"
        self.manifest_name = prefix + "MANIFEST"

        self._lock = threading.RLock()
        # group commit: each waiting appender blocks on its own lock, released
        # by whoever makes its bytes durable (cheaper than a shared Condition)
        self._waiters: deque[tuple[int, threading.Lock]] = deque()
        self._work = threading.Condition(self._lock)      # the group flusher waits for work
        self._compact_lock = threading.Lock()

        self.segments: list[Segment] = []      # live, sorted by first_seq, non-overlapping
        self._pins: dict[str, int] = {}
        self._retired: set[str] = set()        # replaced segment files waiting for their last pin
        self._gen = 0                          # manifest generation
        self._flushed_seq = 0                  # highest seq ever written to a segment

        self._next_seq = 1
        self._visible = 0                      # highest durable (acknowledged) seq
        self._mem: list[Entry] = []            # (seq, id, scope, key, hlc, json bytes), seq order
        self._mem_ids: dict[str, int] = {}     # id -> index in _mem (latest copy)
        self._mem_keys: dict[tuple, list[int]] = {}

        self._wal_phys = 0                     # physical WAL size
        self._wal_written = 0                  # logical bytes ever appended (monotonic)
        self._wal_synced = 0                   # logical bytes known durable
        self._pending: deque[tuple[int, int]] = deque()   # (logical wal end, last seq) awaiting fsync
        self._last_batch = 1                   # waiters the last group fsync released

        self._flusher: Optional[threading.Thread] = None
        self._closed = False
        self._failed: Optional[BaseException] = None
        self.counters = {"appends": 0, "records": 0, "wal_syncs": 0, "flushes": 0, "compactions": 0,
                         "flush_errors": 0}
        self.last_flush_error: Optional[BaseException] = None
        self._recover()

    # ---- recovery ----
    def _recover(self) -> None:
        be = self.backend
        names: list[str] = []
        if be.exists(self.manifest_name):
            man = json.loads(be.read(self.manifest_name))
            self._gen = int(man.get("gen", 0))
            self._flushed_seq = int(man.get("last_seq", 0))
            names = [s["name"] for s in man.get("segments", ())]
        self.segments = sorted((Segment.open(be, self.prefix + n) for n in names), key=lambda s: s.first_seq)
        if not be.shared:
            live = {self.prefix + n for n in names}
            for n in be.list(self.prefix):
                rest = n[len(self.prefix):]
                if "/" not in rest and rest.startswith("seg-") and rest.endswith(".eng") and n not in live:
                    be.delete(n)       # orphan of a crashed flush or compaction
        seq = self._flushed_seq
        if be.exists(self.wal_name):
            data = be.read(self.wal_name)
            frames, cut = framing.read_frames(data)
            for off, batch in frames:
                if not isinstance(batch, list) or not batch or not all(isinstance(r, dict) for r in batch):
                    cut = off
                    break
                fresh = [r for r in batch if r.get("seq", 0) > self._flushed_seq]
                if not fresh:
                    continue           # already stored in a segment
                if [r.get("seq") for r in fresh] != list(range(seq + 1, seq + 1 + len(fresh))):
                    cut = off          # does not continue the sequence: treat as corrupt tail
                    break
                for r in fresh:
                    self._mem_insert((r["seq"], r["id"], r.get("scope"), r.get("key"), r.get("hlc"),
                                      framing.dumps(r)))
                seq = fresh[-1]["seq"]
            if cut < len(data):
                be.truncate(self.wal_name, cut)
            self._wal_phys = self._wal_written = self._wal_synced = cut
        self._next_seq = seq + 1
        self._visible = seq

    # ---- memtable ----
    def _mem_insert(self, e: Entry) -> None:
        i = len(self._mem)
        self._mem.append(e)
        self._mem_ids[e[1]] = i
        if e[3] is not None:
            self._mem_keys.setdefault((e[2], e[3]), []).append(i)

    def _mem_clear(self) -> None:
        self._mem = []
        self._mem_ids = {}
        self._mem_keys = {}

    # ---- durability bookkeeping (lock held) ----
    def _mark_synced(self, upto: int) -> None:
        if upto > self._wal_synced:
            self._wal_synced = upto
        while self._pending and self._pending[0][0] <= self._wal_synced:
            self._visible = self._pending.popleft()[1]
        released = 0
        while self._waiters and self._waiters[0][0] <= self._wal_synced:
            self._waiters.popleft()[1].release()
            released += 1
        if released:
            self._last_batch = released

    def _wake_all(self) -> None:
        while self._waiters:
            self._waiters.popleft()[1].release()

    def _check_writable(self) -> None:
        if self._closed:
            raise StorageError(f"shard {self.index} is closed")
        if self._failed is not None:
            raise StorageError(f"shard {self.index} failed to make writes durable: {self._failed!r}")

    def _ensure_flusher(self) -> None:
        if self._flusher is None:
            self._flusher = threading.Thread(target=self._flush_loop, name=f"engram-wal-{self.index}",
                                             daemon=True)
            self._flusher.start()

    def _flush_loop(self) -> None:
        """Group commit: one fsync covers every append made before it starts."""
        while True:
            with self._lock:
                while not self._closed and self._wal_synced >= self._wal_written:
                    self._work.wait()
                if self._wal_synced >= self._wal_written:
                    return
            if self.group_ms and not self._closed and self._last_batch > 1:
                # concurrent appenders exist (the last fsync covered several):
                # wait a moment so more of them join this one. A lone writer
                # is never delayed: there is nobody to wait for.
                time.sleep(self.group_ms / 1000.0)
            with self._lock:
                target = self._wal_written
            try:
                self.backend.sync(self.wal_name)
            except BaseException as e:          # noqa: BLE001 - must wake the waiters whatever happened
                with self._lock:
                    self._failed = e
                    self._wake_all()
                return
            with self._lock:
                self.counters["wal_syncs"] += 1
                self._mark_synced(target)

    # ---- writes ----
    def append(self, records: Sequence[dict]) -> list[dict]:
        """Append ``records`` atomically; returns the stored dicts (with
        ``seq`` and ``shard`` set, and ``committed_at`` set to the shard clock
        unless the caller already stamped one). Durable per the shard's mode
        when it returns. Equivalent to :meth:`append_nowait` followed by
        :meth:`wait_durable`."""
        out, ticket = self.append_nowait(records)
        self.wait_durable(ticket)
        return out

    def append_nowait(self, records: Sequence[dict]) -> tuple[list[dict], Optional["Ticket"]]:
        """Sequence and write ``records`` (one WAL frame) without waiting for
        the fsync. Returns the stored dicts and a ticket to pass to
        :meth:`wait_durable` (None when they are already durable: modes
        ``sync`` and ``none``). Readers of this shard do not see the records
        until they are durable, exactly as with :meth:`append`; only their
        seqs are fixed. This is what lets a caller that must sequence under
        its own lock (the engine's per-shard compare-and-set lock) release that
        lock before it waits, so concurrent writers share one fsync."""
        if not records:
            return [], None
        ticket: Optional[Ticket] = None
        with self._lock:
            self._check_writable()
            now = self.clock()
            seq = self._next_seq
            out: list[dict] = []
            entries: list[Entry] = []
            for r in records:
                if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]:
                    raise ValueError("each record must be a dict with a non-empty string 'id'")
                d = dict(r)
                d["seq"], d["shard"] = seq, self.index
                if not d.get("committed_at"):     # keep a time the engine stamped with its own clock
                    d["committed_at"] = now
                entries.append((seq, d["id"], d.get("scope"), d.get("key"), d.get("hlc"), framing.dumps(d)))
                out.append(d)
                seq += 1
            frame = framing.encode(b"[" + b",".join(e[5] for e in entries) + b"]")
            try:
                self.backend.append(self.wal_name, frame)
            except BaseException:
                # do not leave a half-written frame in front of later batches
                try:
                    self.backend.truncate(self.wal_name, self._wal_phys)
                except Exception:   # noqa: BLE001
                    pass
                raise
            self._wal_phys += len(frame)
            self._wal_written += len(frame)
            target = self._wal_written
            self._next_seq = seq
            for e in entries:
                self._mem_insert(e)
            last = seq - 1
            self.counters["appends"] += 1
            self.counters["records"] += len(entries)
            if self.durability == "sync":
                try:
                    self.backend.sync(self.wal_name)
                except BaseException as e:
                    self._failed = e
                    raise
                self.counters["wal_syncs"] += 1
                self._wal_synced = target
                self._visible = last
            elif self.durability == "none":
                self._visible = last
            else:
                self._pending.append((target, last))
                waiter = threading.Lock()
                waiter.acquire()
                self._waiters.append((target, waiter))
                ticket = Ticket(target, last, waiter)
                self._ensure_flusher()
                self._work.notify()
            if len(self._mem) >= self.flush_records:
                try:
                    self._flush_memtable()
                except Exception as e:   # noqa: BLE001
                    # the batch is already in the WAL, so the append itself
                    # stands; the flush is retried on the next append
                    self.counters["flush_errors"] += 1
                    self.last_flush_error = e
        return out, ticket

    def wait_durable(self, ticket: Optional["Ticket"]) -> None:
        """Block until the append that returned ``ticket`` is durable; raises
        :class:`StorageError` if the fsync failed or the shard closed first.
        ``None`` returns at once. Waiting twice on one ticket is allowed."""
        if ticket is None:
            return
        if not ticket.done:
            ticket.waiter.acquire()     # released once our bytes are durable (or on failure)
            ticket.waiter.release()     # let a second wait on the same ticket through
            ticket.done = True
        if self._wal_synced < ticket.target:
            raise StorageError(f"shard {self.index}: WAL fsync failed: {self._failed!r}")

    def _write_manifest(self, segments: list[Segment], flushed_seq: int) -> None:
        self._gen += 1
        man = {"format": 1, "shard": self.index, "gen": self._gen, "last_seq": flushed_seq,
               "segments": [{"name": s.name[len(self.prefix):], "first_seq": s.first_seq,
                             "last_seq": s.last_seq, "count": s.count} for s in segments]}
        self.backend.write_atomic(self.manifest_name, framing.dumps(man))

    def _flush_memtable(self) -> None:
        """Memtable -> new segment -> MANIFEST -> truncate WAL (lock held)."""
        if not self._mem:
            return
        entries = self._mem
        seg = Segment.write(self.backend, self.prefix + segment_name(entries[0][0], entries[-1][0]), entries)
        flushed = entries[-1][0]
        self._write_manifest(self.segments + [seg], flushed)
        self.segments.append(seg)
        self._flushed_seq = flushed
        self._mem_clear()
        self._mark_synced(self._wal_written)      # every WAL byte is now in a durable segment
        self.backend.truncate(self.wal_name, 0)
        self._wal_phys = 0
        self.counters["flushes"] += 1

    def flush(self) -> None:
        """Write the memtable out as a segment (so it is durable and, on
        object storage, visible to other readers) and empty the WAL."""
        with self._lock:
            self._check_writable()
            self._flush_memtable()

    def sync(self) -> None:
        """fsync the WAL now (useful with ``durability="none"``)."""
        with self._lock:
            self._check_writable()
            target = self._wal_written
            self.backend.sync(self.wal_name)
            self.counters["wal_syncs"] += 1
            self._mark_synced(target)

    # ---- pins ----
    def _pin(self, segs: Sequence[Segment]) -> None:
        for s in segs:
            self._pins[s.name] = self._pins.get(s.name, 0) + 1

    def _unpin(self, segs: Sequence[Segment]) -> None:
        with self._lock:
            for s in segs:
                n = self._pins.get(s.name, 0) - 1
                if n > 0:
                    self._pins[s.name] = n
                    continue
                self._pins.pop(s.name, None)
                if s.name in self._retired:
                    self._retired.discard(s.name)
                    self.backend.delete(s.name)

    # ---- reads ----
    def get(self, record_id: str) -> Optional[dict]:
        """The latest stored copy of ``record_id``, or None."""
        with self._lock:
            i = self._mem_ids.get(record_id)
            if i is not None and self._mem[i][0] <= self._visible:
                return json.loads(self._mem[i][5])
            h = Bloom.hashes(record_id)
            cands = [s for s in reversed(self.segments) if s.may_have_id(h)]
            if not cands:
                return None
            self._pin(cands)
        try:
            for s in cands:
                r = s.get(record_id)
                if r is not None:
                    return r
            return None
        finally:
            self._unpin(cands)

    def by_key(self, scope: str, key: str) -> list[dict]:
        """Every stored record with this (scope, key), in seq order."""
        with self._lock:
            mem = [self._mem[i][5] for i in self._mem_keys.get((scope, key), ())
                   if self._mem[i][0] <= self._visible]
            h = Bloom.hashes(key_token(scope, key))
            cands = [s for s in self.segments if s.may_have_key(h)]
            self._pin(cands)
        try:
            out: list[dict] = []
            for s in cands:
                out.extend(s.by_key(scope, key))
        finally:
            self._unpin(cands)
        out.extend(json.loads(b) for b in mem)
        out.sort(key=lambda r: r.get("seq", 0))
        return out

    def scan(self, since_seq: int = 0) -> Iterator[dict]:
        """Records with seq > ``since_seq`` in seq order, from a snapshot
        taken when iteration starts."""
        with self._lock:
            segs = [s for s in self.segments if s.last_seq > since_seq]
            mem = [e[5] for e in self._mem if since_seq < e[0] <= self._visible]
            self._pin(segs)
        try:
            for s in segs:
                yield from s.iter_records(since_seq)
            for b in mem:
                yield json.loads(b)
        finally:
            self._unpin(segs)

    def last_seq(self) -> int:
        with self._lock:
            return self._visible

    # ---- compaction ----
    def compact(self, drop: Optional[Callable[[dict], bool]] = None) -> dict:
        """Merge every segment into as few as possible (``compact_records``
        each), leaving out records for which ``drop(record)`` is true. The
        memtable is flushed first, so ``drop`` sees every record. Appends and
        reads continue while the new segments are written."""
        with self._compact_lock:
            with self._lock:
                self._check_writable()
                self._flush_memtable()
                inputs = list(self.segments)
                gen = self._gen + 1
                self._pin(inputs)
            stats = {"shard": self.index, "segments_in": len(inputs), "segments_out": len(inputs),
                     "records_in": 0, "records_out": 0, "dropped": 0,
                     "bytes_in": sum(s.size for s in inputs), "bytes_out": 0, "rewritten": False}
            outputs: list[Segment] = []
            try:
                batch: list[Entry] = []

                def emit():
                    outputs.append(Segment.write(self.backend, self.prefix + segment_name(
                        batch[0][0], batch[-1][0], gen), batch))

                for s in inputs:
                    for seq, payload in s.iter_raw():
                        stats["records_in"] += 1
                        rec = json.loads(payload)
                        if drop is not None and drop(rec):
                            stats["dropped"] += 1
                            continue
                        batch.append((seq, rec["id"], rec.get("scope"), rec.get("key"), rec.get("hlc"), payload))
                        if len(batch) >= self.compact_records:
                            emit()
                            batch = []
                if batch:
                    emit()
            except BaseException:
                for o in outputs:
                    self.backend.delete(o.name)
                self._unpin(inputs)
                raise
            least = -(-stats["records_in"] // self.compact_records)    # ceil: fewest segments possible
            if not inputs or (stats["dropped"] == 0 and len(inputs) <= least):
                for o in outputs:            # nothing to gain: keep the existing segments
                    self.backend.delete(o.name)
                self._unpin(inputs)
                stats["records_out"] = stats["records_in"]
                stats["bytes_out"] = stats["bytes_in"]
                return stats
            with self._lock:
                gone = {id(s) for s in inputs}
                live = sorted(outputs + [s for s in self.segments if id(s) not in gone], key=lambda s: s.first_seq)
                self._write_manifest(live, self._flushed_seq)
                self.segments = live
                self._retired.update(s.name for s in inputs)
                self.counters["compactions"] += 1
            self._unpin(inputs)              # deletes the replaced files unless a reader holds them
            stats.update(segments_out=len(outputs), records_out=sum(o.count for o in outputs),
                         bytes_out=sum(o.size for o in outputs), rewritten=True)
            return stats

    # ---- lifecycle ----
    def verify(self) -> int:
        """Check every segment's CRCs; returns the number of segment records."""
        with self._lock:
            segs = list(self.segments)
            self._pin(segs)
        try:
            return sum(s.verify() for s in segs)
        finally:
            self._unpin(segs)

    def stats(self) -> dict:
        with self._lock:
            return {"shard": self.index, "durability": self.durability, "last_seq": self._visible,
                    "next_seq": self._next_seq, "flushed_seq": self._flushed_seq, "memtable": len(self._mem),
                    "segments": len(self.segments), "segment_records": sum(s.count for s in self.segments),
                    "wal_bytes": self._wal_phys, "gen": self._gen, **self.counters}

    def close(self) -> None:
        """Flush the memtable to a segment and stop the group flusher."""
        with self._lock:
            if self._closed:
                return
            try:
                if self._failed is None:
                    self._flush_memtable()
            finally:
                self._closed = True
                self._wake_all()
                self._work.notify_all()
        if self._flusher is not None:
            self._flusher.join(timeout=5)
