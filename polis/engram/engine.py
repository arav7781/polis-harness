"""The Engram engine: the one write path into shared agent memory.

The log (a :class:`~polis.engram.model.LogStore`) is the source of truth.
Everything this module keeps in memory, the *catalog*, is a view rebuilt from
the log when the engine opens:

* per ``(scope, key)``: the chain of records in version order, the key's merge
  mode and (for LWW keys) the cached winner;
* per task: the highest fencing token accepted;
* the set of forgotten record ids (from tombstones);
* trust counts per record (from outcome and corroboration records);
* per-scope counters for ``stats()`` and ``scopes()``.

Write path (``remember``)::

    validate -> board fence_check (optional, may raise)
    -> lock the scope's shard (the *sequencing* lock)
       -> read the key's head -> CAS / merge-mode checks
       -> fence check (refuse a lower fence than one already accepted)
       -> build the content-addressed record, tick the HLC, sign it
       -> store.append_nowait: fix its seq and write the WAL frame
       -> fold it into the catalog as *in flight*
    -> unlock
    -> wait until the store says the record is durable (group commit)
    -> under the shard's *apply* lock, in seq order, for every in-flight
       record of the shard that is now durable: make it visible, apply its
       trust effects, update the index (consecutive unkeyed records in one
       batch) and publish it on the change feed

The sequencing lock is held only while a record is ordered against the
key's head, never across the fsync, so with ``durability="group"`` many
writers of one shard share one fsync (before, the lock was held across
``store.append``, which made every record pay a whole group window).

Visibility (read-your-writes): a record is never shown to a reader before
it is durable. In flight it is part of the *sequencing view* only: a later
writer's compare-and-set is checked against it (so CAS stays linearizable:
two writers can never both pass ``expected=n``), its version number is
taken, and a fence it carries is already enforced (a lower fence is
refused; refusing early is the safe direction). ``head``, ``value``,
``history``, ``scan``, ``search``, trust and the change feed see it once it
is durable and applied, and ``remember`` returns only then, so a writer
always reads its own write. If the fsync fails, the shard refuses every
later write and the record stays invisible.

One scope's records live in one shard (``blake2b(scope) % shards``), so a
CAS on a key only needs that shard's lock and unrelated scopes never wait for
each other.

Keyed writes have one of four merge modes, fixed by the key's first record:

* ``None``: compare-and-set. ``expected`` is the head version the writer saw
  (0 = the key must not exist yet). A mismatch raises
  :class:`~polis.engram.model.Conflict` carrying the head as it now stands.
  ``expected=None`` is a blind write and needs the ``mem:blind`` capability.
* ``"lww"``: last-writer-wins by hybrid logical clock; never conflicts.
* ``"counter"``: content is a numeric delta; ``value()`` is the sum.
* ``"set"``: content is ``{"add": [...], "remove": [...]}``; observed-remove
  semantics (the engine records which adds the writer saw, see
  :mod:`polis.engram.crdt`); ``value()`` is the sorted member list.

For every mode the chain still carries versions 1..n and ``replaces``, so
history and time travel work the same way.

Visibility: a record is *visible* unless it is a tombstone, has been
forgotten, or is working memory whose ``ttl`` has passed. ``head``, ``scan``,
``search`` and ``value`` only see visible records; ``get(id)`` always returns
what the log holds (use ``is_forgotten``).

Trust: each record has a trust in [0, 1] that starts at its ``confidence``.
Verified task outcomes (``record_outcome``) and agreement from independent
writers (``corroborate``, or automatically when a different writer writes the
same content to the same key) move it, as a Beta posterior::

    alpha = PRIOR * confidence       + passes + CORROBORATION * corroborations
    beta  = PRIOR * (1 - confidence) + fails
    trust = alpha / (alpha + beta)

Outcomes and explicit corroborations are themselves records (scope ``org``,
kind ``episodic``, entity ``engram:outcome`` / ``engram:corroboration``), so
trust survives a restart by being replayed from the log like everything else.
"""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import logging
import queue
import threading
import time
from collections import Counter, deque
from dataclasses import replace
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from ..identity import has_cap, verify_sig
from . import crdt
from .access import AccessPolicy
from .model import (KINDS, MERGES, HLC, Actor, Conflict, Denied, EngramError, Fenced, Hit, Index, Link,
                    LogStore, Query, Record, canonical, content_id, validate_scope)

log = logging.getLogger("polis.engram")

#: strength of the prior that ``confidence`` stands for, in "observations"
TRUST_PRIOR = 2.0
#: weight of one independent corroboration, relative to one passed outcome
CORROBORATION_WEIGHT = 0.5
#: entities that mark the engine's own trust records
OUTCOME_ENTITY = "engram:outcome"
CORROBORATION_ENTITY = "engram:corroboration"
#: default bound of a change-feed subscription's queue
SUBSCRIPTION_MAXSIZE = 10_000

_ENGINE_ARGS = ("access", "node", "fence_check", "clock", "index", "snapshots", "snapshot_every")
#: where the index snapshot lives in the store's backend
SNAPSHOT_NAME = "index/snapshot.idx"


def shard_for(scope: str, shards: int) -> int:
    """``blake2b(scope) % shards``: every record of a scope lands in one shard."""
    h = hashlib.blake2b(scope.encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") % shards


def verify_record(record: Record, pubkey: bytes) -> bool:
    """True if ``record`` is intact (its id is the hash of its content) and its
    signature was made by the key ``pubkey`` (raw Ed25519 public bytes)."""
    if not record.sig:
        return False
    if content_id(record.hashed()) != record.id:
        return False
    try:
        sig = bytes.fromhex(record.sig)
    except ValueError:
        return False
    return verify_sig(pubkey, sig, record.id.encode())


class _TrustView:
    """A read-only, lazy ``{record id: trust}`` mapping for the index: trust is
    computed only for the candidates the index asks about, so a search costs
    the same whether ten or a million records have outcomes (``trust_map()``
    computes every one)."""

    __slots__ = ("_engine",)

    def __init__(self, engine: "Engram"):
        self._engine = engine

    def __bool__(self) -> bool:
        return bool(self._engine._tstate)

    def __len__(self) -> int:
        return len(self._engine._tstate)

    def __contains__(self, record_id: object) -> bool:
        return record_id in self._engine._tstate

    def get(self, record_id: str, default: Any = None) -> Any:
        if record_id not in self._engine._tstate:
            return default
        return self._engine.trust(record_id)

    def __getitem__(self, record_id: str) -> float:
        if record_id not in self._engine._tstate:
            raise KeyError(record_id)
        return self._engine.trust(record_id)


# -- change feed -------------------------------------------------------------------

class Subscription:
    """A bounded, thread-safe queue of committed records.

    Writers never wait for a listener: when the queue is full the oldest
    record is dropped and ``dropped`` counts it. Read with ``get(timeout)``
    from a thread, or ``async for rec in sub`` from asyncio."""

    def __init__(self, engine: "Engram", prefix: str, maxsize: int = SUBSCRIPTION_MAXSIZE):
        self.prefix = prefix
        self.maxsize = max(1, maxsize)
        self.dropped = 0
        self.closed = False
        self._engine = engine
        self._q: deque[Record] = deque()
        self._cond = threading.Condition()

    def _offer(self, rec: Record) -> None:
        with self._cond:
            if self.closed:
                return
            if len(self._q) >= self.maxsize:
                self._q.popleft()
                self.dropped += 1
            self._q.append(rec)
            self._cond.notify()

    def get(self, timeout: Optional[float] = None) -> Record:
        """Next record; raises ``queue.Empty`` after ``timeout`` seconds or when closed."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._q or self.closed, timeout):
                raise queue.Empty
            if self._q:
                return self._q.popleft()
            raise queue.Empty

    def get_nowait(self) -> Record:
        with self._cond:
            if self._q:
                return self._q.popleft()
        raise queue.Empty

    def __len__(self) -> int:
        with self._cond:
            return len(self._q)

    async def __aiter__(self):
        """Async iteration; ends when the subscription is closed and drained."""
        while True:
            try:
                yield self.get_nowait()
            except queue.Empty:
                if self.closed:
                    return
                await asyncio.sleep(0.005)

    def close(self) -> None:
        self._engine._unsubscribe(self)
        with self._cond:
            self.closed = True
            self._cond.notify_all()


# -- the engine ----------------------------------------------------------------------

class _Pending:
    """A record that is sequenced (seq, WAL frame, sequencing view) but not yet
    visible: what ``_finish`` waits for and ``_drain_locked`` applies."""

    __slots__ = ("seq", "rec", "ticket", "old", "new", "corr", "applied")

    def __init__(self, seq: int, rec: Record, ticket: Any, old: Optional[Record], new: Optional[Record],
                 corr: Optional[str]):
        self.seq = seq
        self.rec = rec
        self.ticket = ticket
        self.old = old
        self.new = new
        self.corr = corr
        self.applied = False


class Engram:
    """Shared, durable memory for many agents. Implements ``EngramLike``."""

    def __init__(self, store: LogStore, index: Optional[Index] = None, access: Optional[AccessPolicy] = None,
                 node: str = "n0", fence_check: Optional[Callable[[Actor, str, int], Any]] = None,
                 clock: Callable[[], float] = time.time, snapshots: bool = True, snapshot_every: int = 50_000):
        self.store = store
        self.snapshots = bool(snapshots)
        self.snapshot_every = int(snapshot_every or 0)
        self._snap_lock = threading.Lock()
        self._snap_seqs: Optional[list[int]] = None
        self._snap_size = 0
        self._since_snap = 0
        self.snapshots_written = 0
        self.open_info: dict = {}
        self.index = index
        self.access = access if access is not None else AccessPolicy()
        self.node = node
        self.fence_check = fence_check
        self.clock = clock
        self.hlc = HLC(node, now=clock)
        self.system = Actor(agent_id=f"engram:{node}", caps=frozenset({"mem:*"}))
        self.shards = int(store.shards)
        self._locks = [threading.Lock() for _ in range(self.shards)]          # sequencing
        self._apply_locks = [threading.Lock() for _ in range(self.shards)]    # durable -> visible, index, feed
        self._inflight: list[deque] = [deque() for _ in range(self.shards)]   # _Pending, seq order
        self._hidden: dict[str, "_Pending"] = {}             # id -> in-flight record (not yet visible)
        self._indexed_seq = [0] * self.shards                 # last seq applied to catalog view + index

        # catalog (all rebuilt from the log)
        self._chains: dict[tuple[str, str], list[Record]] = {}
        self._key_scopes: dict[str, set[str]] = {}            # key -> scopes holding a chain for it
        self._key_of: dict[str, tuple[str, str]] = {}         # keyed record id -> (scope, key)
        self._modes: dict[tuple[str, str], Optional[str]] = {}
        self._lww: dict[tuple[str, str], Optional[Record]] = {}       # LWW winner, sequencing view
        self._lww_read: dict[tuple[str, str], Optional[Record]] = {}  # LWW winner, reader view
        self._forgotten: dict[str, str] = {}                  # target id -> tombstone id
        self._fences: dict[str, int] = {}
        self._fence_lock = threading.Lock()
        self._tstate: dict[str, list[float]] = {}            # id -> [passes, fails, corroborations]
        self._conf: dict[str, float] = {}                     # confidence cache for trust()
        self._trust_lock = threading.Lock()
        self._scopes: dict[str, list] = {}                    # scope -> [records, last_hlc]
        self._scope_shard: dict[str, int] = {}
        self._by_kind: Counter = Counter()
        self._writers: set[str] = set()
        self._nrec = 0
        self._meta_lock = threading.Lock()
        self._expiry: list[tuple[float, str, str, str]] = []  # heap of (expires_at, id, scope, kind)
        self._swept: list[tuple[str, str]] = []               # expired (scope, kind) awaiting compaction
        self._exp_lock = threading.Lock()
        self._subs: tuple[Subscription, ...] = ()
        self._subs_lock = threading.Lock()
        self.index_errors = 0
        self._closed = False

        self._rebuild()

    # -- construction ----------------------------------------------------------------
    @classmethod
    def open(cls, url_or_path: str = "mem://", shards: int = 16, durability: str = "group",
             **kw: Any) -> "Engram":
        """Open (or create) an Engram over a store URL or directory.

        ``"mem://"`` is in memory; a path is local disk; ``s3://...`` is object
        storage (see :mod:`polis.engram.storage`). Keyword arguments named
        like ``Engram.__init__``'s go to the engine, the rest to ``open_store``.
        Without ``index=`` :func:`polis.engram.core.default_index` picks one:
        the compiled index when ``polis_core`` is installed, else the Python
        one, which gives the same answers."""
        try:
            from .storage import open_store
        except ImportError as e:  # pragma: no cover - depends on the install
            raise EngramError("polis.engram.storage is missing; pass a LogStore to Engram(...) "
                              f"directly ({e})") from e
        engine_kw = {k: kw.pop(k) for k in list(kw) if k in _ENGINE_ARGS}
        if engine_kw.get("index") is None:
            try:
                from .core import default_index
            except ImportError as e:  # pragma: no cover
                raise EngramError("polis.engram.index is missing; pass index=... or use "
                                  f"Engram(store) without an index ({e})") from e
            engine_kw["index"] = default_index()
        store = open_store(url_or_path, shards=shards, durability=durability, **kw)
        return cls(store, **engine_kw)

    def _rebuild(self) -> None:
        """Replay the whole log into the catalog, then fill an empty index: from
        the index snapshot plus the log's tail when a valid snapshot exists,
        else by re-indexing every visible record."""
        max_hlc = None
        want_index = self.index is not None and len(self.index) == 0
        logs: list[list[Record]] = []
        t0 = time.perf_counter()
        for s in range(self.shards):
            recs: list[Record] = []
            with self._locks[s]:
                for d in self.store.scan(s):
                    rec = Record.from_dict(d)
                    self._apply(rec, rebuilding=True)
                    if max_hlc is None or rec.hlc > max_hlc:
                        max_hlc = rec.hlc
                    if want_index:
                        recs.append(rec)
            logs.append(recs)
        for s in range(self.shards):
            self._indexed_seq[s] = self.store.last_seq(s)
        if max_hlc is not None:
            try:
                self.hlc.observe(max_hlc)   # never issue a timestamp at or before one in the log
            except ValueError:
                pass
        t1 = time.perf_counter()
        info: dict = {"catalog_s": round(t1 - t0, 3), "records": sum(len(r) for r in logs), "index": "none"}
        if want_index and self._nrec:
            snap = self._load_snapshot(logs)
            if snap is not None:
                info.update(index="snapshot", **snap)
            else:
                info.update(index="reindex", reindexed=self._reindex_records(logs))
        info["index_s"] = round(time.perf_counter() - t1, 3)
        self.open_info = info

    # -- index snapshots ---------------------------------------------------------------
    def _snapshot_backend(self):
        be = getattr(self.store, "backend", None)
        idx = self.index
        if (not self.snapshots or be is None or idx is None or not hasattr(idx, "snapshot")
                or not hasattr(idx, "load_snapshot")):
            return None
        try:
            if idx.fingerprint() is None:
                return None
        except Exception:  # noqa: BLE001 - an index without a usable fingerprint just never snapshots
            return None
        return be

    def _load_snapshot(self, logs: list[list[Record]]) -> Optional[dict]:
        """Load the index snapshot and index the log records written after it.
        None (index untouched) if there is no snapshot or it cannot be used."""
        be = self._snapshot_backend()
        if be is None:
            return None
        try:
            if not be.exists(SNAPSHOT_NAME):
                return None
            data = be.read(SNAPSHOT_NAME)
        except Exception:  # noqa: BLE001 - a missing or unreadable snapshot means a full re-index
            log.warning("engram: index snapshot unreadable; re-indexing", exc_info=True)
            return None
        head = self.index.snapshot_meta(data)
        meta = (head or {}).get("meta") or {}
        seqs = meta.get("seqs")
        if (head is None or meta.get("shards") != self.shards or not isinstance(seqs, list)
                or len(seqs) != self.shards
                or any(int(seqs[s]) > self.store.last_seq(s) for s in range(self.shards))):
            log.warning("engram: index snapshot does not match this log; re-indexing")
            return None
        records = {r.id: r for recs in logs for r in recs}
        if self.index.load_snapshot(data, records) is None:
            log.warning("engram: index snapshot damaged or written with another index fingerprint; re-indexing")
            return None
        # the tail: records written after the snapshot, in seq order per shard
        now = self.clock()
        touched: set[tuple[str, str]] = set()
        run: list[Record] = []
        tail = 0
        for s, recs in enumerate(logs):
            after = int(seqs[s])
            for rec in recs:
                if rec.seq <= after:
                    continue
                tail += 1
                if rec.tombstone:
                    self._index_batch(run)
                    run = []
                    target = rec.parents[0] if rec.parents else None
                    if target:
                        self.index.remove(target)
                    tkey = rec.content.get("key") if isinstance(rec.content, dict) else None
                    if tkey is not None:
                        touched.add((rec.scope, tkey))
                    continue
                if not self._visible(rec, now):
                    continue
                if rec.key is None:
                    run.append(rec)
                else:
                    self._index_batch(run)
                    run = []
                    self.index.add(rec)
                    touched.add((rec.scope, rec.key))
        self._index_batch(run)
        for ck in touched:                  # the key's head in the log is the head in the index
            h = self._head_now(ck)
            if h is not None:
                self.index.add(h)
        pruned = 0
        prune = getattr(self.index, "prune", None)
        if callable(prune):
            pruned = prune(lambda r: r.ttl is not None and self._expired(r, now))
        self._snap_seqs = [int(x) for x in seqs]
        self._snap_size = len(self.index)
        return {"snapshot_records": int(head.get("n", 0)), "tail_records": tail, "pruned": pruned,
                "snapshot_bytes": len(data)}

    def checkpoint(self) -> Optional[dict]:
        """Write the index snapshot now (``index/snapshot.idx`` in the store's
        backend), so the next open loads it and replays only the log written
        after it. Applies durable in-flight records first; writers keep
        sequencing meanwhile. Returns what was written, ``{"unchanged": True}``
        if nothing was indexed since the last snapshot, or None when this
        engine cannot snapshot (no index, an embedder without a fingerprint,
        a store without a backend, or ``snapshots=False``)."""
        be = self._snapshot_backend()
        if be is None:
            return None
        with self._snap_lock:
            t0 = time.perf_counter()
            for lk in self._apply_locks:
                lk.acquire()
            try:
                for s in range(self.shards):
                    self._drain_locked(s)
                seqs = list(self._indexed_seq)
                if seqs == self._snap_seqs:
                    return {"unchanged": True}
                data = self.index.snapshot(meta={"shards": self.shards, "seqs": seqs, "node": self.node,
                                                 "written_at": self.clock()})
                size = len(self.index)
            finally:
                for lk in reversed(self._apply_locks):
                    lk.release()
            t1 = time.perf_counter()
            be.write_atomic(SNAPSHOT_NAME, data)
            self._snap_seqs = seqs
            self._snap_size = size
            self._since_snap = 0
            self.snapshots_written += 1
            return {"bytes": len(data), "records": size, "encode_s": round(t1 - t0, 3),
                    "write_s": round(time.perf_counter() - t1, 3)}

    def _maybe_checkpoint(self) -> None:
        """Geometric checkpointing: snapshot once the records indexed since the
        last snapshot reach ``max(snapshot_every, records in that snapshot)``.
        Snapshot cost is linear in the index, so this keeps it O(1) amortized
        per write and bounds a crash's re-index tail by about half the index."""
        if (not self.snapshot_every or self._since_snap < max(self.snapshot_every, self._snap_size)
                or getattr(getattr(self.store, "backend", None), "volatile", False)):
            return
        if self._snap_lock.locked():
            return
        try:
            self.checkpoint()
        except Exception:  # noqa: BLE001 - a snapshot is an optimisation; the log is the truth
            log.exception("engram: index snapshot failed")
            self._since_snap = 0

    def _reindex_records(self, logs: Iterable[Iterable[Record]]) -> int:
        """Feed every visible record to the index, in log order per shard
        (consecutive unkeyed records in batches)."""
        now = self.clock()
        n = 0
        run: list[Record] = []
        for recs in logs:
            for rec in recs:
                if not self._visible(rec, now):
                    continue
                n += 1
                if rec.key is None:
                    run.append(rec)
                    if len(run) >= 512:
                        self._index_batch(run)
                        run = []
                    continue
                self._index_batch(run)
                run = []
                self.index.add(rec)
                head = self._head_now((rec.scope, rec.key))
                if head is not None and head.id != rec.id:
                    self.index.supersede(rec.id, head)
        self._index_batch(run)
        return n

    def reindex(self) -> int:
        """Feed every visible record to the index (after the index was lost)."""
        if self.index is None:
            return 0
        return self._reindex_records((Record.from_dict(d) for d in self.store.scan(s)) for s in range(self.shards))

    # -- helpers -------------------------------------------------------------------------
    def shard_of(self, scope: str) -> int:
        s = self._scope_shard.get(scope)
        if s is None:
            s = shard_for(scope, self.shards)
            self._scope_shard[scope] = s
        return s

    def _expired(self, rec: Record, now: float) -> bool:
        return rec.ttl is not None and rec.committed_at + rec.ttl <= now

    def _visible(self, rec: Record, now: float) -> bool:
        """Reader view: durable and applied, not a tombstone, not forgotten by a
        durable tombstone, not expired."""
        if rec.tombstone or self._expired(rec, now):
            return False
        hidden = self._hidden
        if hidden and rec.id in hidden:
            return False
        tomb = self._forgotten.get(rec.id)
        return tomb is None or tomb in hidden

    def _live(self, rec: Record, now: float) -> bool:
        """Sequencing view (writers, under the shard lock): in-flight records
        count, and so do in-flight tombstones."""
        return not rec.tombstone and rec.id not in self._forgotten and not self._expired(rec, now)

    def _visible_chain(self, ck: tuple[str, str], as_of_hlc: Optional[str] = None) -> list[Record]:
        now = self.clock()
        return [r for r in list(self._chains.get(ck, ())) if self._visible(r, now)
                and (as_of_hlc is None or r.hlc <= as_of_hlc)]

    def _head_now(self, ck: tuple[str, str]) -> Optional[Record]:
        """The key's current head as readers see it (fast path, no time travel).
        Never writes a cache: readers hold no lock."""
        chain = self._chains.get(ck)
        if not chain:
            return None
        now = self.clock()
        if self._modes.get(ck) == "lww":
            c = self._lww_read.get(ck)
            if c is not None and self._visible(c, now):
                return c
            return crdt.lww_head(r for r in list(chain) if self._visible(r, now))
        for r in reversed(chain):
            if self._visible(r, now):
                return r
        return None

    def _seq_head(self, ck: tuple[str, str]) -> Optional[Record]:
        """The key's head in the sequencing view (in-flight writes included).
        The caller holds the key's shard lock, which also guards ``_lww``."""
        chain = self._chains.get(ck)
        if not chain:
            return None
        now = self.clock()
        if self._modes.get(ck) == "lww":
            c = self._lww.get(ck)
            if c is not None and self._live(c, now):
                return c
            c = crdt.lww_head(r for r in list(chain) if self._live(r, now))
            self._lww[ck] = c
            return c
        for r in reversed(chain):
            if self._live(r, now):
                return r
        return None

    # -- catalog update (live commits and rebuild share this) -----------------------------
    def _apply(self, rec: Record, rebuilding: bool = False
               ) -> tuple[Optional[Record], Optional[Record], Optional[str]]:
        """Fold one record into the sequencing view of the catalog (chains,
        merge modes, LWW winner, fences, forgotten ids, expiry). The caller
        holds the record's shard lock. Returns (old head, new head) of the
        record's key (or of the forgotten record's key, for tombstones) and
        the id of the head this record independently corroborates, if any.
        On rebuild the reader-visible effects (:meth:`_effects`) are applied
        at once; a live commit applies them when the record is durable."""
        if rec.task_id is not None and rec.fence is not None:
            with self._fence_lock:
                cur = self._fences.get(rec.task_id)
                if cur is None or rec.fence > cur:
                    self._fences[rec.task_id] = rec.fence
        if rec.ttl is not None and not rec.tombstone:
            exp = rec.committed_at + rec.ttl
            with self._exp_lock:
                if rebuilding and exp <= self.clock():
                    self._swept.append((rec.scope, rec.kind))
                else:
                    heapq.heappush(self._expiry, (exp, rec.id, rec.scope, rec.kind))

        old = new = None
        corr = None
        if rec.tombstone:
            target = rec.parents[0] if rec.parents else (rec.content or {}).get("forget")
            if target:
                tkey = rec.content.get("key") if isinstance(rec.content, dict) else None
                tgt = self._find_in_chain((rec.scope, tkey), target) if tkey is not None else None
                if tgt is not None:
                    ck = (tgt.scope, tgt.key)
                    old = self._seq_head(ck)
                    self._forgotten[target] = rec.id
                    self._lww.pop(ck, None)
                    new = self._seq_head(ck)
                else:
                    self._forgotten[target] = rec.id
        elif rec.key is not None:
            ck = (rec.scope, rec.key)
            old = self._seq_head(ck)
            self._modes.setdefault(ck, rec.merge)
            self._chains.setdefault(ck, []).append(rec)
            self._key_scopes.setdefault(rec.key, set()).add(rec.scope)
            self._key_of[rec.id] = ck
            if self._modes[ck] == "lww" and self._live(rec, self.clock()):
                self._lww[ck] = crdt.lww_merge(old, rec)
            new = self._seq_head(ck)
            # independent agreement: a different writer wrote what the head already said
            if (old is not None and rec.merge in (None, "lww") and old.writer != rec.writer
                    and canonical(old.content) == canonical(rec.content)):
                corr = old.id
        if rebuilding:
            self._effects(rec, corr)
        return old, new, corr

    def _effects(self, rec: Record, corr: Optional[str]) -> None:
        """What readers see change once ``rec`` is visible: counters, the
        reader-view LWW winner, trust (corroboration, outcome records)."""
        with self._meta_lock:
            self._nrec += 1
            st = self._scopes.setdefault(rec.scope, [0, ""])
            st[0] += 1
            if rec.hlc > st[1]:
                st[1] = rec.hlc
            self._by_kind[rec.kind] += 1
            self._writers.add(rec.writer)
        ck = None
        if rec.tombstone:
            tkey = rec.content.get("key") if isinstance(rec.content, dict) else None
            if tkey is not None:
                ck = (rec.scope, tkey)
        elif rec.key is not None:
            ck = (rec.scope, rec.key)
        if ck is not None and self._modes.get(ck) == "lww":
            now = self.clock()
            cur = self._lww_read.get(ck)
            if (not rec.tombstone and cur is not None and self._visible(cur, now)
                    and self._visible(rec, now)):
                self._lww_read[ck] = crdt.lww_merge(cur, rec)
            else:
                self._lww_read[ck] = crdt.lww_head(r for r in list(self._chains.get(ck, ()))
                                                   if self._visible(r, now))
        if corr is not None:
            with self._trust_lock:
                self._tstate.setdefault(corr, [0.0, 0.0, 0.0])[2] += 1
                self._tstate.setdefault(rec.id, [0.0, 0.0, 0.0])[2] += 1
        # the engine's own trust records
        if OUTCOME_ENTITY in rec.entities and isinstance(rec.content, dict):
            passed = rec.content.get("outcome") == "pass"
            with self._trust_lock:
                for rid in rec.content.get("records") or ():
                    self._tstate.setdefault(rid, [0.0, 0.0, 0.0])[0 if passed else 1] += 1
        elif CORROBORATION_ENTITY in rec.entities and isinstance(rec.content, dict):
            with self._trust_lock:
                for rid in rec.content.get("corroborate") or ():
                    self._tstate.setdefault(rid, [0.0, 0.0, 0.0])[2] += 1

    def _find_in_chain(self, ck: tuple[str, str], record_id: str) -> Optional[Record]:
        """A keyed record by id, from the key's chain in the catalog."""
        for r in reversed(self._chains.get(ck, ())):
            if r.id == record_id:
                return r
        return None

    def _index_commit(self, rec: Record, old: Optional[Record], new: Optional[Record]) -> None:
        """Mirror one commit into the index. The record is already durable, so an
        index failure is logged and counted, never raised to the writer."""
        if self.index is None:
            return
        try:
            if rec.tombstone:
                target = rec.parents[0] if rec.parents else None
                if target:
                    self.index.remove(target)
                    if old is not None and old.id == target and new is not None:
                        self.index.add(new)     # an older version is the head again
                return
            self.index.add(rec)
            if rec.key is not None:
                if new is not None and new.id == rec.id:
                    if old is not None and old.id != rec.id:
                        self.index.supersede(old.id, rec)
                elif new is not None:
                    self.index.supersede(rec.id, new)   # lww: arrived late, lost straight away
        except Exception:  # noqa: BLE001 - see docstring
            self.index_errors += 1
            log.exception("engram index update failed for %s", rec.id)

    def _index_batch(self, recs: list[Record]) -> None:
        """Index consecutive unkeyed records in one call (one lock, one embed batch)."""
        if self.index is None or not recs:
            return
        add_many = getattr(self.index, "add_many", None)
        if add_many is None or len(recs) == 1:
            for r in recs:
                self._index_commit(r, None, None)
            return
        try:
            add_many(recs)
        except Exception:  # noqa: BLE001 - durable already; see _index_commit
            self.index_errors += 1
            log.exception("engram index batch update failed (%d records)", len(recs))

    def _publish(self, rec: Record) -> None:
        for sub in self._subs:
            if rec.scope.startswith(sub.prefix):
                sub._offer(rec)

    def _sequence(self, shard: int, rec: Record) -> "_Pending":
        """Under the shard's sequencing lock: give the record its seq and WAL
        frame (no fsync wait) and fold it into the sequencing view as in flight."""
        d = rec.to_dict()
        d["committed_at"] = self.clock()
        nowait = getattr(self.store, "append_nowait", None)
        if nowait is not None:
            stored_list, ticket = nowait(shard, [d])
        else:                                   # a LogStore without tickets: durable on return
            stored_list, ticket = self.store.append(shard, [d]), None
        out = Record.from_dict(stored_list[0])
        if not out.committed_at:
            out = replace(out, committed_at=d["committed_at"])
        old, new, corr = self._apply(out)
        p = _Pending(out.seq, out, ticket, old, new, corr)
        self._hidden[out.id] = p
        self._inflight[shard].append(p)
        return p

    def _finish(self, shard: int, p: "_Pending") -> Record:
        """Outside the sequencing lock: wait until ``p`` is durable, then apply
        every durable in-flight record of the shard, in seq order."""
        if p.ticket is not None:
            self.store.wait_durable(shard, p.ticket)     # raises on an fsync failure: p stays hidden
        if not p.applied:
            with self._apply_locks[shard]:
                self._drain_locked(shard)
        if self.snapshot_every and self._since_snap >= self.snapshot_every:
            self._maybe_checkpoint()
        return p.rec

    def _drain_locked(self, shard: int) -> int:
        """Apply the shard's durable in-flight records in seq order (the caller
        holds the shard's apply lock): visible, trust effects, index, feed."""
        q = self._inflight[shard]
        if not q:
            return 0
        durable = self.store.last_seq(shard)
        batch: list[_Pending] = []
        while q and q[0].seq <= durable:
            batch.append(q.popleft())
        if not batch:
            return 0
        now = self.clock()
        run: list[Record] = []
        for p in batch:
            rec = p.rec
            self._hidden.pop(rec.id, None)
            self._effects(rec, p.corr)
            if self.index is not None:
                if rec.key is None and not rec.tombstone:
                    if not self._expired(rec, now):
                        run.append(rec)
                else:
                    self._index_batch(run)
                    run = []
                    self._index_commit(rec, p.old, p.new)
        self._index_batch(run)
        self._indexed_seq[shard] = batch[-1].seq
        self._since_snap += len(batch)
        for p in batch:
            self._publish(p.rec)
        for p in batch:
            p.applied = True
        return len(batch)

    def _settle(self) -> None:
        """Wait for every in-flight record to be durable and applied. The caller
        holds every apply lock (and every sequencing lock, so none is added)."""
        for s in range(self.shards):
            q = self._inflight[s]
            if q and q[-1].ticket is not None:
                try:
                    self.store.wait_durable(s, q[-1].ticket)
                except Exception:  # noqa: BLE001 - a failed shard keeps its in-flight records hidden
                    pass
            self._drain_locked(s)

    # -- writes ---------------------------------------------------------------------------
    def remember(self, actor: Actor, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                 expected: Optional[int] = None, merge: Optional[str] = None,
                 parents: Iterable[str] = (), links: Iterable[Link] = (), entities: Iterable[str] = (),
                 importance: float = 0.5, confidence: float = 1.0, source: Any = None,
                 task_id: Optional[str] = None, fence: Optional[int] = None, ttl: Optional[float] = None,
                 valid_from: Optional[float] = None, valid_to: Optional[float] = None) -> Record:
        """Commit one memory and return it as stored (see the module docstring)."""
        self._check_open()
        validate_scope(scope)
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r} must be one of {KINDS}")
        if merge not in MERGES:
            raise ValueError(f"merge {merge!r} must be one of {MERGES}")
        if key is not None and (not isinstance(key, str) or not key):
            raise ValueError("key must be a non-empty string")
        if key is None and merge is not None:
            raise ValueError("merge modes apply to keyed records only; pass key=")
        if expected is not None and (key is None or merge is not None):
            raise ValueError("expected= is for compare-and-set keys (keyed, merge=None) only")
        for name, v in (("importance", importance), ("confidence", confidence)):
            if not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if ttl is not None and ttl < 0:
            raise ValueError("ttl must be >= 0 seconds")
        if merge == "counter" and not crdt.is_number(content):
            raise ValueError("a counter write's content must be a number (the delta)")
        if merge == "set":
            if not isinstance(content, dict) or set(content) - {"add", "remove", "observed"}:
                raise ValueError('a set write\'s content must be {"add": [...], "remove": [...]}')
        if key is not None and merge is None and expected is None and not has_cap(actor.caps, "mem:blind"):
            raise ValueError(f"{scope}/{key} is a compare-and-set key: pass expected=<head version you "
                             "read> (0 if new), or hold the mem:blind capability for a blind write")
        if fence is not None and task_id is None:
            raise ValueError("fence= needs task_id=")
        self.access.check_write(actor, scope)
        if fence is not None and self.fence_check is not None:
            self.fence_check(actor, task_id, fence)        # the board's lease check; may raise

        shard = self.shard_of(scope)
        while True:
            wait_for = None
            with self._locks[shard]:
                version, replaces = 0, None
                head = None
                if key is not None:
                    ck = (scope, key)
                    if ck in self._modes and self._modes[ck] != merge:
                        raise ValueError(f"{scope}/{key} has merge mode {self._modes[ck]!r}; "
                                         f"a write with merge={merge!r} is not allowed")
                    head = self._seq_head(ck)
                    if merge is None and expected is not None:
                        cur = head.version if head is not None else 0
                        if cur != expected:
                            wait_for = self._hidden.get(head.id) if head is not None else None
                            if wait_for is None:
                                raise Conflict(scope, key, expected, head)
                if wait_for is None:
                    if key is not None:
                        if merge == "set":
                            content = self._set_content(ck, content)
                        chain = self._chains.get(ck)
                        version = (chain[-1].version if chain else 0) + 1
                        replaces = head.id if head is not None else None
                    if fence is not None:
                        with self._fence_lock:
                            cur = self._fences.get(task_id)
                            if cur is not None and fence < cur:
                                raise Fenced(f"task {task_id}: fence {fence} is below accepted fence {cur}")
                            self._fences[task_id] = fence if cur is None else max(cur, fence)
                    rec = Record.build(
                        scope=scope, kind=kind, content=content, writer=actor.agent_id, hlc=self.hlc.tick(),
                        key=key, parents=tuple(parents), links=tuple(links), entities=tuple(entities),
                        epoch=actor.epoch, task_id=task_id, fence=fence, source=source, merge=merge,
                        importance=float(importance), confidence=float(confidence),
                        valid_from=valid_from, valid_to=valid_to, ttl=ttl)
                    sig = actor.sign(rec.id.encode()).hex() if actor.sign else None
                    rec = replace(rec, shard=shard, version=version, replaces=replaces, sig=sig)
                    p = self._sequence(shard, rec)
            if wait_for is not None:
                # the head we conflict with is still in flight: let it become
                # durable and visible, then re-check, so a Conflict always
                # carries a head the caller can read
                self._finish(shard, wait_for)
                continue
            return self._finish(shard, p)

    def _set_content(self, ck: tuple[str, str], content: dict) -> dict:
        """Normalise a set write; record the adds the writer observed for its removes."""
        adds = list(content.get("add") or ())
        removes = list(content.get("remove") or ())
        if "observed" in content:
            observed = sorted(set(content.get("observed") or ()))
        else:
            observed = crdt.orset_observed(self._visible_chain(ck), removes) if removes else []
        return {"add": adds, "remove": removes, "observed": observed}

    def ingest(self, record: Record | dict) -> Optional[Record]:
        """Accept a record built elsewhere (another node, a replica), keeping its
        id and hlc. Idempotent. CRDT keys and unkeyed records only: a
        compare-and-set key needs one authority, its home node. Returns the
        stored record, or None if the id was forgotten (never resurrected)."""
        self._check_open()
        rec = Record.from_dict(record) if isinstance(record, dict) else record
        if content_id(rec.hashed()) != rec.id:
            raise ValueError(f"record {rec.id} does not match its content hash")
        if rec.id in self._forgotten:
            return None
        if rec.key is not None and rec.merge is None:
            raise ValueError("compare-and-set records cannot be ingested; write them on their home node")
        validate_scope(rec.scope)
        shard = self.shard_of(rec.scope)
        with self._locks[shard]:
            inflight = self._hidden.get(rec.id)
            if inflight is None:
                existing = self.store.get(shard, rec.id)
                if existing is not None:
                    return Record.from_dict(existing)
                version, replaces = 0, None
                if rec.key is not None:
                    ck = (rec.scope, rec.key)
                    if ck in self._modes and self._modes[ck] != rec.merge:
                        raise ValueError(f"{rec.scope}/{rec.key} has merge mode {self._modes[ck]!r}")
                    chain = self._chains.get(ck)
                    version = (chain[-1].version if chain else 0) + 1
                    head = self._seq_head(ck)
                    replaces = head.id if head is not None else None
                self.hlc.observe(rec.hlc)
                rec = replace(rec, seq=0, shard=shard, version=version, replaces=replaces)
                p = self._sequence(shard, rec)
        if inflight is not None:            # the same record is being ingested right now
            return self._finish(shard, inflight)
        return self._finish(shard, p)

    def forget(self, actor: Actor, record_id: str, reason: str = "") -> Record:
        """Hide a record for good by appending a tombstone for it. The original
        stays readable through ``get`` (audit); ``is_forgotten`` says so."""
        self._check_open()
        target = self.get(record_id)
        if target is None:
            raise KeyError(record_id)
        if target.tombstone:
            raise ValueError("a tombstone cannot be forgotten")
        self.access.check_write(actor, target.scope)
        shard = self.shard_of(target.scope)
        with self._locks[shard]:
            tomb_id = self._forgotten.get(record_id)
            inflight = self._hidden.get(tomb_id) if tomb_id is not None else None
            if inflight is None:
                if tomb_id is not None:
                    t = self.get(tomb_id)
                    if t is not None:
                        return t
                tomb = Record.build(
                    scope=target.scope, kind=target.kind,
                    content={"forget": record_id, "key": target.key, "reason": reason},
                    writer=actor.agent_id, hlc=self.hlc.tick(), parents=(record_id,), epoch=actor.epoch,
                    tombstone=True)
                sig = actor.sign(tomb.id.encode()).hex() if actor.sign else None
                tomb = replace(tomb, shard=shard, sig=sig)
                p = self._sequence(shard, tomb)
        if inflight is not None:            # another forget of the same record is in flight
            return self._finish(shard, inflight)
        return self._finish(shard, p)

    def _commit_system(self, content: dict, entity: str) -> Record:
        return self.remember(self.system, "org", "episodic", content, entities=(entity,), importance=0.1)

    # -- trust -----------------------------------------------------------------------------
    def record_outcome(self, record_ids: Iterable[str], passed: bool, task_id: Optional[str] = None) -> None:
        """A verifier judged a task that relied on ``record_ids``: move their trust."""
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return
        self._commit_system({"outcome": "pass" if passed else "fail", "records": ids, "task_id": task_id},
                            OUTCOME_ENTITY)

    def corroborate(self, record_id: str, by: Optional[str] = None) -> None:
        """An independent writer agrees with ``record_id``. (Same content written
        to the same key by a different writer is detected automatically.)"""
        self._commit_system({"corroborate": [record_id], "by": by}, CORROBORATION_ENTITY)

    def _confidence(self, record_id: str) -> Optional[float]:
        c = self._conf.get(record_id)
        if c is None:
            rec = self.get(record_id)
            if rec is None:
                return None
            c = self._conf[record_id] = rec.confidence
        return c

    def trust(self, record_id: str) -> float:
        """Current trust of a record in [0, 1]; 0.0 for an unknown id."""
        conf = self._confidence(record_id)
        if conf is None:
            return 0.0
        with self._trust_lock:
            st = self._tstate.get(record_id)
            if not st:
                return conf
            passes, fails, corr = st
        a = TRUST_PRIOR * conf + passes + CORROBORATION_WEIGHT * corr
        b = TRUST_PRIOR * (1.0 - conf) + fails
        return a / (a + b) if a + b > 0 else conf

    def evidence(self, record_id: str) -> tuple[float, float, float]:
        """(passes, fails, corroborations) recorded for a record: the verifier
        outcomes of tasks that wrote or relied on it, and independent writers
        that agreed with it."""
        with self._trust_lock:
            st = self._tstate.get(record_id)
            return (st[0], st[1], st[2]) if st else (0.0, 0.0, 0.0)

    def refuted(self, record_id: str) -> bool:
        """True when the verifier's evidence against a record outweighs the
        evidence for it: more failed than passed verdicts on the tasks that
        wrote or relied on it, counting each independent agreement as
        ``CORROBORATION_WEIGHT`` of a pass (the trust model's own weights).
        A refuted claim is something the memory *knows* is wrong, not merely
        unverified."""
        passes, fails, corr = self.evidence(record_id)
        return fails > 0 and fails > passes + CORROBORATION_WEIGHT * corr

    def key_of(self, record_id: str) -> Optional[tuple[str, str]]:
        """(scope, key) of a keyed record, or None (unkeyed or unknown)."""
        return self._key_of.get(record_id)

    def current(self, record_id: str) -> bool:
        """True when the record is visible and, if keyed, is its key's current
        head: what a reader may show as the present value. A superseded or
        forgotten version is not current."""
        if record_id in self._forgotten and self._forgotten[record_id] not in self._hidden:
            return False
        ck = self._key_of.get(record_id)
        if ck is None:
            return record_id not in self._hidden
        h = self._head_now(ck)
        return h is not None and h.id == record_id

    def claims(self, key: str) -> list[Record]:
        """The current head of ``key`` in every scope that holds it (the
        competing claims about one subject, one per scope), oldest scope
        first. Counters and sets are left out (their versions merge)."""
        out = []
        for sc in sorted(self._key_scopes.get(key, ())):
            ck = (sc, key)
            if self._modes.get(ck) in ("counter", "set"):
                continue
            h = self._head_now(ck)
            if h is not None:
                out.append(h)
        return out

    def trust_map(self) -> dict[str, float]:
        """Trust of every record whose trust has moved (others: their confidence)."""
        with self._trust_lock:
            ids = list(self._tstate)
        return {rid: self.trust(rid) for rid in ids}

    # -- fencing ---------------------------------------------------------------------------
    def fence_of(self, task_id: str) -> Optional[int]:
        """Highest fence accepted for a task, or None."""
        with self._fence_lock:
            return self._fences.get(task_id)

    # -- reads -----------------------------------------------------------------------------
    def get(self, record_id: str) -> Optional[Record]:
        """The record as the log holds it (forgotten ones too), or None."""
        for s in range(self.shards):
            d = self.store.get(s, record_id)
            if d is not None:
                return Record.from_dict(d)
        return None

    def is_forgotten(self, record_id: str) -> bool:
        return record_id in self._forgotten

    def head(self, scope: str, key: str, as_of_hlc: Optional[str] = None) -> Optional[Record]:
        """The key's current visible head, or its head as of an HLC timestamp."""
        ck = (scope, key)
        if as_of_hlc is None:
            return self._head_now(ck)
        vis = self._visible_chain(ck, as_of_hlc)
        if not vis:
            return None
        return crdt.lww_head(vis) if self._modes.get(ck) == "lww" else vis[-1]

    def history(self, scope: str, key: str) -> list[Record]:
        """Every version of the key, oldest first (forgotten ones left out)."""
        hidden = self._hidden

        def shown(r: Record) -> bool:
            if r.id in hidden:
                return False
            t = self._forgotten.get(r.id)
            return t is None or t in hidden

        return [r for r in list(self._chains.get((scope, key), ())) if shown(r)]

    def merge_mode(self, scope: str, key: str) -> Optional[str]:
        return self._modes.get((scope, key))

    def value(self, scope: str, key: str, as_of_hlc: Optional[str] = None) -> Any:
        """The key's merged value: the sum for counters, the member list for
        sets, the head's content otherwise. None for an unknown key."""
        ck = (scope, key)
        if ck not in self._chains:
            return None
        mode = self._modes.get(ck)
        if mode == "counter":
            return crdt.counter_value(self._visible_chain(ck, as_of_hlc))
        if mode == "set":
            return crdt.orset_value(self._visible_chain(ck, as_of_hlc))
        h = self.head(scope, key, as_of_hlc)
        return h.content if h is not None else None

    def _shards_for(self, scope_prefix: str) -> list[int]:
        if not scope_prefix:
            return list(range(self.shards))
        with self._meta_lock:
            scopes = [s for s in self._scopes if s.startswith(scope_prefix)]
        return sorted({self.shard_of(s) for s in scopes})

    def _raw(self, scope_prefix: str) -> Iterator[Record]:
        for s in self._shards_for(scope_prefix):
            for d in self.store.scan(s):
                if d["scope"].startswith(scope_prefix):
                    yield Record.from_dict(d)

    def scan(self, scope_prefix: str = "", kinds: Optional[Sequence[str]] = None,
             since_hlc: Optional[str] = None, as_of_hlc: Optional[str] = None,
             include_superseded: bool = False) -> Iterator[Record]:
        """Visible records under a scope prefix, in HLC order. Keyed records
        that are not their key's head (as of ``as_of_hlc``) are left out unless
        ``include_superseded``."""
        now = self.clock()
        kinds = set(kinds) if kinds else None
        heads: dict[tuple[str, str], Optional[str]] = {}
        out: list[Record] = []
        for r in self._raw(scope_prefix):
            if not self._visible(r, now):
                continue
            if kinds is not None and r.kind not in kinds:
                continue
            if since_hlc is not None and r.hlc <= since_hlc:
                continue
            if as_of_hlc is not None and r.hlc > as_of_hlc:
                continue
            if r.key is not None and not include_superseded:
                ck = (r.scope, r.key)
                if ck not in heads:
                    h = self.head(r.scope, r.key, as_of_hlc)
                    heads[ck] = h.id if h is not None else None
                if heads[ck] != r.id:
                    continue
            out.append(r)
        out.sort(key=lambda r: (r.hlc, r.id))
        return iter(out)

    def sweep(self) -> int:
        """Take expired working memory out of the index. Cheap when nothing expired."""
        now = self.clock()
        gone: list[tuple[float, str, str, str]] = []
        with self._exp_lock:
            while self._expiry and self._expiry[0][0] <= now:
                gone.append(heapq.heappop(self._expiry))
            self._swept.extend((sc, k) for _, _, sc, k in gone)
        if self.index is not None:
            for _, rid, _, _ in gone:
                try:
                    self.index.remove(rid)
                except Exception:  # noqa: BLE001
                    self.index_errors += 1
                    log.exception("engram index remove failed for %s", rid)
        return len(gone)

    def search(self, actor: Actor, q: Query) -> list[Hit]:
        """Records matching ``q`` that ``actor`` may read, best first."""
        self.sweep()
        policy_open = getattr(self.access, "open", False)
        q2 = replace(q)
        allowed: Optional[set] = None
        if q.scopes is not None:
            if not q.scopes:
                return []
            readable = getattr(self.access, "readable", None)
            scopes = readable(actor, q.scopes) if callable(readable) else \
                [s for s in q.scopes if self.access.can_read(actor, s)]
            if not scopes:
                raise Denied(f"{actor.agent_id} may not read any of {list(q.scopes)}")
            q2.scopes = scopes
            allowed = set(scopes)
        if not policy_open:
            q2.k = q.k * 4 + 8          # over-fetch: some hits may be filtered out below
        if self.index is not None:
            hits = self.index.search(q2, trust=_TrustView(self))
        else:
            hits = self._naive_search(q2)
        now = self.clock()
        out: list[Hit] = []
        for h in hits:
            r = h.record
            if not self._visible(r, now):
                continue
            if not policy_open and (r.scope not in allowed if allowed is not None
                                    else not self.access.can_read(actor, r.scope)):
                continue
            out.append(h)
            if len(out) >= q.k:
                break
        return out

    def _naive_search(self, q: Query) -> list[Hit]:
        """Word-overlap search over a scan; used when the engine has no index."""
        words = {w for w in q.text.lower().split() if w}
        scopes = set(q.scopes) if q.scopes is not None else None
        hits = []
        for r in self.scan("", kinds=q.kinds, since_hlc=q.since_hlc, as_of_hlc=q.as_of_hlc,
                           include_superseded=q.include_superseded):
            if scopes is not None and r.scope not in scopes:
                continue
            if q.entities and not set(q.entities) & set(r.entities):
                continue
            if q.key_prefix is not None and not (r.key or "").startswith(q.key_prefix):
                continue
            rw = set(r.text().lower().split())
            lex = len(words & rw) / len(words) if words else 1.0
            if words and lex == 0:
                continue
            t = self.trust(r.id)
            hits.append(Hit(r, lex * (0.5 + 0.5 * t), {"lexical": lex, "trust": t}))
        hits.sort(key=lambda h: (-h.score, h.record.hlc))
        return hits[: q.k]

    # -- change feed ---------------------------------------------------------------------
    def subscribe(self, scope_prefix: str = "", since_hlc: Optional[str] = None,
                  maxsize: int = SUBSCRIPTION_MAXSIZE) -> Subscription:
        """Every record committed from now on (and, with ``since_hlc``, those
        already in the log after that timestamp) whose scope starts with
        ``scope_prefix``. Tombstones are delivered too."""
        sub = Subscription(self, scope_prefix, maxsize)
        if since_hlc is None:
            self._register(sub)
            return sub
        # hold every apply and sequencing lock, and let in-flight records land,
        # so no commit slips between the replay and going live (or arrives twice)
        for lk in self._apply_locks:
            lk.acquire()
        for lk in self._locks:
            lk.acquire()
        try:
            self._settle()
            for r in sorted((r for r in self._raw(scope_prefix) if r.hlc > since_hlc),
                            key=lambda r: (r.hlc, r.id)):
                sub._offer(r)
            self._register(sub)
        finally:
            for lk in reversed(self._locks):
                lk.release()
            for lk in reversed(self._apply_locks):
                lk.release()
        return sub

    def _register(self, sub: Subscription) -> None:
        with self._subs_lock:
            self._subs = self._subs + (sub,)

    def _unsubscribe(self, sub: Subscription) -> None:
        with self._subs_lock:
            self._subs = tuple(s for s in self._subs if s is not sub)

    # -- maintenance -----------------------------------------------------------------------
    def compact(self) -> dict:
        """Compact every shard: drop expired working memory (never tombstones,
        so a forgotten id cannot come back), and prune it from the catalog."""
        self.sweep()
        now = self.clock()
        dropped: list[tuple[str, str]] = []

        # A fenced record is kept even when it has expired: it may carry the
        # task's highest accepted fence, which the catalog rebuilds from the
        # log on open, so dropping it would let a stale fence through again.
        def drop(d: dict) -> bool:
            ttl = d.get("ttl")
            if (d.get("tombstone") or ttl is None or d.get("fence") is not None
                    or (d.get("committed_at") or 0) + ttl > now):
                return False
            dropped.append((d.get("scope"), d.get("kind")))
            return True

        per_shard = {}
        for s in range(self.shards):
            with self._locks[s]:
                per_shard[s] = self.store.compact(s, drop=drop)
                for ck in [ck for ck in list(self._chains) if self.shard_of(ck[0]) == s]:
                    chain = self._chains[ck]
                    keep = [r for r in chain if r.fence is not None or not self._expired(r, now)]
                    if len(keep) != len(chain):
                        self._chains[ck] = keep
                        self._lww.pop(ck, None)
                        if ck in self._lww_read:
                            self._lww_read[ck] = crdt.lww_head(r for r in keep if self._visible(r, now))
        with self._exp_lock:
            self._swept = []
        with self._meta_lock:
            for sc, kind in dropped:      # exactly what left the log
                self._nrec -= 1
                self._by_kind[kind] -= 1
                if sc in self._scopes:
                    self._scopes[sc][0] -= 1
        out = {"dropped_expired": len(dropped), "shards": per_shard}
        if not getattr(getattr(self.store, "backend", None), "volatile", False):
            try:
                out["snapshot"] = self.checkpoint()
            except Exception:  # noqa: BLE001 - see close()
                log.exception("engram: index snapshot after compaction failed")
        return out

    def stats(self) -> dict:
        with self._meta_lock:
            out = {"records": self._nrec, "shards": self.shards, "scopes": len(self._scopes),
                   "by_kind": {k: v for k, v in self._by_kind.items() if v}, "writers": len(self._writers)}
        nbytes = 0
        st = getattr(self.store, "stats", None)
        if callable(st):
            try:
                nbytes = int((st() or {}).get("bytes", 0))
            except Exception:  # noqa: BLE001 - stats are best effort
                nbytes = 0
        out["bytes"] = nbytes
        out["index_errors"] = self.index_errors
        return out

    def scopes(self) -> list[dict]:
        with self._meta_lock:
            return [{"scope": s, "records": v[0], "last_hlc": v[1] or None}
                    for s, v in sorted(self._scopes.items())]

    def verify(self, record: Record, pubkey: bytes) -> bool:
        """See :func:`verify_record`."""
        return verify_record(record, pubkey)

    def _check_open(self) -> None:
        if self._closed:
            raise EngramError("engram is closed")

    def _all_locks(self):
        """Context manager: every apply lock, then every sequencing lock."""
        engine = self

        class _All:
            def __enter__(self_inner):
                for lk in engine._apply_locks:
                    lk.acquire()
                for lk in engine._locks:
                    lk.acquire()

            def __exit__(self_inner, *exc):
                for lk in reversed(engine._locks):
                    lk.release()
                for lk in reversed(engine._apply_locks):
                    lk.release()
        return _All()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._all_locks():
            self._settle()
        if not getattr(getattr(self.store, "backend", None), "volatile", False):
            try:
                self.checkpoint()
            except Exception:  # noqa: BLE001 - the log is the truth; the next open re-indexes
                log.exception("engram: index snapshot at close failed")
        for sub in list(self._subs):
            sub.close()
        close_index = getattr(self.index, "close", None)
        if callable(close_index):
            close_index()
        self.store.close()

    def __enter__(self) -> "Engram":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
