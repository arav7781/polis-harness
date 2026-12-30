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
    -> lock the scope's shard
       -> read the key's head -> CAS / merge-mode checks
       -> fence check (refuse a lower fence than one already accepted)
       -> build the content-addressed record, tick the HLC, sign it
       -> store.append (durable when it returns)
       -> update the catalog, the index and the change feed
    -> unlock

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

_ENGINE_ARGS = ("access", "node", "fence_check", "clock", "index")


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

class Engram:
    """Shared, durable memory for many agents. Implements ``EngramLike``."""

    def __init__(self, store: LogStore, index: Optional[Index] = None, access: Optional[AccessPolicy] = None,
                 node: str = "n0", fence_check: Optional[Callable[[Actor, str, int], Any]] = None,
                 clock: Callable[[], float] = time.time):
        self.store = store
        self.index = index
        self.access = access if access is not None else AccessPolicy()
        self.node = node
        self.fence_check = fence_check
        self.clock = clock
        self.hlc = HLC(node, now=clock)
        self.system = Actor(agent_id=f"engram:{node}", caps=frozenset({"mem:*"}))
        self.shards = int(store.shards)
        self._locks = [threading.Lock() for _ in range(self.shards)]

        # catalog (all rebuilt from the log)
        self._chains: dict[tuple[str, str], list[Record]] = {}
        self._modes: dict[tuple[str, str], Optional[str]] = {}
        self._lww: dict[tuple[str, str], Optional[Record]] = {}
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
        Without ``index=`` a :class:`polis.engram.index.MemoryIndex` is used."""
        try:
            from .storage import open_store
        except ImportError as e:  # pragma: no cover - depends on the install
            raise EngramError("polis.engram.storage is missing; pass a LogStore to Engram(...) "
                              f"directly ({e})") from e
        engine_kw = {k: kw.pop(k) for k in list(kw) if k in _ENGINE_ARGS}
        if engine_kw.get("index") is None:
            try:
                from .index import MemoryIndex
            except ImportError as e:  # pragma: no cover
                raise EngramError("polis.engram.index is missing; pass index=... or use "
                                  f"Engram(store) without an index ({e})") from e
            engine_kw["index"] = MemoryIndex()
        store = open_store(url_or_path, shards=shards, durability=durability, **kw)
        return cls(store, **engine_kw)

    def _rebuild(self) -> None:
        """Replay the whole log into the catalog, then (re)fill an empty index."""
        max_hlc = None
        for s in range(self.shards):
            with self._locks[s]:
                for d in self.store.scan(s):
                    rec = Record.from_dict(d)
                    self._apply(rec, rebuilding=True)
                    if max_hlc is None or rec.hlc > max_hlc:
                        max_hlc = rec.hlc
        if max_hlc is not None:
            try:
                self.hlc.observe(max_hlc)   # never issue a timestamp at or before one in the log
            except ValueError:
                pass
        if self.index is not None and len(self.index) == 0 and self._nrec:
            self.reindex()

    def reindex(self) -> int:
        """Feed every visible record to the index (after the index was lost)."""
        if self.index is None:
            return 0
        now = self.clock()
        n = 0
        for s in range(self.shards):
            for d in self.store.scan(s):
                rec = Record.from_dict(d)
                if not self._visible(rec, now):
                    continue
                self.index.add(rec)
                n += 1
                if rec.key is not None:
                    head = self._head_now((rec.scope, rec.key))
                    if head is not None and head.id != rec.id:
                        self.index.supersede(rec.id, head)
        return n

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
        return not rec.tombstone and rec.id not in self._forgotten and not self._expired(rec, now)

    def _visible_chain(self, ck: tuple[str, str], as_of_hlc: Optional[str] = None) -> list[Record]:
        now = self.clock()
        return [r for r in list(self._chains.get(ck, ())) if self._visible(r, now)
                and (as_of_hlc is None or r.hlc <= as_of_hlc)]

    def _head_now(self, ck: tuple[str, str]) -> Optional[Record]:
        """The key's current visible head (fast path, no time travel)."""
        chain = self._chains.get(ck)
        if not chain:
            return None
        now = self.clock()
        if self._modes.get(ck) == "lww":
            c = self._lww.get(ck)
            if c is not None and self._visible(c, now):
                return c
            c = crdt.lww_head(r for r in list(chain) if self._visible(r, now))
            self._lww[ck] = c
            return c
        for r in reversed(chain):
            if self._visible(r, now):
                return r
        return None

    # -- catalog update (live commits and rebuild share this) -----------------------------
    def _apply(self, rec: Record, rebuilding: bool = False) -> tuple[Optional[Record], Optional[Record]]:
        """Fold one committed record into the catalog. The caller holds the
        record's shard lock. Returns (old head, new head) of the record's key
        (or of the forgotten record's key, for tombstones)."""
        with self._meta_lock:
            self._nrec += 1
            st = self._scopes.setdefault(rec.scope, [0, ""])
            st[0] += 1
            if rec.hlc > st[1]:
                st[1] = rec.hlc
            self._by_kind[rec.kind] += 1
            self._writers.add(rec.writer)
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
        if rec.tombstone:
            target = rec.parents[0] if rec.parents else (rec.content or {}).get("forget")
            if target:
                tkey = rec.content.get("key") if isinstance(rec.content, dict) else None
                tgt = self._find_in_chain((rec.scope, tkey), target) if tkey is not None else None
                if tgt is not None:
                    ck = (tgt.scope, tgt.key)
                    old = self._head_now(ck)
                    self._forgotten[target] = rec.id
                    self._lww.pop(ck, None)
                    new = self._head_now(ck)
                else:
                    self._forgotten[target] = rec.id
        elif rec.key is not None:
            ck = (rec.scope, rec.key)
            old = self._head_now(ck)
            self._modes.setdefault(ck, rec.merge)
            self._chains.setdefault(ck, []).append(rec)
            if self._modes[ck] == "lww":
                if self._visible(rec, self.clock()):
                    self._lww[ck] = crdt.lww_merge(old, rec)
                new = self._head_now(ck)
            else:
                new = self._head_now(ck)
            # independent agreement: a different writer wrote what the head already said
            if (old is not None and rec.merge in (None, "lww") and old.writer != rec.writer
                    and canonical(old.content) == canonical(rec.content)):
                with self._trust_lock:
                    self._tstate.setdefault(old.id, [0.0, 0.0, 0.0])[2] += 1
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
        return old, new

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

    def _publish(self, rec: Record) -> None:
        for sub in self._subs:
            if rec.scope.startswith(sub.prefix):
                sub._offer(rec)

    def _append(self, shard: int, rec: Record) -> Record:
        """Append under the shard lock, then update catalog, index and feed."""
        d = rec.to_dict()
        d["committed_at"] = self.clock()
        stored = self.store.append(shard, [d])[0]
        out = Record.from_dict(stored)
        if not out.committed_at:
            out = replace(out, committed_at=d["committed_at"])
        old, new = self._apply(out)
        self._index_commit(out, old, new)
        self._publish(out)
        return out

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
        with self._locks[shard]:
            version, replaces = 0, None
            if key is not None:
                ck = (scope, key)
                if ck in self._modes and self._modes[ck] != merge:
                    raise ValueError(f"{scope}/{key} has merge mode {self._modes[ck]!r}; "
                                     f"a write with merge={merge!r} is not allowed")
                head = self._head_now(ck)
                if merge is None and expected is not None:
                    cur = head.version if head is not None else 0
                    if cur != expected:
                        raise Conflict(scope, key, expected, head)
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
            return self._append(shard, rec)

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
                head = self._head_now(ck)
                replaces = head.id if head is not None else None
            self.hlc.observe(rec.hlc)
            rec = replace(rec, seq=0, shard=shard, version=version, replaces=replaces)
            return self._append(shard, rec)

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
            if tomb_id is not None:
                t = self.get(tomb_id)
                if t is not None:
                    return t
            tomb = Record.build(
                scope=target.scope, kind=target.kind, content={"forget": record_id, "key": target.key, "reason": reason},
                writer=actor.agent_id, hlc=self.hlc.tick(), parents=(record_id,), epoch=actor.epoch,
                tombstone=True)
            sig = actor.sign(tomb.id.encode()).hex() if actor.sign else None
            tomb = replace(tomb, shard=shard, sig=sig)
            return self._append(shard, tomb)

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
        return [r for r in list(self._chains.get((scope, key), ())) if r.id not in self._forgotten]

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
        if q.scopes is not None:
            if not q.scopes:
                return []
            scopes = [s for s in q.scopes if self.access.can_read(actor, s)]
            if not scopes:
                raise Denied(f"{actor.agent_id} may not read any of {list(q.scopes)}")
            q2.scopes = scopes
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
            if not policy_open and not self.access.can_read(actor, r.scope):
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
        # hold every shard lock so no commit slips between the replay and going live
        for lk in self._locks:
            lk.acquire()
        try:
            for r in sorted((r for r in self._raw(scope_prefix) if r.hlc > since_hlc),
                            key=lambda r: (r.hlc, r.id)):
                sub._offer(r)
            self._register(sub)
        finally:
            for lk in reversed(self._locks):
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
        with self._exp_lock:
            self._swept = []
        with self._meta_lock:
            for sc, kind in dropped:      # exactly what left the log
                self._nrec -= 1
                self._by_kind[kind] -= 1
                if sc in self._scopes:
                    self._scopes[sc][0] -= 1
        return {"dropped_expired": len(dropped), "shards": per_shard}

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

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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
