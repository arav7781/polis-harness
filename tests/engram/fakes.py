"""An in-memory fake of the Engram engine, for tests of the layers above it.

``FakeEngram`` implements :class:`polis.engram.model.EngramLike` faithfully
enough that consolidation, capsules and interests can be tested without the
real engine (``polis.engram.engine``):

* keyed records form a versioned chain per (scope, key); ``merge=None`` keys
  are compare-and-set: ``expected`` must equal the head's version (0 = the
  key must not exist yet) or :class:`Conflict` is raised carrying the head.
  As in the real engine, a CAS write with ``expected=None`` (a blind write)
  needs the ``mem:blind`` capability (the default ``mem:*`` has it), and
  ``expected`` is refused on CRDT keys. ``lww`` heads are chosen with
  :func:`polis.engram.crdt.lww_head`; ``counter``/``set`` keys just chain.
* fences: per task, a fence lower than the highest accepted raises
  :class:`Fenced`; a fence needs ``task_id``.
* ``ttl`` hides a record once ``committed_at + ttl`` has passed.
* ``forget`` writes a tombstone record and hides the target from ``scan``,
  ``head`` and ``search`` (``get`` still returns it: the log is immutable).
* ``scan`` filters by scope prefix, kinds and HLC (``since_hlc`` exclusive,
  ``as_of_hlc`` inclusive), hiding superseded versions unless asked.
* ``search`` scores by token overlap times trust.
* trust starts at a record's ``confidence`` and moves like the engine's
  Beta posterior (prior weight 2) with verifier outcomes and with
  corroboration (a different writer writing the head's content again).
  Like the engine, ``record_outcome`` also commits a system record to
  ``org`` (episodic, entity ``engram:outcome``, writer ``engram:fake``).
* ``subscribe()`` returns a ``queue.Queue`` fed with every committed record.

Everything is single-process and guarded by one lock. ``stats`` counts how
many records each operation touched, so tests can assert bounded work.
"""

from __future__ import annotations

import queue
import re
import threading
from dataclasses import replace
from typing import Any, Iterable, Iterator, Optional, Sequence

from polis.engram.crdt import lww_head
from polis.engram.model import (HLC, KINDS, MERGES, Actor, Conflict, Fenced, Hit, Link, Query, Record,
                                canonical, validate_scope)
from polis.identity import has_cap

OUTCOME_ENTITY = "engram:outcome"          # same names as polis.engram.engine
CORROBORATION_ENTITY = "engram:corroboration"
TRUST_PRIOR = 2.0
CORROBORATION_WEIGHT = 0.5

_WORD = re.compile(r"[a-z0-9]+")


def _toks(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class FakeClock:
    """A settable wall clock (unix seconds)."""

    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class FakeEngram:
    """In-memory EngramLike. See the module docstring for its semantics."""

    def __init__(self, clock: Optional[FakeClock] = None, policy: Any = None, node: str = "fake"):
        self.clock = clock or FakeClock()
        self.hlc = HLC(node=node, now=self.clock)
        self.policy = policy                       # AccessPolicy-like or None (= open)
        self._lock = threading.RLock()
        self._log: list[Record] = []               # commit order
        self._by_id: dict[str, Record] = {}
        self._chains: dict[tuple[str, str], list[Record]] = {}
        self._forgotten: set[str] = set()
        self._fences: dict[str, int] = {}
        self._outcomes: dict[str, list[float]] = {}  # id -> [passes, fails, corroborations]
        self._subs: list[queue.Queue] = []
        self._seq = 0
        self.stats = {"scanned": 0, "writes": 0, "searched": 0}
        self.system = Actor(f"engram:{node}")

    # -- writes -----------------------------------------------------------------
    def remember(self, actor: Actor, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                 expected: Optional[int] = None, merge: Optional[str] = None,
                 parents: Iterable[str] = (), links: Iterable[Link] = (), entities: Iterable[str] = (),
                 importance: float = 0.5, confidence: float = 1.0, source: Any = None,
                 task_id: Optional[str] = None, fence: Optional[int] = None, ttl: Optional[float] = None,
                 valid_from: Optional[float] = None, valid_to: Optional[float] = None,
                 _tombstone: bool = False) -> Record:
        validate_scope(scope)
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        if merge not in MERGES:
            raise ValueError(f"unknown merge {merge!r}")
        if key is None and merge is not None:
            raise ValueError("merge modes apply to keyed records only")
        if expected is not None and (key is None or merge is not None):
            raise ValueError("expected= is for compare-and-set keys only")
        if key is not None and merge is None and expected is None and not has_cap(actor.caps, "mem:blind"):
            raise ValueError(f"{scope}/{key}: blind CAS write needs expected= or the mem:blind capability")
        if fence is not None and task_id is None:
            raise ValueError("fence= needs task_id=")
        if self.policy is not None:
            self.policy.check_write(actor, scope)
        with self._lock:
            if fence is not None and task_id is not None:
                if fence < self._fences.get(task_id, -1):
                    raise Fenced(f"task {task_id}: fence {fence} < {self._fences[task_id]}")
                self._fences[task_id] = fence
            prev = None
            if key is not None:
                prev = self._visible_head(scope, key)
                if merge is None and expected is not None:
                    have = prev.version if prev else 0
                    if have != expected:
                        raise Conflict(scope, key, expected, prev)
            rec = Record.build(
                scope=scope, kind=kind, content=content, writer=actor.agent_id, hlc=self.hlc.tick(), key=key,
                parents=tuple(parents), links=tuple(links), entities=tuple(entities), epoch=actor.epoch,
                task_id=task_id, fence=fence, source=source, merge=merge, tombstone=_tombstone,
                importance=importance, confidence=confidence, valid_from=valid_from, valid_to=valid_to, ttl=ttl)
            self._seq += 1
            chain = self._chains.setdefault((scope, key), []) if key is not None else None
            rec = replace(rec, seq=self._seq, committed_at=self.clock(),
                          version=(len(chain) + 1) if chain is not None else 0,
                          replaces=prev.id if prev else None)
            if actor.sign is not None:
                rec = replace(rec, sig=actor.sign(rec.id.encode()).hex())
            if chain is not None:
                if (prev is not None and merge in (None, "lww") and prev.writer != rec.writer
                        and canonical(prev.content) == canonical(rec.content)):
                    for rid in (prev.id, rec.id):
                        self._outcomes.setdefault(rid, [0, 0, 0])[2] += 1
                chain.append(rec)
            self._log.append(rec)
            self._by_id[rec.id] = rec
            self.stats["writes"] += 1
            subs = list(self._subs)
        for q in subs:
            q.put(rec)
        return rec

    def forget(self, actor: Actor, record_id: str, reason: str = "") -> Record:
        target = self.get(record_id)
        if target is None:
            raise KeyError(record_id)
        if target.tombstone:
            raise ValueError("a tombstone cannot be forgotten")
        if self.policy is not None:
            self.policy.check_write(actor, target.scope)
        with self._lock:
            self._forgotten.add(record_id)
        return self.remember(actor, target.scope, target.kind, {"forget": record_id, "reason": reason},
                             parents=(record_id,), importance=0.0, _tombstone=True)

    # -- reads ------------------------------------------------------------------
    def get(self, record_id: str) -> Optional[Record]:
        return self._by_id.get(record_id)

    def _visible(self, rec: Record) -> bool:
        if rec.ttl is not None and rec.committed_at + rec.ttl <= self.clock():
            return False
        return not rec.tombstone and rec.id not in self._forgotten

    def _visible_head(self, scope: str, key: str, as_of_hlc: Optional[str] = None) -> Optional[Record]:
        chain = [r for r in self._chains.get((scope, key), ())
                 if self._visible(r) and (as_of_hlc is None or r.hlc <= as_of_hlc)]
        if not chain:
            return None
        if chain[-1].merge == "lww":
            return lww_head(chain)
        return chain[-1]

    def head(self, scope: str, key: str, as_of_hlc: Optional[str] = None) -> Optional[Record]:
        with self._lock:
            return self._visible_head(scope, key, as_of_hlc)

    def history(self, scope: str, key: str) -> list[Record]:
        with self._lock:
            return list(self._chains.get((scope, key), ()))

    def scan(self, scope_prefix: str = "", kinds: Optional[Sequence[str]] = None,
             since_hlc: Optional[str] = None, as_of_hlc: Optional[str] = None,
             include_superseded: bool = False) -> Iterator[Record]:
        with self._lock:
            snapshot = list(self._log)
        heads: dict[tuple[str, str], Optional[Record]] = {}
        for rec in snapshot:
            self.stats["scanned"] += 1
            if not rec.scope.startswith(scope_prefix) or not self._visible(rec):
                continue
            if kinds is not None and rec.kind not in kinds:
                continue
            if since_hlc is not None and rec.hlc <= since_hlc:
                continue
            if as_of_hlc is not None and rec.hlc > as_of_hlc:
                continue
            if rec.key is not None and not include_superseded:
                k = (rec.scope, rec.key)
                if k not in heads:
                    heads[k] = self.head(rec.scope, rec.key, as_of_hlc)
                h = heads[k]
                if h is None or h.id != rec.id:
                    continue
            yield rec

    def search(self, actor: Actor, q: Query) -> list[Hit]:
        qt = _toks(q.text)
        hits = []
        for rec in self.scan("", kinds=q.kinds, since_hlc=q.since_hlc, as_of_hlc=q.as_of_hlc,
                             include_superseded=q.include_superseded):
            self.stats["searched"] += 1
            if q.scopes is not None and rec.scope not in q.scopes:
                continue
            if q.key_prefix is not None and not (rec.key or "").startswith(q.key_prefix):
                continue
            ent = len(set(q.entities) & set(rec.entities))
            if q.entities and not ent:
                continue
            overlap = len(qt & _toks(rec.text())) / len(qt) if qt else 0.0
            if not overlap and not ent:
                continue
            t = self.trust(rec.id)
            score = (overlap + ent) * (0.5 + 0.5 * t)
            hits.append(Hit(rec, score, {"lexical": overlap, "entity": ent, "trust": t}))
        hits.sort(key=lambda h: (-h.score, h.record.hlc))
        return hits[: q.k]

    # -- trust --------------------------------------------------------------------
    def trust(self, record_id: str) -> float:
        rec = self.get(record_id)
        if rec is None:
            return 0.0
        st = self._outcomes.get(record_id)
        if not st:
            return rec.confidence
        p, f, c = st
        a = TRUST_PRIOR * rec.confidence + p + CORROBORATION_WEIGHT * c
        b = TRUST_PRIOR * (1.0 - rec.confidence) + f
        return a / (a + b) if a + b > 0 else rec.confidence

    def record_outcome(self, record_ids: Iterable[str], passed: bool, task_id: Optional[str] = None) -> None:
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return
        with self._lock:
            for rid in ids:
                self._outcomes.setdefault(rid, [0, 0, 0])[0 if passed else 1] += 1
        self.remember(self.system, "org", "episodic",
                      {"outcome": "pass" if passed else "fail", "records": ids, "task_id": task_id},
                      entities=(OUTCOME_ENTITY,), importance=0.1)

    # -- change feed ----------------------------------------------------------------
    def subscribe(self) -> "queue.Queue[Record]":
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._subs.append(q)
        return q

    def __len__(self) -> int:
        return len(self._log)
