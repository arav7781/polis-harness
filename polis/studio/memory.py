"""Engram behind Polis Studio: the API's ``MemoryService`` and the
executor's ``FlowMemory`` in one object.

:class:`EngramMemory` wraps an :class:`polis.engram.Engram` engine (and,
optionally, a :class:`polis.engram.consolidate.Consolidator` that keeps the
context pyramid of digests):

* **MemoryService** (``stats``, ``scopes``, ``recall``, ``record``,
  ``scan``) is what the memory explorer of the web app reads. Every method
  is synchronous and thread safe, so the API runs them in worker threads.
* **FlowMemory** (``recall_text``, ``remember``) is what flow steps use. Both
  are coroutines that do the engine work in a thread, so a 1,000-agent swarm
  never stalls the event loop on a write or a search.

Provenance across agents
------------------------
When an agent's prompt was given recalled memories and the agent then writes
its answer, the answer's record names the recalled records (and digests) as
its ``parents``. Recall and the write happen in the same asyncio task (the
executor runs one agent per task at a time), so a context variable carries
the recalled ids from one to the other. The provenance DAG then shows, for
any answer, which memories it was built on, and ``record()`` shows both
directions (``parents`` and ``children``).

After a run, :meth:`EngramMemory.consolidate` rolls the scopes the run wrote
up the pyramid (``task`` -> ``run`` -> ``team`` -> ``org``), so the next
run's agents start from a short, cited digest of everything before them.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import random
import re
import threading
import time
from typing import Any, Iterable, Optional

from polis.engram.consolidate import DIGEST_KEY
from polis.engram.model import KINDS, Actor, Conflict, Packed, Query, Record, ScopeChain, scope_kind, validate_scope
from polis.engram.recall import pack, recall

log = logging.getLogger("polis.studio.memory")

__all__ = ["EngramMemory", "packed_to_dict", "parent_scope"]

#: who reads memory through the API (people using Studio)
API_READER = Actor(agent_id="human:studio", caps=frozenset({"mem:*"}))
#: who writes digests
CONSOLIDATOR = Actor(agent_id="engram:studio-consolidator", caps=frozenset({"mem:*"}))
CAS_RETRIES = 12
MAX_PARENTS = 32

# ids of the records the current agent was given by its last recall
_recalled: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("polis_studio_recalled", default=())


def packed_to_dict(p: Packed) -> dict:
    return {"hits": [{"record": h.record.to_dict(), "score": float(h.score), "why": dict(h.why or {})}
                     for h in p.hits],
            "context": p.context, "tokens": int(p.tokens), "budget": int(p.budget),
            "dropped": int(p.dropped), "digests": [d.to_dict() for d in p.digests]}


def parent_scope(scope: str, team: Optional[str] = None) -> Optional[str]:
    """The scope a Studio scope rolls up into: ``task:<run>.<node>`` ->
    ``run:<run>``; ``run:*`` and ``agent:*`` -> ``team:<team>`` (when the
    team is known) else ``org``; ``team:*`` -> ``org``; ``org`` -> None."""
    kind = scope_kind(scope)
    if kind == "org":
        return None
    if kind == "team":
        return "org"
    if kind == "task":
        name = scope.split(":", 1)[1]
        if name.startswith("run_") and "." in name:
            return "run:" + name.split(".", 1)[0]
        return f"team:{team}" if team else "org"
    return f"team:{team}" if team else "org"


class EngramMemory:
    """``MemoryService`` and ``FlowMemory`` over one Engram engine."""

    def __init__(self, engine: Any, consolidator: Any = None, reader: Actor = API_READER):
        self.engine = engine
        self.consolidator = consolidator
        self.reader = reader
        self._lock = threading.Lock()
        self._written: dict[str, set[str]] = {}     # run id -> scopes its steps wrote
        self._consolidate_lock = threading.Lock()

    # -- digests ---------------------------------------------------------------------
    def digest(self, scope: str) -> Optional[Record]:
        """The scope's current digest record, or None."""
        if self.consolidator is not None:
            return self.consolidator.digest(scope)
        d = self.engine.head(scope, DIGEST_KEY)
        return d if d is not None and d.kind == "digest" else None

    @staticmethod
    def _digest_text(d: Optional[Record]) -> Optional[str]:
        if d is None:
            return None
        c = d.content
        if isinstance(c, dict):
            t = c.get("text")
            return t if isinstance(t, str) else None
        return c if isinstance(c, str) else None

    # -- MemoryService ------------------------------------------------------------------
    def stats(self) -> dict:
        s = dict(self.engine.stats())
        s.setdefault("by_kind", {})
        return s

    def scopes(self) -> list[dict]:
        out = []
        for s in self.engine.scopes():
            d = dict(s)
            try:
                d["digest"] = self._digest_text(self.digest(d["scope"]))
            except Exception:  # noqa: BLE001 - a listing must not fail over one digest
                log.exception("could not read the digest of %s", d.get("scope"))
                d["digest"] = None
            out.append(d)
        return out

    def recall(self, query: str, scopes: Optional[list] = None, kinds: Optional[list] = None,
               budget_tokens: int = 1500) -> dict:
        """What an agent would be given for ``query`` (Packed as a dict).

        With ``scopes`` (innermost first) this is exactly an agent's recall
        over that chain, digests included. Without, every scope is searched
        and the ``org`` digest leads."""
        budget = max(0, min(int(budget_tokens or 0), 64000))
        if kinds is not None:
            bad = [k for k in kinds if k not in KINDS]
            if bad:
                raise ValueError(f"unknown kind(s) {bad}; use {list(KINDS)}")
        if scopes:
            chain = [validate_scope(str(s)) for s in scopes]
            p = recall(self.engine, ScopeChain(tuple(chain)), str(query or ""), budget,
                       kinds=list(kinds) if kinds else None, digest_lookup=self.digest, actor=self.reader)
            return packed_to_dict(p)
        ks = list(kinds) if kinds else [k for k in KINDS if k != "digest"]
        hits = self.engine.search(self.reader, Query(text=str(query or ""), scopes=None, kinds=ks, k=40))
        org = self.digest("org")
        p = pack(hits, budget, digests=[org] if org is not None else [], trust=self.engine.trust)
        return packed_to_dict(p)

    def _children(self, rec: Record) -> list[Record]:
        """Records that name ``rec`` as a parent, oldest first."""
        index = getattr(self.engine, "index", None)
        ids: Iterable[str]
        if index is not None and callable(getattr(index, "neighbours", None)):
            ids = index.neighbours(rec.id, depth=1, limit=5000)
            found = [self.engine.get(i) for i in ids]
            kids = [r for r in found if r is not None and rec.id in r.parents]
        else:  # no graph index: look through the log
            kids = [r for r in self.engine.scan("", include_superseded=True) if rec.id in r.parents]
        kids.sort(key=lambda r: (r.hlc, r.id))
        return kids[:200]

    def record(self, record_id: str) -> dict:
        """One record with its trust, parents, children and (for keyed
        records) every version of its key. ``KeyError`` when unknown."""
        rec = self.engine.get(str(record_id))
        if rec is None:
            raise KeyError(f"memory record {record_id} not found")
        parents = [p for p in (self.engine.get(pid) for pid in rec.parents) if p is not None]
        history = self.engine.history(rec.scope, rec.key) if rec.key is not None else []
        forgotten = getattr(self.engine, "is_forgotten", lambda _i: False)(rec.id)
        return {"record": rec.to_dict(), "trust": float(self.engine.trust(rec.id)),
                "parents": [p.to_dict() for p in parents],
                "children": [c.to_dict() for c in self._children(rec)],
                "history": [h.to_dict() for h in history], "forgotten": bool(forgotten)}

    def scan(self, scope: str = "", kind: Optional[str] = None, limit: int = 100) -> list[dict]:
        """Records newest first. ``scope`` is a whole scope (``run:run_1``) or a
        prefix (``run:``, ``team:``, empty for all)."""
        if kind is not None and kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}; use one of {list(KINDS)}")
        limit = max(0, min(int(limit), 1000))
        scope = scope or ""
        exact = bool(scope) and scope != "org" and any(s["scope"] == scope for s in self.engine.scopes())
        recs = list(self.engine.scan(scope, kinds=[kind] if kind else None))
        if exact:
            recs = [r for r in recs if r.scope == scope]
        elif scope == "org":
            recs = [r for r in recs if r.scope == "org"]
        recs.reverse()
        return [r.to_dict() for r in recs[:limit]]

    # -- FlowMemory ------------------------------------------------------------------------
    def _recall_sync(self, chain: list[str], query: str, budget: int) -> Packed:
        chain = [validate_scope(s) for s in chain]
        return recall(self.engine, ScopeChain(tuple(chain)), query, max(0, int(budget)),
                      digest_lookup=self.digest)

    async def recall_text(self, chain: list[str], query: str, budget: int) -> dict:
        """Context text for a prompt: digests of the chain (outermost first),
        then the best records that fit ``budget`` tokens."""
        p = await asyncio.to_thread(self._recall_sync, list(chain), str(query or ""), int(budget))
        ids = [h.record.id for h in p.hits] + [d.id for d in p.digests]
        _recalled.set(tuple(dict.fromkeys(ids))[:MAX_PARENTS])
        return {"context": p.context, "hits": len(p.hits), "digests": len(p.digests), "tokens": p.tokens}

    def remember_sync(self, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                      writer: str = "", meta: Optional[dict] = None, parents: Iterable[str] = ()) -> Record:
        """Write one record as ``writer``. A keyed write is a compare-and-set
        on the key's head, retried when another writer moved it first."""
        validate_scope(scope)
        meta = dict(meta or {})
        actor = Actor(agent_id=str(writer or "studio"), caps=frozenset({"mem:*"}),
                      run=meta.get("run_id") or None)
        source = {k: v for k, v in meta.items() if v is not None} or None
        parents = tuple(dict.fromkeys(p for p in parents if p))
        if key is None:
            rec = self.engine.remember(actor, scope, kind, content, parents=parents, source=source)
        else:
            for attempt in range(CAS_RETRIES):
                head = self.engine.head(scope, key)
                expected = head.version if head is not None else 0
                try:
                    rec = self.engine.remember(actor, scope, kind, content, key=key, expected=expected,
                                               parents=parents, source=source)
                    break
                except Conflict:
                    if attempt == CAS_RETRIES - 1:
                        raise
                    time.sleep(random.uniform(0, min(0.001 * 2 ** attempt, 0.05)))     # writers that collide step apart
        run_id = meta.get("run_id")
        if run_id:
            with self._lock:
                self._written.setdefault(str(run_id), set()).add(scope)
        return rec

    async def remember(self, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                       writer: str = "", meta: Optional[dict] = None) -> Record:
        parents = _recalled.get()
        _recalled.set(())
        return await asyncio.to_thread(self.remember_sync, scope, kind, content, key=key, writer=writer,
                                       meta=meta, parents=parents)

    # -- the context pyramid ----------------------------------------------------------------
    def written_by(self, run_id: str) -> set[str]:
        with self._lock:
            return set(self._written.get(run_id, ()))

    def consolidate(self, scopes: Iterable[str], team: Optional[str] = None) -> list[Record]:
        """Roll ``scopes`` and their parents up to ``org`` (innermost first).
        Returns the digests written. Needs a consolidator."""
        if self.consolidator is None:
            return []
        order: dict[str, Optional[str]] = {}
        todo = list(scopes)
        while todo:
            s = todo.pop()
            if s in order:
                continue
            par = parent_scope(s, team)
            order[s] = par
            if par:
                todo.append(par)
        depth = {"agent": 0, "task": 1, "run": 2, "team": 3, "org": 4}
        written = []
        with self._consolidate_lock:     # one consolidation at a time: no CAS races on team/org
            for s in sorted(order, key=lambda x: (depth.get(scope_kind(x), 5), x)):
                prev = self.digest(s)
                d = self.consolidator.consolidate(s, CONSOLIDATOR, parent=order[s])
                if prev is None or d.id != prev.id:
                    written.append(d)
        return written

    def consolidate_run(self, run_id: str, team: Optional[str] = None) -> list[Record]:
        """Consolidate what one run wrote, then forget the bookkeeping."""
        scopes = self.written_by(run_id)
        with self._lock:
            self._written.pop(run_id, None)
        return self.consolidate(scopes, team) if scopes else []


def team_slug(team: Any) -> str:
    """The executor's team scope name for ``flow.settings.memory_team``."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(team or "default")) or "default"
