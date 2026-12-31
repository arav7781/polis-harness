"""Plugin ``engram``: the Engram memory layer inside the harness.

Service ``engram`` (:class:`EngramService`) wraps one :class:`polis.engram.Engram`
(``Config.url``, else the ``engram.url`` setting, else
``<workspace>/.polis/engram``; the ``test`` profile uses ``mem://``), a
:class:`~polis.engram.consolidate.Consolidator` that keeps the context
pyramid, and :class:`~polis.engram.interests.Interests` fed from the engine's
change feed. The board's SQLite memory (``tool_memory``) stays for board
facts; Engram is the agents' collective memory.

Who an agent is, in memory terms
--------------------------------
Every agent reads a *scope chain*, innermost first::

    agent:<principal> > task:<task> > run:<run> > team:<team> > org

``principal`` is the agent's Polis identity id when it has one (a board
worker keeps its identity across tasks), else the agent id. The task, run
and team come from the agent's meta, then from its ancestors (a subagent
shares its parent's task and run), in this order of sources:

* ``meta["engram.task" | "engram.run" | "engram.team"]`` (explicit),
* the orchestrator: ``meta["orchestrator.task"]`` and
  ``meta["orchestrator.run"].run_id``,
* the board lease ``meta["polis.lease"]``: ``task_id``, ``payload["run_id"]``,
  ``payload["team"]``,
* ``spec.meta["team"]``, then ``Config.default_team``.

Every edge seen (task -> run -> team -> org) is recorded in ``parent_of``,
which drives consolidation. An agent with ``spec.meta["engram"] = False`` or
``meta["engram.off"] = True`` gets no tools' memory effects from the hooks and
no automatic context (used by experiments with a control group).

Tools for the model
-------------------
``recall(query, budget_tokens?, kinds?)``, ``remember(content, kind?, key?,
scope?, importance?, entities?, expected_version?, merge?)``,
``pin(record_ids)``, ``open_item(text)``, ``close_item(id)``, ``inbox()``,
``interest(query, entities?)``.

``remember`` writes an unkeyed record (default kind ``episodic``) to the task
scope and a keyed one (default kind ``semantic``) to ``Config.fact_scope``
(default ``run``): a fact about the world belongs to everyone working on the
run, so a later correction by *another* agent of the run is a new version of
the same key instead of a second, competing copy. Keyed writes are
compare-and-set: ``expected_version`` is the head version the model saw (0
when it believes the key is new, the default); on a conflict the tool answers
with the current head so the model can decide. While the agent holds a board
lease every write carries ``task_id`` and the lease's fencing token, and is
checked against the board's current fence for the task, so a zombie (an
agent whose lease was taken over) cannot write; the tool tells the model to
stop and sets ``meta["polis.lease_lost"]``.

Automatic context (the "context never lost" path)
-------------------------------------------------
Section ``engram`` of the system prompt (order 63) is built for every turn
(and reused, with ``Config.context_cache``, while nothing the agent may read
has changed: change counters fed by the engine's change feed, one for the
scopes agents share and one per private agent scope, plus ttl expiries,
decide that; the text is then the same a fresh recall would give):

1. a restored capsule, if a predecessor left one for this task (verbatim,
   :func:`polis.engram.capsule.restore_context`, outside the budget);
2. the digests of the chain, outermost first;
3. the best memories for the agent's task text (reduced to its rarest terms,
   :meth:`EngramService.focus`): one search over every scope the agent may
   read (the readable scopes are passed to the engine, so other agents'
   private scopes are not scored only to be dropped), re-weighted by place
   (its own chain ranks higher, innermost first;
   other tasks, runs and teams are scored down by ``wide_discount``; with
   ``Config.wide = False`` only the chain is searched), with the records its
   interests pushed to it (resolved to current heads) ranked first;
4. claims about the same key from several scopes are *collapsed*: only the
   most trusted one is shown and the key is listed under "disputed", so a
   claim whose task failed verification does not sit next to the verified
   one; superseded versions never show (only key heads are searched).

Everything but the capsule fits ``Config.budget_tokens`` (default 1,200),
packed by :func:`polis.engram.recall.pack` (MMR, near-duplicates dropped).

Lifecycle
---------
* ``agent/start``: record the chain's edges; restore the task's capsule.
* ``agent/pre-step``: with ``checkpoint="write"`` save a capsule for the task
  when the agent wrote to memory since the last one (a crash then loses at
  most one step).
* ``agent/finish``: write an episodic record of the result (task scope; the
  commit runs on a writer thread, so the event loop does not wait for the
  store's group commit, and ``run()`` returns once it is committed);
  if the run ended ``cancelled`` / ``error`` or the lease was lost, save a
  capsule (fenced: a zombie's capsule is refused); keep the agent's pins and
  writes for the task's verdict; drop its interests.
* ``board/event`` with ``op == "verdict"``: ``record_outcome`` on the pins
  and (``outcome_on_writes``) the records written for that task, so trust
  follows verified outcomes.
* Consolidation: a background task calls :meth:`EngramService.tick` every
  ``consolidate_every_s`` seconds or after ``consolidate_every_n`` new
  records. A tick consolidates only *dirty* scopes (new records, or a child
  digest that changed), innermost first, at most ``consolidate_max_writes``
  digests, so its work grows with what changed, not with the size of the
  memory. :meth:`EngramService.consolidate_all` runs the Consolidator's full
  ``consolidate_tree`` over the recorded ``parent_of`` (catch-up after a
  restart).
"""

from __future__ import annotations

import asyncio
import functools
import heapq
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional, Sequence

from polis.engram import (Actor, Conflict, Denied, Engram, EngramError, Fenced, Hit, Link, Packed, Query, Record,
                          ScopeChain)
from polis.engram.capsule import (CAPSULE_KEY, Pins, close_item, load_capsule, make_capsule, open_item,
                                  restore_context, save_capsule, sign as sign_capsule, verify_capsule)
from polis.engram.consolidate import RESTATES, Consolidator, is_system
from polis.engram.index import tokenize as _tokenize
from polis.engram.interests import STOPWORDS as _STOPWORDS, Interests
from polis.engram.model import KINDS, SCOPE_ORDER, scope_kind
from polis.engram.recall import (DIGEST_HEADING, HITS_HEADING, content_text, item_cost, pack, plain_body,
                                 plain_cost, plain_line, render_line, short_id, strong_reserve)
from polis.identity import has_cap as _has_cap
from polis.kernel import Plugin as _Plugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import ToolResult
from polis.plugins.agent_loop import tool_allowed

log = logging.getLogger("polis.plugins.engram")

PROMPT_ORDER = 63
SECTION_KEY = "engram"
HEADER = ("Engram, the collective memory (a memory line starts with [id scope kind key vN trust], kind only when "
          "unusual; a digest line ends with [id trust]; use `recall` for more, `remember` to share what you learn, "
          "`pin` the ids you rely on):")
#: the same for an agent without memory tools: no legend for ids it cannot use
PLAIN_HEADER = "What your team has found out (shared memory; the current value of each fact):"
#: tools that take a memory id: an agent with none of them gets plain lines (``context_style="auto"``)
CITING_TOOLS = ("recall", "pin", "open_item", "close_item")
#: a result whose text is nothing but restated facts (plus this many words) is covered by those facts
RESTATE_SLACK_WORDS = 12
RESULT_ENTITY = "engram:result"
SCOPE_WORDS = ("agent", "task", "run", "team", "org")
LOST_STATUSES = ("cancelled", "error")
_MORE_STOPWORDS = frozenset("i me my we our you your yours they them their these those there here then than so if "
                            "into about also just only all any some out up".split())


@dataclass
class Config:
    url: Optional[str] = None             # None: setting engram.url, else <workspace>/.polis/engram
    engine_service: Optional[str] = None  # reuse an Engram another plugin provides under this service name
    shards: int = 16
    durability: str = "group"
    budget_tokens: int = 1200             # automatic context per turn (digests + memories + pushed)
    recall_budget: int = 1500             # default budget of the recall tool
    recall_k: int = 24                    # results per search (the engine over-fetches for access checks)
    query_terms: int = 16                 # a long query (a task text) keeps its rarest terms only
    wide: bool = True                     # also search scopes outside the chain the agent may read
    wide_discount: float = 0.85
    readable_only: bool = True            # search only scopes the agent may read (see candidates)
    agent_caps: list = field(default_factory=lambda: ["mem:read:task:*", "mem:read:run:*",
                                                      "mem:read:team:*"])
    fact_scope: str = "run"               # default scope of keyed writes
    default_confidence: float = 0.8       # an unverified claim; verdicts move it
    min_trust: float = 0.35               # memories below this trust are not put in context
    auto_context: bool = True
    context_style: str = "auto"           # "cited" lines, "plain" ones, or "auto": plain without memory tools
    min_relevance: float = 0.15           # leave out hits scoring under this share of the best one
    context_cache: bool = True            # reuse a turn's context until memory the agent can see changes
    capsule_budget: int = 800
    checkpoint: str = "write"             # "write": after steps that wrote; "end": only when lost; "off"
    consolidate_every_s: float = 5.0      # 0 = no background consolidation
    consolidate_every_n: int = 500
    consolidate_max_writes: int = 200
    digest_tokens: dict = field(default_factory=lambda: {"task": 150, "run": 250, "team": 250, "org": 300,
                                                         "default": 250})
    record_results: bool = True
    result_chars: int = 600
    outcome_on_writes: bool = True
    inbox_size: int = 200
    pushed_max: int = 100                 # pushed records kept per agent until it drains its inbox
    default_team: Optional[str] = None
    board_fence_check: bool = True
    latency_samples: int = 20000


@dataclass(frozen=True)
class ScopeIds:
    principal: str
    task: Optional[str] = None
    run: Optional[str] = None
    team: Optional[str] = None

    def chain(self) -> ScopeChain:
        return ScopeChain.of(agent=self.principal, task=self.task, run=self.run, team=self.team)

    def scope(self, word: str) -> Optional[str]:
        if word == "org":
            return "org"
        v = {"agent": self.principal, "task": self.task, "run": self.run, "team": self.team}.get(word)
        return f"{word}:{v}" if v else None


# -- small helpers --------------------------------------------------------------------

def _meta(agent: Any) -> dict:
    m = getattr(agent, "meta", None)
    return m if isinstance(m, dict) else {}


def _lease(agent: Any) -> Any:
    return _meta(agent).get("polis.lease")


def _text_of(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    c = getattr(x, "content", None)
    return c if isinstance(c, str) else str(x)


def _jdump(x: Any) -> str:
    return json.dumps(x, default=str, ensure_ascii=False)


def _ok(data: Any, text: Optional[str] = None) -> ToolResult:
    return ToolResult(text if text is not None else _jdump(data), data=data)


def _err(msg: str, **meta: Any) -> ToolResult:
    return ToolResult(msg, is_error=True, meta=meta)


def _depth(scope: str) -> int:
    return SCOPE_ORDER.index(scope_kind(scope))


def _rec_brief(r: Record, trust: Optional[float] = None) -> dict:
    d = {"id": r.id, "scope": r.scope, "kind": r.kind, "key": r.key, "version": r.version,
         "writer": r.writer, "content": r.content}
    if trust is not None:
        d["trust"] = round(trust, 3)
    return d


def _percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


class EngramService:
    """The ``engram`` service. All methods are safe to call from the event loop."""

    def __init__(self, ctx: Any, cfg: Config, engine: Engram):
        self.ctx = ctx
        self.cfg = cfg
        self.engine = engine
        self.parent_of: dict[str, str] = {}
        self.consolidator = Consolidator(engine, digest_tokens=dict(cfg.digest_tokens), parent_of=self.parent_of)
        self.interests = Interests(engine, inbox_size=cfg.inbox_size)
        self._sub = engine.subscribe()
        self._task_written: dict[str, list[str]] = {}
        self._task_pins: dict[str, list[str]] = {}
        self._dirty: dict[str, int] = {}
        self._children: dict[str, dict[str, Record]] = {}   # parent scope -> child scope -> latest digest
        self._own_digests: "OrderedDict[str, None]" = OrderedDict()
        self.new_since_tick = 0
        self.latencies: deque = deque(maxlen=max(1, cfg.latency_samples))
        self.stats: Counter = Counter()
        self.last_tick: dict = {}
        self._focus_cache: dict[str, tuple[int, str]] = {}
        # change generations for the per-turn context cache (see ``context``):
        # ``_gen`` counts every record that any agent might be able to read,
        # ``_agent_gen`` the records of each ``agent:`` scope (readable only by
        # that agent unless capabilities or an open policy say otherwise)
        self._gen = 0
        self._agent_gen: dict[str, int] = {}
        self._expiries: list[float] = []       # heap of ttl expiry times seen on the feed
        self._sub_dropped = 0
        self._agent_scopes_shared = self._agent_scopes_readable()
        self._writer: Optional[ThreadPoolExecutor] = None
        # every non-agent scope that holds records (for readable-only searches)
        self._shared_scopes: set[str] = set()
        self._scopes_version = 0
        self._readable_cache: dict[tuple, tuple[int, list[str]]] = {}
        try:
            for row in engine.scopes():
                sc = row.get("scope") if isinstance(row, dict) else None
                if sc and scope_kind(sc) != "agent":
                    self._shared_scopes.add(sc)
        except Exception:  # noqa: BLE001 - an engine without scopes(): search everything
            self._shared_scopes = None  # type: ignore[assignment]

    # -- who is asking -------------------------------------------------------------------
    def enabled(self, agent: Any) -> bool:
        if agent is None:
            return False
        spec_meta = getattr(getattr(agent, "spec", None), "meta", None) or {}
        return spec_meta.get("engram", True) is not False and not _meta(agent).get("engram.off")

    def opt(self, agent: Any, name: str, default: Any) -> Any:
        """A per-agent override of a retrieval option, from ``spec.meta["engram.<name>"]``
        (``wide``, ``push``, ``trust``, ``digests``, ``style``): for ablations and special agents."""
        spec_meta = getattr(getattr(agent, "spec", None), "meta", None) or {}
        v = spec_meta.get(f"engram.{name}")
        return default if v is None else v

    @staticmethod
    def principal(agent: Any) -> str:
        ident = getattr(agent, "identity", None)
        pid = getattr(ident, "agent_id", None)
        return str(pid or getattr(agent, "id", None) or "anonymous")

    def scope_ids(self, agent: Any) -> ScopeIds:
        task = run = team = None
        a, hops = agent, 0
        while a is not None and hops < 64 and (task is None or run is None or team is None):
            m = _meta(a)
            lease = m.get("polis.lease")
            payload = getattr(lease, "payload", None)
            payload = payload if isinstance(payload, dict) else {}
            orun = m.get("orchestrator.run")
            if task is None:
                task = m.get("engram.task") or m.get("orchestrator.task") or getattr(lease, "task_id", None)
            if run is None:
                run = m.get("engram.run") or getattr(orun, "run_id", None) or payload.get("run_id")
            if team is None:
                spec_meta = getattr(getattr(a, "spec", None), "meta", None) or {}
                team = m.get("engram.team") or payload.get("team") or spec_meta.get("team")
            a, hops = getattr(a, "parent", None), hops + 1
        team = team or self.cfg.default_team
        return ScopeIds(self.principal(agent), str(task) if task else None, str(run) if run else None,
                        str(team) if team else None)

    def chain(self, agent: Any) -> ScopeChain:
        return self.scope_ids(agent).chain()

    def actor(self, agent: Any, ids: Optional[ScopeIds] = None) -> Actor:
        ids = ids or self.scope_ids(agent)
        ident = getattr(agent, "identity", None)
        sign = getattr(ident, "sign", None)
        return Actor(agent_id=ids.principal, epoch=int(getattr(ident, "epoch", 0) or 0),
                     caps=frozenset(self.cfg.agent_caps), sign=sign if callable(sign) else None,
                     team=ids.team, run=ids.run, task=ids.task)

    def note_topology(self, ids: ScopeIds) -> None:
        """Record the chain's edges for consolidation (inner scope -> the next one out)."""
        chain = [s for s in ids.chain() if scope_kind(s) != "agent"]
        for inner, outer in zip(chain, chain[1:]):
            if self.parent_of.get(inner) != outer:
                self.parent_of.setdefault(inner, outer)

    # -- the change feed -----------------------------------------------------------------
    def pump(self, limit: int = 100_000) -> int:
        """Drain the change feed: push to interests, mark scopes dirty."""
        n = 0
        shared = self._agent_scopes_readable()
        if shared != self._agent_scopes_shared:
            self._agent_scopes_shared = shared
            self._gen += 1
        while n < limit:
            try:
                rec = self._sub.get_nowait()
            except Exception:
                break
            n += 1
            self._note_change(rec)
            try:
                self.interests.on_record(rec)
            except Exception:  # noqa: BLE001 - matching must never lose the feed
                log.exception("engram: interest matching failed for %s", rec.id)
            if rec.tombstone or is_system(rec) or rec.key == CAPSULE_KEY:
                continue
            if rec.kind == "digest":
                if rec.id in self._own_digests:
                    continue
                par = rec.source.get("parent") if isinstance(rec.source, dict) else None
                if par:
                    self._children.setdefault(par, {})[rec.scope] = rec
                    self._dirty[par] = self._dirty.get(par, 0) + 1
                continue
            if scope_kind(rec.scope) == "agent":
                continue
            self._dirty[rec.scope] = self._dirty.get(rec.scope, 0) + 1
            self.new_since_tick += 1
        dropped = int(getattr(self._sub, "dropped", 0) or 0)
        if dropped != self._sub_dropped:      # records we never saw: assume anything changed
            self._sub_dropped = dropped
            self._gen += 1
            self._agent_gen.clear()
        self.stats["fed"] += n
        return n

    def _agent_scopes_readable(self) -> bool:
        """True when an agent may read *other* agents' scopes (an open access
        policy, or a capability that reaches into ``agent:`` scopes); the
        context cache then treats every agent scope as shared."""
        if getattr(self.engine.access, "open", False):
            return True
        for c in self.cfg.agent_caps:
            c = str(c)
            if c.startswith(("mem:read:agent:", "mem:write:agent:")) or \
                    _has_cap([c], "mem:read:agent:\x00") or _has_cap([c], "mem:write:agent:\x00"):
                return True
        return False

    def _note_change(self, rec: Record) -> None:
        private = scope_kind(rec.scope) == "agent"
        if private and not self._agent_scopes_shared:
            self._agent_gen[rec.scope] = self._agent_gen.get(rec.scope, 0) + 1
        else:
            self._gen += 1
        if not private and self._shared_scopes is not None and rec.scope not in self._shared_scopes:
            self._shared_scopes.add(rec.scope)
            self._scopes_version += 1
        ttl = getattr(rec, "ttl", None)
        if ttl is not None:
            heapq.heappush(self._expiries, float(rec.committed_at or time.time()) + float(ttl))

    def generation(self, agent_scope: Optional[str] = None) -> tuple[int, int]:
        """A version of everything an agent with ``agent_scope`` as its own scope
        could read: it changes when a record is committed to a scope the agent
        may see (any non-agent scope, or that agent scope), when trust moves (an
        outcome or corroboration is a record too), when a record is forgotten
        (a tombstone) or when working memory's ttl runs out."""
        self.pump()
        if self._expiries:
            now = self.engine.clock()
            while self._expiries and self._expiries[0] <= now:
                heapq.heappop(self._expiries)
                self._gen += 1
        return self._gen, self._agent_gen.get(agent_scope, 0) if agent_scope else 0

    # -- writes --------------------------------------------------------------------------
    def resolve_scope(self, agent: Any, ids: ScopeIds, scope: Optional[str], keyed: bool) -> str:
        if scope:
            s = str(scope).strip()
            if s in SCOPE_WORDS:
                r = ids.scope(s)
                if r is None:
                    raise ValueError(f"this agent has no {s} scope (chain: {' > '.join(ids.chain())})")
                return r
            return s
        order = ([self.cfg.fact_scope] if keyed else []) + ["task", "run", "agent"]
        for w in order:
            r = ids.scope(w)
            if r is not None:
                return r
        return f"agent:{ids.principal}"

    def _write_args(self, agent: Any, content: Any, kind: Optional[str], key: Optional[str],
                    scope: Optional[str], importance: float, entities: Iterable[str], expected: Optional[int],
                    merge: Optional[str], confidence: Optional[float], parents: Iterable[str], links: Iterable,
                    source: Any, fenced: bool) -> tuple[ScopeIds, tuple, dict]:
        ids = self.scope_ids(agent)
        actor = self.actor(agent, ids)
        sc = self.resolve_scope(agent, ids, scope, key is not None)
        kind = kind or ("semantic" if key is not None else "episodic")
        if key is not None and merge is None and expected is None:
            expected = 0
        lease = _lease(agent) if fenced else None
        task_id = getattr(lease, "task_id", None) if lease is not None else None
        fence = getattr(lease, "fence", None) if lease is not None else None
        if source is None:
            session = getattr(agent, "session", None)
            source = {"agent": getattr(agent, "id", None), "session": getattr(session, "id", None),
                      "task": ids.task}
        kw = dict(key=key, expected=expected if merge is None else None, merge=merge,
                  parents=tuple(parents), links=tuple(links), entities=tuple(entities), importance=float(importance),
                  confidence=float(self.cfg.default_confidence if confidence is None else confidence),
                  source=source, task_id=task_id if fence is not None else None, fence=fence)
        return ids, (actor, sc, kind, content), kw

    def _wrote(self, agent: Any, ids: ScopeIds, rec: Record) -> Record:
        self.stats["writes"] += 1
        if ids.task:
            self._task_written.setdefault(ids.task, []).append(rec.id)
        m = _meta(agent)
        if m is not None:
            m["engram.dirty"] = True
            m.setdefault("engram.written", []).append(rec.id)
        self.note_topology(ids)
        self.pump()
        return rec

    def remember(self, agent: Any, content: Any, *, kind: Optional[str] = None, key: Optional[str] = None,
                 scope: Optional[str] = None, importance: float = 0.5, entities: Iterable[str] = (),
                 expected: Optional[int] = None, merge: Optional[str] = None,
                 confidence: Optional[float] = None, parents: Iterable[str] = (), links: Iterable = (),
                 source: Any = None, fenced: bool = True) -> Record:
        """Write one memory for ``agent`` (see the module docstring for defaults)."""
        ids, args, kw = self._write_args(agent, content, kind, key, scope, importance, entities, expected, merge,
                                         confidence, parents, links, source, fenced)
        return self._wrote(agent, ids, self.engine.remember(*args, **kw))

    async def aremember(self, agent: Any, content: Any, **kw: Any) -> Record:
        """``remember`` from the event loop without blocking it: the commit (and
        its wait for the store's group commit) runs on a writer thread, so
        concurrent agents' writes share fsyncs instead of queueing behind one
        another on the loop. Returns once the record is committed, exactly as
        ``remember`` does; the bookkeeping runs on the loop."""
        a = dict(kind=None, key=None, scope=None, importance=0.5, entities=(), expected=None, merge=None,
                 confidence=None, parents=(), links=(), source=None, fenced=True)
        unknown = set(kw) - set(a)
        if unknown:
            raise TypeError(f"aremember() got unexpected arguments {sorted(unknown)}")
        a.update(kw)
        ids, args, ekw = self._write_args(agent, content, a["kind"], a["key"], a["scope"], a["importance"],
                                          a["entities"], a["expected"], a["merge"], a["confidence"], a["parents"],
                                          a["links"], a["source"], a["fenced"])
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=max(1, min(32, int(self.cfg.shards or 1))),
                                              thread_name_prefix="engram-writer")
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(self._writer, functools.partial(self.engine.remember, *args, **ekw))
        try:
            rec = await asyncio.shield(fut)
        except asyncio.CancelledError:
            # the commit goes ahead on its thread; keep the books when it lands
            def done(f: "asyncio.Future") -> None:
                if not f.cancelled() and f.exception() is None:
                    self._wrote(agent, ids, f.result())
            fut.add_done_callback(done)
            raise
        return self._wrote(agent, ids, rec)

    def record(self, record_id: str) -> Optional[Record]:
        """A record by id: from the search index when it has it (one dict
        lookup), else from the log (a lookup per shard)."""
        get = getattr(self.engine.index, "get", None)
        if callable(get):
            try:
                rec = get(record_id)
            except Exception:  # noqa: BLE001 - fall back to the log
                rec = None
            if rec is not None:
                return rec
        return self.engine.get(record_id)

    def result_provenance(self, agent: Any, text: str) -> tuple[list[str], list[Link], bool]:
        """Provenance of a task's result record: (parents, links, restates_only).

        A result ("<agent> finished: <output>") is derived from what the agent
        wrote during the run, so those records are its ``parents``. Each keyed
        fact whose content the text repeats gets a ``restates`` link: a reader
        then sees that fact's present value instead of a copy that could
        outlive it (a later correction, a verdict against it; see
        ``_lift_derived``). ``restates_only`` is True when nothing but those
        facts and a few words (``RESTATE_SLACK_WORDS``) remain once they are
        taken out of the text."""
        m = _meta(agent)
        written = list(m.get("engram.written") or ())[int(m.get("engram.run_writes_from") or 0):]
        if not written:
            return [], [], False
        latest: "OrderedDict[str, str]" = OrderedDict()      # one per key: the last version this run wrote
        key_of = getattr(self.engine, "key_of", None)
        for rid in written:
            ck = key_of(rid) if callable(key_of) else None
            k = f"{ck[0]}\x00{ck[1]}" if ck is not None else rid
            latest.pop(k, None)
            latest[k] = rid
        parents = list(latest.values())[-64:]
        links: list[Link] = []
        rest = " ".join(text.split())
        for rid in parents:
            if not callable(key_of) or key_of(rid) is None:
                continue
            rec = self.record(rid)
            if rec is None or rec.kind not in ("semantic", "procedural"):
                continue
            body = content_text(rec)
            if len(body) >= 8 and body in rest:
                links.append(Link(RESTATES, rid))
                rest = rest.replace(body, " ")
        if not links:
            return parents, [], False
        words = [w for w in _tokenize(rest) if w not in _STOPWORDS]
        return parents, links, len(words) <= RESTATE_SLACK_WORDS

    # -- reads ---------------------------------------------------------------------------
    def _visible_hit(self, h: Hit, use_trust: bool = True) -> bool:
        r = h.record
        if r.tombstone or is_system(r) or r.key == CAPSULE_KEY or r.kind == "digest":
            return False
        if use_trust and self.cfg.min_trust > 0 and self.engine.trust(r.id) < self.cfg.min_trust:
            return False
        return True

    def _display(self, r: Record) -> Record:
        """Counters and sets show their merged value, not the last delta."""
        if r.key is not None and r.merge in ("counter", "set"):
            return replace(r, content={"value": self.engine.value(r.scope, r.key)})
        return r

    def candidates(self, agent: Any, query: str, kinds: Optional[Sequence[str]] = None,
                   k: Optional[int] = None, ids: Optional[ScopeIds] = None) -> tuple[list[Hit], list[str]]:
        """Search hits for ``query`` (every readable scope, re-weighted by chain
        proximity; or the chain alone without ``Config.wide``), filtered, with
        same-key claims collapsed to the most trusted one. Returns (hits,
        disputed keys). Digests are left out here (they come in through the
        pyramid); ``kinds`` narrows the search when given."""
        ids = ids or self.scope_ids(agent)
        actor = self.actor(agent, ids)
        chain = list(ids.chain())
        # no kinds filter by default: a filter that matches almost every record
        # makes the index score candidates one by one instead of in packed blocks
        kinds = list(kinds) if kinds else None
        k = k or self.cfg.recall_k
        query = self.focus(" ".join((query or "").split())[:4000])
        by_id: dict[str, Hit] = {}
        use_trust = bool(self.opt(agent, "trust", True))
        if query:
            if self.opt(agent, "wide", self.cfg.wide):
                # One search over everything the agent may read, then re-weight by
                # where a record lives: the chain innermost first, other scopes
                # discounted. (One unrestricted search is also cheaper than a
                # scope-restricted one plus a wide one.)
                readable = self._readable_scopes(actor)
                try:
                    # the scopes are a filter, not a chain: the place weighting below ranks by
                    # proximity, so the index gives every scope the same prior (chain=())
                    found = self.engine.search(actor, Query(text=query, scopes=readable, kinds=kinds, k=k,
                                                            chain=() if readable is not None else None))
                except Denied:
                    found = []
                pos = {s: i for i, s in enumerate(chain)}
                for h in found:
                    i = pos.get(h.record.scope)
                    w = (1.0 + 0.25 * (1.0 - i / len(chain))) if i is not None else self.cfg.wide_discount
                    by_id[h.record.id] = Hit(h.record, h.score * w, dict(h.why, place=w))
            else:
                for h in self.engine.search(actor, Query(text=query, scopes=chain, kinds=kinds, k=k)):
                    by_id[h.record.id] = h
        hits = [h for h in by_id.values() if self._visible_hit(h, use_trust)]
        if self.opt(agent, "push", True):
            hits.extend(self._pushed_hits(agent, hits))
        if not use_trust:
            return self._collapse(hits, by_trust=False)
        if not _judges(self.engine):
            return self._collapse(hits, by_trust=True)
        judge = self.judge(actor, chain if not self.opt(agent, "wide", self.cfg.wide) else None)
        return self._collapse(self._lift_derived(hits, judge, kinds), by_trust=True, judge=judge)

    def judge(self, actor: Actor, chain: Optional[Sequence[str]] = None) -> "_Judge":
        """What may be shown to ``actor`` as the present value of a subject (one
        per context build; it memoises). ``chain``: only those scopes count
        (an agent without wide reads)."""
        return _Judge(self, actor, chain)

    def _lift_derived(self, hits: list[Hit], judge: "_Judge",
                      kinds: Optional[Sequence[str]] = None) -> list[Hit]:
        """Records that restate keyed facts (a task's result record links each
        fact it restates, see ``_on_finish``) follow those facts.

        * If a restated fact is no longer the present value of its key
          (superseded by a newer version, or outvoted by a more trusted claim
          in another scope, e.g. one whose task failed verification), the
          record carries a value the memory knows is stale or rejected: it
          is not shown.
        * Each restated key's present value is added as a hit with the
          record's score, so what the record matched leads to the current,
          versioned fact (with its own citation and trust), unless ``kinds``
          leaves that fact's kind out.
        * A record that is nothing but those facts (``restates_only``) is
          then redundant and is dropped; one with more to say stays."""
        out: dict[str, Hit] = {}
        lifted: list[Hit] = []
        for h in hits:
            r = h.record
            rest = [l.target for l in r.links if l.rel == RESTATES]
            if not rest:
                cur = out.get(r.id)
                if cur is None or h.score > cur.score:
                    out[r.id] = h
                continue
            fine = True
            for rid in rest:
                ck = judge.key_of(rid)
                if ck is None:
                    continue
                w = judge.winner(ck[1])
                if w is None or w.id != rid:
                    fine = False
                if w is not None:
                    lifted.append(Hit(w, h.score, dict(h.why, lifted=1.0)))
            # covered only if the facts it restates can take its place (a kinds filter may leave them out)
            only = isinstance(r.source, dict) and bool(r.source.get("restates_only")) and \
                (not kinds or all(w.kind in kinds for w in winners))
            if fine and not only:
                cur = out.get(r.id)
                if cur is None or h.score > cur.score:
                    out[r.id] = h
            else:
                self.stats["derived_hidden" if not fine else "derived_covered"] += 1
        for h in lifted:
            if (kinds and h.record.kind not in kinds) or not self._visible_hit(h, True):
                continue
            cur = out.get(h.record.id)
            if cur is None or h.score > cur.score:
                out[h.record.id] = h if cur is None else Hit(cur.record, h.score, dict(cur.why, lifted=1.0))
        return list(out.values())

    def _readable_scopes(self, actor: Actor) -> Optional[list[str]]:
        """The scopes ``actor`` may read, for a wide search: its own agent
        scope plus every non-agent scope with records that the access policy
        lets it read. The engine drops what an actor may not read after
        scoring; leaving other agents' private scopes out of the query
        instead means a swarm's thousands of private records are never
        scored, and cannot crowd readable ones out of the over-fetched
        candidates. None (search everything, as before) when agents may read
        each other's scopes, when ``readable_only`` is off, or when the
        engine cannot list its scopes."""
        if not self.cfg.readable_only or self._shared_scopes is None or self._agent_scopes_shared:
            return None
        own = f"agent:{actor.agent_id}"
        # which non-agent scopes are readable depends on the team, run, task
        # and capabilities, not on who the agent is
        ck = (actor.team, actor.run, actor.task, actor.caps, id(self.engine.access))
        hit = self._readable_cache.get(ck)
        if hit is None or hit[0] != self._scopes_version:
            access = self.engine.access
            readable = getattr(access, "readable", None)
            shared = []
            names = sorted(self._shared_scopes)
            try:
                shared = readable(actor, names) if callable(readable) else None
            except Exception:  # noqa: BLE001 - an odd scope name: check one by one below
                shared = None
            if shared is None:
                shared = []
                for sc in names:
                    try:
                        if access.can_read(actor, sc):
                            shared.append(sc)
                    except Exception:  # noqa: BLE001 - an odd scope name: leave it out
                        continue
            if len(self._readable_cache) > 50_000:
                self._readable_cache.clear()
            hit = self._readable_cache[ck] = (self._scopes_version, shared)
        return [own] + hit[1]

    def focus(self, text: str) -> str:
        """Query reduction for long queries (a whole task description): keep the
        terms that occur in memory and are not common (in at most an eighth of
        the records, or 64), rarest first, at most ``query_terms`` of them, in
        their original order. A common word carries little ranking signal but
        costs a scan of its whole posting list, so an unreduced task text makes
        every search as slow as the memory is large. Terms memory has never
        seen cannot match and are dropped too."""
        limit = int(self.cfg.query_terms or 0)
        index = self.engine.index
        df = getattr(index, "doc_freq", None)
        if limit <= 0 or not callable(df) or not text:
            return text
        size = len(index)
        toks = list(dict.fromkeys(_tokenize(text)))
        if size < 64 or len(toks) <= 4:
            return text
        cached = self._focus_cache.get(text)
        if cached is not None and cached[0] * 1.5 + 64 >= size:
            return cached[1]
        cutoff = max(64, size // 8)
        toks = [t for t in toks if t not in _STOPWORDS and t not in _MORE_STOPWORDS] or toks
        freq = {t: df(t) for t in toks}
        present = sorted((t for t in toks if freq[t] > 0), key=lambda t: (freq[t], toks.index(t)))
        keep = [t for t in present if freq[t] <= cutoff][:limit] or present[:3]
        out = " ".join(t for t in toks if t in set(keep)) or text
        if len(self._focus_cache) > 50_000:
            self._focus_cache.clear()
        self._focus_cache[text] = (size, out)
        return out

    def _pushed_hits(self, agent: Any, have: list[Hit]) -> list[Hit]:
        """Records pushed by the agent's interests (resolved to current heads)
        rank first: the agent asked for exactly these. Ones the search already
        found are lifted in place; the others are returned to be added."""
        pushed = self.pushed(agent)
        if not pushed:
            return []
        top = max((h.score for h in have), default=1.0) or 1.0
        boost = {"pushed": 1.0}
        found = {h.record.id: i for i, h in enumerate(have)}
        added: dict[str, Hit] = {}
        for rec in pushed.values():
            if rec.key is not None:
                head = self.engine.head(rec.scope, rec.key)
                if head is None:
                    continue
                rec = head
            if self.engine.is_forgotten(rec.id) or rec.id in added:
                continue
            i = found.get(rec.id)
            if i is not None:
                h = have[i]
                have[i] = Hit(h.record, max(h.score, top * 1.05), dict(h.why, **boost))
                continue
            h = Hit(rec, top * 1.05, dict(boost))
            if self._visible_hit(h, bool(self.opt(agent, "trust", True))):
                added[rec.id] = h
        return list(added.values())

    def _collapse(self, hits: list[Hit], by_trust: bool = True,
                  judge: Optional["_Judge"] = None) -> tuple[list[Hit], list[str]]:
        """One claim per key: the most trusted (then newest) one. With a
        ``judge`` the choice is made among *every* claim about the key the
        reader may read, not only those the search happened to find, so a
        rejected or outvoted claim is never shown just because the better one
        ranked lower; a key with differing claims is listed as disputed."""
        if not by_trust:
            hits = sorted(hits, key=lambda h: (-h.score, h.record.id))
            return [replace(h, record=self._display(h.record)) for h in hits], []
        best: dict[str, Hit] = {}
        rank: dict[str, tuple] = {}
        disputed: dict[str, int] = {}
        out: list[Hit] = []
        for h in sorted(hits, key=lambda h: (-h.score, h.record.id)):
            r = h.record
            if r.key is None or r.merge in ("counter", "set"):
                out.append(h)
                continue
            key = r.key
            if judge is not None:
                cur = best.get(key)
                if cur is not None:
                    if h.score > cur.score:
                        best[key] = Hit(cur.record, h.score, cur.why)
                    continue
                w = judge.winner(key)
                if w is None:
                    continue
                if judge.contested(key):
                    disputed[key] = 1
                if w.id != r.id:
                    h = Hit(w, h.score, dict(h.why, resolved=1.0))
                    if not self._visible_hit(h, True):
                        continue
                best[key] = h
                continue
            t = self.engine.trust(r.id)
            cand = (t, r.version, r.hlc)
            cur = best.get(key)
            if cur is None:
                best[key], rank[key] = h, cand
                continue
            disputed[key] = disputed.get(key, 0) + 1
            if cand > rank[key]:
                best[key], rank[key] = Hit(r, max(h.score, cur.score), h.why), cand
        out.extend(best.values())
        out.sort(key=lambda h: (-h.score, h.record.id))
        return [replace(h, record=self._display(h.record)) for h in out], sorted(disputed)

    def recall(self, agent: Any, query: str, budget_tokens: Optional[int] = None,
               kinds: Optional[Sequence[str]] = None, digests: bool = True,
               plain: bool = False) -> tuple[Any, list[str]]:
        """Packed context for ``query`` under ``budget_tokens``: (Packed, disputed keys)."""
        t0 = time.perf_counter()
        self.pump()
        ids = self.scope_ids(agent)
        hits, disputed = self.candidates(agent, query, kinds, ids=ids)
        ds = []
        if digests and self.opt(agent, "digests", True):
            for s in reversed(list(ids.chain())):
                d = self.consolidator.digest(s)
                if d is not None and scope_kind(s) != "agent" and isinstance(d.content, dict) \
                        and d.content.get("text"):
                    ds.append(d)
        budget = int(budget_tokens or self.cfg.recall_budget)
        judge = None
        if ds and _judges(self.engine):
            # digests summarise what lies outside the reader's chain too, so their lines are
            # judged against every scope the reader may read, also when its search is chain-only
            judge = self.judge(self.actor(agent, ids))
        hits = self._relevant(hits, query)
        packed = self.assemble(hits, ds, budget, judge, use_trust=bool(self.opt(agent, "trust", True)),
                               plain=plain, answered=bool(ds) and self.answered(query, hits))
        self._remember_shown(agent, packed)
        self.latencies.append(time.perf_counter() - t0)
        self.stats["recalls"] += 1
        return packed, disputed

    # -- what the reader needs, and no more ------------------------------------------------
    def plain(self, agent: Any) -> bool:
        """Does this agent get plain lines? (``context_style``; ``engram.style`` in its spec's meta wins)."""
        style = str(self.opt(agent, "style", self.cfg.context_style) or "auto")
        if style != "auto":
            return style == "plain"
        allow = getattr(getattr(agent, "spec", None), "tools", None)
        return allow is not None and not any(tool_allowed(t, allow) for t in CITING_TOOLS)

    def _relevant(self, hits: list[Hit], query: str = "") -> list[Hit]:
        """The budget is a ceiling, not a target: hits far below the best one (``min_relevance``) matched
        only common words. They cost tokens, and a small model reads them as part of the answer.

        "Far below the best" says nothing about a hit that is the only one to speak to something rare the
        query names: a query naming eight things is eight lookups, and one whose other words happen to be
        common scores low for that reason alone. So each rare term no strong hit covers keeps its best hit."""
        best = max((h.score for h in hits), default=0.0)
        floor = best * float(self.cfg.min_relevance or 0.0)
        if best <= 0 or floor <= 0:
            return hits
        keep = [h.score >= floor for h in hits]
        if not all(keep):
            open_terms = self._rare_terms(query)
            for h, k in zip(hits, keep):
                if k and open_terms:
                    open_terms -= self._terms_of(h)
            for i in sorted((i for i, k in enumerate(keep) if not k), key=lambda i: -hits[i].score):
                if not open_terms:
                    break
                got = open_terms & self._terms_of(hits[i])
                if got:
                    keep[i] = True
                    open_terms -= got
        return [h for h, k in zip(hits, keep) if k]

    @staticmethod
    def _terms_of(h: Hit) -> set:
        return set(_tokenize(f"{h.record.key or ''} {content_text(h.record)}"))

    def _rare_terms(self, query: str) -> set:
        """The terms of ``query`` that memory knows but few records hold: what the query is specifically about."""
        index = self.engine.index
        df = getattr(index, "doc_freq", None)
        if not callable(df) or not query:
            return set()
        rare = max(2, len(index) // 8)
        return {t for t in _tokenize(self.focus(" ".join(query.split())[:4000]))
                if t not in _STOPWORDS and t not in _MORE_STOPWORDS and 0 < df(t) <= rare}

    def answered(self, query: str, hits: Sequence[Hit]) -> bool:
        """Does a hit speak to every rare term of the query that memory knows at all? Then the digests'
        general facts and events add nothing this query asked for (see :meth:`assemble`)."""
        want = self._rare_terms(query)
        if not want:
            return False
        have: set = set()
        for h in hits:
            have |= self._terms_of(h)
        return want <= have

    def assemble(self, hits: list[Hit], digests: Sequence[Record], budget: int,
                 judge: Optional["_Judge"] = None, use_trust: bool = True, *, plain: bool = False,
                 answered: bool = False) -> Packed:
        """The context block: the pyramid's digests and the ranked hits under
        one token budget. What it maximises is the facts the reader needs per
        token, so:

        * **Raw beats summary when it fits.** If every hit the search found
          fits the budget, all of them go in and the digests get only what
          is left. Otherwise the *strong* hits (at least half the best score)
          are reserved first and the digests get at most ``digest_share``
          (60 %) of the rest, as :func:`polis.engram.recall.pack` does.
        * **Digests are read line by line, live.** Each digest line is
          checked against the memory as it is now (``_digest_lines``): a fact
          that was superseded or outvoted since the digest was written shows
          its key's present value instead, a refuted alternative of a
          dispute is left out, every line carries the trust of the record it
          cites (not the digest's own), and a line restating a fact already
          in context (a hit, or a line of an outer digest) is skipped, so the
          same fact never costs twice.
        * Hits whose record a digest line already shows are not repeated.
        * **An answered query needs no summary.** With ``answered`` (every
          rare term of the query is covered by a strong hit) digests give only
          their open items and how-to, not facts and events about other things.
        * ``plain``: lines without citations, for an agent with no tool that
          takes one."""
        trust = self.engine.trust
        render, cost_of = (plain_line, plain_cost) if plain else (render_line, item_cost)
        if not digests or judge is None:
            ds = [replace(d, content=d.content.get("text")) for d in digests if isinstance(d.content, dict)]
            return pack(hits, budget, digests=ds, trust=trust, plain=plain)
        budget = max(0, int(budget))
        rendered = [render(h.record, trust, 400) for h in hits]
        costs = [cost_of(h.record, ln, sh) for h, (ln, sh) in zip(hits, rendered)]
        hh = _tokens_of(HITS_HEADING) if hits else 0
        total = sum(costs) + hh
        if total <= budget:
            reserved = list(hits)
            cap = budget - total
        else:
            best = max((h.score for h in hits), default=0.0)
            reserved, room = [], 0
            for i in sorted(range(len(hits)), key=lambda i: -hits[i].score):
                if best <= 0 or hits[i].score < STRONG_SHARE * best or room + costs[i] > budget:
                    break
                reserved.append(hits[i])
                room += costs[i]
            cap = max(0, min(int(budget * DIGEST_SHARE), budget - room - (hh if reserved else 0)))
        seen_ids = {h.record.id for h in reserved}
        seen_keys = {h.record.key for h in reserved if h.record.key and h.record.merge not in ("counter", "set")}
        lines, used, shown, used_ds = self._digest_lines(digests, cap, seen_ids, seen_keys, judge, use_trust,
                                                             plain, answered)
        rest = [h for h in hits if h.record.id not in shown]
        p = pack(rest, budget - used, trust=trust, plain=plain, header=not plain or bool(lines))
        context = "\n".join(lines + ([p.context] if p.context else []))
        return Packed(hits=p.hits, context=context, tokens=used + p.tokens, budget=budget, dropped=p.dropped,
                      digests=used_ds)

    def _digest_lines(self, digests: Sequence[Record], cap: int, seen_ids: set, seen_keys: set,
                      judge: "_Judge", use_trust: bool = True, plain: bool = False,
                      answered: bool = False) -> tuple[list[str], int, set, list[Record]]:
        """Render digests (outermost first) line by line under ``cap`` tokens,
        as checked against the memory now. Returns (lines, tokens used, ids
        of the records the lines show, digests that contributed)."""
        lines: list[str] = []
        used = 0
        shown: set[str] = set()
        used_ds: list[Record] = []
        heading = _tokens_of(DIGEST_HEADING)
        min_trust = self.cfg.min_trust if use_trust else 0.0
        for d in digests:
            hdr = "" if plain else f"[{short_id(d.id)} {d.scope} digest]"
            mine: list[str] = []
            for line, rid, key in self._digest_items(d, judge, min_trust, plain, answered):
                if rid in seen_ids or (key is not None and key in seen_keys):
                    continue
                cost = _tokens_of(line) + (0 if mine or not hdr else _tokens_of(hdr)) + (0 if lines or mine else heading)
                if used + cost > cap:
                    continue
                used += cost
                mine.append(line)
                seen_ids.add(rid)
                shown.add(rid)
                if key is not None:
                    seen_keys.add(key)
            if mine:
                if not lines:
                    lines.append(DIGEST_HEADING)
                if hdr:
                    lines.append(hdr)
                lines.extend(mine)
                used_ds.append(d)
        return lines, used, shown, used_ds

    def _digest_items(self, d: Record, judge: "_Judge", min_trust: float, plain: bool = False,
                      answered: bool = False):
        """(line, cited record id, key or None) for each line of a digest, in
        the digest's order (facts, open items, how-to, events), as the
        memory stands now (see :meth:`assemble`)."""
        c = d.content if isinstance(d.content, dict) else {}
        trust = self.engine.trust
        for section, field_name in (("fact", "facts"), ("open", "open"), ("procedure", "procedures"),
                                    ("episode", "episodes")):
            if answered and section in ("fact", "episode"):
                continue
            for x in c.get(field_name) or ():
                rid = x.get("id")
                if not rid:
                    continue
                body = str(x.get("text") or "")
                where = x.get("scope")
                key = None
                if section in ("fact", "procedure"):
                    ck = judge.key_of(rid)
                    if ck is not None:
                        key = ck[1]
                        w = judge.winner(key)
                        if w is None:
                            # no claim about the key in a scope the reader may read itself: a digest
                            # still carries what was summarised up to it, if it is still current
                            if not judge.current(rid) or judge.refuted(rid):
                                continue
                        elif w.id != rid:         # superseded or outvoted since the digest was written
                            body = f"{key}: {_clip(content_text(w), 140)}"
                            rid, where = w.id, w.scope
                    elif not judge.current(rid):
                        continue
                elif not judge.current(rid):
                    continue
                elif section == "episode" and judge.restates(rid):
                    continue                       # a restatement of facts: the facts are the canonical form
                t = trust(rid)
                if t < min_trust:
                    continue
                extra = []
                if section == "fact" and rid == x.get("id") and int(x.get("n") or 1) > 1:
                    extra.append(f"{int(x['n'])} agree")
                if section == "episode" and int(x.get("n") or 1) > 1:
                    extra.append(f"x{int(x['n'])}")
                if where and where != d.scope:
                    extra.append(str(where))
                if plain:
                    line = f"- {plain_body(key, body)}"
                else:
                    line = (f"- {body}" + (f" ({', '.join(extra)})" if extra else "")
                            + f" [{short_id(rid)} trust {t:.2f}]")
                alts = []
                for alt in x.get("disputed") or ():
                    aid = alt.get("id")
                    if not aid or aid == rid or not judge.current(aid) or judge.refuted(aid):
                        continue
                    ta = trust(aid)
                    if ta < min_trust:
                        continue
                    alts.append(_clip(str(alt.get("value", "")), 60) if plain else
                                f"{_clip(str(alt.get('value', '')), 60)} @{alt.get('scope', '?')} "
                                f"[{short_id(aid)} trust {ta:.2f}]")
                if alts:
                    line += " DISPUTED vs " + "; ".join(alts[:3])
                yield line, rid, key

    def _remember_shown(self, agent: Any, packed: Any) -> None:
        m = _meta(agent)
        shown = m.setdefault("engram.shown", OrderedDict())
        for h in packed.hits:
            shown[h.record.id] = None
        for d in packed.digests:
            shown[d.id] = None
            if isinstance(d.content, dict):
                for rid in d.content.get("cites") or ():
                    shown[rid] = None
        while len(shown) > 2000:
            shown.popitem(last=False)
        m["engram.last_recall"] = [h.record.id for h in packed.hits]

    def context(self, agent: Any) -> str:
        """The automatic ``engram`` prompt section for this turn."""
        if not self.cfg.auto_context or not self.enabled(agent):
            return ""
        m = _meta(agent)
        query = m.get("engram.query") or ""
        plain = self.plain(agent)
        header = PLAIN_HEADER if plain else HEADER
        parts = [header]
        restored = m.get("engram.restored")
        if restored:
            parts.append(restored)
        header_cost = (len(header) + 1) // 4 + 1
        budget = max(50, self.cfg.budget_tokens - header_cost - 12)
        key = None
        if self.cfg.context_cache:
            # The section is a pure function of what this agent may read and of
            # its own query, capsule, pushed records and budget. Turns of one
            # agent usually see the same memory (other agents' private scopes
            # do not count), so it is computed again only when one of those
            # changed: same text as a fresh recall, without the search.
            pushed = self.pushed(agent) if m.get("engram.interests") else None
            key = (self.generation(f"agent:{self.principal(agent)}"), query, restored, budget,
                   tuple(pushed) if pushed else (), self.scope_ids(agent),
                   tuple(self.opt(agent, o, None) for o in ("wide", "push", "trust", "digests", "style")))
            hit = m.get("engram.context_cache")
            if isinstance(hit, tuple) and len(hit) == 3 and hit[0] == key:
                self._remember_shown(agent, hit[1])
                self.stats["context_cached"] += 1
                return hit[2]
        packed, disputed = self.recall(agent, query, budget_tokens=budget, plain=plain)
        if packed.context:
            parts.append(packed.context)
        if disputed:
            note = "Disputed (only the most trusted claim is shown): " + ", ".join(disputed[:8])
            if len(disputed) > 8:
                note += f" (+{len(disputed) - 8} more)"
            parts.append(note)
        text = "" if len(parts) == 1 else "\n\n".join(parts)
        if key is not None:
            m["engram.context_cache"] = (key, packed, text)
        return text

    # -- pins ----------------------------------------------------------------------------
    def pins(self, agent: Any) -> Pins:
        m = _meta(agent)
        p = m.get("engram.pins")
        if not isinstance(p, Pins):
            p = m["engram.pins"] = Pins(self.engine)
        return p

    def resolve_ids(self, agent: Any, refs: Iterable[str]) -> tuple[list[str], list[str]]:
        """Full record ids for refs as shown in context (``m_ab12..``, ``[ab12cd]``, or full)."""
        shown = list((_meta(agent).get("engram.shown") or {}).keys())
        found, missing = [], []
        for ref in refs:
            r = str(ref).strip().strip("[]").rstrip(".").strip()
            if not r:
                continue
            if r.startswith("m_") and len(r) >= 34:
                if self.engine.get(r) is not None:
                    found.append(r)
                else:
                    missing.append(ref)
                continue
            if r.startswith("m_"):
                matches = [i for i in shown if i.startswith(r)]
            else:
                matches = [i for i in shown if i[2:].startswith(r)]
            if len(matches) == 1:
                found.append(matches[0])
            elif matches:
                found.append(matches[-1])     # the most recently shown
            else:
                missing.append(ref)
        return list(dict.fromkeys(found)), missing

    # -- interests and inbox ---------------------------------------------------------------
    def pushed(self, agent: Any) -> "OrderedDict[str, Record]":
        """Drain the principal's inbox into the agent's pushed buffer and return it."""
        m = _meta(agent)
        buf = m.get("engram.pushed")
        if not isinstance(buf, OrderedDict):
            buf = m["engram.pushed"] = OrderedDict()
        if not m.get("engram.interests"):
            return buf
        self.pump()
        for d in self.interests.inbox(self.principal(agent)).drain():
            buf[d.record.id] = d.record
            buf.move_to_end(d.record.id)
        while len(buf) > self.cfg.pushed_max:
            buf.popitem(last=False)
        return buf

    def register_interest(self, agent: Any, query: str, entities: Iterable[str] = (),
                          min_score: Optional[float] = None, persist: bool = False) -> str:
        """Register a standing query for the agent's principal. It is dropped when
        the agent's run finishes, unless ``persist`` (kept across the agent's
        later runs; still dropped when the service closes)."""
        ids = self.scope_ids(agent)
        iid = self.interests.register(ids.principal, query, entities=tuple(entities), min_score=min_score)
        m = _meta(agent)
        m.setdefault("engram.interests", []).append(iid)
        if not persist:
            m.setdefault("engram.interests_run", []).append(iid)
        return iid

    # -- capsules ------------------------------------------------------------------------
    def save_capsule(self, agent: Any, reason: str = "checkpoint") -> Optional[Record]:
        ids = self.scope_ids(agent)
        if not ids.task:
            return None
        actor = self.actor(agent, ids)
        m = _meta(agent)
        pins = m.get("engram.pins")
        cap = make_capsule(self.engine, actor, ids.task, list(ids.chain()), recall_query=None,
                           budget_tokens=self.cfg.capsule_budget,
                           pins=pins if isinstance(pins, Pins) else None,
                           digest_lookup=self.consolidator.digest)
        ident = getattr(agent, "identity", None)
        if callable(getattr(ident, "sign", None)):
            cap = sign_capsule(cap, ident.sign, signer=ids.principal)
        lease = _lease(agent)
        fence = getattr(lease, "fence", None) if lease is not None and getattr(lease, "task_id", None) == ids.task \
            else None
        rec = save_capsule(self.engine, actor, cap, fence=fence)
        m["engram.dirty"] = False
        m["engram.capsule_saved"] = rec.id
        self.stats["capsules"] += 1
        self.stats[f"capsules_{reason}"] += 1
        return rec

    def restore(self, agent: Any) -> Optional[str]:
        """Restore the capsule a predecessor left for the agent's task, if any."""
        ids = self.scope_ids(agent)
        if not ids.task:
            return None
        cap = load_capsule(self.engine, ids.task)
        if cap is None:
            return None
        if not cap.intact():
            log.warning("engram: capsule for %s does not match its hash; not restored", ids.task)
            self.stats["capsules_corrupt"] += 1
            return None
        if cap.sig:
            pub = self._pubkey(cap.signer or cap.agent_id, cap.epoch)
            if pub is not None and not verify_capsule(cap, pub):
                log.warning("engram: capsule signature for %s is invalid; not restored", ids.task)
                self.stats["capsules_bad_sig"] += 1
                return None
        text = restore_context(cap)
        m = _meta(agent)
        m["engram.restored"] = text
        m["engram.restored_capsule"] = cap.hash
        pins = self.pins(agent)
        for p in cap.pins:
            pins.pin(p)
        self.stats["restored"] += 1
        return text

    def _pubkey(self, agent_id: str, epoch: int) -> Optional[bytes]:
        polis = self.ctx.get("polis")
        reg = getattr(polis, "registry", None)
        if reg is None:
            return None
        try:
            return reg.pubkey(agent_id, epoch)
        except Exception:  # noqa: BLE001
            return None

    def board_fence_check(self, actor: Actor, task_id: str, fence: int) -> None:
        """Refuse a write whose fence is below the board's current fence for the task."""
        polis = self.ctx.get("polis")
        board = getattr(polis, "board", None)
        if board is None:
            return
        try:
            row = board.task(task_id)
        except Exception:  # noqa: BLE001 - the board being unreadable must not block memory
            return
        cur = (row or {}).get("fence")
        if cur is not None and int(cur) > int(fence):
            raise Fenced(f"task {task_id}: your lease (fence {fence}) was taken over (board fence {cur})")

    # -- outcomes ------------------------------------------------------------------------
    def on_verdict(self, task_id: str, passed: bool) -> int:
        ids = list(self._task_pins.pop(task_id, []))
        written = self._task_written.pop(task_id, [])
        if self.cfg.outcome_on_writes:
            ids += written
        ids = list(dict.fromkeys(ids))
        if ids:
            self.engine.record_outcome(ids, bool(passed), task_id)
            self.stats["outcomes"] += 1
        return len(ids)

    def keep_for_verdict(self, task_id: str, pins: Iterable[str]) -> None:
        if pins:
            self._task_pins.setdefault(task_id, []).extend(pins)

    # -- consolidation ---------------------------------------------------------------------
    def tick(self, max_writes: Optional[int] = None) -> dict:
        """Consolidate dirty scopes, innermost first, at most ``max_writes`` digests."""
        self.pump()
        limit = int(max_writes if max_writes is not None else self.cfg.consolidate_max_writes)
        system = self.engine.system
        written = unchanged = 0
        t0 = time.perf_counter()
        progress = True
        while self._dirty and written < limit and progress:
            progress = False
            for s in sorted(self._dirty, key=lambda x: (_depth(x), x)):
                if written >= limit:
                    break
                if s not in self._dirty:
                    continue
                if scope_kind(s) == "agent":
                    self._dirty.pop(s, None)
                    continue
                parent = self.parent_of.get(s) or ("org" if scope_kind(s) == "team" else None)
                prev = self.consolidator.digest(s)
                kids = list(self._children.get(s, {}).values())
                try:
                    rec = self.consolidator.consolidate(s, system, parent=parent, children=kids)
                except EngramError:
                    log.exception("engram: consolidating %s failed", s)
                    self._dirty.pop(s, None)
                    continue
                self._dirty.pop(s, None)
                progress = True
                if prev is not None and rec.id == prev.id:
                    unchanged += 1
                    continue
                written += 1
                self._own_digests[rec.id] = None
                while len(self._own_digests) > 100_000:
                    self._own_digests.popitem(last=False)
                if parent:
                    self._children.setdefault(parent, {})[s] = rec
                    self._dirty[parent] = self._dirty.get(parent, 0) + 1
        self.new_since_tick = 0
        out = {"written": written, "unchanged": unchanged, "remaining": len(self._dirty),
               "seconds": round(time.perf_counter() - t0, 4)}
        self.stats["digests"] += written
        self.stats["ticks"] += 1
        self.last_tick = out
        return out

    def settle(self, max_ticks: int = 100) -> dict:
        """Tick until nothing is dirty (or ``max_ticks``)."""
        total = {"written": 0, "unchanged": 0, "ticks": 0}
        for _ in range(max_ticks):
            out = self.tick()
            total["written"] += out["written"]
            total["unchanged"] += out["unchanged"]
            total["ticks"] += 1
            if not out["remaining"]:
                break
        total["remaining"] = len(self._dirty)
        return total

    def consolidate_all(self, max_writes: int = 500) -> dict:
        """The Consolidator's full ``consolidate_tree`` from ``org`` over ``parent_of``."""
        roots = ["org"] + sorted({p for p in self.parent_of.values() if p not in self.parent_of and p != "org"})
        out = self.consolidator.consolidate_tree(roots, self.engine.system, max_writes=max_writes)
        for rec in out["written"]:
            self._own_digests[rec.id] = None
        return out

    async def run_consolidation(self) -> None:
        every_s = max(0.05, float(self.cfg.consolidate_every_s))
        last = time.monotonic()
        while True:
            await asyncio.sleep(min(0.25, every_s))
            try:
                self.pump()
                due_n = self.cfg.consolidate_every_n and self.new_since_tick >= self.cfg.consolidate_every_n
                due_t = time.monotonic() - last >= every_s and self._dirty
                if due_n or due_t:
                    self.tick()
                    last = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the loop must survive one bad tick
                log.exception("engram: consolidation tick failed")

    # -- reporting -----------------------------------------------------------------------
    def latency(self) -> dict:
        xs = list(self.latencies)
        return {"n": len(xs), "p50_ms": round(_percentile(xs, 0.5) * 1000, 3),
                "p95_ms": round(_percentile(xs, 0.95) * 1000, 3),
                "max_ms": round(max(xs) * 1000, 3) if xs else 0.0}

    def report(self) -> dict:
        return {"engine": self.engine.stats(), "service": dict(self.stats), "latency": self.latency(),
                "interests": len(self.interests), "scopes_known": len(self.parent_of),
                "dirty": len(self._dirty), "last_tick": self.last_tick}

    def detach(self) -> None:
        """Stop listening to the engine without closing it (it belongs to someone else)."""
        try:
            self._sub.close()
        except Exception:  # noqa: BLE001
            pass
        if self._writer is not None:
            self._writer.shutdown(wait=True)
            self._writer = None

    def close(self) -> None:
        self.detach()
        if self._writer is not None:
            self._writer.shutdown(wait=True)
            self._writer = None
        self.engine.close()


#: share of the best score at which a hit is *strong* (as in polis.engram.recall.STRONG_HIT)
STRONG_SHARE = 0.5
#: most of the budget digests may take when the hits do not all fit (as pack's digest_share)
DIGEST_SHARE = 0.6


def _tokens_of(text: str) -> int:
    return max(1, -(-(len(text) + 1) // 4))


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _judges(engine: Any) -> bool:
    """Whether the engine can say what is presently true (claims across scopes)."""
    return all(callable(getattr(engine, n, None)) for n in ("claims", "key_of", "current", "refuted"))


class _Judge:
    """What one reader may be shown as the *present* value of a subject,
    for one context build (memoised). A keyed subject's present value is the
    most trusted (then newest) current head of the key among the scopes the
    reader may read: a superseded version is never it, nor a claim outvoted
    by a better one, wherever the search ranked the two, nor a claim the
    verifier has refuted (``Engram.refuted``), even when nothing opposes it."""

    def __init__(self, svc: "EngramService", actor: Actor, chain: Optional[Sequence[str]] = None):
        self.svc = svc
        self.engine = svc.engine
        self.actor = actor
        self.chain = set(chain) if chain is not None else None
        self._read: dict[str, bool] = {}
        self._win: dict[str, Optional[Record]] = {}
        self._contested: dict[str, bool] = {}
        self._restates: dict[str, bool] = {}

    def readable(self, scope: str) -> bool:
        v = self._read.get(scope)
        if v is None:
            if self.chain is not None:
                v = scope in self.chain
            else:
                try:
                    v = bool(self.engine.access.can_read(self.actor, scope))
                except Exception:  # noqa: BLE001 - an odd scope name: not readable
                    v = False
            self._read[scope] = v
        return v

    def key_of(self, record_id: str) -> Optional[tuple[str, str]]:
        return self.engine.key_of(record_id)

    def current(self, record_id: str) -> bool:
        return self.engine.current(record_id)

    def refuted(self, record_id: str) -> bool:
        return self.engine.refuted(record_id)

    def winner(self, key: str) -> Optional[Record]:
        if key in self._win:
            return self._win[key]
        trust = self.engine.trust
        best, rank = None, None
        claims = []
        for c in self.engine.claims(key):
            if c.tombstone or c.kind == "digest" or c.key == CAPSULE_KEY or is_system(c) \
                    or not self.readable(c.scope):
                continue
            claims.append(c)
            if self.engine.refuted(c.id):
                continue                  # known to be wrong: never the present value, even unopposed
            cand = (trust(c.id), c.version, c.hlc)
            if rank is None or cand > rank:
                best, rank = c, cand
        self._win[key] = best
        self._contested[key] = best is not None and any(c.content != best.content for c in claims)
        return best

    def contested(self, key: str) -> bool:
        if key not in self._contested:
            self.winner(key)
        return self._contested.get(key, False)

    def restates(self, record_id: str) -> bool:
        """Whether a record restates keyed facts (a task's result record)."""
        v = self._restates.get(record_id)
        if v is None:
            rec = self.svc.record(record_id)
            v = self._restates[record_id] = rec is not None and any(l.rel == RESTATES for l in rec.links)
        return v


# -- tools ---------------------------------------------------------------------------------

class EngramTools:
    def __init__(self, get: Callable[[], Optional[EngramService]]):
        self.get = get

    def _svc(self, inv: ToolInvocation) -> tuple[Optional[EngramService], Optional[ToolResult]]:
        svc = self.get()
        if svc is None:
            return None, _err("Engram is not loaded")
        if inv.agent is None:
            return None, _err("Engram tools need a calling agent")
        return svc, None

    @staticmethod
    def _lost(agent: Any, e: Exception) -> ToolResult:
        m = _meta(agent)
        m["polis.lease_lost"] = True
        return _err(f"{e}; your lease is no longer current, so stop and do not retry", fenced=True, stop=True)

    async def recall(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        query = str(args.get("query") or "").strip()
        if not query:
            return _err("query is required")
        kinds = args.get("kinds")
        if isinstance(kinds, str):
            kinds = [kinds]
        if kinds:
            wrong = [k for k in kinds if k not in KINDS]
            if wrong:
                return _err(f"unknown kinds {wrong}; use {list(KINDS)}")
        try:
            budget = int(args.get("budget_tokens") or svc.cfg.recall_budget)
        except (TypeError, ValueError):
            return _err("budget_tokens must be an integer")
        packed, disputed = svc.recall(inv.agent, query, budget, kinds=kinds)
        text = packed.context or "(nothing in memory matches)"
        if disputed:
            text += "\nDisputed (only the most trusted claim is shown): " + ", ".join(disputed)
        return ToolResult(text, data={"ids": [h.record.id for h in packed.hits], "tokens": packed.tokens,
                                      "dropped": packed.dropped, "disputed": disputed,
                                      "digests": [d.scope for d in packed.digests]})

    async def remember(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        if "content" not in args or args.get("content") in (None, ""):
            return _err("content is required (text or JSON)")
        key = args.get("key") or None
        try:
            expected = args.get("expected_version")
            expected = None if expected is None else int(expected)
            importance = float(args.get("importance", 0.5))
        except (TypeError, ValueError):
            return _err("expected_version must be an integer and importance a number")
        ents = args.get("entities") or ()
        if isinstance(ents, str):
            ents = [ents]
        # Versions are the harness's job, not the model's: after a conflict showed this agent a key's
        # current value, the same write again (no expected_version) replaces exactly that version. If
        # somebody else wrote in between, that is a new conflict, so nothing is lost unseen.
        shown = _meta(inv.agent).setdefault("engram.conflicts", {})
        slot = (str(args.get("scope") or ""), str(key), _jdump(args["content"]))
        if key and expected is None:
            expected = shown.pop(slot, None)
        implicit = "expected_version" not in args or args.get("expected_version") is None
        try:
            rec = svc.remember(inv.agent, args["content"], kind=args.get("kind") or None, key=key,
                               scope=args.get("scope") or None, importance=importance,
                               entities=[str(e) for e in ents], expected=expected,
                               merge=args.get("merge") or None)
        except Conflict as e:
            cur = e.current
            if cur is None:
                return _err(f"conflict on {e.key}: you expected version {e.expected} but the key does not "
                            "exist; write again with expected_version 0", conflict=True, current_version=0)
            if implicit:
                if len(shown) > 200:
                    shown.clear()
                shown[slot] = cur.version
                return ToolResult(
                    f"conflict: {e.key} already says: {_jdump(cur.content)} (version {cur.version}, by "
                    f"{cur.writer}). To replace it with yours, send the same write again. To keep it, do nothing.",
                    is_error=True, data=_rec_brief(cur, svc.engine.trust(cur.id)),
                    meta={"conflict": True, "current_version": cur.version})
            return ToolResult(
                f"conflict on {e.scope}/{e.key}: you expected version {e.expected}, the current version is "
                f"{cur.version} (by {cur.writer}): {_jdump(cur.content)}. If yours should replace it, write "
                f"again with expected_version {cur.version}.",
                is_error=True, data=_rec_brief(cur, svc.engine.trust(cur.id)),
                meta={"conflict": True, "current_version": cur.version})
        except Fenced as e:
            return self._lost(inv.agent, e)
        except Denied as e:
            return _err(f"denied: {e}")
        except (ValueError, EngramError) as e:
            return _err(str(e))
        return _ok({"id": rec.id, "scope": rec.scope, "key": rec.key, "version": rec.version,
                    "replaces": rec.replaces})

    async def pin(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        refs = args.get("record_ids") or args.get("ids") or []
        if isinstance(refs, str):
            refs = [refs]
        found, missing = svc.resolve_ids(inv.agent, refs)
        pins = svc.pins(inv.agent)
        for rid in found:
            pins.pin(rid)
        _meta(inv.agent)["engram.dirty"] = True
        return _ok({"pinned": found, "unknown": missing, "total": len(pins)})

    async def open_item(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        text = str(args.get("text") or "").strip()
        if not text:
            return _err("text is required")
        agent = inv.agent
        ids = svc.scope_ids(agent)
        scope = svc.resolve_scope(agent, ids, None, keyed=False)
        lease = _lease(agent)
        kw = {}
        if lease is not None and getattr(lease, "fence", None) is not None:
            kw = {"task_id": lease.task_id, "fence": lease.fence}
        try:
            rec = open_item(svc.engine, svc.actor(agent, ids), scope, text, importance=0.7,
                            confidence=svc.cfg.default_confidence, **kw)
        except Fenced as e:
            return self._lost(agent, e)
        except (Denied, ValueError, EngramError) as e:
            return _err(str(e))
        if ids.task:
            svc._task_written.setdefault(ids.task, []).append(rec.id)
        _meta(agent)["engram.dirty"] = True
        _meta(agent).setdefault("engram.shown", OrderedDict())[rec.id] = None
        svc.pump()
        return _ok({"id": rec.id, "scope": rec.scope})

    async def close_item(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        agent = inv.agent
        found, missing = svc.resolve_ids(agent, [args.get("id") or ""])
        if not found:
            return _err(f"unknown open item {args.get('id')!r}")
        target = svc.engine.get(found[0])
        ids = svc.scope_ids(agent)
        lease = _lease(agent)
        kw = {}
        if lease is not None and getattr(lease, "fence", None) is not None:
            kw = {"task_id": lease.task_id, "fence": lease.fence}
        try:
            rec = close_item(svc.engine, svc.actor(agent, ids), target.scope, target.id,
                             str(args.get("note") or "closed"), **kw)
        except Fenced as e:
            return self._lost(agent, e)
        except (Denied, ValueError, EngramError) as e:
            return _err(str(e))
        _meta(agent)["engram.dirty"] = True
        svc.pump()
        return _ok({"id": rec.id, "closed": target.id})

    async def inbox(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        buf = svc.pushed(inv.agent)
        items = []
        for rec in buf.values():
            if rec.key is not None:
                rec = svc.engine.head(rec.scope, rec.key) or rec
            items.append(_rec_brief(rec, svc.engine.trust(rec.id)))
        buf.clear()
        return _ok({"items": items, "count": len(items)})

    async def interest(self, args: dict, inv: ToolInvocation) -> ToolResult:
        svc, bad = self._svc(inv)
        if bad:
            return bad
        query = str(args.get("query") or "").strip()
        ents = args.get("entities") or ()
        if isinstance(ents, str):
            ents = [ents]
        try:
            iid = svc.register_interest(inv.agent, query, [str(e) for e in ents], args.get("min_score"),
                                        persist=bool(args.get("persist")))
        except ValueError as e:
            return _err(str(e))
        return _ok({"interest": iid, "query": query})

    def tools(self) -> list[Tool]:
        S = {"type": "string"}
        return [
            Tool("recall",
                 "Search the collective memory (your task, run, team and org, plus other teams' work you may "
                 "read) and get the best memories that fit a token budget, each with a citation.",
                 {"type": "object", "properties": {
                     "query": S,
                     "budget_tokens": {"type": "integer", "minimum": 50},
                     "kinds": {"type": "array", "items": {"type": "string", "enum": list(KINDS)}}},
                  "required": ["query"]},
                 self.recall, permission="memory"),
            Tool("remember",
                 "Write a memory others can use. Without key it is an event in your task (kind episodic). With "
                 "key it is a versioned fact (kind semantic) shared with your run: pass expected_version = the "
                 "version you saw (0, the default, if you think it is new); on a conflict you get the current "
                 "value and version and decide whether to write again.",
                 {"type": "object", "properties": {
                     "content": {"description": "text or any JSON value"},
                     "kind": {"type": "string", "enum": [k for k in KINDS if k != "digest"]},
                     "key": {"type": "string", "description": "e.g. supplier/27AAB/status"},
                     "scope": {"type": "string", "description": "task | run | team | org | agent (default: "
                                                                 "task for events, run for keyed facts)"},
                     "importance": {"type": "number", "minimum": 0, "maximum": 1},
                     "entities": {"type": "array", "items": S},
                     "expected_version": {"type": "integer", "minimum": 0},
                     "merge": {"type": "string", "enum": ["lww", "counter", "set"]}},
                  "required": ["content"]},
                 self.remember, permission="memory"),
            Tool("pin",
                 "Record which memories (ids as shown in your context) you relied on; their trust follows "
                 "the verifier's verdict on your task.",
                 {"type": "object", "properties": {"record_ids": {"type": "array", "items": S}},
                  "required": ["record_ids"]},
                 self.pin, permission="memory"),
            Tool("open_item", "Record an open question, todo or blocker for your task.",
                 {"type": "object", "properties": {"text": S}, "required": ["text"]},
                 self.open_item, permission="memory"),
            Tool("close_item", "Close an open item by its id.",
                 {"type": "object", "properties": {"id": S, "note": S}, "required": ["id"]},
                 self.close_item, permission="memory"),
            Tool("inbox", "New memories pushed to you by your interests (and clear them).",
                 {"type": "object", "properties": {}},
                 self.inbox, permission="memory"),
            Tool("interest",
                 "Register a standing interest: new memories matching it are pushed to your inbox and "
                 "into your context.",
                 {"type": "object", "properties": {"query": S, "entities": {"type": "array", "items": S},
                                                   "min_score": {"type": "number"},
                                                   "persist": {"type": "boolean", "description":
                                                               "keep it after this run ends"}},
                  "required": []},
                 self.interest, permission="memory"),
        ]


# -- the plugin ------------------------------------------------------------------------------

def _setting(ctx: Any, key: str, default: Any = None) -> Any:
    settings = ctx.get("settings")
    if settings is None:
        return default
    try:
        v = settings.get(key, None)
    except Exception:  # noqa: BLE001
        return default
    return default if v is None else v


def _url(ctx: Any, cfg: Config) -> str:
    url = cfg.url or _setting(ctx, "engram.url")
    if url:
        return str(url)
    ws = getattr(ctx.root(), "workspace", None) or os.getcwd()
    path = os.path.join(ws, ".polis", "engram")
    os.makedirs(path, exist_ok=True)
    return path


class Plugin(_Plugin):
    """Provides ``engram``, the Engram tools, the ``engram`` prompt section and lifecycle hooks."""

    name = "engram"
    requires = ()
    provides = ("engram",)
    Config = Config

    def setup(self) -> None:
        ctx = self.ctx
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.config = cfg
        holder: dict = {}

        def fence_check(actor: Actor, task_id: str, fence: int) -> None:
            svc = holder.get("svc")
            if svc is not None and cfg.board_fence_check:
                svc.board_fence_check(actor, task_id, fence)

        shared = ctx.get(cfg.engine_service) if cfg.engine_service else None
        if shared is not None:
            # an embedding app (e.g. the Studio) owns the store; it keeps closing it
            engine = shared
            if engine.fence_check is None:
                engine.fence_check = fence_check
        else:
            engine = Engram.open(_url(ctx, cfg), shards=cfg.shards, durability=cfg.durability,
                                 fence_check=fence_check)
        svc = EngramService(ctx, cfg, engine)
        holder["svc"] = svc
        self.service = svc
        ctx.provide("engram", svc)
        ctx.effect(svc.close if shared is None else svc.detach)

        self.handlers = EngramTools(lambda: ctx.get("engram"))
        self._registered = False
        if ctx.get("tools") is not None:
            self._register_tools()
        else:
            ctx.on("harness/ready", lambda *_: self._register_tools())

        sp = ctx.get("system_prompt")
        if sp is not None:
            ctx.effect(sp.add(SECTION_KEY, self._section, PROMPT_ORDER))

        ctx.on("agent/start", self._on_start)
        ctx.on("agent/pre-step", self._on_pre_step)
        ctx.on("agent/finish", self._on_finish)
        ctx.on("board/event", self._on_board)

        if cfg.consolidate_every_s and cfg.consolidate_every_s > 0:
            try:
                asyncio.get_running_loop()
                ctx.task(svc.run_consolidation(), name="engram-consolidation")
            except RuntimeError:
                log.debug("engram: no running loop; background consolidation off")

    def _register_tools(self) -> None:
        tools = self.ctx.get("tools")
        if tools is None or self._registered:
            return
        self._registered = True
        for t in self.handlers.tools():
            self.ctx.effect(tools.register(t))

    # -- hooks ----------------------------------------------------------------------------
    def _section(self, agent: Any) -> str:
        svc = self.ctx.get("engram")
        if svc is None:
            return ""
        try:
            return svc.context(agent)
        except Exception:  # noqa: BLE001 - a memory failure must not break a turn
            log.exception("engram: context section failed")
            return ""

    def _on_start(self, agent: Any, input: Any = None, *_: Any) -> None:
        svc = self.ctx.get("engram")
        if svc is None or not svc.enabled(agent):
            return
        m = _meta(agent)
        text = _text_of(input)
        if text and not m.get("engram.query"):
            m["engram.query"] = text
        m["engram.run_writes_from"] = len(m.get("engram.written") or ())
        try:
            svc.note_topology(svc.scope_ids(agent))
            if "engram.restored" not in m:
                svc.restore(agent)
        except Exception:  # noqa: BLE001
            log.exception("engram: start hook failed")

    def _on_pre_step(self, agent: Any, step: int = 0, *_: Any) -> None:
        svc = self.ctx.get("engram")
        if svc is None or svc.cfg.checkpoint != "write" or not svc.enabled(agent):
            return
        m = _meta(agent)
        if not m.get("engram.dirty") or m.get("polis.lease_lost"):
            return
        try:
            svc.save_capsule(agent, "checkpoint")
        except Fenced:
            m["polis.lease_lost"] = True
            m["engram.dirty"] = False
        except Exception:  # noqa: BLE001
            m["engram.dirty"] = False
            log.exception("engram: checkpoint failed")

    async def _on_finish(self, agent: Any, result: Any = None, *_: Any) -> None:
        svc = self.ctx.get("engram")
        if svc is None or not svc.enabled(agent):
            return
        m = _meta(agent)
        status = getattr(result, "status", None)
        ids = svc.scope_ids(agent)
        lost = bool(m.get("polis.lease_lost")) or status in LOST_STATUSES
        try:
            if svc.cfg.record_results and status == "completed" and not lost:
                out = " ".join(str(getattr(result, "output", "") or "").split())
                if out:
                    name = getattr(getattr(agent, "spec", None), "name", "agent")
                    text = f"{name} finished: {out[:svc.cfg.result_chars]}"
                    parents, links, only = svc.result_provenance(agent, text)
                    session = getattr(agent, "session", None)
                    source = {"agent": getattr(agent, "id", None), "session": getattr(session, "id", None),
                              "task": ids.task}
                    if links:
                        source["restates_only"] = only
                    await svc.aremember(agent, text, kind="episodic", scope="task" if ids.task else "agent",
                                        importance=0.4, entities=[RESULT_ENTITY], parents=parents, links=links,
                                        source=source)
            if lost and ids.task and svc.cfg.checkpoint != "off":
                try:
                    svc.save_capsule(agent, "lost" if m.get("polis.lease_lost") else str(status))
                except Fenced:
                    svc.stats["capsules_fenced"] += 1
        except Fenced:
            m["polis.lease_lost"] = True
        except Exception:  # noqa: BLE001
            log.exception("engram: finish hook failed")
        pins = m.get("engram.pins")
        if ids.task and isinstance(pins, Pins) and len(pins):
            svc.keep_for_verdict(ids.task, pins.ids())
        dropped = set(m.pop("engram.interests_run", None) or ())
        for iid in dropped:
            svc.interests.unregister(iid)
        if dropped:
            left = [i for i in m.get("engram.interests") or () if i not in dropped]
            if left:
                m["engram.interests"] = left
            else:
                m.pop("engram.interests", None)

    def _on_board(self, ev: Any) -> None:
        if not isinstance(ev, dict) or ev.get("op") != "verdict" or not ev.get("task_id"):
            return
        svc = self.ctx.get("engram")
        if svc is None:
            return
        try:
            svc.on_verdict(str(ev["task_id"]), bool(ev.get("passed")))
        except Exception:  # noqa: BLE001
            log.exception("engram: verdict hook failed")


__all__ = ["Plugin", "Config", "EngramService", "EngramTools", "ScopeIds", "PROMPT_ORDER", "SECTION_KEY"]
