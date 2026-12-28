"""Subagents: spawn one child agent, or fan out to many in parallel.

Service ``subagents`` (``services.Subagents``) plus two model tools, ``task``
and ``fan_out`` (permission ``spawn``). See docs/ARCHITECTURE.md §6.

Design
------
A child is an ordinary agent built by the ``agents`` service with
``parent=<parent>``, its own session (``parent_session`` in its meta) and the
parent's workspace. The only thing this plugin adds is *policy*, and the
policy has one rule: **children only narrow**.

1. Resolve the spec (an ``AgentSpec`` or a preset name from
   ``agents.presets()``) and copy it, so presets are never mutated.
2. ``waterfall("subagent/spawn", SpawnRequest)`` lets listeners rewrite the
   request (route to another preset, add instructions, veto by raising or by
   not returning a ``SpawnRequest``).
3. Enforce the limits *after* the waterfall, so no listener can widen them:

   * depth: ``parent.depth + 1 <= max_depth``;
   * fan-in: at most ``max_children_per_agent`` children per parent over the
     parent's lifetime, and at most ``max_total`` children running at once in
     the whole harness. Over a limit the spawn is rejected with an
     ``AgentResult(status="error")`` rather than queued: a parent waiting on a
     slot while holding one could deadlock a deep tree;
   * tools: the child's list is intersected with the parent's (``None`` means
     "all"), patterns (``"fs_*"``) included; a child that may not spawn
     (``depth >= max_depth``) loses ``task`` and ``fan_out``;
   * cost: when the parent has ``max_cost``, the child's cap is
     ``min(spec.max_cost, child_cost_fraction * remaining)`` where
     ``remaining = parent.max_cost - parent.usage.cost - committed`` and
     ``committed`` is the sum of the caps of the parent's running children
     plus what its finished children actually spent. Siblings therefore can
     not jointly overspend the parent. Nothing left: ``budget_exceeded``.

4. Create the child; when the ``polis`` service exists, give it an identity
   spawned from the parent's (``polis.identity_for(child)``). Polis narrows
   capabilities and budget itself; a refusal over budget yields
   ``budget_exceeded`` and any other refusal ``error``; the child never runs
   without its identity.
5. Log ``subagent/spawned`` and ``subagent/finished`` in the parent's
   session, run the child as a tracked ``asyncio.Task`` and emit
   ``subagent/finished(parent_session_id, result)``.

Cancellation: every running child task is tracked under its parent. When the
coroutine waiting for a child is cancelled, the child is cancelled too and the
cancellation propagates. When ``parent.cancel()`` is called (the agent loop
only checks its flag between steps), this plugin's wrapper around the
parent's ``cancel`` cancels the running children at once, recursively; an
``agent/status`` = ``cancelled`` session event for the parent does the same.
The waiting tool call then returns ``cancelled`` results.

``fan_out`` runs jobs under an ``asyncio.Semaphore`` (``max_concurrency``),
returns results in job order, and turns an exception in one child into an
``AgentResult(status="error")`` without touching its siblings.

Config keys (``[subagents]`` settings override the plugin config):
``max_depth``, ``max_children_per_agent``, ``max_total``, ``max_concurrency``,
``child_cost_fraction``, ``result_chars``, ``register_tools``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from polis.kernel import Context, Plugin as BasePlugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import (EV_STATUS, EV_SUBAGENT, EV_SUBAGENT_DONE, AgentResult, AgentSpec,
                                SessionEvent, ToolResult, Usage)

log = logging.getLogger("polis.subagents")

SPAWN_TOOLS = ("task", "fan_out")
ROOT_KEY = "__root__"


@dataclass
class Config:
    max_depth: int = 3
    max_children_per_agent: int = 64
    max_total: int = 1024
    max_concurrency: int = 32
    child_cost_fraction: float = 0.5
    result_chars: int = 4000
    register_tools: bool = True


@dataclass
class SpawnRequest:
    """What ``subagent/spawn`` listeners see and may rewrite."""
    parent: Any
    spec: AgentSpec
    task: str
    meta: dict = field(default_factory=dict)


Job = Any  # tuple[AgentSpec | str, str] or {"agent": ..., "prompt": ...}


# -- narrowing helpers ---------------------------------------------------------

def _covers(pattern: str, name: str) -> bool:
    """Does ``pattern`` (exact name or ``prefix*``) allow ``name`` (which may
    itself be a pattern)?"""
    if pattern == name:
        return True
    if pattern.endswith("*"):
        prefix = pattern[:-1]
        base = name[:-1] if name.endswith("*") else name
        return base.startswith(prefix)
    return False


def narrow_tools(parent: Optional[list[str]], child: Optional[list[str]]) -> Optional[list[str]]:
    """Intersect two tool allow-lists (``None`` = everything). Never widens."""
    if parent is None:
        return None if child is None else list(dict.fromkeys(child))
    if child is None:
        return list(dict.fromkeys(parent))
    out: list[str] = []
    for c in child:
        if any(_covers(p, c) for p in parent):
            out.append(c)
        elif c.endswith("*"):
            # child pattern wider than the parent's entries: keep the parent's
            # entries that fall inside it
            out.extend(p for p in parent if _covers(c, p))
    return list(dict.fromkeys(out))


def _allows(allowed: Optional[list[str]], name: str) -> bool:
    return allowed is None or any(_covers(a, name) for a in allowed)


# -- the service ---------------------------------------------------------------

class SubagentService:
    """Implements ``services.Subagents``."""

    def __init__(self, ctx: Context, config: Config):
        self.ctx = ctx
        self.config = config
        self.running = 0                                  # children running, harness-wide
        self._spawned: dict[str, int] = {}               # parent key -> children ever spawned
        self._committed: dict[str, float] = {}           # parent key -> cost reserved/spent by children
        self._children: dict[str, dict[str, tuple[Any, asyncio.Task]]] = {}
        self._parents: dict[str, Any] = {}               # parent key -> parent agent
        self._wrapped: dict[str, tuple[Any, Any]] = {}   # parent key -> (agent, original cancel)
        self._closed = False

    # -- config -------------------------------------------------------------
    def setting(self, key: str) -> Any:
        default = getattr(self.config, key)
        settings = self.ctx.get("settings")
        if settings is not None:
            try:
                v = settings.get(f"subagents.{key}", None)
            except Exception:
                v = None
            if v is not None:
                return type(default)(v)
        return default

    # -- public API -----------------------------------------------------------
    async def spawn(self, parent: Any, spec: AgentSpec | str, task: str) -> AgentResult:
        """Create, run and return one child agent. Never raises for limits or
        failures (they come back as an ``AgentResult``); only cancellation of
        the caller propagates."""
        if self._closed:
            return _rejected("error", "subagents plugin is disposed")
        agents = self.ctx.get("agents")
        if agents is None:
            return _rejected("error", "no 'agents' service")
        try:
            resolved = self._resolve(agents, spec)
        except KeyError as e:
            return _rejected("error", str(e.args[0]) if e.args else str(e))
        try:
            req = await self.ctx.waterfall("subagent/spawn", SpawnRequest(parent, resolved, task))
        except Exception as e:
            return _rejected("error", f"spawn refused: {e}")
        if not isinstance(req, SpawnRequest):
            return _rejected("error", "spawn vetoed by a subagent/spawn listener")
        spec, task = req.spec, req.task
        if isinstance(spec, str):
            try:
                spec = self._resolve(agents, spec)
            except KeyError as e:
                return _rejected("error", str(e.args[0]) if e.args else str(e))
        spec = dataclasses.replace(spec, meta=dict(spec.meta or {}),
                                   tools=None if spec.tools is None else list(spec.tools))

        # -- limits (after the waterfall: listeners cannot widen) ----------
        pkey = _key(parent)
        depth = (getattr(parent, "depth", 0) + 1) if parent is not None else 0
        max_depth = self.setting("max_depth")
        if depth > max_depth:
            return _rejected("error", f"subagent depth {depth} exceeds max_depth {max_depth}")
        if parent is not None and self._spawned.get(pkey, 0) >= self.setting("max_children_per_agent"):
            return _rejected("error", f"agent {pkey} reached max_children_per_agent "
                                      f"({self.setting('max_children_per_agent')})")
        if self.running >= self.setting("max_total"):
            return _rejected("error", f"max_total ({self.setting('max_total')}) subagents already running")

        # tools: intersect with the parent's; no spawning past max_depth
        if parent is not None:
            spec.tools = narrow_tools(getattr(parent.spec, "tools", None), spec.tools)
        if depth >= max_depth:
            spec.tools = self._without_spawn_tools(spec.tools)

        # cost: a slice of what the parent has left
        reserve = 0.0
        pcap = getattr(getattr(parent, "spec", None), "max_cost", None) if parent is not None else None
        if pcap is not None:
            remaining = pcap - _cost(getattr(parent, "usage", None)) - self._committed.get(pkey, 0.0)
            if remaining <= 1e-12:
                return _rejected("budget_exceeded", f"parent {pkey} has no budget left for a subagent")
            slice_ = self.setting("child_cost_fraction") * remaining
            spec.max_cost = slice_ if spec.max_cost is None else min(spec.max_cost, slice_)
            reserve = spec.max_cost

        # -- create -----------------------------------------------------------
        session = None
        sessions = self.ctx.get("sessions")
        psession = getattr(parent, "session", None) if parent is not None else None
        if sessions is not None:
            meta = {"agent": spec.name, "title": task[:80], "depth": depth}
            if psession is not None:
                meta["parent_session"] = psession.id
            if parent is not None:
                meta["parent_agent"] = parent.id
            try:
                session = sessions.create(meta)
            except Exception:
                log.exception("could not create a subagent session")
                session = None
        workspace = getattr(parent, "workspace", None) if parent is not None else None
        if workspace is None:
            workspace = getattr(self.ctx.root(), "workspace", None)
        try:
            child = agents.create(spec, session=session, parent=parent, workspace=workspace)
        except Exception as e:
            return _rejected("error", f"could not create subagent: {type(e).__name__}: {e}")
        try:
            child.meta["subagent"] = {"parent": getattr(parent, "id", None), "task": task}
        except Exception:
            pass
        child_session_id = getattr(getattr(child, "session", None), "id", "") or ""

        polis = self.ctx.get("polis")
        if polis is not None:
            try:
                child.identity = await polis.identity_for(child)
            except Exception as e:
                status = "budget_exceeded" if "budget" in str(e).lower() else "error"
                return _rejected(status, f"no Polis identity for subagent: {e}", child_session_id)

        # -- bookkeeping -------------------------------------------------------
        self._spawned[pkey] = self._spawned.get(pkey, 0) + 1
        self._committed[pkey] = self._committed.get(pkey, 0.0) + reserve
        self.running += 1
        if parent is not None:
            self._parents[pkey] = parent
            self._hook_cancel(parent)
        _append(psession, EV_SUBAGENT, {"child_session": child_session_id, "agent": spec.name,
                                        "task": task, "child_agent": getattr(child, "id", ""),
                                        "depth": depth})

        t = asyncio.ensure_future(child.run(task))
        cid = getattr(child, "id", None) or str(id(child))
        self._children.setdefault(pkey, {})[cid] = (child, t)
        result: Optional[AgentResult] = None
        try:
            try:
                result = await t
            except asyncio.CancelledError:
                me = asyncio.current_task()
                if me is not None and me.cancelling():
                    # the caller is being cancelled: take the child down, propagate
                    _cancel_child(child, t)
                    _append(psession, EV_SUBAGENT_DONE, {
                        "child_session": child_session_id, "status": "cancelled", "output": "",
                        "cost": _cost(_usage(child)), "steps": getattr(child, "steps", 0),
                        "error": "parent cancelled"})
                    raise
                result = AgentResult("cancelled by parent", "cancelled", child_session_id,
                                     _usage(child), getattr(child, "steps", 0))
            except Exception as e:
                result = AgentResult("", "error", child_session_id, _usage(child),
                                     getattr(child, "steps", 0), error=f"{type(e).__name__}: {e}")
            if not isinstance(result, AgentResult):
                result = AgentResult(str(result), "completed", child_session_id, _usage(child),
                                     getattr(child, "steps", 0))
        finally:
            self.running -= 1
            kids = self._children.get(pkey, {})
            kids.pop(cid, None)
            if not kids:
                self._children.pop(pkey, None)
            spent = self._spent(child, result)
            self._committed[pkey] = self._committed.get(pkey, 0.0) - reserve + spent
        _append(psession, EV_SUBAGENT_DONE, {
            "child_session": result.session_id or child_session_id, "status": result.status,
            "output": result.output[: self.setting("result_chars")], "cost": result.usage.cost,
            "steps": result.steps, "error": result.error})
        self.ctx.emit("subagent/finished", getattr(psession, "id", ""), result)
        return result

    async def fan_out(self, parent: Any, jobs: Iterable[Job],
                      concurrency: Optional[int] = None) -> list[AgentResult]:
        """Run many children, at most ``concurrency`` at once; results come
        back in job order and one failure never cancels a sibling."""
        jobs = list(jobs)
        limit = max(1, int(concurrency or self.setting("max_concurrency")))
        sem = asyncio.Semaphore(limit)

        async def one(job: Job) -> AgentResult:
            async with sem:
                try:
                    spec, task = _job(job)
                    return await self.spawn(parent, spec, task)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    return _rejected("error", f"{type(e).__name__}: {e}")

        return list(await asyncio.gather(*(one(j) for j in jobs)))

    def children(self, parent: Any = None) -> list[Any]:
        """The running children of ``parent`` (``None``: top-level spawns)."""
        return [c for c, _ in self._children.get(_key(parent), {}).values()]

    def cancel_children(self, parent: Any) -> int:
        """Cancel every running child of ``parent`` (recursively, through the
        children's own wrapped ``cancel``). Returns how many were cancelled."""
        kids = list(self._children.get(_key(parent), {}).values())
        for child, t in kids:
            _cancel_child(child, t)
        return len(kids)

    # -- internals ------------------------------------------------------------
    def _resolve(self, agents: Any, spec: AgentSpec | str) -> AgentSpec:
        if isinstance(spec, AgentSpec):
            return spec
        presets = agents.presets() or {}
        if spec not in presets:
            raise KeyError(f"unknown agent preset {spec!r}; have {sorted(presets)}")
        return presets[spec]

    def _without_spawn_tools(self, tools: Optional[list[str]]) -> list[str]:
        if tools is None or any(t.endswith("*") for t in tools):
            reg = self.ctx.get("tools")
            names: list[str] = []
            if reg is not None:
                try:
                    names = [s.name for s in reg.specs(tools)]
                except Exception:
                    names = []
            if tools is not None:  # keep exact names even if not registered yet
                names += [t for t in tools if not t.endswith("*")]
            tools = names
        return [t for t in dict.fromkeys(tools) if t not in SPAWN_TOOLS]

    def _spent(self, child: Any, result: Optional[AgentResult]) -> float:
        c = _cost(result.usage) if result is not None else 0.0
        if c <= 0:
            c = _cost(_usage(child))
        if c <= 0:
            meter = self.ctx.get("cost")
            if meter is not None:
                try:
                    c = _cost(meter.total(getattr(child, "id", None)))
                except Exception:
                    c = 0.0
        return c

    def _hook_cancel(self, parent: Any) -> None:
        pkey = _key(parent)
        if pkey in self._wrapped:
            return
        original = getattr(parent, "cancel", None)
        if original is None:
            return

        def cancel(*a: Any, **kw: Any) -> Any:
            try:
                return original(*a, **kw)
            finally:
                self.cancel_children(parent)
        try:
            parent.cancel = cancel
        except Exception:  # slots or a frozen object: the status listener still works
            return
        self._wrapped[pkey] = (parent, original)

    def on_session_event(self, ev: SessionEvent) -> None:
        if getattr(ev, "type", None) != EV_STATUS or (ev.data or {}).get("status") != "cancelled":
            return
        for pkey, parent in list(self._parents.items()):
            if getattr(getattr(parent, "session", None), "id", None) == ev.session_id:
                self.cancel_children(parent)

    def close(self) -> None:
        """Undo everything: cancel every running child, restore wrapped
        ``cancel`` methods."""
        self._closed = True
        for kids in list(self._children.values()):
            for child, t in list(kids.values()):
                _cancel_child(child, t)
        for parent, original in self._wrapped.values():
            try:
                if "cancel" in getattr(parent, "__dict__", {}):
                    del parent.cancel
                if getattr(parent, "cancel", None) is not original:
                    parent.cancel = original
            except Exception:
                pass
        self._wrapped.clear()
        self._parents.clear()

    # -- model tools ------------------------------------------------------------
    def _format(self, labels: list[str], results: list[AgentResult]) -> ToolResult:
        n = self.setting("result_chars")
        parts, data = [], []
        total = Usage()
        for i, (label, r) in enumerate(zip(labels, results)):
            out = r.output or ""
            cut = out if len(out) <= n else out[:n] + f"\n... [truncated {len(out) - n} chars]"
            if r.error and r.status != "completed":
                cut = f"{cut}\n[error] {r.error[:500]}".strip()
            parts.append(f"### [{i}] {label} ({r.status}, session {r.session_id or '-'})\n{cut}")
            total = total + (r.usage or Usage())
            data.append({"index": i, "agent": label, "status": r.status, "session_id": r.session_id,
                         "output": r.output, "steps": r.steps, "cost": _cost(r.usage),
                         "error": r.error})
        parts.append(f"Total cost: ${total.cost:.4f} ({len(results)} subagent(s))")
        all_failed = bool(results) and all(r.status == "error" for r in results)
        return ToolResult("\n\n".join(parts), is_error=all_failed, data=data,
                          meta={"subagents": len(results), "cost": total.cost})

    async def tool_task(self, args: dict, inv: ToolInvocation) -> ToolResult:
        agent = str(args.get("agent") or "general")
        prompt = str(args.get("prompt") or "")
        if not prompt:
            return ToolResult("task: 'prompt' is required", is_error=True)
        r = await self.spawn(inv.agent, agent, prompt)
        return self._format([agent], [r])

    async def tool_fan_out(self, args: dict, inv: ToolInvocation) -> ToolResult:
        jobs = args.get("jobs")
        if not isinstance(jobs, list) or not jobs:
            return ToolResult("fan_out: 'jobs' must be a non-empty list of {agent, prompt}", is_error=True)
        norm: list[tuple[str, str]] = []
        for i, j in enumerate(jobs):
            if not isinstance(j, dict) or not j.get("prompt"):
                return ToolResult(f"fan_out: job {i} needs a 'prompt'", is_error=True)
            norm.append((str(j.get("agent") or "general"), str(j["prompt"])))
        conc = args.get("concurrency")
        try:
            conc = int(conc) if conc is not None else None
        except (TypeError, ValueError):
            conc = None
        results = await self.fan_out(inv.agent, norm, conc)
        return self._format([a for a, _ in norm], results)


def _key(agent: Any) -> str:
    if agent is None:
        return ROOT_KEY
    return getattr(agent, "id", None) or str(id(agent))


def _cost(u: Any) -> float:
    try:
        return float(getattr(u, "cost", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _usage(agent: Any) -> Usage:
    u = getattr(agent, "usage", None)
    return u if isinstance(u, Usage) else Usage()


def _rejected(status: str, error: str, session_id: str = "") -> AgentResult:
    return AgentResult("", status, session_id, Usage(), 0, error=error)  # type: ignore[arg-type]


def _job(job: Job) -> tuple[AgentSpec | str, str]:
    if isinstance(job, dict):
        return job.get("agent") or job.get("spec") or "general", str(job.get("prompt") or job.get("task") or "")
    spec, task = job
    return spec, task


def _cancel_child(child: Any, t: asyncio.Task) -> None:
    try:
        child.cancel()
    except Exception:
        log.exception("child.cancel() failed")
    if not t.done():
        t.cancel()


def _append(session: Any, type_: str, data: dict) -> None:
    if session is None:
        return
    try:
        session.append(type_, data)
    except Exception:
        log.exception("could not log %s to the parent session", type_)


TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "agent": {"type": "string", "description": "Agent preset to run, e.g. general, worker, explorer."},
        "prompt": {"type": "string", "description": "The complete task for the subagent; it sees nothing else."},
    },
    "required": ["agent", "prompt"],
    "additionalProperties": False,
}

FAN_OUT_SCHEMA = {
    "type": "object",
    "properties": {
        "jobs": {
            "type": "array",
            "minItems": 1,
            "description": "Independent subtasks, each run by its own subagent in parallel.",
            "items": {
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "description": "Agent preset for this job."},
                    "prompt": {"type": "string", "description": "The complete, self-contained subtask."},
                },
                "required": ["agent", "prompt"],
                "additionalProperties": False,
            },
        },
        "concurrency": {"type": "integer", "minimum": 1,
                        "description": "How many subagents may run at once (optional)."},
    },
    "required": ["jobs"],
    "additionalProperties": False,
}


class Plugin(BasePlugin):
    name = "subagents"
    requires = ("agents",)
    provides = ("subagents",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        svc = SubagentService(self.ctx, cfg)
        self.service = svc
        self.ctx.provide("subagents", svc)
        self.ctx.effect(svc.close)
        self.ctx.on("session/event", svc.on_session_event)
        tools = self.ctx.get("tools")
        if tools is not None and svc.setting("register_tools"):
            presets = ""
            try:
                presets = ", ".join(sorted(self.ctx.require("agents").presets() or {}))
            except Exception:
                pass
            hint = f" Presets: {presets}." if presets else ""
            self.ctx.effect(tools.register(Tool(
                "task",
                "Run one subagent on a self-contained subtask and return its final answer. "
                "The subagent has its own context; give it everything it needs." + hint,
                TASK_SCHEMA, svc.tool_task, permission="spawn", timeout=None)))
            self.ctx.effect(tools.register(Tool(
                "fan_out",
                "Run several independent subtasks in parallel, one subagent each, and return all "
                "their answers in order. Use it when subtasks do not depend on each other." + hint,
                FAN_OUT_SCHEMA, svc.tool_fan_out, permission="spawn", timeout=None)))
