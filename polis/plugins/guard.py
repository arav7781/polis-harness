"""Guard: loop hygiene, budgets, wall-clock limits and model-call throttling.

The guard owns no part of the agent loop. It only *listens* and says no:

* ``agent/start`` (serial) records when a run began in
  ``agent.meta["guard"]["started"]``.
* ``agent/pre-step`` (serial) ends a run cleanly by raising
  ``AgentStop`` when

  - the agent's own cap is spent (``spec.max_cost`` vs ``agent.usage.cost``)
    -> ``budget_exceeded``;
  - the harness-wide cap is spent (``max_total_cost`` vs
    ``ctx.get("cost").total().cost``) -> ``budget_exceeded``;
  - the Polis identity the agent acts for has nothing left
    (``budget - spent - reserved <= 0`` in ``polis.registry``)
    -> ``budget_exceeded``;
  - the run has been going longer than ``max_run_seconds`` (or the agent's
    own ``spec.meta["max_run_seconds"]``) -> ``cancelled`` with reason
    ``"wall clock limit ..."``.

* ``tools/pre-execute`` (waterfall, early) denies a call that is the exact
  same call (tool name + canonical JSON arguments) the agent already ran
  ``max_identical_calls`` times *in a row*. Any different call resets the
  streak. The model reads the ``ToolDenied`` message as an error result and
  is told to change approach, which breaks the classic "re-run the same
  failing command forever" loop without killing the agent.

* ``agent/request`` (waterfall, innermost) wraps the real model call in a
  global ``asyncio.Semaphore(max_concurrent_requests)`` and, optionally, a
  token bucket of ``requests_per_minute``. A swarm of thousands of agents
  then shares a bounded number of open HTTP requests instead of stampeding
  the provider. Listeners with higher priority (caches, mocks, replay) run
  first, so a short-circuited request never takes a slot. An optional
  ``request_timeout`` bounds each call; the timeout surfaces as an exception
  for the loop's ``agent/request-error`` retry policy.

Per-agent state lives in ``agent.meta["guard"]`` so it disappears with the
agent (important with millions of short-lived agents); agents without a
``meta`` dict fall back to a bounded LRU table.

Configuration: each ``Config`` field left as ``None`` falls back to the
``settings`` service key ``guard.<field>`` and then to ``DEFAULTS``.

Service ``guard`` exposes ``stats()``: stops by kind and by status, denied
repeats, requests, current and peak in-flight model requests and rate-limit
waits. The guard also emits ``guard/stop`` (agent, kind, reason) and
``guard/denied`` (inv, count) for telemetry.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from polis.kernel import AgentStop, ToolDenied
from polis.kernel import Plugin as KernelPlugin

DEFAULTS: dict[str, Any] = {
    "max_total_cost": None,          # USD across the whole harness; None = off
    "max_run_seconds": None,         # wall clock per agent run; None = off
    "max_identical_calls": 3,        # identical consecutive tool calls allowed
    "max_concurrent_requests": 64,   # model requests in flight at once
    "requests_per_minute": None,     # token-bucket rate; None = off
    "burst": None,                   # bucket size; None = min(rpm, max_concurrent_requests)
    "request_timeout": None,         # seconds per model call; None = off
    "check_identity_budget": True,   # consult polis.registry before each step
}


@dataclass
class Config:
    max_total_cost: Optional[float] = None
    max_run_seconds: Optional[float] = None
    max_identical_calls: Optional[int] = None
    max_concurrent_requests: Optional[int] = None
    requests_per_minute: Optional[float] = None
    burst: Optional[int] = None
    request_timeout: Optional[float] = None
    check_identity_budget: Optional[bool] = None


def canonical_call(name: str, arguments: Any) -> str:
    """A stable signature of one tool call: name plus sorted, compact JSON."""
    try:
        args = json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str,
                          ensure_ascii=False)
    except (TypeError, ValueError):
        args = repr(arguments)
    return f"{name}\x00{args}"


class TokenBucket:
    """A token bucket refilled at ``rate_per_minute`` up to ``capacity``.

    ``clock`` and ``sleep`` are injectable so tests can run on a fake clock.
    Waiters are served in arrival order (one lock)."""

    def __init__(self, rate_per_minute: float, capacity: int,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep):
        if rate_per_minute <= 0:
            raise ValueError("requests_per_minute must be > 0")
        self.rate = rate_per_minute / 60.0  # tokens per second
        self.capacity = max(1, int(capacity))
        self.tokens = float(self.capacity)
        self.clock = clock
        self.sleep = sleep
        self.updated = clock()
        self.waits = 0
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self.clock()
        if now > self.updated:
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                self._refill()
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                self.waits += 1
                await self.sleep((1.0 - self.tokens) / self.rate)


class Guard:
    """The ``guard`` service: the state behind the listeners, plus ``stats()``."""

    FALLBACK_MAX = 10_000  # agents tracked without a meta dict

    def __init__(self, ctx: Any, opts: dict[str, Any],
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep):
        self.ctx = ctx
        self.opts = opts
        self.clock = clock
        self.max_identical = max(1, int(opts["max_identical_calls"]))
        self.semaphore = asyncio.Semaphore(max(1, int(opts["max_concurrent_requests"])))
        rpm = opts.get("requests_per_minute")
        self.bucket: Optional[TokenBucket] = None
        if rpm:
            cap = opts.get("burst") or max(1, min(int(rpm), int(opts["max_concurrent_requests"])))
            self.bucket = TokenBucket(float(rpm), int(cap), clock=clock, sleep=sleep)
        self.stops: dict[str, int] = {}
        self.stops_by_status: dict[str, int] = {}
        self.denied_repeats = 0
        self.requests = 0
        self.in_flight = 0
        self.peak_in_flight = 0
        self._fallback: "OrderedDict[str, dict]" = OrderedDict()

    # -- per-agent state ------------------------------------------------------
    def state(self, agent: Any, key: str = "") -> dict:
        meta = getattr(agent, "meta", None) if agent is not None else None
        if isinstance(meta, dict):
            st = meta.get("guard")
            if not isinstance(st, dict):
                st = meta["guard"] = {}
            return st
        k = str(getattr(agent, "id", None) or key or id(agent))
        st = self._fallback.get(k)
        if st is None:
            st = self._fallback[k] = {}
            while len(self._fallback) > self.FALLBACK_MAX:
                self._fallback.popitem(last=False)
        else:
            self._fallback.move_to_end(k)
        return st

    # -- stops ----------------------------------------------------------------
    def _stop(self, agent: Any, kind: str, status: str, reason: str) -> AgentStop:
        self.stops[kind] = self.stops.get(kind, 0) + 1
        self.stops_by_status[status] = self.stops_by_status.get(status, 0) + 1
        self.ctx.emit("guard/stop", agent, kind, reason)
        return AgentStop(status, reason)

    def on_start(self, agent: Any, input: Any = None) -> None:
        st = self.state(agent)
        st["started"] = self.clock()
        st["last_call"] = None
        st["streak"] = 0

    def on_pre_step(self, agent: Any, step: int = 0) -> None:
        st = self.state(agent)
        st.setdefault("started", self.clock())
        spec = getattr(agent, "spec", None)

        # 1. the agent's own cap
        max_cost = getattr(spec, "max_cost", None)
        usage = getattr(agent, "usage", None)
        spent = float(getattr(usage, "cost", 0.0) or 0.0)
        if max_cost is not None and spent >= float(max_cost):
            raise self._stop(agent, "agent_cost", "budget_exceeded",
                             f"agent spent ${spent:.4f} of its ${float(max_cost):.4f} cap")

        # 2. the harness-wide cap
        total_cap = self.opts.get("max_total_cost")
        if total_cap is not None:
            meter = self.ctx.get("cost")
            total = None
            if meter is not None:
                try:
                    total = float(meter.total().cost)
                except Exception:
                    total = None
            if total is not None and total >= float(total_cap):
                raise self._stop(agent, "total_cost", "budget_exceeded",
                                 f"harness spent ${total:.4f} of its ${float(total_cap):.4f} cap")

        # 3. the Polis identity's budget
        if self.opts.get("check_identity_budget", True):
            left = self.identity_remaining(agent)
            if left is not None and left <= 0:
                raise self._stop(agent, "identity_budget", "budget_exceeded",
                                 f"identity budget exhausted (remaining {left:.4f})")

        # 4. wall clock
        limit = None
        smeta = getattr(spec, "meta", None)
        if isinstance(smeta, dict) and smeta.get("max_run_seconds") is not None:
            limit = smeta.get("max_run_seconds")
        elif self.opts.get("max_run_seconds") is not None:
            limit = self.opts["max_run_seconds"]
        if limit is not None:
            elapsed = self.clock() - float(st["started"])
            if elapsed >= float(limit):
                raise self._stop(agent, "wall_clock", "cancelled",
                                 f"wall clock limit: ran {elapsed:.1f}s of {float(limit):.1f}s")

    def identity_remaining(self, agent: Any) -> Optional[float]:
        """``budget - spent - reserved`` for the agent's Polis identity, or
        None when there is no identity, no ``polis`` service or no row."""
        ident = getattr(agent, "identity", None)
        if ident is None:
            return None
        polis = self.ctx.get("polis")
        registry = getattr(polis, "registry", None) if polis is not None else None
        agent_id = getattr(ident, "agent_id", None)
        if registry is None or agent_id is None or not hasattr(registry, "get"):
            return None
        try:
            remaining = getattr(registry, "remaining", None)
            if callable(remaining):
                # from memory until the identity's row changes (polis.identity.Registry.remaining)
                return remaining(agent_id)
            row = registry.get(agent_id)
            if row is None:
                return None
            budget = row["budget"]
            if budget is None:
                return None
            spent = row["spent"] or 0.0
            reserved = row["reserved"] or 0.0
            return float(budget) - float(spent) - float(reserved)
        except Exception:
            return None  # defensive: a broken registry must not stop the agent

    def on_finish(self, agent: Any, result: Any = None) -> None:
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict) and isinstance(meta.get("guard"), dict):
            meta["guard"]["finished"] = self.clock()
        else:
            self._fallback.pop(str(getattr(agent, "id", None) or id(agent)), None)

    # -- tools ----------------------------------------------------------------
    async def on_tool_pre(self, inv: Any, next: Callable[[Any], Awaitable[Any]]) -> Any:
        call = getattr(inv, "call", None)
        if call is not None:
            agent = getattr(inv, "agent", None)
            st = self.state(agent, getattr(inv, "session_id", "") or "")
            sig = canonical_call(getattr(call, "name", ""), getattr(call, "arguments", None))
            if st.get("last_call") == sig:
                if st.get("streak", 0) >= self.max_identical:
                    self.denied_repeats += 1
                    st["denied"] = st.get("denied", 0) + 1
                    self.ctx.emit("guard/denied", inv, st["streak"])
                    raise ToolDenied(
                        f"this exact call already ran {st['streak']} times with the same "
                        f"arguments; change approach")
                st["streak"] = st.get("streak", 0) + 1
            else:
                st["last_call"] = sig
                st["streak"] = 1
        return await next(inv)

    # -- model requests -------------------------------------------------------
    async def on_request(self, req: Any, next: Callable[[Any], Awaitable[Any]]) -> Any:
        if self.bucket is not None:
            await self.bucket.acquire()
        async with self.semaphore:
            self.requests += 1
            self.in_flight += 1
            if self.in_flight > self.peak_in_flight:
                self.peak_in_flight = self.in_flight
            try:
                timeout = self.opts.get("request_timeout")
                if timeout:
                    return await asyncio.wait_for(next(req), float(timeout))
                return await next(req)
            finally:
                self.in_flight -= 1

    # -- reporting ------------------------------------------------------------
    def stats(self) -> dict:
        return {
            "stops": dict(self.stops),
            "stops_by_status": dict(self.stops_by_status),
            "denied_repeats": self.denied_repeats,
            "requests": self.requests,
            "in_flight": self.in_flight,
            "peak_in_flight": self.peak_in_flight,
            "rate_limited_waits": self.bucket.waits if self.bucket else 0,
            "max_concurrent_requests": int(self.opts["max_concurrent_requests"]),
        }


def resolve_options(config: Any, settings: Any) -> dict[str, Any]:
    """Config field -> ``settings["guard.<field>"]`` -> DEFAULTS."""
    out: dict[str, Any] = {}
    for key, default in DEFAULTS.items():
        val = getattr(config, key, None) if config is not None else None
        if val is None and isinstance(config, dict):
            val = config.get(key)
        if val is None and settings is not None:
            try:
                val = settings.get(f"guard.{key}", None)
            except Exception:
                val = None
        out[key] = default if val is None else val
    return out


class Plugin(KernelPlugin):
    name = "guard"
    provides = ("guard",)
    Config = Config

    #: priorities: deny repeats early; throttle innermost (closest to llm)
    TOOL_PRIORITY = 100
    REQUEST_PRIORITY = -1000

    def setup(self) -> None:
        ctx = self.ctx
        opts = resolve_options(self.config, ctx.get("settings"))
        guard = Guard(ctx, opts)
        self.guard = guard
        ctx.provide("guard", guard)
        ctx.on("agent/start", guard.on_start)
        ctx.on("agent/pre-step", guard.on_pre_step)
        ctx.on("agent/finish", guard.on_finish)
        ctx.on("tools/pre-execute", guard.on_tool_pre, priority=self.TOOL_PRIORITY)
        ctx.on("agent/request", guard.on_request, priority=self.REQUEST_PRIORITY)
