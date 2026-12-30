"""The agent loop: service ``agents`` (docs/ARCHITECTURE.md, section 2).

This is the heart of the harness. An :class:`Agent` is a model, a session (a
durable, append-only event log) and a tool registry tied together by a loop.
Every step of the loop is an event, so other plugins steer it without
touching this module:

1. ``message/user`` is appended; ``serial("agent/start", agent, input)``.
2. For ``step`` in ``1..spec.max_steps``:

   1. stop if cancelled (or if ``spec.max_cost`` is spent);
      ``serial("agent/pre-step", agent, step)`` (may raise ``AgentStop``);
   2. ``system = await system_prompt.assemble(agent)`` (else
      ``spec.instructions``); ``message/system`` is logged when it changes;
   3. ``messages = session.messages()``, through ``compaction.maybe_compact``;
   4. an ``LLMRequest`` with the allowed tool specs and meta
      ``{session_id, agent_id, agent, step, depth}``;
   5. ``waterfall("agent/request", req, final=llm.complete)`` (or the
      streaming variant), with retries driven by ``bail("agent/request-error")``
      and by exceptions that carry ``retryable = True``;
   6. ``cost.record`` prices the usage; ``message/assistant`` is appended;
      ``serial("agent/response", agent, resp)``;
   7. tool calls run **concurrently** through ``tools.execute`` and their
      results are appended in call order as ``message/tool``;
   8. otherwise ``bail("agent/turn-stopping", agent, resp)`` either returns a
      Message to continue with or ends the run as ``completed``.

3. After the last step: ``max_steps``. ``serial("agent/finish", agent, result)``.

Design notes

* Services are looked up on every use (``ctx.require`` / ``ctx.get``), so a
  model, tool registry or compactor swapped at run time is picked up at the
  next step, and optional services (``system_prompt``, ``compaction``,
  ``cost``, ``polis``, ``settings``) may be absent.
* ``run()`` never raises, except ``asyncio.CancelledError`` when the task
  running it is cancelled from outside (the agent is then marked
  ``cancelled`` and the error re-raised). ``AgentStop`` from any listener
  ends the run with its status; any other exception gives ``error`` and an
  ``agent/error`` session event.
* ``cancel()`` sets a flag and cancels the in-flight model call, tool calls
  or retry backoff. The run returns ``cancelled``; its live children (from
  the registry) are cancelled too.
* The transcript is always valid: tool calls that never got a result (the
  run was cancelled or stopped mid-tool) get error results, and
  ``agents.resume`` repairs a session left behind by a crash the same way.
* The registry holds agents weakly (strongly while running), so millions of
  short-lived subagents do not accumulate in memory; ``children`` is indexed
  by parent id.
* Status changes emit ``agent/status`` (agent, status) and are logged as
  ``agent/status`` session events.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import inspect
import json
import logging
import os
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from polis.kernel import Context, Plugin as _BasePlugin
from polis.kernel.services import AgentStop, Tool, ToolDenied, ToolInvocation
from polis.kernel.types import (EV_ASSISTANT, EV_ERROR, EV_STATUS, EV_SYSTEM, EV_TOOL_RESULT, EV_USER,
                                AgentResult, AgentSpec, LLMRequest, LLMResponse, Message, StreamChunk,
                                ToolCall, ToolResult, Usage, new_id)

log = logging.getLogger("polis.agent_loop")

TERMINAL = ("completed", "max_steps", "cancelled", "error", "budget_exceeded")
ACTIVE = ("idle", "running")


@dataclass
class Config:
    stream: bool = False          # use llm.stream() and emit llm/stream chunks
    max_retries: int = 3          # retries of a failed model request
    retry_backoff: float = 0.5    # seconds; doubled on every retry
    max_backoff: float = 30.0     # cap of one backoff sleep
    default_max_steps: int = 50   # when a spec has no max_steps


# --------------------------------------------------------------------------
# presets

_READ_TOOLS = ["read_file", "list_dir", "glob", "grep", "memory_get", "memory_search", "skill"]

BUILTIN_PRESETS: list[AgentSpec] = [
    AgentSpec(
        name="general",
        instructions=("You are a capable general-purpose agent. Work step by step, use the tools "
                      "available to you to inspect and change things instead of guessing, and finish "
                      "with a short, concrete answer that states what you did and what is left."),
    ),
    AgentSpec(
        name="planner",
        instructions=("You are a planner. Break the goal into small, independent tasks with clear "
                      "inputs, outputs and acceptance checks, and list the dependencies between them. "
                      "Prefer tasks that can run in parallel. Do not do the work yourself; describe "
                      "it precisely enough that another agent can do it without asking."),
        max_steps=30,
    ),
    AgentSpec(
        name="worker",
        instructions=("You are a worker. Do exactly the task you were given, nothing more. Read "
                      "before you write, keep changes minimal, check your result, and report what "
                      "you produced, where it is, and anything that blocked you."),
    ),
    AgentSpec(
        name="verifier",
        instructions=("You are a verifier. Check the work you are given against its task and its "
                      "acceptance checks. Run or read whatever proves it right or wrong, and do not "
                      "fix it yourself. Answer with PASS or FAIL on the first line, then the evidence."),
        max_steps=30,
    ),
    AgentSpec(
        name="explorer",
        instructions=("You are an explorer with read-only access. Find and read what is relevant to "
                      "the question, never modify anything, and answer with the facts you found, "
                      "citing file paths and memory keys."),
        tools=list(_READ_TOOLS),
        max_steps=30,
        permission_preset="read-only",
    ),
]


def copy_spec(spec: AgentSpec) -> AgentSpec:
    """A deep copy, so callers may change a preset's lists without leaking."""
    return copy.deepcopy(spec)


def tool_allowed(name: str, allowed: Optional[Iterable[str]]) -> bool:
    if allowed is None:
        return True
    return any(name == a or (a.endswith("*") and name.startswith(a[:-1])) for a in allowed)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _as_result(r: Any) -> ToolResult:
    if isinstance(r, ToolResult):
        return r
    if isinstance(r, str):
        return ToolResult(r)
    try:
        return ToolResult(json.dumps(r, default=str, ensure_ascii=False), data=r)
    except Exception:  # pragma: no cover
        return ToolResult(str(r), data=r)


def _as_response(out: Any, model: str = "") -> LLMResponse:
    if isinstance(out, LLMResponse):
        return out
    if isinstance(out, Message):
        return LLMResponse(out, Usage(), "tool_use" if out.tool_calls else "end_turn", model)
    if isinstance(out, str):
        return LLMResponse(Message("assistant", out), Usage(), "end_turn", model)
    raise TypeError(f"agent/request produced {type(out).__name__}, not an LLMResponse")


def _err_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


class _Cancelled(Exception):
    """Internal: the run was cancelled by ``Agent.cancel()``."""


class _RequestFailed(Exception):
    """Internal: the model request failed for good."""

    def __init__(self, exc: BaseException):
        super().__init__(_err_text(exc))
        self.exc = exc


def _cancelled_from_outside() -> bool:
    task = asyncio.current_task()
    return bool(task is not None and task.cancelling())


# --------------------------------------------------------------------------
# the agent

class Agent:
    """One agent instance (``services.Agent``)."""

    def __init__(self, agents: "AgentsService", spec: AgentSpec, session: Any, parent: Optional["Agent"],
                 workspace: str, identity: Any = None):
        self._agents = agents
        self.ctx: Context = agents.ctx
        self.id: str = new_id("agent")
        self.spec = spec
        self.session = session
        self.parent = parent
        self.depth: int = (parent.depth + 1) if parent is not None else 0
        self.workspace = workspace
        self.identity = identity
        self.usage = Usage()
        self.steps = 0
        self.status = "idle"
        self.meta: dict = {}
        self.error: Optional[str] = None
        self.last_result: Optional[AgentResult] = None
        self._cancel_requested = False
        self._inflight: set[asyncio.Future] = set()
        self._pending_calls: list[ToolCall] = []
        self._last_system_hash: Optional[str] = None
        self._last_system_text: Optional[str] = None
        for ev in reversed(self._events()):
            if ev.type == EV_SYSTEM:
                self._last_system_hash = ev.data.get("hash") or _hash(ev.data.get("content", ""))
                break

    def __repr__(self) -> str:
        return f"<Agent {self.spec.name} {self.id} {self.status} depth={self.depth}>"

    # -- helpers ------------------------------------------------------------
    @property
    def config(self) -> Config:
        return self._agents.config

    @property
    def cancelled(self) -> bool:
        return self._cancel_requested

    def _events(self) -> list:
        try:
            return list(self.session.events())
        except Exception:
            return []

    def _append(self, type: str, data: dict) -> None:
        self.session.append(type, data)

    def _set_status(self, status: str) -> None:
        if status == self.status:
            return
        self.status = status
        try:
            self._append(EV_STATUS, {"status": status, "agent_id": self.id})
        except Exception:  # a broken log must not hide the status change
            log.exception("could not log status of %s", self.id)
        self.ctx.emit("agent/status", self, status)

    def _log_error(self, error: str, **extra: Any) -> None:
        try:
            self._append(EV_ERROR, {"error": error, "agent_id": self.id, **extra})
        except Exception:
            log.exception("could not log error of %s", self.id)

    def _stream_enabled(self) -> bool:
        if "stream" in self.spec.meta:
            return bool(self.spec.meta["stream"])
        return bool(self.config.stream)

    # -- control ------------------------------------------------------------
    def cancel(self) -> None:
        """Stop the run: cancel in-flight model and tool calls and children."""
        self._cancel_requested = True
        for fut in list(self._inflight):
            fut.cancel()
        for child in self._agents.children(self):
            if child.status == "running":
                child.cancel()

    async def _track(self, aw: Any) -> Any:
        """Await ``aw`` as a task that ``cancel()`` can cancel."""
        if self._cancel_requested:
            raise _Cancelled()
        fut = asyncio.ensure_future(aw)
        self._inflight.add(fut)
        try:
            return await fut
        except asyncio.CancelledError:
            if _cancelled_from_outside():
                raise
            if self._cancel_requested:
                raise _Cancelled() from None
            raise
        finally:
            self._inflight.discard(fut)

    # -- run ----------------------------------------------------------------
    async def run(self, input: Optional[str | Message] = None) -> AgentResult:
        """Run the loop on ``input`` (None continues the transcript as is)."""
        if self.status == "running":
            return AgentResult("", "error", self.session.id, Usage(), 0, error="agent is already running")
        self._agents._running[self.id] = self
        self.error = None
        self._set_status("running")
        run = _Run()
        status = "error"
        error: Optional[str] = None
        try:
            try:
                if input is not None:
                    msg = Message("user", input) if isinstance(input, str) else dataclasses.replace(input, role="user")
                    self._append(EV_USER, msg.to_dict())
                await self._ensure_identity()
                await self.ctx.serial("agent/start", self, input)
                status = await self._loop(run)
            except AgentStop as e:
                status, error = e.status, (e.reason or None)
                self._close_pending(f"stopped: {e.status}")
            except _Cancelled:
                status, error = "cancelled", None
                self._close_pending("cancelled")
            except _RequestFailed as e:
                status, error = "error", str(e)
                self._log_error(error, step=run.step)
            except asyncio.CancelledError:
                if not (_cancelled_from_outside() or self._cancel_requested):
                    status, error = "error", "CancelledError"
                    self._log_error(error, step=run.step)
                    self._close_pending("error")
                else:
                    # cancelled from outside: mark, finish, re-raise
                    self._close_pending("cancelled")
                    await self._finish(run, "cancelled", None, quiet=True)
                    raise
            except Exception as e:
                status, error = "error", _err_text(e)
                log.debug("agent %s failed", self.id, exc_info=True)
                self._log_error(error, step=run.step)
                self._close_pending("error")
        finally:
            self._cancel_requested = False
        return await self._finish(run, status, error)

    async def _finish(self, run: "_Run", status: str, error: Optional[str], quiet: bool = False) -> AgentResult:
        self._agents._running.pop(self.id, None)
        result = AgentResult(run.output, status, self.session.id, run.usage, run.steps, None, error)  # type: ignore[arg-type]
        self.error = error
        self.last_result = result
        self._set_status(status)
        try:
            await self.ctx.serial("agent/finish", self, result)
        except BaseException as e:  # never let a finish listener change the outcome
            if isinstance(e, asyncio.CancelledError) and not quiet:
                raise
            log.exception("agent/finish listener failed for %s", self.id)
        return result

    async def _ensure_identity(self) -> None:
        if self.identity is not None or self.spec.capabilities is None:
            return
        polis = self.ctx.get("polis")
        if polis is None:
            return
        try:
            self.identity = await polis.identity_for(self)
        except AgentStop:
            raise
        except Exception as e:
            self._log_error(f"no Polis identity: {_err_text(e)}")

    async def _loop(self, run: "_Run") -> str:
        spec = self.spec
        max_steps = spec.max_steps if spec.max_steps else self.config.default_max_steps
        for step in range(1, max_steps + 1):
            run.step = step
            if self._cancel_requested:
                raise _Cancelled()
            if spec.max_cost is not None and self.usage.cost >= spec.max_cost:
                raise AgentStop("budget_exceeded",
                                f"spent ${self.usage.cost:.4f} of ${spec.max_cost:.4f}")
            self.steps += 1
            run.steps += 1
            await self.ctx.serial("agent/pre-step", self, step)

            system = await self._system()
            messages = self.session.messages()
            compaction = self.ctx.get("compaction")
            if compaction is not None:
                messages = await compaction.maybe_compact(self, messages, system)

            tools = self.ctx.require("tools")
            req = LLMRequest(list(messages), tools.specs(spec.tools), spec.model, system,
                             meta={"session_id": self.session.id, "agent_id": self.id,
                                   "agent": spec.name, "step": step, "depth": self.depth})
            resp = await self._request(req)

            usage = self._price(resp, req)
            run.usage = run.usage + usage
            self.usage = self.usage + usage
            msg = resp.message if resp.message.role == "assistant" else dataclasses.replace(resp.message, role="assistant")
            data = msg.to_dict()
            data["usage"] = usage.to_dict()
            data["model"] = resp.model
            data["stop_reason"] = resp.stop_reason
            if msg.tool_calls:
                self._pending_calls = list(msg.tool_calls)
            self._append(EV_ASSISTANT, data)
            run.output = msg.content
            await self.ctx.serial("agent/response", self, resp)

            if msg.tool_calls:
                if self._cancel_requested:
                    raise _Cancelled()
                results = await self._track(self._run_tools(msg.tool_calls))
                for call, res in zip(msg.tool_calls, results):
                    self._append_result(call, res)
                self._pending_calls = []
                continue

            cont = await self.ctx.bail("agent/turn-stopping", self, resp)
            if cont is None:
                return "completed"
            if isinstance(cont, str):
                cont = Message("user", cont)
            elif isinstance(cont, Message):
                cont = dataclasses.replace(cont, role="user")
            else:
                raise TypeError(f"agent/turn-stopping returned {type(cont).__name__}")
            self._append(EV_USER, cont.to_dict())
        return "max_steps"

    # -- steps ----------------------------------------------------------------
    async def _system(self) -> str:
        sp = self.ctx.get("system_prompt")
        system = await sp.assemble(self) if sp is not None else (self.spec.instructions or "")
        system = system or ""
        if system == self._last_system_text:
            # unchanged since the last step: no need to hash it again (sha256
            # releases the GIL for inputs over 2 KiB, which is costly on a
            # busy event loop); a string compare gives the same answer
            return system
        h = _hash(system)
        if h != self._last_system_hash:
            self._last_system_hash = h
            self._append(EV_SYSTEM, {"content": system, "hash": h})
        self._last_system_text = system
        return system

    async def _final(self, req: LLMRequest) -> LLMResponse:
        llm = self.ctx.require("llm")
        stream = getattr(llm, "stream", None)
        if self._stream_enabled() and callable(stream):
            return await self._consume_stream(stream, req)
        return await llm.complete(req)

    async def _consume_stream(self, stream: Callable, req: LLMRequest) -> LLMResponse:
        it = stream(req)
        if inspect.isawaitable(it):
            it = await it
        meta = {"agent_id": self.id, "session_id": self.session.id}
        text: list[str] = []
        calls: list[ToolCall] = []
        final: Optional[LLMResponse] = None
        async for chunk in it:
            self.ctx.emit("llm/stream", chunk, meta)
            if not isinstance(chunk, StreamChunk):
                continue
            if chunk.text:
                text.append(chunk.text)
            if chunk.tool_call is not None:
                calls.append(chunk.tool_call)
            if chunk.done:
                final = chunk.response
                break
        if final is not None:
            return final
        msg = Message("assistant", "".join(text), calls)
        return LLMResponse(msg, Usage(), "tool_use" if calls else "end_turn", req.model or "")

    async def _request(self, req: LLMRequest) -> LLMResponse:
        attempt = 0
        cfg = self.config
        while True:
            try:
                out = await self._track(self.ctx.waterfall("agent/request", req, final=self._final))
                return _as_response(out, req.model or "")
            except (AgentStop, _Cancelled):
                raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                decision = await self.ctx.bail("agent/request-error", self, exc)
                wants = decision == "retry" or bool(getattr(exc, "retryable", False))
                if not wants or attempt >= cfg.max_retries:
                    raise _RequestFailed(exc) from exc
                attempt += 1
                delay = min(cfg.max_backoff, cfg.retry_backoff * (2 ** (attempt - 1)))
                self._log_error(_err_text(exc), retrying=True, attempt=attempt, step=req.meta.get("step"))
                if delay > 0:
                    await self._track(asyncio.sleep(delay))
                elif self._cancel_requested:
                    raise _Cancelled()

    def _price(self, resp: LLMResponse, req: LLMRequest) -> Usage:
        usage = resp.usage or Usage()
        cost = self.ctx.get("cost")
        if cost is None:
            return usage
        model = resp.model or req.model or getattr(self.ctx.get("llm"), "default_model", "") or ""
        try:
            priced = cost.record(self.id, model, usage)
        except Exception:
            log.exception("cost.record failed for %s", self.id)
            return usage
        return priced if isinstance(priced, Usage) else usage

    async def _run_tools(self, calls: list[ToolCall]) -> list[ToolResult]:
        tools = self.ctx.require("tools")

        async def one(call: ToolCall) -> ToolResult:
            if not tool_allowed(call.name, self.spec.tools):
                return ToolResult(f"tool {call.name!r} is not available to this agent", is_error=True)
            tool: Optional[Tool] = tools.get(call.name)
            inv = ToolInvocation(call, tool, self, self.session.id, self.workspace)
            try:
                return _as_result(await tools.execute(inv))
            except ToolDenied as e:
                return ToolResult(f"denied: {e}", is_error=True)
            except (AgentStop, asyncio.CancelledError):
                raise
            except Exception as e:
                return ToolResult(_err_text(e), is_error=True)

        tasks = [asyncio.ensure_future(one(c)) for c in calls]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:
                t.cancel()
            raise

    def _append_result(self, call: ToolCall, res: ToolResult) -> None:
        m = Message("tool", res.content, tool_call_id=call.id, name=call.name, meta=dict(res.meta or {}))
        data = m.to_dict()
        data["is_error"] = bool(res.is_error)
        self._append(EV_TOOL_RESULT, data)

    def _close_pending(self, reason: str) -> None:
        """Give every tool call still waiting for a result an error result."""
        pending, self._pending_calls = self._pending_calls, []
        for call in pending:
            try:
                self._append_result(call, ToolResult(reason, is_error=True))
            except Exception:
                log.exception("could not close tool call %s", call.id)


@dataclass
class _Run:
    step: int = 0
    steps: int = 0
    output: str = ""
    usage: Usage = dataclasses.field(default_factory=Usage)


# --------------------------------------------------------------------------
# the service

class AgentsService:
    """``services.Agents`` plus a registry of agents and ``resume``."""

    def __init__(self, ctx: Context, config: Optional[Config] = None):
        self.ctx = ctx
        self.config = config or Config()
        self._presets: dict[str, AgentSpec] = {}
        self._known: "weakref.WeakValueDictionary[str, Agent]" = weakref.WeakValueDictionary()
        self._running: dict[str, Agent] = {}
        self._children: dict[str, "weakref.WeakSet[Agent]"] = {}

    # -- presets ------------------------------------------------------------
    def register_preset(self, spec: AgentSpec) -> Callable[[], None]:
        previous = self._presets.get(spec.name)
        self._presets[spec.name] = spec

        def unregister() -> None:
            if self._presets.get(spec.name) is spec:
                if previous is not None:
                    self._presets[spec.name] = previous
                else:
                    del self._presets[spec.name]
        return unregister

    def presets(self) -> dict[str, AgentSpec]:
        return dict(self._presets)

    def preset(self, name: str) -> AgentSpec:
        """A copy of a registered preset."""
        try:
            return copy_spec(self._presets[name])
        except KeyError:
            raise KeyError(f"unknown agent preset {name!r}; have {sorted(self._presets)}") from None

    def _spec(self, spec: AgentSpec | str | None) -> AgentSpec:
        if spec is None:
            return self.preset("general") if "general" in self._presets else AgentSpec()
        if isinstance(spec, str):
            return self.preset(spec)
        return spec

    # -- agents ---------------------------------------------------------------
    def _workspace(self, parent: Optional[Agent], workspace: Optional[str]) -> str:
        if workspace:
            return workspace
        if parent is not None and getattr(parent, "workspace", None):
            return parent.workspace
        return getattr(self.ctx.root(), "workspace", None) or os.getcwd()

    def create(self, spec: AgentSpec | str, session: Any = None, parent: Any = None,
               workspace: Optional[str] = None, identity: Any = None) -> Agent:
        spec = self._spec(spec)
        ws = self._workspace(parent, workspace)
        sessions = self.ctx.require("sessions")
        if isinstance(session, str):
            session = sessions.open(session)
        if session is None:
            title = spec.name if parent is None else f"{spec.name} (subagent of {parent.spec.name})"
            meta = {"agent": spec.name, "parent_session": parent.session.id if parent is not None else None,
                    "title": title, "cwd": ws}
            session = sessions.create(meta)
        agent = Agent(self, spec, session, parent, ws, identity)
        self._known[agent.id] = agent
        if parent is not None:
            pid = getattr(parent, "id", None)
            if pid is not None:
                self._children.setdefault(pid, weakref.WeakSet()).add(agent)
        return agent

    def resume(self, session_id: str, spec: AgentSpec | str | None = None, parent: Any = None,
               workspace: Optional[str] = None, identity: Any = None) -> Agent:
        """An agent continuing an existing session.

        A trailing assistant tool call without a result (the process died
        mid-tool) gets an ``interrupted`` error result, so the transcript is
        valid for the model. Run it with ``run(None)`` to continue, or with
        new input."""
        sessions = self.ctx.require("sessions")
        session = sessions.open(session_id)
        meta = dict(getattr(session, "meta", {}) or {})
        if spec is None:
            name = meta.get("agent")
            spec = self.preset(name) if name in self._presets else AgentSpec(name=name or "agent")
        ws = workspace or meta.get("cwd")
        agent = self.create(spec, session=session, parent=parent, workspace=ws, identity=identity)
        repair_dangling(agent)
        return agent

    def get(self, agent_id: str) -> Optional[Agent]:
        return self._running.get(agent_id) or self._known.get(agent_id)

    def live(self) -> list[Agent]:
        """Agents that exist and have not finished (idle or running)."""
        seen = {a.id: a for a in list(self._known.values()) if a.status in ACTIVE}
        seen.update(self._running)
        return list(seen.values())

    def running(self) -> list[Agent]:
        return list(self._running.values())

    def children(self, agent: Any) -> list[Agent]:
        ws = self._children.get(getattr(agent, "id", ""))
        return list(ws) if ws is not None else []

    def cancel_all(self) -> None:
        for a in list(self._running.values()):
            a.cancel()


def repair_dangling(agent: Agent) -> int:
    """Append ``interrupted`` error results for unanswered tool calls of the
    last assistant message. Returns how many were added."""
    msgs = agent.session.messages()
    last = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].role == "assistant":
            last = i
            break
    if last is None or not msgs[last].tool_calls:
        return 0
    answered = {m.tool_call_id for m in msgs[last + 1:] if m.role == "tool"}
    missing = [c for c in msgs[last].tool_calls if c.id not in answered]
    for call in missing:
        agent._append_result(call, ToolResult("interrupted", is_error=True))
    return len(missing)


class Plugin(_BasePlugin):
    name = "agent_loop"
    requires = ("llm", "tools", "sessions")
    provides = ("agents",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.service = AgentsService(self.ctx, cfg)
        for spec in BUILTIN_PRESETS:
            self.service.register_preset(copy_spec(spec))
        self.ctx.provide("agents", self.service)
        self.ctx.effect(self.service.cancel_all)
