"""Test-only plugin modules for the CLI tests.

``Plugin`` provides a fake ``llm`` (``polis.testing.FakeLLM`` with a scripted
fn), ``sessions`` (``MemorySessions`` that emit ``session/event`` and, like a
durable backend, outlive one harness),
``tools`` (``SimpleTools`` with an ``echo`` and a ``fail`` tool) and a tiny
``agents`` service (call the model, run tool calls, call again, return an
``AgentResult``), so the CLI can be tested without the real plugins.

The model's script, by prompt:

* contains ``tool``  -> calls ``echo(text="hi")`` then answers ``used echo: hi``
* contains ``fail``  -> calls ``fail`` then answers ``tool failed``
* contains ``loop``  -> keeps calling ``echo`` (ends with status max_steps)
* contains ``hang``  -> sends SIGINT to this process, then waits to be cancelled
* otherwise          -> answers ``echo: <prompt>``

``OrchestratorPlugin`` and ``WebPlugin`` fake the ``orchestrator`` and
``web`` services. ``STATE`` records what happened, for assertions.
"""

from __future__ import annotations

import asyncio
import os
import signal
from typing import Any, Optional

from polis.kernel import Plugin as BasePlugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import (EV_ASSISTANT, EV_TOOL_RESULT, EV_USER, AgentResult, AgentSpec,
                                LLMRequest, Message, StreamChunk, Usage, new_id)
from polis.testing import FakeLLM, MemorySession, MemorySessions, SimpleTools

STATE: dict[str, Any] = {}


def reset() -> None:
    STATE.clear()
    STATE.update(started=0, stopped=0, cancelled=0, orchestrator_calls=[], served=[],
                 sessions={})  # sessions outlive a harness, like a durable backend


reset()


def script(req: LLMRequest) -> Any:
    first = next((m.content for m in req.messages if m.role == "user"), "")
    last = req.messages[-1] if req.messages else None
    if "hang" in first:
        return _hang()
    if "loop" in first:
        return {"tool": "echo", "args": {"text": "again"}}
    if "fail" in first:
        if last is not None and last.role == "tool":
            return "tool failed"
        return {"tool": "fail", "args": {}}
    if "tool" in first:
        if last is not None and last.role == "tool":
            return f"used echo: {last.content}"
        return {"tool": "echo", "args": {"text": "hi"}}
    return f"echo: {last.content if last is not None else ''}"


async def _hang() -> str:
    os.kill(os.getpid(), signal.SIGINT)
    await asyncio.sleep(30)
    return "never"


class EmittingSessions(MemorySessions):
    """MemorySessions whose appends emit ``session/event`` like the real plugin."""

    def __init__(self, ctx: Any):
        super().__init__()
        self.all = STATE["sessions"]
        self.ctx = ctx

    def create(self, meta: Optional[dict] = None) -> MemorySession:
        s = super().create(meta)
        orig = s.append

        def append(type: str, data: dict):
            ev = orig(type, data)
            s.emitter.emit("session/event", ev)  # type: ignore[attr-defined]
            return ev
        s.append = append  # type: ignore[method-assign]
        s.emitter = self.ctx  # type: ignore[attr-defined]
        return s

    def open(self, session_id: str) -> MemorySession:
        s = super().open(session_id)
        s.emitter = self.ctx  # type: ignore[attr-defined]  # re-bind to this harness
        return s


class FakeAgent:
    def __init__(self, ctx: Any, spec: AgentSpec, session: Any, workspace: Optional[str]):
        self.ctx = ctx
        self.id = new_id("agent")
        self.spec = spec
        self.session = session
        self.parent = None
        self.depth = 0
        self.workspace = workspace or ""
        self.identity = None
        self.usage = Usage()
        self.steps = 0
        self.status = "idle"
        self.meta: dict = {}
        self._cancelled = False
        self._current: Optional[asyncio.Task] = None

    def cancel(self) -> None:
        self._cancelled = True
        STATE["cancelled"] += 1
        if self._current is not None:
            self._current.cancel()

    def _result(self, output: str, status: str, error: Optional[str] = None) -> AgentResult:
        self.status = status
        return AgentResult(output, status, self.session.id, self.usage, self.steps, error=error)  # type: ignore[arg-type]

    async def run(self, input: str | Message) -> AgentResult:
        ctx = self.ctx
        msg = input if isinstance(input, Message) else Message("user", input)
        self.session.append(EV_USER, msg.to_dict())
        self.status = "running"
        for step in range(1, self.spec.max_steps + 1):
            if self._cancelled:
                return self._result("", "cancelled")
            self.steps = step
            req = LLMRequest(self.session.messages(), ctx.tools.specs(self.spec.tools), self.spec.model,
                             self.spec.instructions,
                             meta={"session_id": self.session.id, "agent_id": self.id, "step": step})
            self._current = asyncio.ensure_future(ctx.llm.complete(req))
            try:
                resp = await self._current
            except asyncio.CancelledError:
                if self._cancelled:
                    return self._result("", "cancelled")
                raise
            finally:
                self._current = None
            self.usage = self.usage + resp.usage
            if resp.message.content:
                ctx.emit("llm/stream", StreamChunk(text=resp.message.content), req.meta)
            self.session.append(EV_ASSISTANT, dict(resp.message.to_dict(), usage=resp.usage.to_dict()))
            if resp.message.tool_calls:
                invs = [ToolInvocation(c, ctx.tools.get(c.name), self, self.session.id, self.workspace)
                        for c in resp.message.tool_calls]
                results = await asyncio.gather(*(ctx.tools.execute(i) for i in invs))
                for c, r in zip(resp.message.tool_calls, results):
                    m = Message("tool", r.content, tool_call_id=c.id, name=c.name)
                    self.session.append(EV_TOOL_RESULT, dict(m.to_dict(), is_error=r.is_error))
                continue
            return self._result(resp.message.content, "completed")
        return self._result("", "max_steps")


class FakeAgents:
    def __init__(self, ctx: Any):
        self.ctx = ctx
        self._presets = {"general": AgentSpec(name="general", max_steps=6),
                         "worker": AgentSpec(name="worker", max_steps=6)}
        self.created: list[FakeAgent] = []

    def create(self, spec: AgentSpec, session: Any = None, parent: Any = None,
               workspace: Optional[str] = None, identity: Any = None) -> FakeAgent:
        session = session or self.ctx.sessions.create({"agent": spec.name, "title": spec.name})
        a = FakeAgent(self.ctx, spec, session, workspace)
        self.created.append(a)
        return a

    def presets(self) -> dict[str, AgentSpec]:
        return dict(self._presets)

    def register_preset(self, spec: AgentSpec):
        self._presets[spec.name] = spec
        return lambda: self._presets.pop(spec.name, None)


def _echo(args: dict, inv: ToolInvocation) -> str:
    return str(args.get("text", ""))


def _fail(args: dict, inv: ToolInvocation) -> str:
    raise RuntimeError("boom\nsecond line")


class Plugin(BasePlugin):
    name = "cli_fixtures"
    provides = ("llm", "sessions", "tools", "agents")

    def setup(self) -> None:
        ctx = self.ctx
        root = ctx.root()
        STATE["started"] += 1
        STATE["settings"] = dict(root.config or {})
        ctx.provide("llm", FakeLLM(fn=script))
        ctx.provide("sessions", EmittingSessions(root))
        tools = SimpleTools()
        tools.register(Tool("echo", "echo text", {"type": "object", "properties": {"text": {"type": "string"}}},
                            _echo))
        tools.register(Tool("fail", "always fails", {"type": "object", "properties": {}}, _fail))
        ctx.provide("tools", tools)
        ctx.provide("agents", FakeAgents(root))

    def teardown(self) -> None:
        STATE["stopped"] += 1


class FakeOrchestrator:
    async def run(self, goal: str, *, workers: int = 8, planner: str = "planner", worker: str = "worker",
                  verifier: Optional[str] = None, checks: Optional[dict] = None,
                  tasks: Optional[list[dict]] = None, parent: Any = None) -> dict:
        STATE["orchestrator_calls"].append({"goal": goal, "workers": workers, "tasks": tasks})
        n = len(tasks) if tasks else 3
        return {"goal": goal, "workers": workers, "status": "completed",
                "tasks": [{"id": f"t{i}", "status": "done"} for i in range(n)]}


class OrchestratorPlugin(BasePlugin):
    name = "orchestrator"
    provides = ("orchestrator",)

    def setup(self) -> None:
        self.ctx.provide("orchestrator", FakeOrchestrator())


class FakeWeb:
    url = "http://127.0.0.1:9999/"

    async def serve_forever(self, port: Optional[int] = None) -> None:
        STATE["served"].append(port)


class StartableWeb:
    """Shaped like polis.plugins.web: ``start()`` takes no port (settings web.port)."""

    def __init__(self) -> None:
        self.running = False
        self.url = ""

    async def start(self) -> str:
        self.running = True
        self.url = "http://127.0.0.1:7777/?token=t"
        STATE["served"].append("start")
        os.kill(os.getpid(), signal.SIGINT)  # the user presses Ctrl-C at once
        return self.url


class StartableWebPlugin(BasePlugin):
    name = "web"
    provides = ("web",)

    def setup(self) -> None:
        self.ctx.provide("web", StartableWeb())


class WebPlugin(BasePlugin):
    name = "web"
    provides = ("web",)

    def setup(self) -> None:
        self.ctx.provide("web", FakeWeb())
