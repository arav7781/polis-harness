"""Tests for polis.sdk: run, stream, the tool decorator, spawn, swarm, run_sync.

The harness is built from rows that point at a test-only module
(``_polis_sdk_fakes``, registered in ``sys.modules``) providing a fake
model, sessions that emit ``session/event``, a tool registry, a minimal
agent loop and subagents, so the SDK is tested without other plugins.
"""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any, Optional

import pytest

from polis.kernel import ToolInvocation
from polis.kernel.types import (AgentResult, AgentSpec, LLMRequest, LLMResponse, Message, StreamChunk,
                                Usage, EV_ASSISTANT, EV_META, EV_SUBAGENT, EV_SUBAGENT_DONE,
                                EV_TOOL_RESULT, EV_USER, new_id)
from polis.sdk import Polis, function_tool, run_sync
from polis.testing import FakeLLM, MemorySession, MemorySessions, SimpleTools

FAKES = "_polis_sdk_fakes"


# -- the fake plugin module ------------------------------------------------------

def _script(req: LLMRequest) -> Any:
    """Policy: user text decides what the model does."""
    first = next((m.content for m in req.messages if m.role == "user"), "")
    last = req.messages[-1]
    if first.startswith("loop"):
        return {"tool": "add", "args": {"a": 1, "b": 1}}
    if last.role == "tool":
        return f"final: {last.content}"
    if first.startswith("add"):
        return {"tool": "add", "args": {"a": 2, "b": 3}}
    if first.startswith("delegate"):
        return {"tool": "task", "args": {"task": "child job"}}
    if first.startswith("noise"):
        return {"tool": "noise", "args": {}}
    if first.startswith("child"):
        return "child says hi"
    return f"echo: {first}"


class EmittingSession(MemorySession):
    def __init__(self, ctx: Any, meta: Optional[dict] = None):
        super().__init__(meta)
        self._ctx = ctx

    def append(self, type: str, data: dict):
        ev = super().append(type, data)
        self._ctx.emit("session/event", ev)
        return ev


class EmittingSessions(MemorySessions):
    def __init__(self, ctx: Any):
        super().__init__()
        self._ctx = ctx

    def create(self, meta: Optional[dict] = None) -> EmittingSession:
        s = EmittingSession(self._ctx, meta)
        self.all[s.id] = s
        s.append(EV_META, dict(meta or {}))
        return s


class EmittingLLM(FakeLLM):
    """Streams, and like real providers also emits ``llm/stream`` itself."""

    def __init__(self, ctx: Any, **kw: Any):
        super().__init__(**kw)
        self._ctx = ctx
        self.streamed = 0

    async def stream(self, req: LLMRequest):
        self.streamed += 1
        resp = await self.complete(req)
        text = resp.message.content
        for part in (text[: len(text) // 2], text[len(text) // 2:]):
            if part:
                ch = StreamChunk(text=part)
                self._ctx.emit("llm/stream", ch, req.meta)
                yield ch
        for c in resp.message.tool_calls:
            yield StreamChunk(tool_call=c)
        yield StreamChunk(done=True, response=resp)


class FakeAgent:
    def __init__(self, ctx: Any, spec: AgentSpec, session: Any, parent: Any, workspace: Optional[str]):
        self.ctx = ctx
        self.id = new_id("agent")
        self.spec = spec
        self.session = session
        self.parent = parent
        self.depth = 0 if parent is None else parent.depth + 1
        self.workspace = workspace
        self.identity = None
        self.usage = Usage()
        self.steps = 0
        self.status = "idle"
        self.meta: dict = {}

    def cancel(self) -> None:
        self.status = "cancelled"

    async def run(self, input: Any) -> AgentResult:
        ctx = self.ctx
        self.status = "running"
        self.session.append(EV_USER, Message("user", str(input)).to_dict())
        tools = ctx.tools
        for step in range(1, self.spec.max_steps + 1):
            self.steps = step
            req = LLMRequest(self.session.messages(), tools.specs(self.spec.tools), self.spec.model,
                             self.spec.instructions,
                             meta={"session_id": self.session.id, "agent_id": self.id,
                                   "agent": self.spec.name, "step": step})
            resp: LLMResponse = await ctx.waterfall("agent/request", req, final=ctx.llm.complete)
            self.usage = self.usage + resp.usage
            self.session.append(EV_ASSISTANT, {**resp.message.to_dict(), "usage": resp.usage.to_dict()})
            await ctx.serial("agent/response", self, resp)
            if resp.message.tool_calls:
                invs = [ToolInvocation(c, tools.get(c.name), self, self.session.id, self.workspace)
                        for c in resp.message.tool_calls]
                results = await asyncio.gather(*(tools.execute(i) for i in invs))
                for c, r in zip(resp.message.tool_calls, results):
                    self.session.append(EV_TOOL_RESULT, {**Message("tool", r.content, tool_call_id=c.id,
                                                                   name=c.name).to_dict(),
                                                         "is_error": r.is_error})
                continue
            self.status = "completed"
            return AgentResult(resp.message.content, "completed", self.session.id, self.usage, step)
        self.status = "max_steps"
        return AgentResult("", "max_steps", self.session.id, self.usage, self.steps)


class FakeAgents:
    def __init__(self, ctx: Any):
        self.ctx = ctx
        self._presets = {"general": AgentSpec(name="general", max_steps=5),
                         "worker": AgentSpec(name="worker", max_steps=3)}

    def create(self, spec, session=None, parent=None, workspace=None, identity=None) -> FakeAgent:
        session = session or self.ctx.sessions.create({"agent": spec.name})
        return FakeAgent(self.ctx, spec, session, parent, workspace)

    def presets(self) -> dict:
        return dict(self._presets)

    def register_preset(self, spec: AgentSpec):
        self._presets[spec.name] = spec
        return lambda: self._presets.pop(spec.name, None)


class FakeSubagents:
    def __init__(self, ctx: Any):
        self.ctx = ctx

    async def spawn(self, parent: Any, spec: Any, task: str) -> AgentResult:
        if isinstance(spec, str):
            spec = self.ctx.agents.presets().get(spec) or AgentSpec(name=spec)
        child_ses = self.ctx.sessions.create({"agent": spec.name, "parent_session": parent.session.id})
        parent.session.append(EV_SUBAGENT, {"child_session": child_ses.id, "agent": spec.name, "task": task})
        child = self.ctx.agents.create(spec, session=child_ses, parent=parent)
        res = await child.run(task)
        parent.session.append(EV_SUBAGENT_DONE, {"child_session": child_ses.id, "status": res.status,
                                                 "output": res.output})
        return res

    async def fan_out(self, parent: Any, jobs: list, concurrency: Optional[int] = None) -> list:
        return list(await asyncio.gather(*(self.spawn(parent, s, t) for s, t in jobs)))


class FakeOrchestrator:
    def __init__(self):
        self.calls: list = []

    async def run(self, goal: str, *, workers: int = 8, tasks=None, **kw: Any) -> dict:
        self.calls.append((goal, workers, tasks, kw))
        return {"goal": goal, "workers": workers, "tasks": len(tasks or []), "kw": kw}


def _apply(ctx: Any, config: Any = None) -> None:
    ctx.provide("llm", EmittingLLM(ctx, fn=_script))
    ctx.provide("sessions", EmittingSessions(ctx))
    ctx.provide("tools", SimpleTools())
    ctx.provide("agents", FakeAgents(ctx))
    ctx.provide("subagents", FakeSubagents(ctx))
    ctx.provide("orchestrator", FakeOrchestrator())

    async def task_tool(args: dict, inv: ToolInvocation) -> str:
        res = await ctx.subagents.spawn(inv.agent, "worker", args["task"])
        return res.output

    async def noise(args: dict, inv: ToolInvocation) -> str:
        other = ctx.sessions.create({"agent": "stranger"})
        other.append(EV_USER, Message("user", "unrelated").to_dict())
        return "made noise"

    from polis.kernel import Tool
    ctx.tools.register(Tool("task", "spawn one subagent", {"type": "object", "properties": {
        "task": {"type": "string"}}}, task_tool, "spawn"))
    ctx.tools.register(Tool("noise", "touch another session", {"type": "object", "properties": {}}, noise))


_mod = types.ModuleType(FAKES)
_mod.apply = _apply  # type: ignore[attr-defined]
sys.modules[FAKES] = _mod

ROWS = [{"id": "fakes", "use": FAKES}]


def make(tmp_path, **kw: Any) -> Polis:
    return Polis(rows=ROWS, workspace=str(tmp_path), **kw)


def _add_fn():
    def add(a: int, b: int = 0) -> int:
        """Add two numbers.

        Args:
            a: first number
            b: second number
        """
        return a + b
    return add


# -- tests ---------------------------------------------------------------------------

def test_run_with_runtime_tool(tmp_path):
    async def main():
        async with make(tmp_path) as p:
            assert p.harness.started and p.ctx.has("agents")
            add = p.tool(_add_fn())
            assert add(1, 2) == 3  # function returned unchanged
            spec = p.ctx.tools.get("add").spec
            assert spec.parameters["required"] == ["a"]
            assert spec.parameters["properties"]["a"]["type"] == "integer"
            assert "Add two numbers" in spec.description
            res = await p.run("add please")
            assert res.status == "completed"
            assert res.output == "final: 5"
            assert len(p.sessions()) == 1
        assert not p.harness.started
    asyncio.run(main())


def test_tool_registered_before_start_and_options(tmp_path):
    async def main():
        p = make(tmp_path)

        @p.tool(name="add", permission="read")
        async def adder(a: int, b: int = 0, inv: Any = None) -> str:
            assert isinstance(inv, ToolInvocation)
            return str(a + b + 100)

        assert adder.tool.permission == "read"
        async with p:
            t = p.ctx.tools.get("add")
            assert t is not None and "inv" not in t.parameters["properties"]
            res = await p.run("add")
            assert res.output == "final: 105"
        # unregistered on close
        assert p.ctx.get("tools") is None or p.ctx.tools.get("add") is None
    asyncio.run(main())


def test_fallback_schema_builder():
    from polis.sdk import _build_tool
    from typing import Literal

    def f(name: str, tags: list[str], mode: Literal["a", "b"] = "a", n: Optional[int] = None):
        """Do f.

        Args:
            name: who
        """
    t = _build_tool(f, None, "none", None, None)
    props = t.parameters["properties"]
    assert props["name"] == {"type": "string", "description": "who"}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert props["mode"]["enum"] == ["a", "b"] and props["mode"]["default"] == "a"
    assert props["n"]["type"] == "integer"
    assert t.parameters["required"] == ["name", "tags"]
    assert function_tool(f).name == "f"


def test_spec_overrides_and_model(tmp_path):
    async def main():
        async with make(tmp_path, model="m-1", yes=True) as p:
            spec = p.agent_spec("general", max_steps=2)
            assert spec.model == "m-1" and spec.max_steps == 2 and spec.permission_preset == "full-auto"
            assert p.harness.settings["llm"]["model"] == "m-1"
            res = await p.run("loop forever", max_steps=2)
            assert res.status == "max_steps"
            with pytest.raises(TypeError):
                await p.run("x", not_a_field=1)
            custom = await p.run("hello", agent=AgentSpec(name="custom"))
            assert custom.output == "echo: hello"
    asyncio.run(main())


def test_stream_text_tools_subagents_and_filter(tmp_path):
    async def main():
        async with make(tmp_path) as p:
            evs = [e async for e in p.stream("delegate this")]
            types_ = [e["type"] for e in evs]
            assert types_[-1] == "result"
            final = evs[-1]
            assert final["status"] == "completed" and final["output"] == "final: child says hi"
            assert isinstance(final["result"], AgentResult)
            texts = [e for e in evs if e["type"] == "text"]
            # deltas of the root and of the child; llm/stream duplicates removed
            root_text = "".join(e["text"] for e in texts if not e["subagent"])
            child_text = "".join(e["text"] for e in texts if e["subagent"])
            assert root_text == "final: child says hi"
            assert child_text == "child says hi"
            assert any(e["type"] == "tool_call" and e["name"] == "task" for e in evs)
            assert any(e["type"] == "tool_result" and e["content"] == "child says hi" for e in evs)
            sub = [e for e in evs if e["type"] == "subagent"]
            assert [e["event"] for e in sub] == ["spawned", "finished"]
            assert p.ctx.llm.streamed == 3  # every model call went through llm.stream

            evs2 = [e async for e in p.stream("noise now")]
            sids = {e["session_id"] for e in evs2 if "session_id" in e}
            assert len(sids) == 1  # the stranger session is filtered out
            assert evs2[-1]["output"] == "final: made noise"
    asyncio.run(main())


def test_stream_without_llm_stream_and_early_exit(tmp_path):
    async def main():
        async with make(tmp_path) as p:
            evs = [e async for e in p.stream("plain", use_llm_stream=False)]
            assert p.ctx.llm.streamed == 0
            assert [e["type"] for e in evs if e["type"] in ("assistant", "result")] == ["assistant", "result"]
            assert not [e for e in evs if e["type"] == "text"]
            # stopping early cleans up the listeners
            n = len(p.ctx.bus.listeners("session/event"))
            agen = p.stream("add")
            first = await agen.__anext__()
            assert first["type"] in ("user", "text", "assistant")
            await agen.aclose()
            assert len(p.ctx.bus.listeners("session/event")) == n
    asyncio.run(main())


def test_spawn_fan_out_swarm(tmp_path):
    async def main():
        async with make(tmp_path) as p:
            r = await p.spawn("worker", "child task")
            assert r.output == "child says hi"
            rs = await p.fan_out([("worker", "child a"), ("worker", "child b")])
            assert [x.output for x in rs] == ["child says hi"] * 2
            report = await p.swarm("goal", workers=4, tasks=[{"id": "t1"}], checks={"x": 1})
            assert report == {"goal": "goal", "workers": 4, "tasks": 1, "kw": {"checks": {"x": 1}}}
            root = [s for s in p.sessions() if s.get("title") == "sdk root"]
            assert len(root) == 1
            assert len(p.sessions(parent=root[0]["id"])) == 3
    asyncio.run(main())


def test_run_sync(tmp_path):
    res = run_sync("hello there", rows=ROWS, workspace=str(tmp_path), max_steps=3)
    assert res.status == "completed" and res.output == "echo: hello there"


def test_run_starts_lazily(tmp_path):
    async def main():
        p = make(tmp_path)
        try:
            res = await p.run("hi")
            assert res.output == "echo: hi"
        finally:
            await p.close()
    asyncio.run(main())
