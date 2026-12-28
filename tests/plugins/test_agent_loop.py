"""Tests for polis.plugins.agent_loop (the `agents` service)."""

from __future__ import annotations

import asyncio
import time

from polis.kernel import AgentStop, Tool
from polis.kernel.types import (EV_ASSISTANT, EV_ERROR, EV_STATUS, EV_SYSTEM, EV_TOOL_RESULT, EV_USER,
                                AgentSpec, LLMResponse, Message, ToolCall, Usage)
from polis.plugins import agent_loop
from polis.testing import FakeLLM, MemorySessions, SimpleTools, make_ctx, tool_call


async def setup(llm=None, tools=None, config=None, **extra):
    llm = llm or FakeLLM()
    tools = tools or SimpleTools()
    sessions = MemorySessions()
    ctx = await make_ctx(llm=llm, tools=tools, sessions=sessions, **extra)
    await ctx.plugin(agent_loop.Plugin, config or agent_loop.Config(retry_backoff=0.0))
    return ctx, ctx.agents, llm, tools, sessions


def add_tool(tools, name, fn, permission="read"):
    tools.register(Tool(name, f"{name} tool", {"type": "object", "properties": {}}, fn, permission))


def types_of(session):
    return [e.type for e in session.events()]


def test_simple_answer():
    async def main():
        ctx, agents, llm, _, sessions = await setup(FakeLLM(["hello there"]))
        statuses = []
        ctx.on("agent/status", lambda a, s: statuses.append(s))
        order = []
        ctx.on("agent/start", lambda a, i: order.append(("start", i)))
        ctx.on("agent/finish", lambda a, r: order.append(("finish", r.status)))
        agent = agents.create(AgentSpec(name="a", instructions="be nice"))
        assert agent.status == "idle" and agent.depth == 0
        res = await agent.run("hi")
        assert res.status == "completed" and res.output == "hello there"
        assert res.steps == 1 and res.session_id == agent.session.id
        assert res.usage.input_tokens == 10
        assert statuses == ["running", "completed"]
        assert order == [("start", "hi"), ("finish", "completed")]
        t = types_of(agent.session)
        assert t.index(EV_USER) < t.index(EV_SYSTEM) < t.index(EV_ASSISTANT)
        req = llm.requests[0]
        assert req.system == "be nice"
        assert req.meta["agent_id"] == agent.id and req.meta["step"] == 1
        assert req.meta["session_id"] == agent.session.id and req.meta["agent"] == "a"
        assert sessions.all[agent.session.id].meta["agent"] == "a"
        ev = [e for e in agent.session.events() if e.type == EV_ASSISTANT][0]
        assert ev.data["usage"]["output_tokens"] == 5
    asyncio.run(main())


def test_tool_loop_and_unknown_tool():
    async def main():
        llm = FakeLLM([tool_call("echo", text="ping"), tool_call("nope"), "finished"])
        ctx, agents, _, tools, _ = await setup(llm)
        seen = []

        def echo(args, inv):
            seen.append((inv.agent, inv.session_id, inv.workspace))
            return "echo:" + args["text"]
        add_tool(tools, "echo", echo)
        agent = agents.create(AgentSpec(name="t"), workspace="/tmp")
        res = await agent.run("go")
        assert res.status == "completed" and res.output == "finished" and res.steps == 3
        assert seen == [(agent, agent.session.id, "/tmp")]
        results = [e.data for e in agent.session.events() if e.type == EV_TOOL_RESULT]
        assert results[0]["content"] == "echo:ping" and results[0]["is_error"] is False
        assert results[0]["role"] == "tool" and results[0]["name"] == "echo"
        assert results[1]["is_error"] is True
        # the third request saw both results
        msgs = llm.requests[2].messages
        assert [m.role for m in msgs] == ["user", "assistant", "tool", "assistant", "tool"]
        assert llm.requests[0].tools[0].name == "echo"
    asyncio.run(main())


def test_parallel_tool_calls_are_concurrent_and_ordered():
    async def main():
        llm = FakeLLM([[{"tool": "slow_a", "id": "c1"}, {"tool": "slow_b", "id": "c2"}], "ok"])
        ctx, agents, _, tools, _ = await setup(llm)

        async def slow_a(args, inv):
            await asyncio.sleep(0.2)
            return "A"

        async def slow_b(args, inv):
            await asyncio.sleep(0.1)
            return "B"
        add_tool(tools, "slow_a", slow_a)
        add_tool(tools, "slow_b", slow_b)
        agent = agents.create(AgentSpec())
        t0 = time.monotonic()
        res = await agent.run("x")
        assert time.monotonic() - t0 < 0.35
        assert res.status == "completed"
        results = [e.data for e in agent.session.events() if e.type == EV_TOOL_RESULT]
        assert [(r["tool_call_id"], r["content"]) for r in results] == [("c1", "A"), ("c2", "B")]
    asyncio.run(main())


def test_max_steps():
    async def main():
        llm = FakeLLM(fn=lambda req: tool_call("noop"))
        ctx, agents, _, tools, _ = await setup(llm)
        add_tool(tools, "noop", lambda a, i: "ok")
        res = await agents.create(AgentSpec(max_steps=3)).run("loop")
        assert res.status == "max_steps" and res.steps == 3 and len(llm.requests) == 3
    asyncio.run(main())


def test_agent_stop_from_pre_step():
    async def main():
        llm = FakeLLM(fn=lambda req: tool_call("noop"))
        ctx, agents, _, tools, _ = await setup(llm)
        add_tool(tools, "noop", lambda a, i: "ok")

        def guard(agent, step):
            if step == 2:
                raise AgentStop("budget_exceeded", "too much")
        ctx.on("agent/pre-step", guard)
        agent = agents.create(AgentSpec())
        res = await agent.run("x")
        assert res.status == "budget_exceeded" and res.error == "too much"
        assert agent.status == "budget_exceeded" and len(llm.requests) == 1
    asyncio.run(main())


def test_listener_exception_gives_error():
    async def main():
        ctx, agents, *_ = await setup()

        def bad(agent, resp):
            raise ValueError("boom")
        ctx.on("agent/response", bad)
        agent = agents.create(AgentSpec())
        res = await agent.run("x")
        assert res.status == "error" and "boom" in res.error
        assert any(e.type == EV_ERROR for e in agent.session.events())
    asyncio.run(main())


class Flaky(Exception):
    retryable = True


def test_retry_on_retryable_error_and_on_bail():
    async def main():
        calls = {"n": 0}

        def fn(req):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise Flaky("503")
            return "recovered"
        ctx, agents, *_ = await setup(FakeLLM(fn=fn))
        agent = agents.create(AgentSpec())
        res = await agent.run("x")
        assert res.status == "completed" and res.output == "recovered" and calls["n"] == 3
        retries = [e for e in agent.session.events() if e.type == EV_ERROR]
        assert len(retries) == 2 and retries[0].data["retrying"] is True

        # a plain error is retried only when a listener says so
        calls2 = {"n": 0}

        def fn2(req):
            calls2["n"] += 1
            if calls2["n"] == 1:
                raise RuntimeError("once")
            return "fine"
        ctx2, agents2, *_ = await setup(FakeLLM(fn=fn2))
        errs = []
        ctx2.on("agent/request-error", lambda a, e: errs.append(e) or "retry")
        res2 = await agents2.create(AgentSpec()).run("x")
        assert res2.status == "completed" and len(errs) == 1

        # without a listener the run ends with status error
        ctx3, agents3, *_ = await setup(FakeLLM(fn=lambda r: (_ for _ in ()).throw(RuntimeError("dead"))))
        a3 = agents3.create(AgentSpec())
        res3 = await a3.run("x")
        assert res3.status == "error" and "dead" in res3.error
        assert [e for e in a3.session.events() if e.type == EV_ERROR][-1].data["error"].startswith("RuntimeError")

        # retries are bounded
        n = {"n": 0}

        def always(req):
            n["n"] += 1
            raise Flaky("x")
        ctx4, agents4, *_ = await setup(FakeLLM(fn=always))
        res4 = await agents4.create(AgentSpec()).run("x")
        assert res4.status == "error" and n["n"] == 4  # 1 + max_retries
    asyncio.run(main())


def test_cancel_mid_tool():
    async def main():
        llm = FakeLLM([tool_call("sleepy"), "never"])
        ctx, agents, _, tools, _ = await setup(llm)
        started = asyncio.Event()

        async def sleepy(args, inv):
            started.set()
            await asyncio.sleep(5)
            return "late"
        add_tool(tools, "sleepy", sleepy)
        parent = agents.create(AgentSpec(name="p"))
        child = agents.create(AgentSpec(name="c"), parent=parent)
        assert child.depth == 1 and agents.children(parent) == [child]
        assert child.session.meta["parent_session"] == parent.session.id
        task = asyncio.ensure_future(parent.run("x"))
        await started.wait()
        assert parent in agents.live() and agents.get(parent.id) is parent
        t0 = time.monotonic()
        parent.cancel()
        res = await task
        assert time.monotonic() - t0 < 1.0
        assert res.status == "cancelled" and parent.status == "cancelled"
        results = [e.data for e in parent.session.events() if e.type == EV_TOOL_RESULT]
        assert results and results[0]["content"] == "cancelled" and results[0]["is_error"]
        assert parent not in agents.running()
        # the agent can run again afterwards
        res2 = await parent.run("again")
        assert res2.status == "completed"
    asyncio.run(main())


def test_external_cancel_reraises():
    async def main():
        async def slow(req):
            await asyncio.sleep(5)
            return "x"
        ctx, agents, *_ = await setup(FakeLLM(fn=slow))
        agent = agents.create(AgentSpec())
        task = asyncio.ensure_future(agent.run("x"))
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
            raise AssertionError("expected CancelledError")
        except asyncio.CancelledError:
            pass
        assert agent.status == "cancelled"
    asyncio.run(main())


def test_waterfall_request_interception():
    async def main():
        llm = FakeLLM(["real"])
        ctx, agents, *_ = await setup(llm)
        ctx.on("agent/request", lambda req, nxt: LLMResponse(Message("assistant", "mocked"), Usage(1, 1)))
        res = await agents.create(AgentSpec()).run("x")
        assert res.output == "mocked" and llm.requests == []

        # a pass-through listener can rewrite the request
        llm2 = FakeLLM(["real"])
        ctx2, agents2, *_ = await setup(llm2)

        async def rewrite(req, nxt):
            req.temperature = 0.1
            return await nxt(req)
        ctx2.on("agent/request", rewrite)
        res2 = await agents2.create(AgentSpec()).run("x")
        assert res2.output == "real" and llm2.requests[0].temperature == 0.1
    asyncio.run(main())


def test_turn_stopping_continuation():
    async def main():
        llm = FakeLLM(["first", "second"])
        ctx, agents, *_ = await setup(llm)
        n = {"n": 0}

        def nudge(agent, resp):
            n["n"] += 1
            return Message("user", "keep going") if n["n"] == 1 else None
        ctx.on("agent/turn-stopping", nudge)
        agent = agents.create(AgentSpec())
        res = await agent.run("x")
        assert res.output == "second" and res.steps == 2
        assert [m.content for m in llm.requests[1].messages] == ["x", "first", "keep going"]
    asyncio.run(main())


class FakeCost:
    def __init__(self):
        self.calls = []

    def price(self, model, usage):
        return 0.01

    def record(self, scope, model, usage):
        self.calls.append((scope, model))
        return Usage(usage.input_tokens, usage.output_tokens, usage.cached_tokens, 0.01)

    def total(self, scope=None):
        return Usage()


def test_cost_recorded_and_max_cost():
    async def main():
        cost = FakeCost()
        llm = FakeLLM(fn=lambda req: tool_call("noop"))
        ctx, agents, _, tools, _ = await setup(llm, cost=cost)
        add_tool(tools, "noop", lambda a, i: "ok")
        agent = agents.create(AgentSpec(max_cost=0.025))
        res = await agent.run("x")
        assert cost.calls[0] == (agent.id, "fake-model")
        assert res.status == "budget_exceeded" and len(cost.calls) == 3
        assert abs(agent.usage.cost - 0.03) < 1e-9
        ev = [e for e in agent.session.events() if e.type == EV_ASSISTANT][0]
        assert ev.data["usage"]["cost"] == 0.01
    asyncio.run(main())


class FakeCompaction:
    def __init__(self):
        self.calls = []

    def count_tokens(self, messages, system=""):
        return 0

    async def maybe_compact(self, agent, messages, system):
        self.calls.append((agent, len(messages), system))
        return messages[-1:]


class FakePrompt:
    def __init__(self):
        self.text = "SYS1"

    def add(self, key, text, order=50):
        return lambda: None

    async def assemble(self, agent):
        return self.text + ":" + agent.spec.name


def test_compaction_and_system_prompt_services():
    async def main():
        comp, sp = FakeCompaction(), FakePrompt()
        llm = FakeLLM([tool_call("noop"), tool_call("noop"), "end"])
        ctx, agents, _, tools, _ = await setup(llm, compaction=comp, system_prompt=sp)

        def noop(args, inv):
            sp.text = "SYS2"
            return "ok"
        add_tool(tools, "noop", noop)
        agent = agents.create(AgentSpec(name="z"))
        res = await agent.run("x")
        assert res.status == "completed" and len(comp.calls) == 3
        assert comp.calls[0][0] is agent and comp.calls[0][2] == "SYS1:z"
        assert all(len(r.messages) == 1 for r in llm.requests)
        systems = [e.data for e in agent.session.events() if e.type == EV_SYSTEM]
        assert [s["content"] for s in systems] == ["SYS1:z", "SYS2:z"] and all(s["hash"] for s in systems)
    asyncio.run(main())


def test_resume_with_dangling_tool_call():
    async def main():
        llm = FakeLLM(["resumed answer"])
        ctx, agents, _, _, sessions = await setup(llm)
        s = sessions.create({"agent": "worker"})
        s.append(EV_USER, Message("user", "do it").to_dict())
        s.append(EV_ASSISTANT, Message("assistant", "", [ToolCall("c1", "read_file", {}),
                                                         ToolCall("c2", "grep", {})]).to_dict())
        s.append(EV_TOOL_RESULT, dict(Message("tool", "ok", tool_call_id="c1", name="read_file").to_dict(),
                                      is_error=False))
        agent = agents.resume(s.id)
        assert agent.spec.name == "worker" and agent.session is s
        msgs = s.messages()
        assert msgs[-1].role == "tool" and msgs[-1].tool_call_id == "c2" and msgs[-1].content == "interrupted"
        res = await agent.run(None)
        assert res.status == "completed" and res.output == "resumed answer"
        assert [m.role for m in llm.requests[0].messages] == ["user", "assistant", "tool", "tool"]
    asyncio.run(main())


def test_presets_and_tool_allowlist():
    async def main():
        llm = FakeLLM([tool_call("write_file"), "done"])
        ctx, agents, _, tools, _ = await setup(llm)
        ran = []
        add_tool(tools, "write_file", lambda a, i: ran.append(1) or "wrote", "write")
        add_tool(tools, "read_file", lambda a, i: "content")
        names = set(agents.presets())
        assert {"general", "planner", "worker", "verifier", "explorer"} <= names
        ex = agents.presets()["explorer"]
        assert ex.permission_preset == "read-only" and "grep" in ex.tools and ex.instructions
        agent = agents.create("explorer")
        agent.spec.tools.append("x")  # a copy: the preset is untouched
        assert "x" not in agents.presets()["explorer"].tools
        res = await agent.run("look")
        assert res.status == "completed" and ran == []
        assert [t.name for t in llm.requests[0].tools] == ["read_file"]
        r = [e.data for e in agent.session.events() if e.type == EV_TOOL_RESULT][0]
        assert r["is_error"] and "not available" in r["content"]

        undo = agents.register_preset(AgentSpec(name="custom", instructions="c"))
        assert agents.create("custom").spec.instructions == "c"
        undo()
        assert "custom" not in agents.presets()
    asyncio.run(main())


def test_streaming():
    async def main():
        llm = FakeLLM(["streamed text"])
        ctx, agents, *_ = await setup(llm, config=agent_loop.Config(stream=True, retry_backoff=0))
        chunks = []
        ctx.on("llm/stream", lambda c, meta: chunks.append((c, meta)))
        agent = agents.create(AgentSpec())
        res = await agent.run("x")
        assert res.output == "streamed text"
        assert chunks[0][0].text == "streamed text" and chunks[-1][0].done
        assert chunks[0][1] == {"agent_id": agent.id, "session_id": agent.session.id}
    asyncio.run(main())


def test_plugin_dispose_removes_service_and_status_logged():
    async def main():
        ctx, agents, *_ = await setup()
        agent = agents.create(AgentSpec())
        await agent.run("x")
        statuses = [e.data["status"] for e in agent.session.events() if e.type == EV_STATUS]
        assert statuses == ["running", "completed"]
        await ctx.dispose()
        assert ctx.get("agents") is None
    asyncio.run(main())
