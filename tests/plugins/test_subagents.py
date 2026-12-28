"""Tests for polis.plugins.subagents (spawn, fan_out, task/fan_out tools)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Optional

import pytest

from polis.kernel import Context
from polis.kernel.services import ToolInvocation
from polis.kernel.types import (EV_STATUS, EV_SUBAGENT, EV_SUBAGENT_DONE, AgentResult, AgentSpec,
                                ToolCall, Usage, new_id)
from polis.plugins import subagents as sub
from polis.testing import FakeLLM, MemorySessions, SimpleTools, make_ctx, tool_call


# -- fakes -----------------------------------------------------------------------

class FakeAgent:
    def __init__(self, owner: "FakeAgents", spec: AgentSpec, session: Any, parent: Any,
                 workspace: Optional[str], identity: Any):
        self.owner = owner
        self.id = new_id("agent")
        self.spec = spec
        self.session = session if session is not None else owner.sessions.create({"agent": spec.name})
        self.parent = parent
        self.depth = parent.depth + 1 if parent is not None else 0
        self.workspace = workspace or "/ws"
        self.identity = identity
        self.usage = Usage()
        self.steps = 0
        self.status = "idle"
        self.meta: dict = {}
        self.cancelled = False

    async def run(self, input: Any) -> AgentResult:
        self.status = "running"
        self.owner.started.append(self)
        r = await self.owner.behavior(self, input)
        self.status = r.status
        return r

    def cancel(self) -> None:
        self.cancelled = True


async def default_behavior(agent: FakeAgent, task: str) -> AgentResult:
    await asyncio.sleep(agent.spec.meta.get("sleep", 0.2))
    if "boom" in task:
        raise RuntimeError("child exploded")
    agent.steps = 1
    agent.usage = Usage(10, 5, cost=agent.spec.meta.get("cost", 0.01))
    return AgentResult(f"done: {task}", "completed", agent.session.id, agent.usage, 1)


class FakeAgents:
    def __init__(self, behavior: Callable[[FakeAgent, str], Awaitable[AgentResult]] = default_behavior):
        self.behavior = behavior
        self.sessions = MemorySessions()
        self.created: list[FakeAgent] = []
        self.started: list[FakeAgent] = []
        self._presets = {"general": AgentSpec("general"), "worker": AgentSpec("worker"),
                         "explorer": AgentSpec("explorer", tools=["read_file", "grep"])}

    def create(self, spec, session=None, parent=None, workspace=None, identity=None):
        a = FakeAgent(self, spec, session, parent, workspace, identity)
        self.created.append(a)
        return a

    def presets(self):
        return dict(self._presets)

    def register_preset(self, spec):
        self._presets[spec.name] = spec
        return lambda: self._presets.pop(spec.name, None)


async def setup(behavior=default_behavior, config: Optional[sub.Config] = None, **services: Any):
    agents = FakeAgents(behavior)
    sessions = services.pop("sessions", MemorySessions())
    tools = services.pop("tools", SimpleTools())
    ctx = await make_ctx(agents=agents, sessions=sessions, tools=tools, **services)
    pctx = await ctx.plugin(sub.Plugin, config or sub.Config())
    return ctx, pctx, agents, sessions, tools


def make_parent(agents: FakeAgents, sessions: MemorySessions, spec: Optional[AgentSpec] = None) -> FakeAgent:
    return agents.create(spec or AgentSpec("boss"), session=sessions.create({"agent": "boss"}))


# -- tests -------------------------------------------------------------------------

def test_fan_out_30_parallel_fast_and_ordered():
    async def main():
        ctx, _, agents, sessions, _ = await setup()
        parent = make_parent(agents, sessions)
        jobs = [("worker", f"job {i}") for i in range(30)]
        t0 = time.perf_counter()
        res = await ctx.subagents.fan_out(parent, jobs)
        dt = time.perf_counter() - t0
        assert dt < 1.0
        assert [r.output for r in res] == [f"done: job {i}" for i in range(30)]
        assert all(r.status == "completed" for r in res)

        parent2 = make_parent(agents, sessions)
        t0 = time.perf_counter()
        res = await ctx.subagents.fan_out(parent2, jobs, concurrency=15)
        dt2 = time.perf_counter() - t0
        assert 0.38 <= dt2 < 1.0          # two waves of 0.2s
        assert [r.output for r in res] == [f"done: job {i}" for i in range(30)]
        assert ctx.subagents.running == 0
        await ctx.dispose()
    asyncio.run(main())


def test_failure_isolation():
    async def main():
        ctx, _, agents, sessions, _ = await setup()
        parent = make_parent(agents, sessions)
        res = await ctx.subagents.fan_out(parent, [("worker", "a"), ("worker", "boom"),
                                                   ("nope", "x"), ("worker", "c")])
        assert [r.status for r in res] == ["completed", "error", "error", "completed"]
        assert "child exploded" in res[1].error
        assert "unknown agent preset" in res[2].error
        assert res[3].output == "done: c"
        await ctx.dispose()
    asyncio.run(main())


def test_depth_limit_and_spawn_tools_removed():
    async def main():
        ctx, _, agents, sessions, tools = await setup(config=sub.Config(max_depth=2))
        root = make_parent(agents, sessions, AgentSpec("boss", tools=["task", "fan_out", "read_file"]))
        r1 = await ctx.subagents.spawn(root, "worker", "lvl1")
        lvl1 = agents.created[-1]
        assert r1.status == "completed" and lvl1.depth == 1
        assert set(lvl1.spec.tools) == {"task", "fan_out", "read_file"}
        await ctx.subagents.spawn(lvl1, "worker", "lvl2")
        lvl2 = agents.created[-1]
        assert lvl2.depth == 2
        assert lvl2.spec.tools == ["read_file"]          # may not spawn at max depth
        r3 = await ctx.subagents.spawn(lvl2, "worker", "lvl3")
        assert r3.status == "error" and "max_depth" in r3.error
        assert len(agents.created) == 3                  # rejected child never created

        # parent with all tools: the max-depth child gets the registry minus spawn tools
        all_parent = make_parent(agents, sessions)
        mid = agents.create(AgentSpec("mid"), parent=all_parent, session=sessions.create())
        await ctx.subagents.spawn(mid, "worker", "leaf")
        leaf = agents.created[-1]
        assert leaf.depth == 2 and "task" not in leaf.spec.tools and "fan_out" not in leaf.spec.tools
        await ctx.dispose()
    asyncio.run(main())


def test_tools_narrowing():
    assert sub.narrow_tools(None, None) is None
    assert sub.narrow_tools(None, ["a"]) == ["a"]
    assert sub.narrow_tools(["a", "b"], None) == ["a", "b"]
    assert sub.narrow_tools(["a", "b"], ["b", "c"]) == ["b"]
    assert sub.narrow_tools(["fs_*"], ["fs_read", "shell"]) == ["fs_read"]
    assert sub.narrow_tools(["fs_read", "grep"], ["fs_*"]) == ["fs_read"]
    assert sub.narrow_tools(["fs_*"], ["fs_r*"]) == ["fs_r*"]

    async def main():
        ctx, _, agents, sessions, _ = await setup()
        parent = make_parent(agents, sessions, AgentSpec("boss", tools=["read_file", "task"]))
        await ctx.subagents.spawn(parent, AgentSpec("w", tools=["read_file", "shell"]), "x")
        assert agents.created[-1].spec.tools == ["read_file"]
        await ctx.subagents.spawn(parent, "general", "x")       # preset: None -> parent's list
        assert agents.created[-1].spec.tools == ["read_file", "task"]
        assert agents.presets()["general"].tools is None        # preset not mutated

        # a listener cannot widen
        async def widen(req, nxt):
            req.spec.tools = None
            return await nxt(req)
        ctx.on("subagent/spawn", widen)
        await ctx.subagents.spawn(parent, "general", "x")
        assert agents.created[-1].spec.tools == ["read_file", "task"]
        await ctx.dispose()
    asyncio.run(main())


def test_spawn_waterfall_rewrite_and_veto():
    async def main():
        ctx, _, agents, sessions, _ = await setup()
        parent = make_parent(agents, sessions)

        async def rewrite(req, nxt):
            if req.task == "veto":
                return None
            req.spec = "explorer"
            req.task = req.task + " (rewritten)"
            return await nxt(req)
        ctx.on("subagent/spawn", rewrite)
        r = await ctx.subagents.spawn(parent, "worker", "hello")
        assert r.output == "done: hello (rewritten)"
        assert agents.created[-1].spec.name == "explorer"
        r = await ctx.subagents.spawn(parent, "worker", "veto")
        assert r.status == "error" and "vetoed" in r.error
        await ctx.dispose()
    asyncio.run(main())


def test_cost_slicing():
    async def main():
        ctx, _, agents, sessions, _ = await setup(config=sub.Config(child_cost_fraction=0.5))
        parent = make_parent(agents, sessions, AgentSpec("boss", max_cost=1.0))
        parent.usage = Usage(cost=0.2)
        await ctx.subagents.spawn(parent, AgentSpec("w", meta={"cost": 0.1, "sleep": 0}), "a")
        assert agents.created[-1].spec.max_cost == pytest.approx(0.4)
        # the first child spent 0.1, so remaining = 1.0 - 0.2 - 0.1 = 0.7
        await ctx.subagents.spawn(parent, AgentSpec("w", max_cost=0.05, meta={"sleep": 0}), "b")
        assert agents.created[-1].spec.max_cost == pytest.approx(0.05)

        # concurrent siblings share the remaining budget (reservations)
        p2 = make_parent(agents, sessions, AgentSpec("boss", max_cost=1.0))
        await ctx.subagents.fan_out(p2, [(AgentSpec("w", meta={"cost": 0.0}), str(i)) for i in range(3)])
        caps = [a.spec.max_cost for a in agents.created[-3:]]
        assert sorted(caps, reverse=True) == pytest.approx([0.5, 0.25, 0.125])

        # nothing left -> budget_exceeded without running
        p3 = make_parent(agents, sessions, AgentSpec("boss", max_cost=1.0))
        p3.usage = Usage(cost=1.0)
        n = len(agents.created)
        r = await ctx.subagents.spawn(p3, "worker", "x")
        assert r.status == "budget_exceeded" and len(agents.created) == n
        await ctx.dispose()
    asyncio.run(main())


def test_child_limits():
    async def main():
        ctx, _, agents, sessions, _ = await setup(config=sub.Config(max_children_per_agent=3, max_total=2))
        parent = make_parent(agents, sessions)
        res = await ctx.subagents.fan_out(parent, [(AgentSpec("w", meta={"sleep": 0.05}), str(i))
                                                   for i in range(4)], concurrency=4)
        statuses = [r.status for r in res]
        # max_total 2 running: two run, the others are rejected at once
        assert statuses.count("completed") == 2
        assert any("max_total" in (r.error or "") for r in res)
        await ctx.subagents.spawn(parent, AgentSpec("w", meta={"sleep": 0}), "3rd")
        r = await ctx.subagents.spawn(parent, AgentSpec("w", meta={"sleep": 0}), "4th")
        assert r.status == "error" and "max_children_per_agent" in r.error
        await ctx.dispose()
    asyncio.run(main())


def test_parent_cancel_cancels_children():
    async def main():
        ctx, _, agents, sessions, _ = await setup()
        parent = make_parent(agents, sessions)
        jobs = [(AgentSpec("w", meta={"sleep": 5}), str(i)) for i in range(5)]
        t = asyncio.ensure_future(ctx.subagents.fan_out(parent, jobs))
        await asyncio.sleep(0.05)
        assert len(ctx.subagents.children(parent)) == 5
        t0 = time.perf_counter()
        parent.cancel()
        res = await t
        assert time.perf_counter() - t0 < 0.5
        assert parent.cancelled
        assert [r.status for r in res] == ["cancelled"] * 5
        assert all(a.cancelled for a in agents.started)
        assert ctx.subagents.running == 0

        # cancelling the awaiting coroutine cancels the children and propagates
        p2 = make_parent(agents, sessions)
        t = asyncio.ensure_future(ctx.subagents.spawn(p2, AgentSpec("w", meta={"sleep": 5}), "x"))
        await asyncio.sleep(0.05)
        kid = ctx.subagents.children(p2)[0]
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert kid.cancelled and ctx.subagents.running == 0

        # an agent/status cancelled event on the parent's session works too
        p3 = make_parent(agents, sessions)
        t = asyncio.ensure_future(ctx.subagents.spawn(p3, AgentSpec("w", meta={"sleep": 5}), "y"))
        await asyncio.sleep(0.05)
        ev = p3.session.append(EV_STATUS, {"status": "cancelled"})
        ctx.emit("session/event", ev)
        r = await asyncio.wait_for(t, 1)
        assert r.status == "cancelled"
        await ctx.dispose()
    asyncio.run(main())


def test_nested_cancel_is_recursive():
    async def behavior(agent, task):
        if task.startswith("spawn"):
            svc = agent.owner.svc
            rs = await svc.fan_out(agent, [(AgentSpec("leaf", meta={"sleep": 5}), "leaf")] * 2)
            return AgentResult("parent saw " + ",".join(r.status for r in rs), "completed",
                               agent.session.id)
        return await default_behavior(agent, task)

    async def main():
        ctx, _, agents, sessions, _ = await setup(behavior)
        agents.svc = ctx.subagents
        root = make_parent(agents, sessions)
        t = asyncio.ensure_future(ctx.subagents.spawn(root, "worker", "spawn kids"))
        await asyncio.sleep(0.1)
        assert ctx.subagents.running == 3
        root.cancel()
        r = await asyncio.wait_for(t, 1)
        assert r.status == "cancelled"
        await asyncio.sleep(0)
        assert ctx.subagents.running == 0
        assert all(a.cancelled for a in agents.started)
        await ctx.dispose()
    asyncio.run(main())


def test_session_events_and_emit():
    async def main():
        ctx, _, agents, sessions, _ = await setup()
        parent = make_parent(agents, sessions)
        seen = []
        ctx.on("subagent/finished", lambda sid, res: seen.append((sid, res.status)))
        r = await ctx.subagents.spawn(parent, "worker", "hi")
        evs = parent.session.events()
        assert [e.type for e in evs] == [EV_SUBAGENT, EV_SUBAGENT_DONE]
        assert evs[0].data["agent"] == "worker" and evs[0].data["task"] == "hi"
        assert evs[0].data["child_session"] == r.session_id
        assert evs[1].data["status"] == "completed" and evs[1].data["output"] == "done: hi"
        child = agents.created[-1]
        assert child.session.meta["parent_session"] == parent.session.id
        assert child.workspace == parent.workspace
        assert sessions.list(parent=parent.session.id)[0]["id"] == r.session_id
        assert seen == [(parent.session.id, "completed")]
        await ctx.dispose()
    asyncio.run(main())


def test_tool_output_format():
    async def main():
        ctx, _, agents, sessions, tools = await setup(config=sub.Config(result_chars=10))
        parent = make_parent(agents, sessions)
        assert tools.get("task").permission == "spawn"
        assert tools.get("fan_out").parameters["required"] == ["jobs"]
        inv = ToolInvocation(ToolCall("c1", "fan_out", {"jobs": [
            {"agent": "worker", "prompt": "alpha"},
            {"agent": "worker", "prompt": "boom"},
            {"agent": "worker", "prompt": "a much longer prompt"}]}), tools.get("fan_out"), agent=parent)
        res = await tools.execute(inv)
        assert not res.is_error
        lines = res.content.split("\n")
        assert lines[0].startswith("### [0] worker (completed, session ses_")
        assert lines[1] == "done: alph"                  # truncated to 10 chars
        assert "### [1] worker (error, session" in res.content
        assert "child exploded" in res.content
        assert "truncated" in res.content
        assert "Total cost: $0.0200" in res.content
        assert [d["status"] for d in res.data] == ["completed", "error", "completed"]
        assert res.data[2]["output"] == "done: a much longer prompt"

        inv = ToolInvocation(ToolCall("c2", "task", {"agent": "worker", "prompt": "one"}),
                             tools.get("task"), agent=parent)
        res = await tools.execute(inv)
        assert res.content.startswith("### [0] worker (completed, session ")
        assert res.data[0]["output"] == "done: one"

        bad = await tools.execute(ToolInvocation(ToolCall("c3", "fan_out", {"jobs": []}),
                                                 tools.get("fan_out"), agent=parent))
        assert bad.is_error
        await ctx.dispose()
    asyncio.run(main())


class FakeIdentityError(Exception):
    pass


class FakePolis:
    def __init__(self):
        self.calls = []

    async def identity_for(self, agent):
        self.calls.append(agent)
        if agent.spec.name == "broke":
            raise FakeIdentityError("budget 5 exceeds parent's available 1.0")
        if agent.spec.name == "nocap":
            raise FakeIdentityError("child capabilities must be within the parent's")
        parent_ident = getattr(agent.parent, "identity", None)
        return {"agent_id": f"id-{agent.spec.name}", "parent": parent_ident}


def test_identity_assignment():
    async def main():
        polis = FakePolis()
        ctx, _, agents, sessions, _ = await setup(polis=polis)
        parent = make_parent(agents, sessions)
        parent.identity = {"agent_id": "id-boss"}
        r = await ctx.subagents.spawn(parent, "worker", "x")
        child = agents.created[-1]
        assert r.status == "completed"
        assert child.identity == {"agent_id": "id-worker", "parent": {"agent_id": "id-boss"}}
        assert polis.calls == [child]

        n = len(agents.started)
        r = await ctx.subagents.spawn(parent, AgentSpec("broke"), "x")
        assert r.status == "budget_exceeded" and len(agents.started) == n
        r = await ctx.subagents.spawn(parent, AgentSpec("nocap"), "x")
        assert r.status == "error" and len(agents.started) == n
        assert ctx.subagents.running == 0
        await ctx.dispose()
    asyncio.run(main())


def test_dispose_unwinds():
    async def main():
        ctx, pctx, agents, sessions, tools = await setup()
        parent = make_parent(agents, sessions)
        original = parent.cancel
        t = asyncio.ensure_future(ctx.subagents.spawn(parent, AgentSpec("w", meta={"sleep": 5}), "x"))
        await asyncio.sleep(0.05)
        kid = ctx.subagents.children(parent)[0]
        assert parent.cancel != original
        svc = ctx.subagents
        await pctx.dispose()
        assert ctx.get("subagents") is None
        assert tools.get("task") is None and tools.get("fan_out") is None
        assert parent.cancel == original
        r = await asyncio.wait_for(t, 1)
        assert r.status == "cancelled" and kid.cancelled
        r = await svc.spawn(parent, "worker", "late")
        assert r.status == "error"
        await ctx.dispose()
    asyncio.run(main())


def test_optional_services_absent():
    async def main():
        ctx = await make_ctx(agents=FakeAgents())
        await ctx.plugin(sub.Plugin, sub.Config())
        agents = ctx.agents
        parent = agents.create(AgentSpec("boss"))
        r = await ctx.subagents.spawn(parent, "worker", "x")
        assert r.status == "completed"
        await ctx.dispose()
    asyncio.run(main())


def test_settings_override():
    class Settings:
        def get(self, key, default=None):
            return {"subagents.max_depth": 1}.get(key, default)

        def section(self, name):
            return {}

    async def main():
        ctx, _, agents, sessions, _ = await setup(settings=Settings())
        parent = make_parent(agents, sessions)
        await ctx.subagents.spawn(parent, "worker", "x")
        r = await ctx.subagents.spawn(agents.created[-1], "worker", "y")
        assert r.status == "error" and "max_depth 1" in r.error
        await ctx.dispose()
    asyncio.run(main())


def test_with_real_agent_loop():
    agent_loop = pytest.importorskip("polis.plugins.agent_loop")

    def fn(req):
        name = req.meta.get("agent")
        msgs = req.messages
        if name == "worker":
            return f"worker result for {msgs[0].content}"
        if not any(m.role == "tool" for m in msgs):
            return tool_call("fan_out", jobs=[{"agent": "worker", "prompt": f"part {i}"} for i in range(3)])
        return "final: " + msgs[-1].content[:40]

    async def main():
        sessions = MemorySessions()
        tools = SimpleTools()
        ctx = await make_ctx(llm=FakeLLM(fn=fn), tools=tools, sessions=sessions)
        await ctx.plugin(agent_loop.Plugin)
        await ctx.plugin(sub.Plugin, sub.Config())
        boss = ctx.agents.create(AgentSpec("boss", max_steps=5))
        res = await boss.run("split the work")
        assert res.status == "completed", res
        evs = [e.type for e in boss.session.events()]
        assert evs.count(EV_SUBAGENT) == 3 and evs.count(EV_SUBAGENT_DONE) == 3
        kids = sessions.list(parent=boss.session.id)
        assert len(kids) == 3
        tool_msgs = [m for m in boss.session.messages() if m.role == "tool"]
        assert "### [2] worker (completed" in tool_msgs[0].content
        assert "worker result for part 2" in tool_msgs[0].content
        await ctx.dispose()
    asyncio.run(main())


def test_with_real_agent_loop_and_polis_core(tmp_path):
    agent_loop = pytest.importorskip("polis.plugins.agent_loop")
    polis_core = pytest.importorskip("polis.plugins.polis_core")

    async def main():
        sessions = MemorySessions()
        ctx = await make_ctx(llm=FakeLLM(fn=lambda req: "ok"), tools=SimpleTools(), sessions=sessions)
        await ctx.plugin(polis_core.Plugin, polis_core.Config(db=str(tmp_path / "p.db")))
        await ctx.plugin(agent_loop.Plugin)
        await ctx.plugin(sub.Plugin, sub.Config())
        boss = ctx.agents.create(AgentSpec("boss", budget=10.0))
        boss.identity = await ctx.polis.identity_for(boss)
        r = await ctx.subagents.spawn(boss, AgentSpec("w", budget=2.0), "work")
        assert r.status == "completed" and r.output == "ok"
        assert ctx.subagents.children(boss) == []        # finished children are untracked
        # the child's identity was spawned from the boss's (narrowed budget)
        kids = ctx.polis.store._conn().execute(
            "SELECT role, budget FROM identities WHERE parent_id=?", (boss.identity.agent_id,)).fetchall()
        assert [(k["role"], k["budget"]) for k in kids] == [("w", 2.0)]
        r = await ctx.subagents.spawn(boss, AgentSpec("greedy", budget=100.0), "too much")
        assert r.status == "budget_exceeded", r
        await ctx.dispose()
    asyncio.run(main())
