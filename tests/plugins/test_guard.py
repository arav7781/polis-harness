"""Tests for polis.plugins.guard (loop hygiene, budgets, throttling)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from polis.kernel import AgentSpec, AgentStop, ToolCall, ToolDenied, ToolInvocation, Usage
from polis.plugins import guard as guard_mod
from polis.plugins.guard import Config, TokenBucket, canonical_call
from polis.testing import make_ctx


class FakeAgent:
    def __init__(self, max_cost: Optional[float] = None, cost: float = 0.0, identity: Any = None,
                 spec_meta: Optional[dict] = None, agent_id: str = "agent_1"):
        self.id = agent_id
        self.spec = AgentSpec(name="t", max_cost=max_cost, meta=spec_meta or {})
        self.usage = Usage(cost=cost)
        self.meta: dict = {}
        self.identity = identity
        self.session = None


class FakeCost:
    def __init__(self, total: float):
        self._total = total

    def total(self, scope: Optional[str] = None) -> Usage:
        return Usage(cost=self._total)


class FakeSettings:
    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def section(self, name: str) -> dict:
        return {}


class FakeRegistry:
    def __init__(self, rows: dict):
        self.rows = rows

    def get(self, agent_id: str):
        return self.rows.get(agent_id)


async def setup(config: Optional[Config] = None, **services: Any):
    ctx = await make_ctx(**services)
    gctx = await ctx.plugin(guard_mod.Plugin, config or Config())
    return ctx, gctx, ctx.get("guard")


def stop_of(coro_fn) -> AgentStop:
    with pytest.raises(AgentStop) as ei:
        asyncio.run(coro_fn())
    return ei.value


def test_agent_cost_cap():
    async def main():
        ctx, _, g = await setup()
        a = FakeAgent(max_cost=1.0, cost=0.5)
        await ctx.serial("agent/start", a, "hi")
        await ctx.serial("agent/pre-step", a, 1)  # under cap: fine
        a.usage = Usage(cost=1.0)
        try:
            await ctx.serial("agent/pre-step", a, 2)
        finally:
            assert g.stats()["stops"] == {"agent_cost": 1}
    e = stop_of(main)
    assert e.status == "budget_exceeded"


def test_total_cost_from_config_and_settings():
    async def main():
        ctx, _, g = await setup(Config(max_total_cost=5.0), cost=FakeCost(5.0))
        await ctx.serial("agent/pre-step", FakeAgent(), 1)
    assert stop_of(main).status == "budget_exceeded"

    async def via_settings():
        ctx, _, g = await setup(cost=FakeCost(2.0), settings=FakeSettings({"guard.max_total_cost": 1.5}))
        assert g.opts["max_total_cost"] == 1.5
        await ctx.serial("agent/pre-step", FakeAgent(), 1)
    assert stop_of(via_settings).status == "budget_exceeded"

    async def no_meter():  # cap set but no cost service: never crashes
        ctx, _, g = await setup(Config(max_total_cost=1.0))
        await ctx.serial("agent/pre-step", FakeAgent(), 1)
        assert g.stats()["stops"] == {}
    asyncio.run(no_meter())


def test_wall_clock_limit():
    async def main():
        ctx, _, g = await setup(Config(max_run_seconds=10))
        now = [100.0]
        g.clock = lambda: now[0]
        a = FakeAgent()
        await ctx.serial("agent/start", a, "go")
        assert a.meta["guard"]["started"] == 100.0
        now[0] = 105.0
        await ctx.serial("agent/pre-step", a, 1)
        now[0] = 110.5
        await ctx.serial("agent/pre-step", a, 2)
    e = stop_of(main)
    assert e.status == "cancelled" and "wall clock" in e.reason

    async def per_spec():
        ctx, _, g = await setup()
        now = [0.0]
        g.clock = lambda: now[0]
        a = FakeAgent(spec_meta={"max_run_seconds": 1})
        await ctx.serial("agent/start", a, "go")
        now[0] = 2.0
        await ctx.serial("agent/pre-step", a, 1)
    assert stop_of(per_spec).status == "cancelled"


def test_identity_budget():
    ident = SimpleNamespace(agent_id="id_1")
    rows = {"id_1": {"budget": 10.0, "spent": 4.0, "reserved": 6.0}}
    polis = SimpleNamespace(registry=FakeRegistry(rows))

    async def main():
        ctx, _, g = await setup(polis=polis)
        await ctx.serial("agent/pre-step", FakeAgent(identity=ident), 1)
    assert stop_of(main).status == "budget_exceeded"

    async def ok_and_defensive():
        rows["id_1"] = {"budget": 10.0, "spent": 4.0, "reserved": 1.0}
        ctx, _, g = await setup(polis=polis)
        await ctx.serial("agent/pre-step", FakeAgent(identity=ident), 1)
        # broken registry, missing row, no polis service: all ignored
        bad = SimpleNamespace(registry=SimpleNamespace(get=lambda _id: 1 / 0))
        ctx2, _, _ = await setup(polis=bad)
        await ctx2.serial("agent/pre-step", FakeAgent(identity=ident), 1)
        await ctx.serial("agent/pre-step", FakeAgent(identity=SimpleNamespace(agent_id="nope")), 1)
        ctx3, _, _ = await setup()
        await ctx3.serial("agent/pre-step", FakeAgent(identity=ident), 1)
        assert g.stats()["stops"] == {}
    asyncio.run(ok_and_defensive())


def test_repeated_calls_denied_and_reset():
    async def main():
        ctx, _, g = await setup(Config(max_identical_calls=3))
        a = FakeAgent()
        ran = []

        async def run(name: str, **args: Any):
            inv = ToolInvocation(ToolCall("c", name, args), None, agent=a)
            return await ctx.waterfall("tools/pre-execute", inv, final=lambda i: ran.append(i) or i)

        for _ in range(3):
            await run("shell", cmd="ls", cwd=".")
        # same args in another key order: still identical
        with pytest.raises(ToolDenied) as ei:
            await run("shell", cwd=".", cmd="ls")
        assert "3 times" in str(ei.value)
        with pytest.raises(ToolDenied):
            await run("shell", cmd="ls", cwd=".")
        assert len(ran) == 3
        # a different call resets the streak
        await run("shell", cmd="pwd")
        for _ in range(3):
            await run("shell", cmd="ls", cwd=".")
        assert len(ran) == 7
        # another agent has its own streak
        b = FakeAgent(agent_id="agent_2")
        inv = ToolInvocation(ToolCall("c", "shell", {"cmd": "ls", "cwd": "."}), None, agent=b)
        await ctx.waterfall("tools/pre-execute", inv)
        assert g.stats()["denied_repeats"] == 2
    asyncio.run(main())


def test_canonical_call():
    assert canonical_call("x", {"b": 1, "a": [1, 2]}) == canonical_call("x", {"a": [1, 2], "b": 1})
    assert canonical_call("x", {"a": 1}) != canonical_call("y", {"a": 1})


def test_semaphore_caps_in_flight():
    async def main():
        ctx, _, g = await setup(Config(max_concurrent_requests=5))
        live = [0]
        peak = [0]

        async def final(req):
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            assert g.stats()["in_flight"] <= 5
            await asyncio.sleep(0.01)
            live[0] -= 1
            return f"resp-{req}"

        out = await asyncio.gather(*(ctx.waterfall("agent/request", i, final=final) for i in range(20)))
        assert out == [f"resp-{i}" for i in range(20)]
        assert peak[0] == 5
        s = g.stats()
        assert s["peak_in_flight"] == 5 and s["in_flight"] == 0 and s["requests"] == 20
    asyncio.run(main())


def test_request_short_circuit_takes_no_slot_and_timeout():
    async def main():
        ctx, _, g = await setup(Config(max_concurrent_requests=1, request_timeout=0.05))

        async def cache(req, next):  # a higher-priority cache answers without the model
            return "cached" if req == "hit" else await next(req)
        ctx.on("agent/request", cache, priority=10)
        assert await ctx.waterfall("agent/request", "hit", final=lambda r: "model") == "cached"
        assert g.stats()["requests"] == 0

        async def slow(req):
            await asyncio.sleep(1)
        with pytest.raises(asyncio.TimeoutError):
            await ctx.waterfall("agent/request", "miss", final=slow)
        assert g.stats()["in_flight"] == 0
    asyncio.run(main())


def test_token_bucket_fake_clock():
    async def main():
        now = [0.0]
        slept: list[float] = []

        async def sleep(d: float):
            slept.append(d)
            now[0] += d

        b = TokenBucket(60, capacity=2, clock=lambda: now[0], sleep=sleep)  # 1 token/s
        for _ in range(5):
            await b.acquire()
        # 2 burst tokens free, then one per second
        assert len(slept) == 3 and abs(now[0] - 3.0) < 1e-9 and b.waits == 3
    asyncio.run(main())


def test_rate_limit_in_request_path():
    async def main():
        ctx, _, g = await setup(Config(requests_per_minute=6000, burst=2))  # 100/s
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await asyncio.gather(*(ctx.waterfall("agent/request", i, final=lambda r: r) for i in range(5)))
        assert loop.time() - t0 >= 0.025  # 3 waits of ~10ms
        assert g.stats()["rate_limited_waits"] >= 3
    asyncio.run(main())


def test_dispose_removes_everything():
    async def main():
        ctx, gctx, g = await setup(Config(max_identical_calls=1, max_total_cost=0.0), cost=FakeCost(1.0))
        await gctx.dispose()
        assert ctx.get("guard") is None
        a = FakeAgent()
        await ctx.serial("agent/pre-step", a, 1)  # no stop any more
        for _ in range(3):
            inv = ToolInvocation(ToolCall("c", "t", {}), None, agent=a)
            await ctx.waterfall("tools/pre-execute", inv)
        assert await ctx.waterfall("agent/request", "r", final=lambda r: "ok") == "ok"
        assert g.stats()["requests"] == 0
    asyncio.run(main())
