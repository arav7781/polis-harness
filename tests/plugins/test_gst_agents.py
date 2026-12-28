"""Tests for the gst_agents plugin and the swarm demo (synthetic data only)."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from polis import gst as G
from polis.board import Board
from polis.identity import Registry
from polis.kernel.services import ToolInvocation
from polis.kernel.types import LLMRequest, Message, ToolCall
from polis.memory import Memory
from polis.store import Store
from polis.testing import FakeLLM, MemorySession, SimpleTools, make_ctx, fake_plugin
from polis.plugins import gst_agents as GA


# -- fakes --------------------------------------------------------------------

class FakePolis:
    """The PolisCore memory surface over the real (sync) board and memory."""

    def __init__(self, store: Store):
        self.store = store
        self.registry = Registry(store)
        self.board = Board(store, self.registry, lease_ttl=5.0)
        self.memory = Memory(store, self.board)

    async def memory_get(self, key, version=None):
        return self.memory.get(key, version)

    async def memory_put(self, identity, lease, key, value, expected_version, source):
        return self.memory.put(identity, lease, key, value, expected_version, source)

    async def memory_latest(self, prefix):
        return self.memory.latest(prefix)


class FakeAgent:
    def __init__(self, identity=None, lease=None, name="gst-worker"):
        self.id = f"agent_{id(self):x}"
        self.spec = types.SimpleNamespace(name=name, tools=GA.WORKER_TOOLS)
        self.session = MemorySession()
        self.identity = identity
        self.meta = {"polis.lease": lease} if lease is not None else {}


async def setup(polis=None, **cfg):
    tools = SimpleTools()
    services = {"tools": tools}
    if polis is not None:
        services["polis"] = polis
    ctx = await make_ctx(**services)
    child = await ctx.plugin(GA.Plugin, GA.Plugin.Config(**cfg))
    return ctx, tools, child.instance


async def call(tools, agent, name, **args):
    inv = ToolInvocation(ToolCall("c1", name, args), tools.get(name), agent, agent.session.id if agent else "")
    return await tools.execute(inv)


async def run_agent(tools, llm, agent, prompt, max_steps=12):
    """A tiny agent loop (parallel tool calls, results in call order)."""
    s = agent.session
    s.append("message/user", Message("user", prompt).to_dict())
    for step in range(1, max_steps + 1):
        req = LLMRequest(s.messages(), tools.specs(agent.spec.tools), meta={
            "session_id": s.id, "agent_id": agent.id, "agent": agent.spec.name, "step": step})
        resp = await llm.complete(req)
        s.append("message/assistant", resp.message.to_dict())
        if not resp.message.tool_calls:
            return resp.message.content
        res = await asyncio.gather(*(tools.execute(ToolInvocation(c, tools.get(c.name), agent, s.id))
                                     for c in resp.message.tool_calls))
        for c, r in zip(resp.message.tool_calls, res):
            s.append("message/tool", {**Message("tool", r.content, tool_call_id=c.id, name=c.name).to_dict(),
                                      "is_error": r.is_error})
    return None


@pytest.fixture
def core(tmp_path):
    s = Store(str(tmp_path / "polis.db"))
    yield FakePolis(s)
    s.close()


def worker_identity(core, name="w1"):
    aid = core.registry.create_root("worker", ["task:*", "memory"], 100.0, agent_id=name)
    return core.registry.wake(aid)


# -- service ------------------------------------------------------------------

def test_tasks_for_month_and_deps():
    async def go():
        ctx, tools, plug = await setup()
        svc = ctx.gst
        data = svc.load_dataset(seed=3, suppliers=4, months=2)
        p1, p2 = data["periods"]
        t1, t2 = svc.tasks_for_month(p1), svc.tasks_for_month(p2)
        assert len(t1) == len(t2) == 4
        assert all(t["type"] == "gst.reconcile" and t["deps"] == [] for t in t1)
        assert [t["deps"] for t in t2] == [[x["id"]] for x in t1]
        assert t1[0]["id"] == G.task_id(data["suppliers"][0], p1)
        assert t1[0]["payload"] is data["tasks"][(data["suppliers"][0], p1)]
        with pytest.raises(KeyError):
            svc.tasks_for_month("1999-01")
        assert {t.name for t in tools.tools.values()} >= {"gst_task_data", "gst_pending_put", "gst_finalize"}
        await ctx.dispose()
        assert tools.tools == {}
    asyncio.run(go())


def test_check_parses_fenced_json_and_reports_missing_fields():
    async def go():
        ctx, _, _ = await setup()
        svc = ctx.gst
        data = svc.load_dataset(seed=5, suppliers=3, months=2)
        check = svc.checks()["gst.reconcile"]
        key = (data["suppliers"][0], data["periods"][0])
        payload = data["tasks"][key]
        result, _ = G.reconcile(payload, {})
        text = f"Done.\n\n```json\n{json.dumps(result, indent=2)}\n```\nThanks"
        assert check(payload, {"output": text, "status": "completed"})[0] is True
        assert check({"payload": payload}, {"output": "prefix " + json.dumps(result)})[0] is True
        assert check(payload, result)[0] is True
        partial = {k: v for k, v in result.items() if k not in ("itc_late", "late_cleared")}
        ok, why = check(payload, {"output": f"```json\n{json.dumps(partial)}\n```"})
        assert not ok and "itc_late" in why and "late_cleared" in why
        assert check(payload, {"output": "I could not do it"}) == (False, "no result JSON in the answer")
        wrong = dict(result, labels={k: "missing" for k in result["labels"]})
        assert check(payload, {"output": json.dumps(wrong)})[0] is False
        other = dict(result, gstin="27AAAAA0000A1Z0")
        assert check(payload, {"output": json.dumps(other)})[0] is False
        assert check({"nope": 1}, {"output": json.dumps(result)})[0] is False
    asyncio.run(go())


# -- tools --------------------------------------------------------------------

def test_tools_with_lease_and_fenced_memory(core):
    async def go():
        ctx, tools, _ = await setup(core)
        data = ctx.gst.load_dataset(seed=11, suppliers=2, months=2)
        g, p = data["suppliers"][0], data["periods"][0]
        payload = data["tasks"][(g, p)]
        core.board.post("gst.reconcile", payload, task_id=G.task_id(g, p))
        ident = worker_identity(core)
        lease = core.board.claim(ident)
        agent = FakeAgent(ident, lease)

        r = await call(tools, agent, "gst_task_data")
        assert not r.is_error and json.loads(r.content)["gstin"] == g
        assert json.loads((await call(tools, agent, "gst_normalise", invoice_no="inv/0042")).content)["normalised"] == "INV42"

        m = json.loads((await call(tools, agent, "gst_match")).content)
        kinds = {row["kind"] for row in m["matches"]}
        assert kinds <= {"exact", "normalised", "amount_mismatch", "tax_head_mismatch", "unmatched"}
        assert len(m["matches"]) == len(payload["register"])
        assert "unmatched" in kinds  # the first month always has a late filing
        reg = [{"inv": "INV-0001", "taxable": 100.0, "igst": 18.0, "cgst": 0.0, "sgst": 0.0}]
        b2 = [{"inv": "inv/1", "taxable": 100.0, "igst": 0.0, "cgst": 9.0, "sgst": 9.0}]
        m2 = json.loads((await call(tools, agent, "gst_match", register=reg, gstr2b=b2)).content)
        assert m2["matches"][0]["kind"] == "tax_head_mismatch" and m2["matches"][0]["candidate"] == "inv/1"

        got = json.loads((await call(tools, agent, "gst_pending_get")).content)
        assert got == {"gstin": g, "key": G.memory_key(g), "exists": False, "version": 0, "value": {}}
        result, pending = G.reconcile(payload, {})
        ok = await call(tools, agent, "gst_pending_put", pending=pending, expected_version=0)
        assert not ok.is_error and json.loads(ok.content)["version"] == 1
        fact = core.memory.get(G.memory_key(g))
        assert fact.writer == ident.agent_id and fact.task_id == lease.task_id and fact.value == pending

        # compare-and-set: a stale expected_version is a conflict, not an overwrite
        c = await call(tools, agent, "gst_pending_put", pending=pending, expected_version=0)
        assert c.is_error and json.loads(c.content)["conflict"] and json.loads(c.content)["current_version"] == 1
        # wrong supplier, bad shape, missing version
        assert (await call(tools, agent, "gst_pending_put", gstin=data["suppliers"][1], pending={},
                           expected_version=0)).is_error
        assert (await call(tools, agent, "gst_pending_put", pending={"X": {"tax": 1}}, expected_version=1)).is_error
        assert (await call(tools, agent, "gst_pending_put", pending={})).is_error

        f = await call(tools, agent, "gst_finalize", result_json=json.dumps(result))
        assert not f.is_error and json.loads(f.content)["ok"]
        bad = dict(result, itc_now=result["itc_now"] + 5)
        fb = json.loads((await call(tools, agent, "gst_finalize", result_json=json.dumps(bad))).content)
        assert not fb["ok"] and any("itc_now" in x for x in fb["problems"])
        fm = json.loads((await call(tools, agent, "gst_finalize", result_json='{"gstin": "x"}')).content)
        assert any("missing fields" in x for x in fm["problems"])
    asyncio.run(go())


def test_pending_put_with_lost_lease_is_stale(tmp_path):
    async def go():
        clock = types.SimpleNamespace(t=1000.0)
        store = Store(str(tmp_path / "p.db"), clock=lambda: clock.t)
        core = FakePolis(store)
        ctx, tools, _ = await setup(core)
        data = ctx.gst.load_dataset(seed=2, suppliers=1, months=1)
        g, p = data["suppliers"][0], data["periods"][0]
        core.board.post("gst.reconcile", data["tasks"][(g, p)], task_id=G.task_id(g, p))
        a, b = worker_identity(core, "a"), worker_identity(core, "b")
        old = core.board.claim(a)
        clock.t += 10  # a's lease expires; b takes the task over with a larger fence
        new = core.board.claim(b)
        assert new.fence > old.fence
        zombie = FakeAgent(a, old)
        r = await call(tools, zombie, "gst_pending_put", pending={}, expected_version=0)
        assert r.is_error and json.loads(r.content)["stale"]
        assert core.memory.get(G.memory_key(g)) is None
        live = await call(tools, FakeAgent(b, new), "gst_pending_put", pending={}, expected_version=0)
        assert not live.is_error
        store.close()
    asyncio.run(go())


def test_task_data_from_prompt_without_lease():
    async def go():
        ctx, tools, _ = await setup()
        data = ctx.gst.load_dataset(seed=4, suppliers=2, months=1)
        g, p = data["suppliers"][1], data["periods"][0]
        agent = FakeAgent()
        r = await call(tools, agent, "gst_task_data")
        assert r.is_error
        agent.session.append("message/user", Message("user", f"Task {G.task_id(g, p)}: reconcile").to_dict())
        assert json.loads((await call(tools, agent, "gst_task_data")).content)["gstin"] == g
        # local (unfenced) memory is used when no polis service is loaded
        assert not (await call(tools, agent, "gst_pending_put", pending={}, expected_version=0)).is_error
        assert json.loads((await call(tools, agent, "gst_pending_get")).content)["version"] == 1
    asyncio.run(go())


# -- the scripted worker, end to end -------------------------------------------

def test_scripted_worker_two_months_memory_carries_over(core):
    async def go():
        ctx, tools, plug = await setup(core)
        svc = ctx.gst
        data = svc.load_dataset(seed=9, suppliers=5, months=2)
        llm = FakeLLM(fn=plug.worker_policy)
        check = svc.checks()["gst.reconcile"]
        ident = worker_identity(core)
        for p in data["periods"]:
            for t in svc.tasks_for_month(p):
                core.board.post(t["type"], t["payload"], task_id=t["id"], deps=t["deps"])
        n = 0
        while True:
            lease = core.board.claim(ident)
            if lease is None:
                break
            agent = FakeAgent(ident, lease)
            out = await run_agent(tools, llm, agent, f"Task {lease.task_id}. Answer with the result JSON.")
            ok, why = check(lease.payload, {"output": out})
            assert ok, why
            core.board.submit(ident, lease, {"output": out})
            with core.store.tx() as c:
                core.board.settle(c, lease.task_id, lease.fence, True)
            n += 1
            called = [c.name for m in agent.session.messages() if m.role == "assistant" for c in m.tool_calls]
            assert called[:2] == ["gst_task_data", "gst_pending_get"]
            assert "gst_pending_put" in called and "gst_finalize" in called
        assert n == 10
        assert G.memory_errors(data, core.memory.latest("gst/")) == []
    asyncio.run(go())


def test_scripted_worker_rereads_on_conflict(core):
    async def go():
        ctx, tools, plug = await setup(core)
        data = ctx.gst.load_dataset(seed=1, suppliers=1, months=1)
        g, p = data["suppliers"][0], data["periods"][0]
        core.board.post("gst.reconcile", data["tasks"][(g, p)], task_id=G.task_id(g, p))
        ident = worker_identity(core)
        lease = core.board.claim(ident)
        agent = FakeAgent(ident, lease)
        policy = plug.worker_policy
        raced = {"done": False}

        def racing(req):
            resp = policy(req)
            names = [c.name for c in resp.message.tool_calls]
            if "gst_pending_put" in names and not raced["done"]:  # someone writes first
                raced["done"] = True
                core.memory.put(ident, lease, G.memory_key(g), {}, 0, {"doc": "test"})
            return resp
        out = await run_agent(tools, FakeLLM(fn=racing), agent, f"Task {lease.task_id}")
        assert ctx.gst.checks()["gst.reconcile"](lease.payload, {"output": out})[0]
        assert core.memory.get(G.memory_key(g)).version == 2
        gets = [c for m in agent.session.messages() if m.role == "assistant" for c in m.tool_calls
                if c.name == "gst_pending_get"]
        assert len(gets) == 2
    asyncio.run(go())


def test_sloppy_identity_fails_the_check(core):
    async def go():
        ctx, tools, plug = await setup(core, error_rate=1.0, sloppy=1)
        data = ctx.gst.load_dataset(seed=6, suppliers=2, months=1)
        check = ctx.gst.checks()["gst.reconcile"]
        for t in ctx.gst.tasks_for_month(data["periods"][0]):
            core.board.post(t["type"], t["payload"], task_id=t["id"])
        sloppy, good = worker_identity(core, "s"), worker_identity(core, "g")
        llm = FakeLLM(fn=plug.worker_policy)
        outcomes = {}
        for ident in (sloppy, good):
            lease = core.board.claim(ident)
            agent = FakeAgent(ident, lease)
            ctx.gst.identities[agent.id] = ident.agent_id  # what the agent/start listener records
            out = await run_agent(tools, llm, agent, f"Task {lease.task_id}")
            outcomes[ident.agent_id] = check(lease.payload, {"output": out})[0]
        assert outcomes == {"s": False, "g": True}
    asyncio.run(go())


def test_planner_policy_and_presets():
    async def go():
        registered = {}

        class Agents:
            def __init__(self):
                self.p = {}

            def register_preset(self, spec):
                self.p[spec.name] = spec
                return lambda: self.p.pop(spec.name, None)

        class LLM:
            def register(self, name, fn):
                registered[name] = fn
                return lambda: registered.pop(name, None)

        agents = Agents()
        ctx = await make_ctx(tools=SimpleTools(), agents=agents, llm=LLM())
        child = await ctx.plugin(GA.Plugin, GA.Plugin.Config(suppliers=3, months=2))
        assert set(agents.p) == {"gst-worker", "gst-planner", "gst-verifier"}
        assert "gst_pending_put" in agents.p["gst-worker"].tools
        assert set(registered) == {"gst-worker", "gst-planner"}
        p2 = ctx.gst.periods[1]
        resp = registered["gst-planner"](LLMRequest([Message("user", f"Reconcile {p2}")]))
        plan = GA.extract_result(resp.message.content, required=("tasks",))
        assert [t["id"] for t in plan["tasks"]] == [t["id"] for t in ctx.gst.tasks_for_month(p2)]
        await child.dispose()
        assert agents.p == {} and registered == {}
    asyncio.run(go())


# -- the swarm demo (only once the real plugins exist) --------------------------

def test_swarm_demo_end_to_end(tmp_path):
    for mod in ("agent_loop", "orchestrator", "polis_core", "llm_scripted", "subagents", "tools", "session"):
        pytest.importorskip(f"polis.plugins.{mod}")
    from polis import swarm_demo
    import io
    buf = io.StringIO()
    report = asyncio.run(swarm_demo.run_swarm(workers=8, suppliers=8, months=2, workspace=str(tmp_path),
                                              quiet=True, out=buf))
    assert report["ok"], buf.getvalue()
    assert report["verified"] == 16 and report["memory_errors"] == []
    assert report["parallel_peak"] >= 2 and report["model_calls"] > 0
    assert "PASS" in buf.getvalue()


def test_swarm_demo_real_without_key(monkeypatch, capsys):
    from polis import swarm_demo
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert swarm_demo.main(["--model", "real"]) == 2
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().out
