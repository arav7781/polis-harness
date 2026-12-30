"""FlowExecutor: every step type on the test harness (scripted model, no network)."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from polis.kernel.loader import Harness
from polis.kernel.services import Tool
from polis.plugins.llm_scripted import user_text
from polis.studio.executor import FlowExecutor, InMemoryFlowMemory
from polis.studio.flows import as_flow
from polis.studio.types import Run


# -- helpers (also used by test_runs) ---------------------------------------------------

def node(id, type, **config):
    return {"id": id, "type": type, "label": id.replace("_", " ").title(), "config": config}


def edge(s, t, handle=None):
    return {"id": f"{s}-{t}-{handle}", "source": s, "target": t, "source_handle": handle}


def agent(id, type="agent", **kw):
    cfg = {"model": "test/scripted", "instructions": "Do the job.", "max_steps": 3}
    cfg.update(kw)
    return node(id, type, **cfg)


def flow(nodes, edges, id="flow_test", **settings):
    return as_flow({"id": id, "name": "test", "version": 1, "nodes": nodes, "edges": edges,
                    "settings": settings})


async def start_harness(tmp_path, **kw) -> Harness:
    h = Harness.from_profile("test", workspace=str(tmp_path / "ws"), read_files=False, **kw)
    await h.start()
    return h


def policy(h, flow_id, node_id, fn):
    """Answer for the agents of one step (agents are named flow:<flow>:<node>)."""
    return h.ctx.llm.register(f"flow:{flow_id}:{node_id}", fn)


class Recorder:
    """An event sink that keeps (type, node_id, data)."""

    def __init__(self):
        self.events = []

    def __call__(self, type, node_id, data):
        json.dumps(data, default=str)  # events must be JSON-able
        self.events.append((type, node_id, data))

    def types(self, node_id=None):
        return [t for t, n, _ in self.events if node_id is None or n == node_id]

    def of(self, type):
        return [(n, d) for t, n, d in self.events if t == type]


def new_run(f, inputs, run_id="run_t1"):
    return Run(id=run_id, flow_id=f.id, flow_version=f.version, inputs=inputs)


async def execute(h, f, inputs, memory=None, **kw):
    rec = Recorder()
    ex = FlowExecutor(lambda: h, memory=memory, event_sink=rec, **kw)
    run = await ex.execute(f, new_run(f, inputs))
    return run, rec, ex


def basic_input(*names):
    return node("start", "input", fields=[{"name": n, "type": "text", "required": True} for n in names])


def run_test(coro):
    return asyncio.run(coro)


# -- tests --------------------------------------------------------------------------------

def test_input_agent_output_and_events(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([basic_input("topic"), agent("writer", prompt="Write about {{input.topic}}"),
                  node("done", "output", template="Result: {{writer.output}}")],
                 [edge("start", "writer"), edge("writer", "done")])
        policy(h, f.id, "writer", lambda req: user_text(req).upper())
        run, rec, _ = await execute(h, f, {"topic": "tea"})
        await h.stop()
        return run, rec

    run, rec = run_test(main())
    assert run.status == "succeeded", run.error
    assert run.outputs == {"done": "Result: WRITE ABOUT TEA"}
    assert run.agents_spawned == 1 and run.tokens > 0
    assert run.nodes["writer"]["status"] == "succeeded" and run.nodes["writer"]["agents"] == 1
    assert run.nodes["writer"]["tokens"] > 0 and run.nodes["start"]["output"] == {"topic": "tea"}
    types = rec.types()
    assert types[0] == "run.started" and types[-1] == "run.finished"
    for t in ("node.started", "node.finished", "agent.spawned", "agent.message", "node.output"):
        assert t in types
    assert rec.of("agent.message")[0][1]["text"] == "WRITE ABOUT TEA"
    assert rec.of("run.finished")[0][1]["status"] == "succeeded"


def test_parallel_branches_run_at_the_same_time(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([basic_input("q"), agent("a"), agent("b"), agent("merge"), node("done", "output")],
                 [edge("start", "a"), edge("start", "b"), edge("a", "merge"), edge("b", "merge"),
                  edge("merge", "done")])

        def slow(text):
            async def fn(req):
                await asyncio.sleep(0.3)
                return text
            return fn
        policy(h, f.id, "a", slow("from A"))
        policy(h, f.id, "b", slow("from B"))
        seen = {}
        policy(h, f.id, "merge", lambda req: seen.setdefault("prompt", user_text(req)) and "merged")
        t0 = time.monotonic()
        run, _, _ = await execute(h, f, {"q": "x"})
        took = time.monotonic() - t0
        await h.stop()
        return run, took, seen

    run, took, seen = run_test(main())
    assert run.status == "succeeded", run.error
    assert took < 0.55  # 2 x 0.3 s in sequence would be 0.6 s
    assert "## A\nfrom A" in seen["prompt"] and "## B\nfrom B" in seen["prompt"]
    assert run.outputs["done"] == "merged"


def test_router_skips_branches_transitively(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([basic_input("ticket"), agent("classify", prompt="{{input.ticket}}"),
                  node("route", "router", routes=[
                      {"handle": "billing", "when": 'contains(lower(input), "billing")'},
                      {"handle": "tech", "when": 'contains(lower(input), "technical")'}], default="else"),
                  agent("bill"), agent("bill_followup"), agent("tech"), agent("general"),
                  node("done", "output")],
                 [edge("start", "classify"), edge("classify", "route"), edge("route", "bill", "billing"),
                  edge("bill", "bill_followup"), edge("route", "tech", "tech"), edge("route", "general", "else"),
                  edge("bill_followup", "done"), edge("tech", "done"), edge("general", "done")])
        policy(h, f.id, "classify", lambda req: "Technical")
        policy(h, f.id, "tech", lambda req: f"tech reply to: {user_text(req)}")
        run, rec, _ = await execute(h, f, {"ticket": "app crashes"})
        await h.stop()
        return run, rec

    run, rec = run_test(main())
    assert run.status == "succeeded", run.error
    st = {k: v["status"] for k, v in run.nodes.items()}
    assert st["tech"] == "succeeded" and st["done"] == "succeeded"
    assert st["bill"] == st["bill_followup"] == st["general"] == "skipped"
    assert run.nodes["route"]["output"] == "Technical"
    assert run.outputs["done"] == "tech reply to: Technical"
    assert {n for n, _ in rec.of("node.skipped")} == {"bill", "bill_followup", "general"}
    assert [d["route"] for n, d in rec.of("node.finished") if n == "route"] == ["tech"]


def test_router_on_structured_input_and_default(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([node("start", "input", fields=[{"name": "amount", "type": "number"}]),
                  node("route", "router", routes=[{"handle": "big", "when": "input.amount > 1000"}]),
                  agent("big"), agent("small"), node("done", "output")],
                 [edge("start", "route"), edge("route", "big", "big"), edge("route", "small", "else"),
                  edge("big", "done"), edge("small", "done")])
        policy(h, f.id, "small", lambda req: "small one")
        r1, _, _ = await execute(h, f, {"amount": "12"})
        await h.stop()
        return r1

    run = run_test(main())
    assert run.status == "succeeded", run.error
    assert run.nodes["big"]["status"] == "skipped" and run.outputs["done"] == "small one"


def test_swarm_2000_items_bounded_concurrency(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([node("start", "input", fields=[{"name": "items", "type": "json"}]),
                  agent("crowd", type="swarm", over="{{input.items}}", prompt="item {{item.n}}",
                        concurrency=40, max_agents=5000, reduce="list"),
                  node("done", "output", template="{{crowd.output}}")],
                 [edge("start", "crowd"), edge("crowd", "done")])
        live = {"now": 0, "peak": 0}

        async def fn(req):
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
            await asyncio.sleep(0.001)
            live["now"] -= 1
            return "done " + user_text(req).split()[-1]
        policy(h, f.id, "crowd", fn)
        items = [{"n": i} for i in range(2000)]
        t0 = time.monotonic()
        run, rec, ex = await execute(h, f, {"items": items})
        took = time.monotonic() - t0
        await h.stop()
        return run, rec, ex, live, took

    run, rec, ex, live, took = run_test(main())
    assert run.status == "succeeded", run.error
    out = run.outputs["done"]
    assert len(out) == 2000 and out[0] == "done 0" and out[1999] == "done 1999"
    assert out == [f"done {i}" for i in range(2000)]
    assert run.agents_spawned == 2000 and run.nodes["crowd"]["agents"] == 2000
    assert 1 < live["peak"] <= 40 and ex.stats["crowd"].peak <= 40
    assert rec.of("node.started")[1][1]["agents"] == 2000
    assert len(rec.of("agent.spawned")) == 25  # a sample, not 2,000
    assert len(rec.events) < 150
    assert took < 25


def test_swarm_reduce_concat_and_agent(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        nodes = [node("start", "input", fields=[{"name": "items", "type": "json"}]),
                 agent("cat", type="swarm", over="{{input.items}}", reduce="concat"),
                 agent("sum", type="swarm", over="{{input.items}}", reduce="agent",
                       reduce_instructions="Add them up."),
                 node("o1", "output", template="{{cat.output}}"), node("o2", "output", template="{{sum.output}}")]
        f = flow(nodes, [edge("start", "cat"), edge("start", "sum"), edge("cat", "o1"), edge("sum", "o2")])
        policy(h, f.id, "cat", lambda req: f"<{user_text(req)}>")
        policy(h, f.id, "sum", lambda req: user_text(req))
        seen = {}
        policy(h, f.id, "sum:reduce", lambda req: seen.setdefault("p", user_text(req)) and "total 6")
        run, _, _ = await execute(h, f, {"items": [1, 2, 3]})
        await h.stop()
        return run, seen

    run, seen = run_test(main())
    assert run.status == "succeeded", run.error
    assert run.outputs["o1"] == "<1>\n\n<2>\n\n<3>"
    assert run.outputs["o2"] == "total 6" and "## Result 3\n3" in seen["p"]
    assert run.nodes["sum"]["agents"] == 4  # three items and the reducer


def test_agent_limits_stop_the_run(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        nodes = [node("start", "input", fields=[{"name": "items", "type": "json"}]),
                 agent("crowd", type="swarm", over="{{input.items}}"), node("done", "output")]
        edges = [edge("start", "crowd"), edge("crowd", "done")]
        r1, _, _ = await execute(h, flow(nodes, edges, max_agents=10), {"items": list(range(20))})
        r2, _, _ = await execute(h, flow(nodes, edges), {"items": list(range(20))}, max_agents=5)
        nodes[1]["config"]["max_agents"] = 3
        r3, _, _ = await execute(h, flow(nodes, edges), {"items": list(range(20))})
        r4, _, _ = await execute(h, flow(nodes, edges), {"items": '"not a list"'})
        await h.stop()
        return r1, r2, r3, r4

    r1, r2, r3, r4 = run_test(main())
    assert r1.status == "failed" and "over the flow's limit" in r1.error and "of 10" in r1.error
    assert r2.status == "failed" and "this server's limit of 5" in r2.error
    assert r3.status == "failed" and "at most 3" in r3.error
    assert r4.status == "failed" and "'over' gave text" in r4.error
    assert r1.agents_spawned == 0 and r1.nodes["done"]["status"] == "skipped"


def test_budget_stops_the_run(tmp_path):
    async def main():
        h = await start_harness(tmp_path, settings={"cost": {"prices": {"test/priced": [1000, 1000, 1000]}}})
        nodes = [node("start", "input", fields=[{"name": "items", "type": "json"}]),
                 agent("crowd", type="swarm", model="test/priced", over="{{input.items}}", concurrency=1),
                 node("done", "output")]
        run, _, _ = await execute(h, flow(nodes, [edge("start", "crowd"), edge("crowd", "done")], budget_usd=1.0),
                                  {"items": list(range(50))})
        await h.stop()
        return run

    run = run_test(main())
    assert run.status == "failed" and "budget of $1.00" in run.error, run.error
    assert 0 < run.cost_usd and run.nodes["crowd"]["agents"] < 50


def test_tool_node(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        h.ctx.tools.register(Tool("add", "Add two numbers", {"type": "object"},
                                  lambda args, inv: {"sum": args["a"] + args["b"]}))
        f = flow([node("start", "input", fields=[{"name": "a", "type": "number"}]),
                  node("calc", "tool", tool="add", args={"a": "{{input.a}}", "b": 2}),
                  node("done", "output", template="{{calc.output.sum}}")],
                 [edge("start", "calc"), edge("calc", "done")])
        run, rec, _ = await execute(h, f, {"a": "40"})
        f2 = flow([basic_input("x"), node("calc", "tool", tool="nope"), node("done", "output")],
                  [edge("start", "calc"), edge("calc", "done")])
        run2, _, _ = await execute(h, f2, {"x": "1"})
        await h.stop()
        return run, rec, run2

    run, rec, run2 = run_test(main())
    assert run.status == "succeeded", run.error
    assert run.outputs["done"] == 42
    assert rec.of("tool.call")[0][1]["tool"] == "add"
    assert run2.status == "failed" and "no tool called 'nope'" in run2.error


def test_memory_recall_and_remember(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        mem = InMemoryFlowMemory()
        mem.remember("team:sales", "semantic", "Acme prefers invoices in EUR", key="acme/currency")
        f = flow([basic_input("company"),
                  node("recall", "memory", op="recall", scope="team", query="{{input.company}} invoices"),
                  agent("writer", prompt="Notes: {{recall.output}}",
                        memory={"read": ["run", "team"], "write": "run", "recall_budget": 500}),
                  node("save", "memory", op="remember", scope="team", key="acme/summary", value="{{writer.output}}"),
                  node("done", "output")],
                 [edge("start", "recall"), edge("recall", "writer"), edge("writer", "save"), edge("save", "done")],
                 memory_team="sales")
        seen = {}
        policy(h, f.id, "writer", lambda req: seen.setdefault("p", user_text(req)) and "Use EUR for Acme")
        run, rec, _ = await execute(h, f, {"company": "Acme"}, memory=mem)
        no_mem, _, _ = await execute(h, f, {"company": "Acme"})
        await h.stop()
        return run, rec, mem, seen, no_mem

    run, rec, mem, seen, no_mem = run_test(main())
    assert run.status == "succeeded", run.error
    assert "Acme prefers invoices in EUR" in run.nodes["recall"]["output"]
    assert "What the team's memory holds" in seen["p"] and "Acme prefers" in seen["p"]
    scopes = {(r["scope"], r["kind"], r["key"]) for r in mem.records}
    assert ("run:run_t1", "episodic", None) in scopes            # the agent's answer
    assert ("team:sales", "semantic", "acme/summary") in scopes   # the remember step
    assert run.outputs["done"] == "Use EUR for Acme"
    assert {d["scope"] for _, d in rec.of("memory.write")} == {"run:run_t1", "team:sales"}
    assert rec.of("memory.recall")[0][1]["hits"] >= 1
    assert no_mem.status == "failed" and "memory isn't connected" in no_mem.error


def test_rule_node_with_lex(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([node("start", "input", fields=[{"name": "rows", "type": "json"}]),
                  node("check", "rule", definition="gst/totals_tie_out", input="{{input.rows}}"),
                  node("one", "rule", definition="gst/amount_match",
                       input='{"row": {"taxable": 100}, "b": {"taxable": 100.5}}'),
                  node("done", "output", template="{{check.output}}")],
                 [edge("start", "check"), edge("start", "one"), edge("check", "done")])
        rows = [json.dumps({"itc_now": 10, "itc_held": 5, "register_total": 15}),
                {"itc_now": 10, "itc_held": 5, "register_total": 99}]
        run, _, _ = await execute(h, f, {"rows": rows})
        bad = flow([basic_input("x"), node("check", "rule", definition="gst/no_such_rule"), node("done", "output")],
                   [edge("start", "check"), edge("check", "done")])
        run2, _, _ = await execute(h, bad, {"x": "1"})
        await h.stop()
        h2 = await start_harness(tmp_path / "nolex", patches=[[{"id": "lex", "disable": True}]])
        run3, _, _ = await execute(h2, bad, {"x": "1"})
        await h2.stop()
        return run, run2, run3

    run, run2, run3 = run_test(main())
    assert run.status == "succeeded", run.error
    out = run.outputs["done"]
    assert out["values"] == [True, False] and out["passed"] == 1 and out["failed"] == 1 and out["total"] == 2
    assert not out["all_passed"] and out["failing"] == [1]
    assert run.nodes["one"]["output"]["value"] is True
    assert run2.status == "failed" and "no active Lex definition 'gst/no_such_rule'" in run2.error
    assert run3.status == "failed" and "Lex" in run3.error and "isn't loaded" in run3.error


def _approval_flow():
    return flow([basic_input("doc"), agent("review"),
                 node("gate", "approval", message="Check the review of {{input.doc}}"),
                 node("done", "output", template="{{review.output}}")],
                [edge("start", "review"), edge("review", "gate"), edge("gate", "done")])


async def _wait_status(run, status, timeout=5.0):
    deadline = time.monotonic() + timeout
    while run.status != status:
        assert time.monotonic() < deadline, f"run is {run.status}"
        await asyncio.sleep(0.005)


def test_approval_approve_reject_and_timeout(tmp_path):
    async def one(h, decision=None, timeout=None):
        f = _approval_flow()
        if timeout:
            f.nodes[2]["config"]["timeout_s"] = timeout
        policy(h, f.id, "review", lambda req: "looks fine")
        rec = Recorder()
        ex = FlowExecutor(lambda: h, event_sink=rec)
        run = new_run(f, {"doc": "contract A"})
        task = asyncio.create_task(ex.execute(f, run))
        await _wait_status(run, "waiting")
        appr = run.approvals[0]
        assert appr["status"] == "pending" and appr["message"] == "Check the review of contract A"
        assert appr["preview"] == "looks fine" and run.nodes["gate"]["status"] == "waiting"
        if decision:
            ex.resolve_approval(appr["id"], decision, by="Ann", note="too risky" if decision == "reject" else "")
            with pytest.raises(ValueError):
                ex.resolve_approval(appr["id"], "approve", by="Bob")
        await task
        return run, rec

    async def main():
        h = await start_harness(tmp_path)
        with pytest.raises(KeyError):
            FlowExecutor(lambda: h).resolve_approval("apr_nope", "approve", "x")
        ok = await one(h, "approve")
        no = await one(h, "reject")
        late = await one(h, timeout=0.05)
        await h.stop()
        return ok, no, late

    (ok, rec), (no, _), (late, _) = run_test(main())
    assert ok.status == "succeeded" and ok.outputs["done"] == "looks fine"
    assert ok.approvals[0]["status"] == "approved" and ok.approvals[0]["decided_by"] == "Ann"
    assert rec.of("approval.requested") and rec.of("approval.resolved")[0][1]["decision"] == "approve"
    assert no.status == "failed" and "rejected by Ann: too risky" in no.error
    assert no.nodes["done"]["status"] == "skipped"
    assert late.status == "failed" and "no one decided" in late.error and late.approvals[0]["status"] == "expired"


def test_cancel_mid_run(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([node("start", "input", fields=[{"name": "items", "type": "json"}]),
                  agent("crowd", type="swarm", over="{{input.items}}", concurrency=8),
                  agent("after"), node("done", "output")],
                 [edge("start", "crowd"), edge("crowd", "after"), edge("after", "done")])

        async def forever(req):
            await asyncio.sleep(30)
            return "never"
        policy(h, f.id, "crowd", forever)
        rec = Recorder()
        ex = FlowExecutor(lambda: h, event_sink=rec)
        run = new_run(f, {"items": list(range(100))})
        task = asyncio.create_task(ex.execute(f, run))
        while ex.stats.get("crowd") is None or ex.stats["crowd"].running < 8:
            await asyncio.sleep(0.005)
        t0 = time.monotonic()
        ex.cancel()
        await asyncio.wait_for(task, 5)
        took = time.monotonic() - t0
        running = len(h.ctx.agents.running())
        await h.stop()
        return run, took, running

    run, took, running = run_test(main())
    assert run.status == "cancelled" and took < 2
    assert run.nodes["crowd"]["status"] == "cancelled"
    assert run.nodes["after"]["status"] == "cancelled" and run.nodes["done"]["status"] == "cancelled"
    assert running == 0  # every agent was stopped


def test_failure_fails_run_and_cancels_others(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        f = flow([basic_input("q"), agent("bad"), agent("slow"), agent("after"), node("done", "output")],
                 [edge("start", "bad"), edge("start", "slow"), edge("bad", "after"), edge("slow", "after"),
                  edge("after", "done")])

        def boom(req):
            raise RuntimeError("provider is down")

        async def slow(req):
            await asyncio.sleep(10)
            return "late"
        policy(h, f.id, "bad", boom)
        policy(h, f.id, "slow", slow)
        t0 = time.monotonic()
        run, rec, _ = await execute(h, f, {"q": "x"})
        took = time.monotonic() - t0
        bad_inputs, _, _ = await execute(h, f, {})
        await h.stop()
        return run, rec, took, bad_inputs

    run, rec, took, bad_inputs = run_test(main())
    assert run.status == "failed" and run.error.startswith("Bad: the agent stopped") and "provider is down" in run.error
    assert took < 5
    st = {k: v["status"] for k, v in run.nodes.items()}
    assert st["bad"] == "failed" and st["slow"] == "cancelled" and st["after"] == "skipped"
    assert rec.of("node.failed")[0][0] == "bad"
    assert bad_inputs.status == "failed" and "'q' is required" in bad_inputs.error
