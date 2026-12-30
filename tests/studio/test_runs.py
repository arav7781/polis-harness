"""Runs: background runs, persisted records and events, subscribe, approvals,
cancel, restart recovery, and every starter template end to end."""

from __future__ import annotations

import asyncio
import json

import pytest

from polis.plugins.llm_scripted import user_text
from polis.studio.executor import FlowExecutor, InMemoryFlowMemory
from polis.studio.flows import Flows, InvalidFlow, InvalidInputs
from polis.studio.runs import RESTART_ERROR, Runs
from polis.studio.state import DocStore
from polis.studio.types import Run, RunEvent

from .test_executor import agent, edge, node, policy, start_harness


def setup(tmp_path, h, memory=None):
    docs = DocStore(str(tmp_path / "state"), fsync=False)
    flows = Flows(docs)
    runs = Runs(docs, flows, lambda sink: FlowExecutor(lambda: h, memory=memory, event_sink=sink))
    return docs, flows, runs


def approval_flow(flows):
    return flows.create({"name": "review", "nodes": [
        node("start", "input", fields=[{"name": "doc", "type": "text", "required": True}]),
        agent("review"),
        node("gate", "approval", message="Check {{input.doc}}"),
        node("done", "output", template="{{review.output}}")],
        "edges": [edge("start", "review"), edge("review", "gate"), edge("gate", "done")]})


def test_start_runs_in_background_and_persists_events(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        docs, flows, runs = setup(tmp_path, h)
        f = flows.create({"name": "hello", "nodes": [
            node("start", "input", fields=[{"name": "name", "type": "text"}]),
            agent("greet", prompt="Hello {{input.name}}"), node("done", "output")],
            "edges": [edge("start", "greet"), edge("greet", "done")]})
        policy(h, f.id, "greet", lambda req: user_text(req) + "!")
        queued = await runs.start(f.id, {"name": "Ann"})
        assert queued.status == "queued" and queued.flow_version == 1
        live = []

        async def follow():
            async for ev in runs.subscribe(queued.id):
                live.append(ev)
        follower = asyncio.create_task(follow())
        run = await runs.wait(queued.id, timeout=10)
        await asyncio.wait_for(follower, 5)
        replay = [ev async for ev in runs.subscribe(queued.id, since=3)]
        await h.stop()
        # a new process: the same store, nothing live
        later = Runs(docs, flows, lambda sink: None)
        return run, live, replay, later, docs

    run, live, replay, later, docs = asyncio.run(main())
    assert run.status == "succeeded" and run.outputs == {"done": "Hello Ann!"}
    assert [e.seq for e in live] == list(range(1, len(live) + 1))
    assert live[0].type == "run.started" and live[-1].type == "run.finished"
    assert all(isinstance(e, RunEvent) for e in live)
    assert [e.seq for e in replay] == [e.seq for e in live if e.seq > 3]
    # events and the run survive a restart
    stored = later.get(run.id)
    assert stored.status == "succeeded" and stored.outputs == run.outputs
    assert [e.to_dict() for e in later.events(run.id)] == [e.to_dict() for e in live]
    assert len(docs.lines("run_events", run.id)) == len(live)
    assert later.recovered == []


def test_subscribe_replays_then_follows_live(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        _, flows, runs = setup(tmp_path, h)
        f = approval_flow(flows)
        policy(h, f.id, "review", lambda req: "fine")
        r = await runs.start(f.id, {"doc": "A"})
        await runs.wait_for_status(r.id, "waiting")
        got = []

        async def follow():
            async for ev in runs.subscribe(r.id, since=0):
                got.append(ev.type)
        task = asyncio.create_task(follow())
        await asyncio.sleep(0.05)
        replayed = list(got)
        aid = runs.get(r.id).approvals[0]["id"]
        after = await runs.resolve_approval(r.id, aid, "approve", by="Ann")
        await asyncio.wait_for(task, 5)
        final = await runs.wait(r.id)
        await h.stop()
        return replayed, got, after, final

    replayed, got, after, final = asyncio.run(main())
    assert "approval.requested" in replayed and "run.finished" not in replayed
    assert got[-1] == "run.finished" and "approval.resolved" in got
    assert after.approvals[0]["status"] == "approved" and after.approvals[0]["decided_by"] == "Ann"
    assert final.status == "succeeded" and final.outputs["done"] == "fine"


def test_reject_and_approval_errors(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        _, flows, runs = setup(tmp_path, h)
        f = approval_flow(flows)
        r = await runs.start(f.id, {"doc": "B"})
        waiting = await runs.wait_for_status(r.id, "waiting")
        aid = waiting.approvals[0]["id"]
        with pytest.raises(ValueError):
            await runs.resolve_approval(r.id, aid, "maybe", by="Ann")
        with pytest.raises(KeyError):
            await runs.resolve_approval(r.id, "apr_nope", "approve", by="Ann")
        await runs.resolve_approval(r.id, aid, "reject", by="Ann", note="wrong numbers")
        final = await runs.wait(r.id)
        with pytest.raises(ValueError):
            await runs.resolve_approval(r.id, aid, "approve", by="Ann")
        await h.stop()
        return final

    final = asyncio.run(main())
    assert final.status == "failed" and "rejected by Ann: wrong numbers" in final.error
    assert final.approvals[0]["status"] == "rejected" and final.approvals[0]["note"] == "wrong numbers"


def test_cancel_a_running_run(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        docs, flows, runs = setup(tmp_path, h)
        f = flows.create({"name": "slow", "nodes": [
            node("start", "input", fields=[{"name": "items", "type": "json"}]),
            agent("crowd", type="swarm", over="{{input.items}}", concurrency=4), node("done", "output")],
            "edges": [edge("start", "crowd"), edge("crowd", "done")]})

        async def slow(req):
            await asyncio.sleep(30)
        policy(h, f.id, "crowd", slow)
        r = await runs.start(f.id, {"items": [1, 2, 3, 4, 5, 6]})
        while runs.get(r.id).nodes["crowd"]["agents"] < 4:
            await asyncio.sleep(0.01)
        cancelled = await asyncio.wait_for(runs.cancel(r.id), 5)
        again = await runs.cancel(r.id)
        events = runs.events(r.id)
        await h.stop()
        return cancelled, again, events, docs

    cancelled, again, events, docs = asyncio.run(main())
    assert cancelled.status == "cancelled" and again.status == "cancelled"
    assert events[-1].type == "run.finished" and events[-1].data["status"] == "cancelled"
    assert docs.get("runs", cancelled.id)["status"] == "cancelled"


def test_start_rejects_invalid_flows_and_inputs(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        _, flows, runs = setup(tmp_path, h)
        bad = flows.create({"name": "no model", "nodes": [node("start", "input"),
                                                          node("a", "agent", instructions="x")],
                            "edges": [edge("start", "a")]})
        with pytest.raises(InvalidFlow) as e:
            await runs.start(bad.id, {})
        assert any(i["field"] == "model" for i in e.value.issues)
        assert isinstance(e.value, ValueError)
        good = approval_flow(flows)
        with pytest.raises(InvalidInputs) as e2:
            await runs.start(good.id, {})
        assert "'doc' is required" in str(e2.value)
        with pytest.raises(KeyError):
            await runs.start("flow_missing", {})
        with pytest.raises(KeyError):
            runs.get("run_missing")
        with pytest.raises(KeyError):
            runs.subscribe("run_missing")
        assert runs.list() == []
        await h.stop()

    asyncio.run(main())


def test_list_newest_first_and_by_flow(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        _, flows, runs = setup(tmp_path, h)
        f1 = approval_flow(flows)
        f2 = flows.create({"name": "two", "nodes": [node("start", "input"), node("done", "output")],
                           "edges": [edge("start", "done")]})
        a = await runs.start(f2.id, {"x": 1})
        await runs.wait(a.id)
        b = await runs.start(f2.id, {"x": 2})
        await runs.wait(b.id)
        c = await runs.start(f1.id, {"doc": "z"})
        await runs.wait_for_status(c.id, "waiting")
        all_runs = runs.list()
        f2_runs = runs.list(flow_id=f2.id)
        one = runs.list(limit=1)
        await runs.close()
        await h.stop()
        return [r.id for r in all_runs], [r.id for r in f2_runs], [r.id for r in one], (a.id, b.id, c.id), runs

    all_ids, f2_ids, one, (a, b, c), runs = asyncio.run(main())
    assert all_ids == [c, b, a] and f2_ids == [b, a] and one == [c]
    assert runs.get(b).outputs["done"] == {"x": 2}


def test_restart_marks_interrupted_runs_failed(tmp_path):
    docs = DocStore(str(tmp_path / "state"), fsync=False)
    flows = Flows(docs)
    for rid, status in (("run_a", "running"), ("run_b", "waiting"), ("run_c", "succeeded")):
        run = Run(id=rid, flow_id="flow_x", flow_version=1, status=status, created_at=1.0,
                  nodes={"n1": {"status": "running"}, "n2": {"status": "pending"}},
                  approvals=[{"id": "apr_1", "status": "pending"}] if status == "waiting" else [])
        docs.put("runs", rid, run.to_dict())
        docs.append("run_events", rid, RunEvent(1, rid, 1.0, "run.started").to_dict())
    runs = Runs(docs, flows, lambda sink: None)
    assert sorted(runs.recovered) == ["run_a", "run_b"]
    a = runs.get("run_a")
    assert a.status == "failed" and a.error == RESTART_ERROR and a.finished_at
    assert a.nodes["n1"]["status"] == "failed" and a.nodes["n2"]["status"] == "skipped"
    assert runs.get("run_b").approvals[0]["status"] == "expired"
    assert runs.get("run_c").status == "succeeded"
    ev = runs.events("run_a")
    assert [e.type for e in ev] == ["run.started", "run.finished"] and ev[-1].seq == 2
    assert ev[-1].data["error"] == RESTART_ERROR

    async def follow():
        return [e.type async for e in runs.subscribe("run_a")]
    assert asyncio.run(follow()) == ["run.started", "run.finished"]
    assert Runs(docs, flows, lambda sink: None).recovered == []  # done once


# -- every starter template, end to end --------------------------------------------------------

def _invoice_policy(req):
    n = len(user_text(req))
    return json.dumps({"gstin": f"29X{n}", "itc_now": 100.0, "itc_held": 20.0, "register_total": 120.0})


TEMPLATE_INPUTS = {
    "invoice-reconciliation": {"suppliers": [{"gstin": f"29ABCDE{i:04d}F1Z5"} for i in range(30)],
                               "period": "2026-11"},
    "research-brief": {"topic": "heat pumps in India", "audience": "the board"},
    "support-triage": {"ticket": "I was charged twice this month", "customer": "Ann"},
    "contract-review": {"contract": "The supplier's liability is unlimited.", "counterparty": "Acme"},
    "lead-enrichment": {"leads": [f"lead{i}@example.com" for i in range(200)]},
    "weekly-digest": {"team": "operations", "week": "2026-W52"},
}


def test_all_templates_run_with_scripted_models(tmp_path):
    async def main():
        h = await start_harness(tmp_path)
        mem = InMemoryFlowMemory()
        mem.remember("team:operations", "episodic", "operations shipped the new warehouse flow in 2026-W52")
        _, flows, runs = setup(tmp_path, h, memory=mem)
        results = {}
        for t in flows.templates():
            f = flows.instantiate(t.id)
            nodes = f.nodes
            for n in nodes:
                if n["type"] in ("agent", "swarm"):
                    n["config"]["model"] = "test/scripted"
            f = flows.update(f.id, {"nodes": nodes})
            assert flows.validate(f).ok, (t.id, flows.validate(f).issues)
            if t.id == "invoice-reconciliation":
                policy(h, f.id, "reconcile", _invoice_policy)
            if t.id == "support-triage":
                policy(h, f.id, "classify", lambda req: "billing")
                policy(h, f.id, "billing", lambda req: "Sorry, refunding the double charge.")
            r = await runs.start(f.id, TEMPLATE_INPUTS[t.id])
            for _ in range(3):  # approve whatever asks
                run = runs.get(r.id)
                if run.status not in ("queued", "running", "waiting"):
                    break
                try:
                    run = await runs.wait_for_status(r.id, "waiting", timeout=15)
                except TimeoutError:
                    break
                for a in run.approvals:
                    if a["status"] == "pending":
                        await runs.resolve_approval(r.id, a["id"], "approve", by="tester")
            results[t.id] = await runs.wait(r.id, timeout=30)
        await h.stop()
        return results, mem

    results, mem = asyncio.run(main())
    assert set(results) == set(TEMPLATE_INPUTS)
    for tid, run in results.items():
        assert run.status == "succeeded", (tid, run.error)
        assert run.outputs, tid
    inv = results["invoice-reconciliation"]
    assert len(inv.outputs["result"]) == 30 and inv.nodes["tie_out"]["output"]["passed"] == 30
    assert inv.approvals[0]["message"].startswith("30 of 30 suppliers tie out for 2026-11")
    tri = results["support-triage"]
    assert tri.outputs["reply"] == "Sorry, refunding the double charge."
    assert tri.nodes["technical"]["status"] == "skipped" and tri.nodes["general"]["status"] == "skipped"
    assert results["lead-enrichment"].agents_spawned == 200
    assert any(r["scope"] == "team:sales" and r["key"] == "leads/latest-enrichment" for r in mem.records)
    assert "warehouse" in results["weekly-digest"].nodes["recall"]["output"]
    assert results["research-brief"].agents_spawned == 4
