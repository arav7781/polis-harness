"""The Engram harness plugin: tools, automatic context, fencing, capsules, trust.

Every agent here is a real harness agent (``test`` profile, scripted model);
no model API is called.
"""

from __future__ import annotations

import asyncio
import io
import json
from types import SimpleNamespace

import pytest

from polis.bundles import profile_rows
from polis.engram.capsule import CAPSULE_KEY, load_capsule, restore_context
from polis.kernel.loader import Harness
from polis.kernel.services import ToolInvocation
from polis.kernel.types import AgentSpec, ToolCall
from polis.plugins.engram import EngramService


def run(coro):
    return asyncio.run(coro)


def harness(tmp_path, **engram):
    cfg = {"url": "mem://", "consolidate_every_s": 0}
    cfg.update(engram)
    patches = [[{"id": "engram", "config": cfg}, {"id": "lex", "disable": True}, {"id": "gst", "disable": True},
                {"id": "telemetry", "disable": True}]]
    return Harness.from_profile("test", patches=patches, workspace=str(tmp_path), read_files=False)


def agent(ctx, name="worker", task=None, run_id=None, team=None, **spec):
    a = ctx.agents.create(AgentSpec(name=name, **spec))
    for k, v in (("engram.task", task), ("engram.run", run_id), ("engram.team", team)):
        if v:
            a.meta[k] = v
    return a


_n = [0]


async def call(ctx, a, name, **args):
    _n[0] += 1
    inv = ToolInvocation(ToolCall(f"c{_n[0]}", name, args), ctx.tools.get(name), agent=a,
                         session_id=a.session.id)
    return await ctx.tools.execute(inv)


# -- bundles -----------------------------------------------------------------------------

def test_engram_is_in_the_default_profiles_after_polis_core():
    for prof in ("headless", "gst", "web", "test"):
        ids = [r["id"] for r in profile_rows(prof)[0]]
        assert ids.index("engram") == ids.index("polis_core") + 1
    test_row = next(r for r in profile_rows("test")[0] if r["id"] == "engram")
    assert test_row["config"]["url"] == "mem://"
    head_row = next(r for r in profile_rows("headless")[0] if r["id"] == "engram")
    assert not (head_row.get("config") or {}).get("url")        # disk under the workspace


def test_disk_default_under_workspace(tmp_path):
    async def go():
        h = Harness.from_profile("headless", patches=[[{"id": "llm", "use": "polis.plugins.llm_scripted"},
                                                       {"id": "mcp", "disable": True},
                                                       {"id": "tool_web", "disable": True}]],
                                 workspace=str(tmp_path), read_files=False)
        async with h:
            a = agent(h.ctx, task="t1")
            await call(h.ctx, a, "remember", content="kept on disk")
        assert (tmp_path / ".polis" / "engram").is_dir()
    run(go())


# -- scope chains ----------------------------------------------------------------------------

def test_scope_chain_from_orchestrator_and_lease_meta_and_parents(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx = h.ctx
            svc: EngramService = ctx.engram
            a = agent(ctx)
            a.meta["orchestrator.run"] = SimpleNamespace(run_id="run-7")
            a.meta["orchestrator.task"] = "run-7:t3"
            a.meta["polis.lease"] = SimpleNamespace(task_id="run-7:t3", fence=2, payload={"team": "recon"})
            ids = svc.scope_ids(a)
            assert (ids.task, ids.run, ids.team) == ("run-7:t3", "run-7", "recon")
            assert list(ids.chain()) == [f"agent:{a.id}", "task:run-7:t3", "run:run-7", "team:recon", "org"]
            child = ctx.agents.create(AgentSpec(name="helper"), parent=a)
            cids = svc.scope_ids(child)
            assert (cids.task, cids.run, cids.team) == ("run-7:t3", "run-7", "recon")
            assert cids.principal == child.id
            svc.note_topology(ids)
            assert svc.parent_of["task:run-7:t3"] == "run:run-7"
            assert svc.parent_of["run:run-7"] == "team:recon"
            assert svc.parent_of["team:recon"] == "org"
    run(go())


# -- tools -------------------------------------------------------------------------------

def test_remember_defaults_cas_conflict_returns_head_then_replace(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx = h.ctx
            a = agent(ctx, task="t1", run_id="r1", team="ops")
            b = agent(ctx, task="t2", run_id="r1", team="ops")
            ev = await call(ctx, a, "remember", content="checked the ledger")
            assert not ev.is_error and ev.data["scope"] == "task:t1"
            rec = ctx.engram.engine.get(ev.data["id"])
            assert rec.kind == "episodic" and rec.confidence == pytest.approx(0.8)
            f1 = await call(ctx, a, "remember", content="sup1 status: ACTIVE", key="supplier/sup1/status",
                            entities=["supplier:sup1"])
            assert f1.data["scope"] == "run:r1" and f1.data["version"] == 1
            assert ctx.engram.engine.get(f1.data["id"]).kind == "semantic"
            # another agent believes the key is new: it is told what is there instead of overwriting
            c = await call(ctx, b, "remember", content="sup1 status: CANCELLED", key="supplier/sup1/status")
            assert c.is_error and c.meta["conflict"] and c.meta["current_version"] == 1
            assert "ACTIVE" in c.content and c.data["version"] == 1
            f2 = await call(ctx, b, "remember", content="sup1 status: CANCELLED", key="supplier/sup1/status",
                            expected_version=1)
            assert not f2.is_error and f2.data["version"] == 2 and f2.data["replaces"] == f1.data["id"]
            assert ctx.engram.engine.head("run:r1", "supplier/sup1/status").content == "sup1 status: CANCELLED"
            denied = await call(ctx, a, "remember", content="x", scope="org")
            assert denied.is_error and "denied" in denied.content
            bad = await call(ctx, a, "remember", content="x", scope="team")
            assert bad.is_error
    run(go())


def test_recall_tool_searches_wide_and_collapses_disputed_claims(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            honest = agent(ctx, task="ta", run_id="ra", team="A")
            sloppy = agent(ctx, task="tb", run_id="rb", team="B")
            reader = agent(ctx, task="tq", run_id="rq", team="Q")
            good = await call(ctx, honest, "remember", content="prt7 unit price: INR-111111", key="part/prt7/unit_price",
                              entities=["part:prt7"])
            bad = await call(ctx, sloppy, "remember", content="prt7 unit price: INR-999999",
                             key="part/prt7/unit_price", entities=["part:prt7"])
            svc.on_verdict("ta", True)
            svc.on_verdict("tb", False)
            assert svc.engine.trust(good.data["id"]) > 0.8 > svc.engine.trust(bad.data["id"])
            r = await call(ctx, reader, "recall", query="unit price of part prt7")
            assert "INR-111111" in r.content and "INR-999999" not in r.content
            assert r.data["disputed"] == ["part/prt7/unit_price"] and "Disputed" in r.content
            assert good.data["id"] in r.data["ids"]
            # the chain alone (no wide search) does not reach another team's run
            svc.cfg.wide = False
            r2 = await call(ctx, reader, "recall", query="unit price of part prt7")
            assert "INR-111111" not in r2.content
            svc.cfg.wide = True
            assert (await call(ctx, reader, "recall", query="")).is_error
    run(go())


def test_pin_open_close_interest_inbox(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            a = agent(ctx, task="t1", run_id="r1", team="A")
            b = agent(ctx, task="t2", run_id="r2", team="B")
            fact = await call(ctx, a, "remember", content="svc9 depends on: LEDGER-abcdef", key="service/svc9/depends_on",
                              entities=["service:svc9"])
            r = await call(ctx, b, "recall", query="what does svc9 depend on")
            assert fact.data["id"] in r.data["ids"]
            shown = fact.data["id"][:6] + ".."                    # as the citation shows it
            p = await call(ctx, b, "pin", record_ids=[shown, "m_nope.."])
            assert p.data["pinned"] == [fact.data["id"]] and p.data["unknown"] == ["m_nope.."]
            assert fact.data["id"] in svc.pins(b).ids()
            o = await call(ctx, b, "open_item", text="who owns svc9?")
            assert not o.is_error and o.data["scope"] == "task:t2"
            cl = await call(ctx, b, "close_item", id=o.data["id"], note="ops owns it")
            assert cl.data["closed"] == o.data["id"]
            # an interest registered before the fact exists gets it pushed
            i = await call(ctx, b, "interest", query="svc4 depends on", entities=["service:svc4"])
            assert i.data["interest"]
            await call(ctx, a, "remember", content="svc4 depends on: QUEUE-123456", key="service/svc4/depends_on",
                       entities=["service:svc4"])
            ib = await call(ctx, b, "inbox")
            assert ib.data["count"] == 1 and "QUEUE-123456" in json.dumps(ib.data["items"])
            assert (await call(ctx, b, "inbox")).data["count"] == 0          # drained
    run(go())


# -- automatic context ---------------------------------------------------------------------

def test_auto_context_has_pyramid_memories_and_pushes_under_budget(tmp_path):
    async def go():
        async with harness(tmp_path, budget_tokens=600) as h:
            ctx, svc = h.ctx, h.ctx.engram
            seen = {}

            def reader(req):
                seen.setdefault(req.meta["agent_id"], []).append(req.system)
                return "ok"
            ctx.llm.register("reader", reader)
            writers = [agent(ctx, task=f"w{i}", run_id="r-a", team="A") for i in range(12)]
            for i, w in enumerate(writers):
                await call(ctx, w, "remember", content=f"inv{i:03d} due date: DUE-{i:06d}", key=f"invoice/inv{i:03d}/due_date",
                           entities=[f"invoice:inv{i:03d}"])
            out = svc.settle()
            assert out["written"] >= 3 and not out["remaining"]           # run, team, org
            q = agent(ctx, name="reader", task="q1", run_id="r-q", team="Q")
            await q.run("When is invoice inv007 due?")
            system = seen[q.id][0]
            i = system.index("Engram, the collective memory")
            section = system[i:system.index("\n\nShared memory:", i)]
            assert "DUE-000007" in section                                  # the memory it needs
            assert (len(section) + 3) // 4 <= 600 + 20
            # every fact fits as a raw hit, so no digest line repeats one (raw beats summary)
            assert all(section.count(f"DUE-{i:06d}") <= 1 for i in range(12))
            # a vague question gets the pyramid, outermost first, one line per fact with its own trust
            q2 = agent(ctx, name="reader", task="q2", run_id="r-q", team="Q")
            await q2.run("What does everyone know so far?")
            system2 = seen[q2.id][0]
            j = system2.index("Engram, the collective memory")
            section2 = system2[j:system2.index("\n\nShared memory:", j)]
            assert "org digest]" in section2 and "## What the team knows" in section2
            assert "- invoice/inv0" in section2                             # digest lines, one fact each
            assert all(section2.count(f"DUE-{i:06d}") == 1 for i in range(12))   # each fact once, digest or hit
            assert "trust 1.00" not in section2                            # a digest line shows its record's trust
            assert svc.latency()["n"] >= 1
            off = ctx.agents.create(AgentSpec(name="reader", meta={"engram": False}))
            await off.run("When is invoice inv007 due?")
            assert "Engram, the collective memory" not in seen[off.id][0]
    run(go())


def test_finish_writes_result_and_background_consolidation(tmp_path):
    async def go():
        async with harness(tmp_path, consolidate_every_s=0.1, consolidate_every_n=1) as h:
            ctx, svc = h.ctx, h.ctx.engram
            ctx.llm.register("w", lambda req: "the reconciliation balanced at 42")
            a = agent(ctx, name="w", task="t9", run_id="r9", team="T")
            res = await a.run("reconcile")
            assert res.status == "completed"
            recs = [r for r in svc.engine.scan("task:t9") if r.scope == "task:t9"]
            assert any("balanced at 42" in str(r.content) for r in recs)
            for _ in range(40):
                await asyncio.sleep(0.05)
                if svc.consolidator.digest("org") is not None:
                    break
            d = svc.consolidator.digest("org")
            assert d is not None and "balanced at 42" in d.content["text"]
            assert svc.stats["ticks"] >= 1
    run(go())


def test_tick_is_bounded_and_settles(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            for i in range(10):
                w = agent(ctx, task=f"t{i}", run_id="r1", team="A")
                await call(ctx, w, "remember", content=f"note {i}: counted crates")
            first = svc.tick(max_writes=3)
            assert first["written"] == 3 and first["remaining"] > 0
            rest = svc.settle()
            assert not rest["remaining"]
            for s in ("task:t0", "run:r1", "team:A", "org"):
                assert svc.consolidator.digest(s) is not None
            assert svc.tick()["written"] == 0                       # nothing new: nothing to do
            full = svc.consolidate_all()
            assert full["remaining"] == []
    run(go())


# -- fencing with a board lease ----------------------------------------------------------------

def test_writes_are_fenced_by_the_board_lease(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, polis, svc = h.ctx, h.ctx.polis, h.ctx.engram
            await polis.post("job", {"run_id": "rf", "team": "F"}, task_id="rf:t1")

            async def claimant(name):
                shell = ctx.agents.create(AgentSpec(name=name, capabilities=["task:*"]))
                ident = await polis.identity_for(shell)
                lease = await polis.claim(ident, ["job"])
                a = ctx.agents.create(AgentSpec(name="w"), identity=ident)
                a.meta["polis.lease"] = lease
                return a, lease

            a, la = await claimant("a")
            ok = await call(ctx, a, "remember", content="started")
            rec = svc.engine.get(ok.data["id"])
            assert rec.task_id == "rf:t1" and rec.fence == la.fence and rec.scope == "task:rf:t1"
            assert rec.writer == a.identity.agent_id and rec.sig            # signed by its session key
            with polis.store.tx() as c:                                     # the lease runs out ...
                c.execute("UPDATE tasks SET lease_expires=? WHERE task_id=?", (polis.store.now() - 1, "rf:t1"))
            b, lb = await claimant("b")                                     # ... and is taken over
            assert lb.fence == la.fence + 1
            z = await call(ctx, a, "remember", content="zombie step")
            assert z.is_error and z.meta.get("stop") and a.meta["polis.lease_lost"] is True
            assert (await call(ctx, b, "remember", content="successor step")).is_error is False
            assert svc.engine.fence_of("rf:t1") == lb.fence
    run(go())


# -- capsules on lease loss --------------------------------------------------------------------

def test_capsule_on_lease_loss_restores_byte_identical_and_no_step_is_redone(tmp_path):
    from polis.engram_crash_demo import run_demo
    r = run(run_demo(steps=5, crash_after=3, workspace=str(tmp_path), out=io.StringIO()))
    assert r["ok"], r
    assert r["status_a"] == "cancelled" and r["fence_b"] == r["fence_a"] + 1
    assert r["restore_identical"] and r["capsule_intact"] and r["capsule_signed_by_a"]
    assert r["steps_recorded"] == [1, 2, 3, 4, 5] and r["successor_started_at"] == 4
    assert r["zombie_write"] == "fenced"


def test_capsule_saved_on_cancel_and_restored_into_successor_prompt(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            hold = asyncio.Event()
            seen = {}

            async def slow(req):
                seen.setdefault(req.meta["agent_id"], []).append(req.system)
                if not any(m.role == "tool" for m in req.messages):
                    return {"tool": "remember", "args": {"content": "fetched 40 invoices"}}
                hold.set()
                await asyncio.sleep(60)
            ctx.llm.register("slow", slow)
            a = agent(ctx, name="slow", task="tc", run_id="rc", team="C")
            t = asyncio.ensure_future(a.run("work"))
            await asyncio.wait_for(hold.wait(), 10)
            a.cancel()
            assert (await t).status == "cancelled"
            cap = load_capsule(svc.engine, "tc")
            assert cap is not None and cap.intact()
            assert "fetched 40 invoices" in restore_context(cap)
            assert svc.stats["capsules_cancelled"] == 1
            ctx.llm.register("next", lambda req: seen.setdefault(req.meta["agent_id"], []).append(req.system) or "ok")
            b = agent(ctx, name="next", task="tc", run_id="rc", team="C")
            await b.run("continue")
            assert restore_context(cap) in seen[b.id][0]
            assert b.meta["engram.restored"] == restore_context(cap)
            # capsules never show up as ordinary memories
            r = await call(ctx, b, "recall", query="capsule invoices")
            assert all(svc.engine.get(i).key != CAPSULE_KEY for i in r.data["ids"])
    run(go())


# -- verdict -> trust -----------------------------------------------------------------------------

def test_verdicts_move_trust_of_written_and_pinned_memories(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            seed = agent(ctx, task="seed", run_id="r0", team="S")
            base = await call(ctx, seed, "remember", content="rate card: INR-050000", key="ratecard/base")
            base_id = base.data["id"]

            def worker(req):
                from polis.plugins.llm_scripted import user_text
                tid = user_text(req).split("TASK ")[1].split()[0]
                done = [m for m in req.messages if m.role == "tool"]
                if not done:
                    return [{"tool": "remember", "args": {"content": f"{tid} priced at INR-0{tid[-1]}0000",
                                                          "key": f"quote/{tid}"}},
                            {"tool": "pin", "args": {"record_ids": [base_id]}}]
                return f"quoted {tid}"
            ctx.llm.register("quoter", worker)
            ctx.agents.register_preset(AgentSpec(name="quoter", tools=["remember", "pin"]))
            tasks = [{"id": "good", "title": "good", "instructions": "TASK good"},
                     {"id": "bad", "title": "bad", "instructions": "TASK bad"}]

            def check(payload, result):
                return payload.get("id") != "bad", "checked"
            rep = await ctx.orchestrator.run("quotes", workers=2, worker="quoter", tasks=tasks, run_id="rq",
                                             checks={"task": check}, max_attempts=1)
            assert rep["done"] == 1 and rep["failed"] == 1
            good = svc.engine.head("run:rq", "quote/good")
            bad = svc.engine.head("run:rq", "quote/bad")
            assert svc.engine.trust(good.id) > 0.8 > svc.engine.trust(bad.id)
            # the base rate was relied on by one passing and one failing task
            t = svc.engine.trust(base_id)
            assert t == pytest.approx((2 * 0.8 + 1) / (2 + 1 + 1))
            assert svc.stats["outcomes"] == 2
    run(go())


_SHARED: dict = {}


def provide_shared_engine(ctx, config):
    ctx.provide("my_engram", _SHARED["engine"])


def test_reuses_an_engine_another_plugin_provides(tmp_path):
    from polis.engram import Engram
    shared = _SHARED["engine"] = Engram.open("mem://", shards=4)

    async def go():
        cfg = {"url": None, "engine_service": "my_engram", "consolidate_every_s": 0}
        patches = [[{"id": "shared_engine", "use": "tests.engram.test_plugin:provide_shared_engine", "after": "polis_core"},
                    {"id": "engram", "config": cfg}, {"id": "lex", "disable": True}, {"id": "gst", "disable": True}]]
        h = Harness.from_profile("test", patches=patches, workspace=str(tmp_path), read_files=False)
        async with h:
            assert h.ctx.engram.engine is shared
            a = agent(h.ctx, task="t1")
            await call(h.ctx, a, "remember", content="kept in the shared store")
        assert any("shared store" in str(r.content) for r in shared.scan("task:t1"))   # still open
        shared.close()
    run(go())


# -- round 2: the present value only (derived records, verdicts, live digests) ----------------

def _section(seen, aid):
    system = seen[aid][0]
    i = system.index("Engram, the collective memory")
    j = system.find("\n\nShared memory:", i)
    return system[i:j if j > 0 else len(system)]


def test_result_records_follow_the_facts_they_restate(tmp_path):
    """A writer's final answer restates what it filed; once the fact is corrected
    (a new version) or the claim is rejected by the verifier, the copy in its
    result record must not reach anyone's context: the present value does."""
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            seen = {}

            def writer(req):
                if not any(m.role == "tool" for m in req.messages):
                    meta = req.meta
                    content, key = meta["fact"]
                    return {"tool": "remember", "args": {"content": content, "key": key,
                                                         "entities": [key.split("/")[1]],
                                                         "expected_version": meta.get("expected", 0)}}
                return "filed: " + req.meta["fact"][0]

            def reader(req):
                seen.setdefault(req.meta["agent_id"], []).append(req.system)
                return "ok"
            ctx.llm.register("reader", reader)

            async def file(task, run_id, team, content, key, expected=0):
                a = agent(ctx, name="w", task=task, run_id=run_id, team=team)
                a.meta["fact"] = (content, key)
                a.meta["expected"] = expected
                return a

            # the scripted model reads its fact from request meta: route agent meta into it
            def with_meta(fn):
                def policy(req):
                    a = next(x for x in created if x.id == req.meta.get("agent_id"))
                    req.meta.update({"fact": a.meta["fact"], "expected": a.meta.get("expected", 0)})
                    return fn(req)
                return policy
            created = []
            ctx.llm.register("w", with_meta(writer))
            for task, run_id, team, content, key, expected in (
                    ("c1", "r-a", "A", "inv1 due date: DUE-aaaaaa", "invoice/inv1/due_date", 0),
                    ("c2", "r-b", "B", "inv2 due date: DUE-bbbbbb", "invoice/inv2/due_date", 0),
                    ("s2", "r-c", "C", "inv2 due date: DUE-ffffff", "invoice/inv2/due_date", 0),
                    ("f1", "r-a", "A", "inv1 due date: DUE-cccccc", "invoice/inv1/due_date", 1)):
                a = await file(task, run_id, team, content, key, expected)
                created.append(a)
                res = await a.run(f"file {key}")
                assert res.status == "completed"
                svc.on_verdict(task, task != "s2")
            results = [r for r in svc.engine.scan("task:") if r.kind == "episodic"
                       and "finished" in str(r.content)]
            assert results and all(any(l.rel == "restates" for l in r.links) for r in results)
            assert all(r.source.get("restates_only") for r in results)
            svc.settle()
            q = agent(ctx, name="reader", task="q1", run_id="r-q", team="Q")
            await q.run("What are the due dates of invoice inv1 and invoice inv2?")
            section = _section(seen, q.id)
            assert "DUE-cccccc" in section and "DUE-bbbbbb" in section      # present values
            assert "DUE-aaaaaa" not in section                               # superseded (corrected)
            assert "DUE-ffffff" not in section                               # rejected by the verifier
            assert "invoice/inv2/due_date" in section.split("Disputed")[-1]
            assert section.count("DUE-cccccc") == 1 and section.count("DUE-bbbbbb") == 1
    run(go())


def test_collapse_considers_claims_the_search_did_not_find(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            honest = agent(ctx, task="ta", run_id="ra", team="A")
            sloppy = agent(ctx, task="tb", run_id="rb", team="B")
            reader = agent(ctx, task="tq", run_id="rq", team="Q")
            # the honest claim's text does not match the reader's words; the wrong one does
            await call(ctx, honest, "remember", content="INR-111111", key="part/prt7/unit_price")
            await call(ctx, sloppy, "remember", content="unit price of part prt7 is INR-999999",
                       key="part/prt7/unit_price")
            svc.on_verdict("ta", True)
            svc.on_verdict("tb", False)
            assert svc.engine.refuted(next(iter(svc.engine.claims("part/prt7/unit_price"))).id) is False
            r = await call(ctx, reader, "recall", query="unit price of part prt7")
            assert "INR-999999" not in r.content and "INR-111111" in r.content
            assert r.data["disputed"] == ["part/prt7/unit_price"]
            # a claim the verifier refuted is not a present value even when nothing opposes it
            sloppy2 = agent(ctx, task="tc", run_id="rc", team="C")
            await call(ctx, sloppy2, "remember", content="prt8 unit price: INR-888888", key="part/prt8/unit_price")
            svc.on_verdict("tc", False)
            r = await call(ctx, reader, "recall", query="unit price of part prt8")
            assert "INR-888888" not in r.content
    run(go())


def test_digest_lines_are_checked_against_memory_now(tmp_path):
    """A digest written before a correction or a verdict still shows only the
    present value, with each line's own trust, never a refuted alternative."""
    async def go():
        async with harness(tmp_path, budget_tokens=800) as h:
            ctx, svc = h.ctx, h.ctx.engram
            seen = {}

            def reader(req):
                seen.setdefault(req.meta["agent_id"], []).append(req.system)
                return "ok"
            ctx.llm.register("reader", reader)
            a = agent(ctx, task="t1", run_id="r-a", team="A")
            b = agent(ctx, task="t2", run_id="r-b", team="B")
            await call(ctx, a, "remember", content="svc9 depends on: DB-000001", key="service/svc9/depends_on")
            await call(ctx, b, "remember", content="svc9 depends on: QUEUE-000009", key="service/svc9/depends_on")
            for i in range(6):
                await call(ctx, a, "remember", content=f"prt{i} unit price: INR-00000{i}", key=f"part/prt{i}/unit_price")
            svc.settle()
            org = svc.consolidator.digest("org")
            assert org is not None
            # after the digest: the verifier rejects B's claim and A corrects its own
            svc.on_verdict("t2", False)
            svc.on_verdict("t1", True)
            a2 = agent(ctx, task="t3", run_id="r-a", team="A")
            head = svc.engine.head("run:r-a", "service/svc9/depends_on")
            await call(ctx, a2, "remember", content="svc9 depends on: CACHE-000003", key="service/svc9/depends_on",
                       expected_version=head.version)
            q = agent(ctx, name="reader", task="q", run_id="r-q", team="Q")
            await q.run("What does everyone know so far?")
            section = _section(seen, q.id)
            assert "## What the team knows" in section
            assert "DB-000001" not in section and "QUEUE-000009" not in section
            assert "CACHE-000003" in section
            assert "trust 1.00" not in section
            lines = [ln for ln in section.splitlines() if "INR-00000" in ln]
            assert lines and all(" trust 0." in ln for ln in lines)
    run(go())
