"""Tests for polis.plugins.lex: service, tools, pinning, prompt, outcomes, packs."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("polis.lex.store")
pytest.importorskip("polis.lex.governance")
pytest.importorskip("polis.lex.runtime")

from polis.kernel import Context  # noqa: E402
from polis.kernel.types import AgentSpec, Message, EV_USER  # noqa: E402
from polis.lex.model import Definition, Example  # noqa: E402
from polis.plugins import lex as lexp  # noqa: E402
from polis.testing import MemorySession, SimpleTools, make_ctx  # noqa: E402

try:
    from polis.plugins import tools as tools_plugin
except ImportError:  # pragma: no cover
    tools_plugin = None
from polis.plugins import polis_core, system_prompt  # noqa: E402


async def harness(tmp_path, *, core: bool = True, prompt: bool = True, packs=("gst",), **cfg: Any):
    root = Context()
    root.workspace = str(tmp_path)  # type: ignore[attr-defined]
    if tools_plugin is not None:
        await root.plugin(tools_plugin.Plugin, tools_plugin.Config(), name="tools")
    else:  # pragma: no cover
        from polis.testing import fake_plugin
        await root.plugin(fake_plugin(tools=SimpleTools()))
    if core:
        await root.plugin(polis_core.Plugin, polis_core.Config(db=str(tmp_path / "polis.db"), lease_ttl=30.0),
                          name="polis_core")
    if prompt:
        await root.plugin(system_prompt.Plugin, system_prompt.Config(), name="system_prompt")
    pctx = await root.plugin(lexp.Plugin, lexp.Config(packs=list(packs), **cfg), name="lex")
    return root, pctx


def make_agent(name: str, task_text: str = "") -> Any:
    session = MemorySession()
    if task_text:
        session.append(EV_USER, Message("user", task_text).to_dict())
    return SimpleNamespace(id=f"agent_{name}", spec=AgentSpec(name=name), session=session, meta={},
                           identity=None, parent=None, depth=0, workspace=None)


async def call(root: Context, name: str, args: dict, agent: Any = None):
    reg = root.require("tools")
    if hasattr(reg, "call"):
        return await reg.call(name, args, agent=agent)
    from polis.kernel.services import ToolInvocation
    from polis.kernel.types import ToolCall
    return await reg.execute(ToolInvocation(ToolCall("c1", name, args), None, agent))


async def on_task(root: Context, agent: Any, task_id: str) -> Any:
    polis = root.require("polis")
    ident = await polis.identity_for(agent)
    await polis.post("lex.test", {"n": task_id}, task_id=task_id)
    lease = await polis.claim(ident, ["lex.test"])
    assert lease is not None and lease.task_id == task_id
    agent.meta["polis.lease"] = lease
    return lease


def put_active(lex: Any, key: str, expr: str, version_expected: int, tier: str = "governed") -> Definition:
    d = Definition(key=key, kind="function", title=f"{key} rule", spec={"params": ["x"], "expr": expr},
                   body="Discount for a customer order.\nMore text.",
                   examples=[], status="active", tier=tier)
    return lex.store.put(d, version_expected, "human:test")


# -- service and packs --------------------------------------------------------

def test_service_shares_polis_db_and_seeds_pack_once(tmp_path):
    async def main():
        root, pctx = await harness(tmp_path)
        lex = root.require("lex")
        polis = root.require("polis")
        assert lex.db is polis.store
        assert pctx.instance.seeded == ["gst"]
        n = len(lex.store.list(domain="gst", status="active"))
        assert n >= 10
        # a steward changes a pack definition; reloading must not overwrite it
        cur = lex.store.get("gst/amount_tolerance")
        new = Definition.from_dict({**cur.to_dict(), "spec": {"value": 2.0, "subject": "INR"},
                                    "status": "active", "tier": "governed"})
        lex.store.put(new, cur.version, "human:steward")
        await pctx.dispose()
        pctx2 = await root.plugin(lexp.Plugin, lexp.Config(packs=["gst", "nope_pack"]), name="lex")
        assert pctx2.instance.seeded == []          # already seeded; the unknown pack is skipped
        lex2 = root.require("lex")
        assert lex2.store.get("gst/amount_tolerance").spec["value"] == 2.0
        assert len(lex2.store.list(domain="gst", status="active")) == n
        await root.dispose()
    asyncio.run(main())


def test_own_db_without_polis_core_and_async_wrappers(tmp_path):
    async def main():
        root, _ = await harness(tmp_path, core=False, prompt=False, packs=())
        lex = root.require("lex")
        assert lex.db.path == str(tmp_path / ".polis" / "lex.db")
        put_active(lex, "acme/discount", "x * 0.1", 0)
        assert (await lex.get("acme/discount")).version == 1
        assert await lex.evaluate("acme/discount", {"x": 50}) == pytest.approx(5.0)
        hits = await lex.search("discount")
        assert hits and hits[0][0].key == "acme/discount"
        lin = await lex.lineage("acme/discount")
        assert lin["definition"] == "acme/discount@1"
        # sample providers feed governance evidence
        seen: list = []

        def samples(defn):
            seen.append(defn.key)
            return [{"x": 10}, {"x": 20}]
        rm = lex.add_samples("acme", samples)
        assert lex.samples_for(Definition("acme/discount", "function", "t")) == [{"x": 10}, {"x": 20}]
        rm()
        assert lex.samples_for(Definition("acme/discount", "function", "t")) == []
        await root.dispose()
    asyncio.run(main())


# -- tools ----------------------------------------------------------------------

def test_search_get_eval_tools(tmp_path):
    async def main():
        root, _ = await harness(tmp_path)
        a = make_agent("w")
        r = await call(root, "lex_search", {"query": "input tax credit claimable now"}, a)
        assert not r.is_error
        first = r.content.splitlines()[0]
        assert first.startswith("gst/itc_now@1 [governed] ITC claimable now — ")
        assert r.data[0]["key"] == "gst/itc_now"
        r = await call(root, "lex_search", {"query": "invoice", "kind": "function", "domain": "gst"}, a)
        assert all(d["kind"] == "function" for d in r.data)
        r = await call(root, "lex_search", {"query": "zzqqxx"}, a)
        assert not r.is_error and r.data == [] and "lex_propose" in r.content

        r = await call(root, "lex_get", {"key": "gst/normalise_invoice"}, a)
        d = json.loads(r.content)
        assert d["version"] == 1 and d["tier"] == "governed" and d["spec"]["params"] == ["s"]
        assert d["examples"] and "scores" in d and d["pinned"] is False

        r = await call(root, "lex_eval", {"key": "gst/normalise_invoice", "input": {"s": "inv-0042"}}, a)
        assert not r.is_error and r.data["value"] == "INV42"
        row = {"inv": "INV-0002", "taxable": 100.0, "igst": 18.0, "cgst": 0.0, "sgst": 0.0}
        r = await call(root, "lex_eval", {"key": "gst/classify", "input": {"row": row, "b": dict(row)}}, a)
        assert r.data["value"] == "matched"
        assert set(r.data["dependencies"]) >= {"gst/normalise_invoice", "gst/amount_match",
                                               "gst/tax_head_match", "gst/amount_tolerance"}
        # errors the model can act on
        r = await call(root, "lex_eval", {"key": "gst/normalise_invoice", "input": {}}, a)
        assert r.is_error and "missing" in r.content
        r = await call(root, "lex_get", {"key": "gst/nothing"}, a)
        assert r.is_error and "not found" in r.content
        r = await call(root, "lex_eval", {"key": "gst/itc", "input": {}}, a)
        assert r.is_error and "not evaluable" in r.content
        r = await call(root, "lex_lineage", {"key": "gst/normalise_invoice"}, a)
        assert not r.is_error and "gst/classify@1" in r.data["used_by"]
        await root.dispose()
    asyncio.run(main())


def test_pinning_records_use_journals_and_reuses_version(tmp_path):
    async def main():
        root, _ = await harness(tmp_path, packs=())
        lex = root.require("lex")
        polis = root.require("polis")
        put_active(lex, "acme/discount", "x * 0.1", 0)
        a = make_agent("w1")
        await on_task(root, a, "t1")

        r = await call(root, "lex_eval", {"key": "acme/discount", "input": {"x": 100}}, a)
        assert r.data["value"] == pytest.approx(10.0) and r.data["pinned"] and not r.data["from_pin"]
        assert a.meta["lex.pins"] == {"acme/discount": 1}
        uses = lex.store.uses(task_id="t1")
        assert [(u["key"], u["version"], u["agent_id"]) for u in uses] == [("acme/discount", 1, a.id)]
        notes = [e for e in polis.journal.entries("t1") if e.get("kind") == "note"]
        assert [json.loads(n["body"]) if isinstance(n["body"], str) else n["body"] for n in notes] == \
            [{"lex_pin": "acme/discount@1"}]

        # a steward activates v2 while the task runs: the task keeps v1
        put_active(lex, "acme/discount", "x * 0.2", 1)
        r = await call(root, "lex_eval", {"key": "acme/discount", "input": {"x": 100}}, a)
        assert r.data["version"] == 1 and r.data["value"] == pytest.approx(10.0) and r.data["from_pin"]
        r = await call(root, "lex_get", {"key": "acme/discount"}, a)
        assert json.loads(r.content)["version"] == 1
        # an explicit version wins, and is recorded too
        r = await call(root, "lex_eval", {"key": "acme/discount", "input": {"x": 100}, "version": 2}, a)
        assert r.data["version"] == 2 and r.data["value"] == pytest.approx(20.0)
        assert sorted((u["key"], u["version"]) for u in lex.store.uses(task_id="t1")) == \
            [("acme/discount", 1), ("acme/discount", 2)]
        assert a.meta["lex.pins"] == {"acme/discount": 1}
        assert len([e for e in polis.journal.entries("t1") if e.get("kind") == "note"]) == 2

        # a new task gets the new active version
        b = make_agent("w2")
        await on_task(root, b, "t2")
        r = await call(root, "lex_get", {"key": "acme/discount"}, b)
        assert json.loads(r.content)["version"] == 2
        # outside a task nothing is pinned
        c = make_agent("w3")
        await call(root, "lex_get", {"key": "acme/discount"}, c)
        assert lex.store.uses(task_id=None) and all(u["agent_id"] != c.id for u in lex.store.uses())
        await root.dispose()
    asyncio.run(main())


def test_eval_pins_dependencies(tmp_path):
    async def main():
        root, _ = await harness(tmp_path)
        lex = root.require("lex")
        a = make_agent("w")
        await on_task(root, a, "t1")
        row = {"inv": "INV-7", "taxable": 100.0, "igst": 18.0, "cgst": 0.0, "sgst": 0.0}
        b = dict(row, taxable=100.5)
        r = await call(root, "lex_eval", {"key": "gst/classify", "input": {"row": row, "b": b}}, a)
        assert r.data["value"] == "matched"
        pinned = set(a.meta["lex.pins"])
        assert {"gst/classify", "gst/amount_match", "gst/amount_tolerance"} <= pinned
        used = {u["key"] for u in lex.store.uses(task_id="t1")}
        assert used == pinned
        # the tolerance changes mid-task; the task keeps evaluating with the pinned one
        cur = lex.store.get("gst/amount_tolerance")
        lex.store.put(Definition.from_dict({**cur.to_dict(), "spec": {"value": 0.1, "subject": "INR"},
                                            "status": "active"}), cur.version, "human:s")
        r = await call(root, "lex_eval", {"key": "gst/classify", "input": {"row": row, "b": b}}, a)
        assert r.data["value"] == "matched"
        r2 = await call(root, "lex_eval", {"key": "gst/classify", "input": {"row": row, "b": b}},
                        make_agent("fresh"))
        assert r2.data["value"] == "amount_mismatch"
        await root.dispose()
    asyncio.run(main())


def test_propose_feedback_and_no_approve_tool(tmp_path):
    async def main():
        root, _ = await harness(tmp_path, packs=())
        lex = root.require("lex")
        a = make_agent("w")
        await on_task(root, a, "t1")
        defn = {"key": "acme/late_fee", "kind": "function", "title": "Late fee",
                "spec": {"params": ["days"], "expr": "days * 5 if days > 0 else 0"},
                "body": "Fee for paying late.",
                "examples": [{"name": "late", "input": {"days": 3}, "expect": 15},
                             {"name": "on time", "input": {"days": 0}, "expect": 0}],
                "status": "active", "tier": "governed", "author": "someone-else"}
        r = await call(root, "lex_propose", {"definition": defn, "rationale": "no rule existed"}, a)
        assert not r.is_error, r.content
        rep = r.data
        assert rep["ok"] and rep["examples"] == {"total": 2, "passed": 2, "failed": []}
        assert rep["status"] == "proposed" and rep["tier"] == "verified"  # cannot self-activate
        saved = lex.store.latest("acme/late_fee")
        assert saved.author == a.identity.agent_id and saved.status == "proposed"
        assert any(s.kind == "task" and s.ref == "t1" for s in saved.sources)

        bad = dict(defn, examples=[{"name": "wrong", "input": {"days": 1}, "expect": 99}])
        r = await call(root, "lex_propose", {"definition": bad, "rationale": "x", "expected_version": 0}, a)
        assert r.is_error and "conflict" in r.content and r.meta.get("current_version") == 1
        r = await call(root, "lex_propose", {"definition": bad, "rationale": "x"}, a)
        assert not r.data["ok"] and r.data["examples"]["failed"][0]["name"] == "wrong"
        r = await call(root, "lex_propose", {"definition": {"key": "acme/x"}, "rationale": "x"}, a)
        assert r.is_error and "kind" in r.content

        assert root.require("tools").get("lex_propose").permission == "memory"
        assert root.require("tools").get("lex_approve") is None

        put_active(lex, "acme/discount", "x * 0.1", 0)
        r = await call(root, "lex_feedback", {"key": "acme/discount", "useful": False, "note": "too coarse"}, a)
        assert not r.is_error and r.data["version"] == 1
        assert lex.store.scores("acme/discount", 1)["not_useful"] == 1
        await root.dispose()
    asyncio.run(main())


# -- outcomes ----------------------------------------------------------------

def test_verdict_event_records_outcome(tmp_path):
    async def main():
        root, _ = await harness(tmp_path, packs=())
        lex = root.require("lex")
        polis = root.require("polis")
        put_active(lex, "acme/discount", "x * 0.1", 0)
        a = make_agent("w")
        lease = await on_task(root, a, "t1")
        await call(root, "lex_eval", {"key": "acme/discount", "input": {"x": 1}}, a)
        await polis.submit(a.identity, lease, {"ok": True})
        await polis.verify({"lex.test": lambda payload, result: (True, "")})
        await lex.drain()
        s = lex.store.scores("acme/discount", 1)
        assert s["uses"] == 1 and s["passed"] == 1 and s["failed"] == 0

        b = make_agent("w2")
        lease = await on_task(root, b, "t2")
        await call(root, "lex_get", {"key": "acme/discount"}, b)
        await polis.submit(b.identity, lease, {"ok": False})
        await polis.verify({"lex.test": lambda payload, result: (False, "wrong")})
        await lex.drain()
        assert lex.store.scores("acme/discount", 1)["failed"] == 1
        # other board events are ignored
        root.emit("board/event", {"op": "claim", "task_id": "t9"})
        root.emit("board/event", "not a dict")
        await lex.drain()
        await root.dispose()
    asyncio.run(main())


# -- system prompt -----------------------------------------------------------

def test_prompt_section_lists_relevant_definitions_governed_first(tmp_path):
    async def main():
        root, _ = await harness(tmp_path, prompt_k=3)
        lex = root.require("lex")
        sp = root.require("system_prompt")
        # a learned definition that matches the query well must come after governed ones
        lex.store.put(Definition(key="gst/itc_now_shortcut", kind="function", title="ITC now shortcut",
                                 spec={"params": ["x"], "expr": "x"}, body="input tax credit claimable now",
                                 status="active", tier="learned"), 0, "agent_x")
        a = make_agent("w", "Reconcile GSTR-2B and compute the input tax credit claimable now for 27AB")
        text = await sp.assemble(a)
        assert "Lex: shared business definitions" in text
        sec = text[text.index("Lex: shared business definitions"):]
        items = [ln for ln in sec.splitlines() if ln.startswith("- ") and "use lex_get for the full rule" in ln]
        assert len(items) == 3
        assert any(ln.startswith("- gst/itc_now@1 (governed): ITC claimable now — ") for ln in items)
        assert all("(governed" in ln for ln in items)  # the learned one is pushed out by governed hits
        assert "itc_now_shortcut" not in sec
        wide = lexp.render_prompt(lex, "input tax credit claimable now", lexp.Config(prompt_k=30))
        lines = [ln for ln in wide.splitlines() if ln.startswith("- ") and "@" in ln.split()[1]]
        tiers = [("(learned" in ln) for ln in lines]
        assert any(tiers) and tiers == sorted(tiers)  # learned after every governed one
        assert "instead of inventing your own" in sec and "lex_propose" in sec
        keys = await sp.sections(a)
        assert [s["order"] for s in keys if s["key"] == "lex"] == [62]
        # stable across steps, even after the store changes
        put_active(lex, "gst/brand_new_itc_rule", "x", 0)
        assert await sp.assemble(a) == text
        # no task text, or nothing relevant: no section
        assert "Lex:" not in await sp.assemble(make_agent("idle"))
        assert "Lex:" not in await sp.assemble(make_agent("x", "zzqqxx wwvv"))
        await root.dispose()
    asyncio.run(main())


def test_settings_fallbacks(tmp_path):
    class Settings:
        def __init__(self, d):
            self.d = d

        def get(self, key, default=None):
            return self.d.get(key, default)

        def section(self, name):
            return {}

    async def main():
        root = await make_ctx(tools=SimpleTools(),
                              settings=Settings({"lex.stewards": ["human:ana"], "lex.prompt_k": 4,
                                                 "lex.db": str(tmp_path / "other.db")}))
        root.workspace = str(tmp_path)  # type: ignore[attr-defined]
        pctx = await root.plugin(lexp.Plugin, None, name="lex")
        lex = root.require("lex")
        assert lex.stewards == ["human:ana"] and pctx.instance.config.prompt_k == 4
        assert lex.db.path == str(tmp_path / "other.db")
        assert {"lex_search", "lex_get", "lex_eval", "lex_propose", "lex_feedback",
                "lex_lineage"} <= set(root.require("tools").tools)
        await pctx.dispose()
        assert not root.has("lex") and "lex_get" not in root.require("tools").tools
        await root.dispose()
    asyncio.run(main())


def test_prompt_section_cache_shares_searches_and_follows_the_store(tmp_path):
    """Agents whose tasks differ only in words Lex does not know share one
    search; a task with no Lex word costs no search; a write that can change
    a result (a new definition, a state change, feedback, a verdict on a task
    that used a definition) moves the store's generation and the cache with it."""
    async def main():
        root, _ = await harness(tmp_path, prompt_k=3)
        lex = root.require("lex")
        cfg = lexp.Config(prompt_k=3)
        section = lexp.make_prompt_section(lambda: lex, cfg)
        texts = [f"Compute the input tax credit claimable now for invoice INV-{i:04d}" for i in range(40)]
        outs = await asyncio.gather(*(section(make_agent(f"a{i}", t)) for i, t in enumerate(texts)))
        assert all(o and o == lexp.render_prompt(lex, t, cfg) for o, t in zip(outs, texts))
        from polis.lex.search import tokenize
        vocab = lex.store.vocabulary()
        distinct = {frozenset(t for t in tokenize(x) if t in vocab) for x in texts}
        assert 1 <= len(distinct) <= 3                                # ids are (almost) never Lex words
        assert section.cache.searches == len(distinct) and section.cache.reused == 40 - len(distinct)
        n = section.cache.searches
        assert await section(make_agent("z", "zzqqxx wwvv")) == ""
        assert section.cache.searches == n
        g0 = lex.store.generation()
        put_active(lex, "gst/itc_claimable_now_v2", "x", 0)          # matches the same words
        assert lex.store.generation() > g0
        fresh = await section(make_agent("b", texts[0]))
        assert fresh == lexp.render_prompt(lex, texts[0], cfg) and section.cache.searches == n + 1
        g1 = lex.store.generation()
        lex.store.record_outcome("t-unused", True)                    # used nothing: no result can change
        assert lex.store.generation() == g1
        lex.store.record_use("t-used", "a1", "gst/itc_now", 1)
        assert lex.store.generation() == g1                          # no verdict yet: scores unchanged
        lex.store.record_outcome("t-used", False)
        g2 = lex.store.generation()
        assert g2 > g1
        lex.store.record_feedback("gst/itc_now", 1, "a1", useful=True)
        assert lex.store.generation() > g2
        await root.dispose()
    asyncio.run(main())
