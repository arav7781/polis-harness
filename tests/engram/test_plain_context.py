"""What reaches an agent's prompt from memory when it has no memory tools: the facts it asked for,
in plain lines, and nothing else; and versions handled by the harness, not by the model."""

from __future__ import annotations

from polis.engram.model import Record
from polis.engram.recall import plain_body, plain_line

from .test_plugin import agent, call, harness, run


def rec(content, key=None, confidence=0.9):
    return Record.build(scope="run:r1", kind="semantic", content=content, writer="a1", key=key,
                        hlc="001800000000000.000001.n0", confidence=confidence)


def test_plain_body_keeps_a_key_only_when_the_text_needs_it():
    assert plain_body(None, "x") == "x"
    assert plain_body("supplier/sup27/status", "sup27 status: cancelled") == "sup27 status: cancelled"
    assert plain_body("supplier/sup27/status", "cancelled") == "supplier/sup27/status: cancelled"
    assert plain_body("supplier/sup27/status", "supplier/sup27/status: cancelled") == \
        "supplier/sup27/status: cancelled"


def test_plain_line_has_no_citation_and_warns_only_about_doubtful_facts():
    line, _ = plain_line(rec("sup1 status: ACTIVE", "supplier/sup1/status"))
    assert line == "sup1 status: ACTIVE"
    line, _ = plain_line(rec("sup1 status: ACTIVE", "supplier/sup1/status", confidence=0.45))
    assert line == "sup1 status: ACTIVE (unconfirmed, trust 0.45)"


async def _filled(ctx):
    w = agent(ctx, "writer", task="t0", run_id="r1", team="ops")
    for i in range(12):
        ev = await call(ctx, w, "remember", content=f"sup{i} status: ACTIVE-{i}", key=f"supplier/sup{i}/status",
                        entities=[f"supplier:sup{i}"])
        assert not ev.is_error, ev.content


def _ctx(svc, a, query):
    a.meta["engram.query"] = query
    return svc.context(a)


def test_auto_style_is_plain_without_memory_tools_and_cited_with_them(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx = h.ctx
            await _filled(ctx)
            q = "What is the status of sup3?"
            reader = _ctx(ctx.engram, agent(ctx, "reader", task="t1", run_id="r1", team="ops", tools=[]), q)
            worker = _ctx(ctx.engram, agent(ctx, "worker", task="t2", run_id="r1", team="ops"), q)
            assert "sup3 status: ACTIVE-3" in reader and "trust" not in reader and "[" not in reader
            assert "sup3 status: ACTIVE-3" in worker and "trust" in worker
            # only what the question is about: the other suppliers matched "status" alone
            assert "ACTIVE-7" not in reader
            forced = agent(ctx, "reader2", task="t3", run_id="r1", team="ops", tools=[],
                           meta={"engram.style": "cited"})
            assert "trust" in _ctx(ctx.engram, forced, q)
    run(go())


def test_min_relevance_zero_keeps_weak_hits(tmp_path):
    async def go():
        async with harness(tmp_path, min_relevance=0.0) as h:
            await _filled(h.ctx)
            a = agent(h.ctx, "reader", task="t1", run_id="r1", team="ops", tools=[])
            assert "ACTIVE-7" in _ctx(h.ctx.engram, a, "What is the status of sup3?")
    run(go())


def test_a_repeated_write_replaces_exactly_the_version_it_was_shown(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx = h.ctx
            a, b, c = (agent(ctx, n, task=f"t-{n}", run_id="r1", team="ops") for n in "abc")
            key = "supplier/sup1/status"
            await call(ctx, a, "remember", content="ACTIVE", key=key)
            first = await call(ctx, b, "remember", content="CANCELLED", key=key)
            assert first.is_error and "ACTIVE" in first.content and "same write again" in first.content
            # somebody else writes in between: the repeat is a new conflict, nothing is lost unseen
            await call(ctx, c, "remember", content="SUSPENDED", key=key, expected_version=1)
            second = await call(ctx, b, "remember", content="CANCELLED", key=key)
            assert second.is_error and "SUSPENDED" in second.content
            third = await call(ctx, b, "remember", content="CANCELLED", key=key)
            assert not third.is_error and third.data["version"] == 3
            # a different value is a different decision: it is shown the conflict again
            other = await call(ctx, b, "remember", content="CLOSED", key=key)
            assert other.is_error
    run(go())


def test_prompt_sections_about_tools_only_reach_agents_that_have_them(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx = h.ctx
            svc = ctx.get("system_prompt")
            bare = await svc.assemble(agent(ctx, "reader", tools=[]))
            full = await svc.assemble(agent(ctx, "worker"))
            for text in ("Workspace:", "fan_out"):
                assert text in full and text not in bare, text
    run(go())


def test_a_weak_hit_stays_when_it_is_the_only_one_about_something_the_query_names(tmp_path):
    """A question naming several things is several lookups. The hit for one of them can score far below the
    others (its other words are common); with room in the budget it must not be left out."""
    from polis.engram.index import Hit

    async def go():
        async with harness(tmp_path) as h:
            await _filled(h.ctx)
            svc = h.ctx.engram
            by = {r.key: r for r in (svc.engine.head("run:r1", f"supplier/sup{i}/status") for i in range(12))}
            hit = lambda i, score: Hit(by[f"supplier/sup{i}/status"], score, {})  # noqa: E731
            hits = [hit(3, 4.5), hit(4, 4.1), hit(5, 0.40), hit(6, 0.39), hit(7, 0.38)]
            kept = svc._relevant(hits, "I need the status of sup3, sup4 and sup5")
            assert [x.record.key for x in kept] == [f"supplier/sup{i}/status" for i in (3, 4, 5)]
            assert svc.answered("I need the status of sup3, sup4 and sup5", kept)
            assert len(svc._relevant(hits, "I need the status of sup3")) == 2        # the rest stay out
    run(go())
