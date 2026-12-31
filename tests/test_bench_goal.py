"""The goal benchmark's shared pieces (bench/goal): world, parser, budget, and one plain run."""

import asyncio

import pytest

from bench.goal.world import (FieldReports, GONE, answer, fit_head, fit_tail, make_world, read_values, score,
                              tokens, writer_step)


def test_world_is_seeded_and_shaped():
    a, b = make_world(200, seed=7, crash_frac=0.1), make_world(200, seed=7, crash_frac=0.1)
    assert [t.id for t in a.tasks] == [t.id for t in b.tasks] and a.doomed == b.doomed
    roles = [t.role for t in a.tasks]
    assert len(a.tasks) == 200 and roles.count("correct") == 20 and roles.count("sloppy") == 10
    assert all(len(q.facts) == 8 for q in a.questions)
    for t in a.tasks:
        if t.role == "sloppy":       # a wrong claim always comes from another team
            assert t.team != a.facts[t.fact].team
    assert not any(a.task(t).role == "sloppy" for t in a.doomed)


def test_reports_are_read_once():
    w = make_world(50)
    r = FieldReports(w)
    t = w.tasks[0].id
    assert '"line"' in r.observe(t) and r.observe(t) == GONE


def test_writer_policy():
    w = make_world(50)
    t = w.tasks[0]
    prompt = w.worker_prompt(t)
    assert writer_step([prompt], [], False) == ("observe", t.id)
    obs = FieldReports(w).observe(t.id)
    kind, rep = writer_step([prompt], [obs], False)
    assert kind == "share" and rep["line"] == w.report(t)["line"]
    assert writer_step([prompt], [obs], True)[0] == "final"
    assert writer_step([prompt], [GONE], False)[0] == "final"


def test_parser_prefers_trust_then_last_and_skips_rejected():
    w = make_world(50)
    f = next(x for x in w.facts if x.stale)
    i = f.idx
    ctx = f"{f.line(f.stale)}\n{f.line(f.fresh)}"
    assert answer(ctx, w.facts, [i])[f.key] == f.fresh                     # the later line
    ctx = f"[a | trust 0.90] {f.line(f.stale)}\n[b | trust 0.40] {f.line(f.fresh)}"
    assert answer(ctx, w.facts, [i])[f.key] == f.stale                     # the more trusted line
    ctx = f"{f.line(f.fresh)}\nREJECTED by the checker: {f.line(f.stale)}"
    assert [c[0] for c in read_values(ctx, w.facts, [i])[i]] == [f.fresh]
    assert answer("nothing here", w.facts, [i])[f.key] is None


def test_score_counts_stale_and_complete():
    w = make_world(50)
    q = w.questions[0]
    ctx = "\n".join(w.facts[i].line(w.facts[i].fresh) for i in q.facts)
    c = score(ctx, answer(ctx, w.facts, q.facts), q, w.facts)
    assert c["fresh"] == c["correct"] == 8 and c["questions_complete"] == 1 and c["stale"] == 0


def test_budget_fitting():
    lines = [f"line {i} " + "x" * 36 for i in range(100)]        # ~11 tokens each
    head, tail = fit_head(lines, 100), fit_tail(lines, 100)
    assert head[0] == lines[0] and tail[-1] == lines[-1]
    assert sum(tokens(x) + 1 for x in head) <= 100 and sum(tokens(x) + 1 for x in tail) <= 100


def test_plain_end_to_end_small():
    from bench.goal import worker
    r = asyncio.run(worker.run("plain", 50, 0.1, 7, 0.0, None))
    assert r["accuracy"] is not None and r["killed"] == r["doomed"] == 5
    assert r["facts_lost"] == 5                   # plain asyncio keeps nothing of a dead run
    assert r["tasks_unshared"] == 5 and r["over_budget"] == 0


def test_a_world_that_is_too_small_says_so():
    with pytest.raises(ValueError, match="too few"):
        make_world(10, 9)
