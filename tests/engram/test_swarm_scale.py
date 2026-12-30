"""Context richness at scale: 1,000 real harness agents share one Engram.

Runs :func:`polis.engram_swarm.run_experiment` with 1,000 clue agents (four
teams, each an orchestrator run on the Polis board) and 50 question agents
per condition. Bigger runs (2,000 and 5,000 agents) are a script, not a test:
``python -m polis.engram_swarm --agents 2000`` (see docs/ENGRAM_BENCH.md).
"""

from __future__ import annotations

import asyncio
import time

import pytest

from polis.engram_swarm import extract_values, make_world, question_text, run_experiment


def test_world_is_deterministic_and_well_formed():
    a = make_world(400, 20, 8, 2, seed=3, correct_frac=0.05, sloppy_frac=0.02, counter_agents=20)
    b = make_world(400, 20, 8, 2, seed=3, correct_frac=0.05, sloppy_frac=0.02, counter_agents=20)
    assert [(f.key, f.fresh, f.stale, f.wrong) for f in a.facts] == [(f.key, f.fresh, f.stale, f.wrong) for f in b.facts]
    assert [w["id"] for w in a.writers] == [w["id"] for w in b.writers]
    assert len(a.writers) == 400 and a.counter_agents == 20
    for q in a.questions:
        assert len(q["facts"]) == 8
        assert sum(a.facts[i].team != q["team"] for i in q["facts"]) == 8     # all held by other teams
        assert any(a.facts[i].stale for i in q["facts"]) and any(a.facts[i].wrong for i in q["facts"])
    for w in a.writers:
        if w["role"] == "correct":
            assert w["team"] == a.facts[w["fact"]].team and w["deps"]
        if w["role"] == "sloppy":
            assert w["team"] != a.facts[w["fact"]].team
    f = a.facts[a.questions[0]["facts"][0]]
    text = question_text(a.questions[0], a.facts)
    assert f.sid in text and f.fresh not in text
    got = extract_values(f"[m_ab.. | run:r | semantic | {f.key} v1 | trust 0.91] {f.text(f.fresh)}",
                         [{"key": f.key, "sid": f.sid, "words": f.words}])
    assert got[f.key][0][:2] == (f.fresh, 0.91)


def test_thousand_agents_engram_keeps_needed_context_fresh_and_cas_exact(tmp_path):
    t0 = time.monotonic()
    r = asyncio.run(run_experiment(agents=1000, questions=50, k=8, budget=1500, seed=7,
                                   workspace=str(tmp_path)))
    took = time.monotonic() - t0
    c = r["conditions"]
    eng, flat, rag, none = c["engram"], c["flat"], c["flat_search"], c["none"]
    # every agent genuinely ran in the harness
    n_q = 50 * len(c)
    assert r["agents_run"] >= 1000 + n_q
    assert r["statuses"].get("completed", 0) >= 1000 + n_q
    assert r["board"]["done"] + r["board"]["failed"] == r["writers"]
    assert r["board"]["failed"] == r["disputed"]                       # exactly the wrong claims fail
    assert r["peak_in_flight"] >= 64
    # context richness: what the question agent sees, under the same 1,500-token budget
    assert eng["coverage"] >= 0.9
    assert eng["coverage"] >= flat["coverage"] + 0.5
    assert none["coverage"] == 0.0
    assert eng["stale_rate"] is not None and eng["stale_rate"] <= 0.05
    assert eng["wrong_rate"] is not None and eng["wrong_rate"] <= 0.1
    assert eng["accuracy"] >= 0.9
    # plain retrieval over the shared log finds the facts but cannot tell fresh from stale or right from wrong
    assert rag["stale_rate"] > eng["stale_rate"] and rag["wrong_rate"] > eng["wrong_rate"]
    assert eng["accuracy"] > rag["accuracy"]
    for m in c.values():
        assert m["context_tokens_avg"] <= 1500 + 40
    # ablations: the knowledge sits in other teams, so the agent's own chain (with its digests) is not
    # enough; without the trust filter the failed claims come back into the context
    assert c["engram_chain"]["coverage"] <= 0.2
    assert c["engram_no_trust"]["wrong_rate"] >= 0.5 > eng["wrong_rate"]
    # compare-and-set under contention: nothing lost, nothing doubled
    cas = r["cas"]
    assert cas["exact"] and cas["final"] == cas["increments"] == cas["versions"] == 50
    assert cas["conflicts"] > 0
    assert r["recall_latency_ms"]["p95"] > 0
    assert took < 180, f"took {took:.0f}s"


def test_max_rss_is_the_kernels_high_water_mark():
    import os
    from polis.engram_swarm import _max_rss_mb
    v = _max_rss_mb()
    assert v is not None and v > 0
    if os.path.exists("/proc/self/status"):
        with open("/proc/self/status") as f:
            hwm = next(int(ln.split()[1]) for ln in f if ln.startswith("VmHWM:"))
        assert abs(v - hwm / 1024) < 64                 # VmHWM (MB); only grows between the two reads
