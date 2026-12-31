"""One measurement of the goal benchmark in a fresh process, printed as one JSON line.

    python -m bench.goal.worker <framework> --n N [--crash 0.1] [--seed 7] [--latency 0.01]
    python -m bench.goal.worker <framework> --n N --model ollama/qwen2.5:1.5b   # a real local model (bench/goal/llm_policy.py)

Phases: (1) clue and sloppy writer tasks, (2) corrections; after each task the
checker's verdict; a killed task (crash variant) is finished by a successor
through the framework's recovery path; then the framework's between-phase
step (Polis: consolidation); (3) the question agents. See docs/bench/GOAL.md.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib
import json
import logging
import os
import sys
import tempfile
import time
import traceback
import warnings
from collections import Counter

from bench.harnesses.common import NET_ATTEMPTS, install_net_guard, peak_rss_mb

from .setups import split
from .world import BUDGET, Killed, make_world, score, tokens

FRAMEWORKS = {"polis": "fw_polis", "polis-noresults": "fw_polis:NoResultsAdapter",
              "polis-nodigests": "fw_polis:NoDigestsAdapter", "langgraph": "fw_langgraph", "autogen": "fw_autogen", "crewai": "fw_crewai",
              "agents": "fw_agents", "plain": "fw_plain", "polis-http": "fw_polis:HttpAdapter",
              "opencode": "fw_opencode", "dsh": "fw_dsh",
              "search": "fw_plain:SearchAdapter"}
CONCURRENCY = 64


async def run(fw: str, n: int, crash: float, seed: int, latency: float, questions, model: str = "",
              base_url: str = "", model_concurrency: int = 8, agents: int = CONCURRENCY) -> dict:
    world = make_world(n, seed, questions=questions, crash_frac=crash)
    base, setup = split(fw)
    modname, _, cls = FRAMEWORKS[base].partition(":")
    a = getattr(importlib.import_module(f"bench.goal.{modname}"), cls or "Adapter")()
    a.setup = setup
    workdir = tempfile.mkdtemp(prefix=f"goal-{fw}-")
    await a.start(world, 0.0 if model else latency, workdir)
    client = None
    if model:                       # a real model on a local server instead of the scripted policy
        from bench.official.llm import local_client

        from .llm_policy import ModelPolicy
        client = local_client(model, base_url=base_url, temperature=0.0, max_tokens=256,
                              concurrency=model_concurrency)
        a.model_policy = ModelPolicy(client, world)
    sem = asyncio.Semaphore(agents)
    errors: list = []
    stats: Counter = Counter()

    async def writer(t) -> None:
        async with sem:
            try:
                try:
                    await a.run_worker(t)
                except (Killed, Exception) as e:
                    # a framework may wrap the kill in its own error (LangChain's model
                    # layer catches BaseException and fails later with another error)
                    if t.id not in a.killed:
                        raise
                    stats["killed"] += 1
                    if not isinstance(e, Killed):
                        stats["kill_wrapped"] += 1
                    await a.recover(t)
                    stats["recovered_runs"] += 1
                await a.verdict(t, t.passes)
            except Exception as e:  # noqa: BLE001 - one failed task must not stop the others
                stats["task_errors"] += 1
                if len(errors) < 5:
                    errors.append(f"{t.id}: {type(e).__name__}: {str(e)[:300]}")

    seconds = {}
    t0 = time.perf_counter()
    for ph in (1, 2):
        tp = time.perf_counter()
        await asyncio.gather(*(writer(t) for t in world.phase(ph)))
        seconds[f"phase{ph}"] = round(time.perf_counter() - tp, 3)
    tp = time.perf_counter()
    await a.settle()
    seconds["settle"] = round(time.perf_counter() - tp, 3)

    results: dict = {}

    async def ask(q) -> None:
        async with sem:
            try:
                results[q.id] = await a.ask(q)
            except Exception as e:  # noqa: BLE001
                stats["question_errors"] += 1
                if len(errors) < 10:
                    errors.append(f"{q.id}: {type(e).__name__}: {str(e)[:300]}")

    tp = time.perf_counter()
    gc.collect()
    await asyncio.gather(*(ask(q) for q in world.questions))
    seconds["questions"] = round(time.perf_counter() - tp, 3)
    seconds["total"] = round(time.perf_counter() - t0, 3)

    tot: Counter = Counter()
    mem_tok, ctx_tok, over = [], [], 0
    for q in world.questions:
        seen = a.seen.get(q.id)
        r = results.get(q.id)
        if seen is None or r is None:                  # a question that never got an answer counts as failed
            tot["questions"] += 1
            tot["needed"] += len(q.facts)
            tot["unanswered"] += 1
            continue
        tot += score(seen["input"], seen["answer"], q, world.facts)
        mem_tok.append(r["memory_tokens"])
        over += r["memory_tokens"] > BUDGET
        ctx_tok.append(tokens(seen["input"]) - tokens(world.question_prompt(q)))

    def rate(a_, b_):
        return round(a_ / b_, 4) if b_ else None

    killed = sorted(a.killed)
    lost = [t for t in killed if not a.shares.get(t)]
    lost_by_role = Counter(world.task(t).role for t in lost)
    unshared = [t.id for t in world.tasks if not a.shares.get(t.id)]
    res = {
        "n": n, "seed": seed, "crash": crash, "latency": None if model else latency, "budget": BUDGET, "k": len(world.questions[0].facts),
        "teams": len(world.teams), "questions": len(world.questions), "writers": len(world.tasks),
        "facts": len(world.facts), "corrected": sum(f.stale is not None for f in world.facts),
        "disputed": sum(f.wrong is not None for f in world.facts),
        "clean": rate(tot["clean"], tot["needed"]), "coverage": rate(tot["fresh"], tot["needed"]), "stale_rate": rate(tot["stale"], tot["stale_n"]),
        "wrong_rate": rate(tot["wrong"], tot["wrong_n"]), "accuracy": rate(tot["correct"], tot["needed"]),
        "goal_completion": rate(tot["questions_complete"], tot["questions"]),
        "filed_right": rate(sum(world.report(t)["line"] in " ".join(map(str, a.shares.get(t.id) or [])) for t in world.tasks),
                            len(world.tasks)),
        "goal_complete": tot["questions_complete"] == len(world.questions),
        "counts": dict(tot),
        "memory_tokens_avg": round(sum(mem_tok) / len(mem_tok), 1) if mem_tok else None,
        "memory_tokens_max": max(mem_tok) if mem_tok else None, "over_budget": over,
        "context_tokens_avg": round(sum(ctx_tok) / len(ctx_tok), 1) if ctx_tok else None,
        "doomed": len(world.doomed), "killed": len(killed), "facts_lost": len(lost),
        "facts_lost_by_role": dict(lost_by_role),
        "reports_reread": sum(1 for v in a.reports.read.values() if v > 1),
        "tasks_unshared": len(unshared),
        "duplicate_shares": sum(1 for v in a.shares.values() if len(v) > 1),
        "model_calls": a.model_calls, "seconds": seconds, "stats": dict(stats), "errors": errors,
        "notes": a.notes(), "peak_rss_mb": round(peak_rss_mb(), 1), "agents_in_flight": agents,
    }
    if a.model_policy is not None:
        res["model"] = dict(a.model_policy.stats(), name=model, base_url=base_url or "default (127.0.0.1)",
                            concurrency=model_concurrency)
        res["model_answers_sample"] = dict(list(a.model_policy.answers.items())[:3])
        await client.aclose()
    await a.stop()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("framework", help=f"{', '.join(sorted(FRAMEWORKS))}; a setup after @")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--crash", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--latency", type=float, default=0.01)
    ap.add_argument("--questions", type=int, default=None)
    ap.add_argument("--model", default="", help="a real model on a local server, e.g. ollama/qwen2.5:1.5b "
                    "(default: the scripted policy)")
    ap.add_argument("--base-url", default="", help="the local server (default http://127.0.0.1:11434/v1 for ollama)")
    ap.add_argument("--model-concurrency", type=int, default=8, help="model requests in flight")
    ap.add_argument("--agents", type=int, default=CONCURRENCY, help="agents running at once")
    a = ap.parse_args(argv)
    if a.model and a.crash:
        ap.error("--crash is for the scripted policy only")
    install_net_guard()
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    sys.setrecursionlimit(10_000)
    t0 = time.time()
    try:
        res = asyncio.run(run(a.framework, a.n, a.crash, a.seed, a.latency, a.questions, a.model, a.base_url,
                              a.model_concurrency, a.agents))
        ok = True
    except Exception as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
        ok = False
    base, setup = split(a.framework)
    mod = importlib.import_module(f"bench.goal.{FRAMEWORKS[base].partition(':')[0]}")
    name = mod.NAME + {"polis-noresults": " (no result records)", "polis-nodigests": " (no digests)",
                       "polis-http": " (HTTP)"}.get(
        base, "")
    res.update({"framework": name, "fw": a.framework, "setup": setup, "ok": ok, "net_attempts": list(NET_ATTEMPTS),
                "elapsed_s": round(time.time() - t0, 2), "pid": os.getpid()})
    sys.stdout.flush()
    print("RESULT " + json.dumps(res, default=str), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
