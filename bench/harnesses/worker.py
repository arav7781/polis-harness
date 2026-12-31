"""One measurement in a fresh process, printed as one JSON line.

    python -m bench.harnesses.worker <framework> <bench> [options]

Every measurement runs in its own process so that peak memory, imports and
caches of one framework or one size never leak into another. The runner
(``run_all``) starts these with a timeout and a memory watchdog.

Benches:
  overhead   --runs R           sequential agent runs at 0 ms latency, with 1
                                and with 10 tool calls; seconds per run
  scale      --n N              N agents at once (asyncio.gather), each 2
                                model calls + 1 tool call, at --latency
  fanout     --k K              one parent spawns K sub-agents and merges
  contention --n N --mode M     N agents update one shared value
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
import time
import traceback
import warnings

from .common import (NET_ATTEMPTS, Timer, current_rss_mb, expected_output, install_net_guard, peak_rss_mb,
                     summary)

FRAMEWORKS = {
    "polis": ("fw_polis", {}),
    "polis-core": ("fw_polis", {"profile": "core"}),
    "langgraph": ("fw_langgraph", {}),
    "autogen": ("fw_autogen", {}),
    "crewai": ("fw_crewai", {}),
    "agents": ("fw_agents", {}),
    "plain": ("fw_plain", {}),
    "polis-http": ("fw_polis_http", {}),
    "opencode": ("fw_opencode", {}),
    "dsh": ("fw_dsh", {}),
}


def make_adapter(fw: str):
    mod, kw = FRAMEWORKS[fw]
    m = importlib.import_module(f"bench.harnesses.{mod}")
    return m.Adapter(**kw) if kw else m.Adapter()


async def bench_overhead(a, runs: int) -> dict:
    await a.start(0.0)
    for i in range(10):                                   # warm-up: imports, caches, first-call costs
        await a.run_agent(f"W{i}")
    out = {}
    for n_tools, r in ((1, runs), (10, max(20, runs // 3))):
        times, bad = [], 0
        for i in range(r):
            t = f"O{n_tools}_{i}"
            t0 = time.perf_counter()
            res = await a.run_agent(t, n_tools)
            times.append(time.perf_counter() - t0)
            bad += res != expected_output(t, n_tools)
        out[f"tools_{n_tools}"] = {"seconds": times, "summary": summary(times), "wrong": bad}
    await a.stop()
    return out


async def bench_scale(a, n: int, latency: float) -> dict:
    await a.start(latency)
    await a.run_agent("warmup")
    gc.collect()
    rss0 = a.current_rss_mb() if hasattr(a, "current_rss_mb") else current_rss_mb()
    failures, wrong = 0, 0
    errors: list[str] = []

    async def one(i: int):
        nonlocal failures, wrong
        t = f"S{i}"
        try:
            res = await a.run_agent(t)
            wrong += res != expected_output(t)
        except Exception as e:  # a failed agent run counts, it does not stop the others
            failures += 1
            if len(errors) < 3:
                errors.append(f"{type(e).__name__}: {str(e)[:200]}")

    with Timer() as tm:
        await asyncio.gather(*(one(i) for i in range(n)))
    peak = a.peak_rss_mb() if hasattr(a, "peak_rss_mb") else peak_rss_mb()
    await a.stop()
    return {"n": n, "latency": latency, "wall_s": tm.seconds, "runs_per_s": n / tm.seconds,
            "failures": failures, "wrong": wrong, "errors": errors, "rss_before_mb": rss0, "peak_rss_mb": peak,
            "rss_per_agent_kb": (peak - rss0) * 1024 / n}


async def bench_fanout(a, k: int, latency: float) -> dict:
    await a.start(latency)
    await a.run_agent("warmup")
    if hasattr(a, "prepare_fanout"):                      # untimed set-up a framework needs for this shape
        await a.prepare_fanout()
    with Timer() as tm:
        outs = await a.fanout(k)
    want = {expected_output(f"P-c{j}") for j in range(k)}
    got = list(outs)
    peak = a.peak_rss_mb() if hasattr(a, "peak_rss_mb") else peak_rss_mb()
    await a.stop()
    return {"k": k, "latency": latency, "wall_s": tm.seconds, "children_returned": len(got),
            "correct": sorted(got) == sorted(want), "missing": len(want - set(got)),
            "extra_or_wrong": len([g for g in got if g not in want]), "peak_rss_mb": peak}


async def bench_contention(a, n: int, mode: str, latency: float) -> dict:
    await a.start(latency)
    with Timer() as tm:
        r = await a.contention(n, mode)
    await a.stop()
    items = r.get("items") or []
    counter = r.get("counter")
    return {"n": n, "mode": mode, "latency": latency, "wall_s": tm.seconds, "counter": counter,
            "items_len": len(items), "items_unique": len(set(items)),
            "lost_counter": None if counter is None else n - counter,
            "lost_items": None if counter is None else n - len(set(items)),
            "rejected": r.get("rejected"), "error": r.get("error"), "primitive": r.get("primitive")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("framework", choices=sorted(FRAMEWORKS))
    ap.add_argument("bench", choices=["overhead", "scale", "fanout", "contention"])
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--mode", default="naive")
    ap.add_argument("--latency", type=float, default=0.05)
    a = ap.parse_args(argv)
    install_net_guard()
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)                    # CrewAI logs a token-count notice per call
    sys.setrecursionlimit(10_000)
    adapter = make_adapter(a.framework)
    t0 = time.time()
    try:
        if a.bench == "overhead":
            res = asyncio.run(bench_overhead(adapter, a.runs))
        elif a.bench == "scale":
            res = asyncio.run(bench_scale(adapter, a.n, a.latency))
        elif a.bench == "fanout":
            res = asyncio.run(bench_fanout(adapter, a.k, a.latency))
        else:
            res = asyncio.run(bench_contention(adapter, a.n, a.mode, a.latency))
        ok = True
    except Exception as e:
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
        ok = False
    if hasattr(adapter, "extra"):
        try:
            res.update(adapter.extra())
        except Exception as e:  # noqa: BLE001
            res["extra_error"] = f"{type(e).__name__}: {e}"
    res.update({"framework": adapter.name, "fw": a.framework, "bench": a.bench, "ok": ok,
                "net_attempts": list(NET_ATTEMPTS), "elapsed_s": time.time() - t0, "pid": os.getpid()})
    sys.stdout.flush()
    print("RESULT " + json.dumps(res, default=str), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
