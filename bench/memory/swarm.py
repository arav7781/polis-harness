"""Multi-agent context at scale: sweeps of polis.engram_swarm.

Every point is one run of :func:`polis.engram_swarm.run_experiment` in its own
process (``python -m bench.memory.swarm_child``), so wall time and peak RSS
are per run, with the seed recorded. Peak RSS is the child's own
``VmHWM`` from ``/proc/self/status``; ``ru_maxrss`` (what engram_swarm
reports as ``max_rss_mb``) is inherited from the parent across fork and exec
on Linux, so it showed the driver's footprint for every point. The
experiment itself (real harness agents on the Polis board, scripted
policies, the conditions and the metrics) is documented in
docs/ENGRAM_BENCH.md and polis/engram_swarm.py; this module only drives it
and keeps the raw reports.

Sweeps:

* agents N = 100, 500, 1,000, 2,000, 5,000 at a 1,500-token budget;
* budget = 500, 1,000, 1,500, 3,000 tokens at N = 2,000;
* a second seed for N <= 1,000, to show run-to-run spread.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Optional

from .common import REPO, load, log, read_json, stamp, write_json

CHARTED = ("engram", "flat", "flat_search", "none")
LABELS = {"engram": "Engram", "engram_no_push": "Engram, no push", "engram_chain": "Engram, own chain only",
          "engram_no_trust": "Engram, no trust filter", "flat": "Flat notes (newest)",
          "flat_search": "Flat notes + BM25", "none": "No memory"}


def one(agents: int, budget: int = 1500, seed: int = 7, timeout: float = 1800.0) -> dict:
    cmd = [sys.executable, "-m", "bench.memory.swarm_child", "--agents", str(agents), "--budget", str(budget),
           "--seed", str(seed)]
    load0 = load()
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    out = p.stdout
    i = out.find("{")
    if i < 0:
        raise RuntimeError(f"engram_swarm gave no JSON (exit {p.returncode}): {p.stderr[-2000:]}")
    rep = json.loads(out[i:])
    rep["_process"] = {"cmd": cmd[1:], "exit": p.returncode, "wall_s": round(wall, 2), "loadavg_before": load0,
                       "loadavg_after": load()}
    return rep


def _points(quick: bool) -> list[tuple[str, int, int, int]]:
    if quick:
        return [("agents", 100, 1500, 7), ("agents", 500, 1500, 7), ("budget", 500, 500, 7),
                ("budget", 500, 3000, 7)]
    pts = [("agents", n, 1500, 7) for n in (100, 500, 1000, 2000, 5000)]
    pts += [("budget", 2000, b, 7) for b in (500, 1000, 3000)]          # 1,500 is the agents sweep's point
    pts += [("seed2", n, 1500, 11) for n in (100, 500, 1000)]
    return pts


def run(quick: bool = False, out_name: str = "swarm.json", resume: bool = True) -> dict:
    prev = read_json(out_name) if resume else None
    runs: dict = (prev or {}).get("runs", {}) if prev and prev.get("quick") == quick else {}
    for sweep, n, b, seed in _points(quick):
        key = f"n{n}_b{b}_s{seed}"
        if key in runs:
            log(f"swarm: {key} already measured, kept")
            continue
        log(f"swarm: running {key} ({sweep})")
        rep = one(n, b, seed)
        runs[key] = rep
        c = rep["conditions"]
        log(f"swarm: {key} done in {rep['_process']['wall_s']}s; coverage " +
            ", ".join(f"{k}={v['coverage']}" for k, v in c.items()))
        write_json(out_name, {"quick": quick, "runs": runs, **stamp()})
    report = {"quick": quick, "runs": runs, "summary": summarise(runs), **stamp()}
    write_json(out_name, report)
    return report


def summarise(runs: dict) -> dict:
    def row(rep: dict) -> dict:
        return {"agents": rep["agents"], "budget": rep["budget"], "seed": rep["seed"],
                "questions": rep["questions"], "k": rep["k"], "teams": rep["teams"],
                "conditions": {c: {m: v.get(m) for m in ("coverage", "stale_rate", "wrong_rate", "accuracy",
                                                           "context_tokens_avg", "needed", "stale_n", "wrong_n")}
                               for c, v in rep["conditions"].items()},
                "wall_s": rep["seconds"]["total"], "process_wall_s": rep["_process"]["wall_s"],
                "agents_run": rep["agents_run"], "records_per_s": rep["records_per_s"],
                "recall_latency_ms": rep["recall_latency_ms"], "cas_exact": rep["cas"]["exact"],
                "board": rep["board"], "peak_rss_mb": rep.get("peak_rss_mb"),
                "rss_after_imports_mb": rep.get("rss_after_imports_mb"),
                "ru_maxrss_mb_inherited": rep.get("max_rss_mb"),
                "records_written": rep.get("records_written"),
                "loadavg_after": rep["_process"].get("loadavg_after")}
    rows = [row(r) for r in runs.values()]
    by_agents = sorted((r for r in rows if r["budget"] == 1500 and r["seed"] == 7), key=lambda r: r["agents"])
    by_budget = sorted((r for r in rows if r["seed"] == 7 and r["agents"] == max((x["agents"] for x in rows
                        if x["budget"] != 1500), default=0)), key=lambda r: r["budget"])
    seeds = sorted((r for r in rows if r["seed"] != 7), key=lambda r: r["agents"])
    return {"by_agents": by_agents, "by_budget": by_budget, "other_seeds": seeds}


if __name__ == "__main__":
    q = "--quick" in sys.argv
    run(quick=q, out_name="swarm_quick.json" if q else "swarm.json")
