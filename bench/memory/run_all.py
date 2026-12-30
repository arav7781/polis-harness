"""Run every memory benchmark and draw the charts.

    python -m bench.memory.run_all --quick     # minutes: 2 LoCoMo conversations, small sweeps
    python -m bench.memory.run_all --full      # the numbers in docs/bench/MEMORY.md (~40 min)

A quick run writes ``*_quick.json`` and draws no charts, so it never
overwrites the full results or the charts in docs/bench/.

Options: ``--only locomo,swarm,micro`` runs a subset; ``--charts`` only
redraws the charts from bench/results/memory/*.json. Datasets are downloaded
to ``$POLIS_BENCHDATA`` (default ``~/benchdata``), outside the repository,
and checked against a recorded SHA-256. No model API is called.
"""

from __future__ import annotations

import argparse
import sys
import time

from . import charts, locomo, micro, swarm
from .common import log, stamp, write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.memory.run_all")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--only", default="locomo,swarm,micro")
    ap.add_argument("--charts", action="store_true", help="only redraw charts from existing results")
    ap.add_argument("--fresh", action="store_true", help="re-run swarm points that are already measured")
    a = ap.parse_args(argv)
    quick = not a.full
    if a.charts:
        print("\n".join(charts.draw_all()))
        return 0
    parts = {p.strip() for p in a.only.split(",") if p.strip()}
    times = {}
    t_all = time.perf_counter()
    sfx = "_quick" if quick else ""
    if "locomo" in parts:
        t = time.perf_counter()
        locomo.run(quick=quick, out_name=f"locomo{sfx}.json")
        times["locomo"] = round(time.perf_counter() - t, 1)
    if "micro" in parts:
        t = time.perf_counter()
        micro.run(quick=quick, out_name=f"micro{sfx}.json")
        times["micro"] = round(time.perf_counter() - t, 1)
    if "swarm" in parts:
        t = time.perf_counter()
        swarm.run(quick=quick, resume=not a.fresh, out_name=f"swarm{sfx}.json")
        times["swarm"] = round(time.perf_counter() - t, 1)
    times["total"] = round(time.perf_counter() - t_all, 1)
    write_json(f"run_all{sfx}.json", {"mode": "quick" if quick else "full", "parts": sorted(parts),
                                      "seconds": times, **stamp()})
    if quick:
        log(f"run_all: {times}; quick results in bench/results/memory/*_quick.json (no charts drawn)")
        return 0
    made = charts.draw_all()
    log(f"run_all: {times}; charts: {', '.join(made)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
