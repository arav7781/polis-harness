"""Run every harness benchmark, then draw the charts and write the report.

    /home/claude/benchenv/bin/python -m bench.harnesses.run_all --quick   # a few minutes
    /home/claude/benchenv/bin/python -m bench.harnesses.run_all --full    # about 30-40 minutes

Results: bench/results/harnesses/*.json. Charts: docs/bench/*.png.
Report: docs/bench/HARNESSES.md. Use ``--only scale fanout`` to run a subset
of benchmarks and ``--frameworks polis`` to re-run some frameworks only (the
other frameworks' rows are kept from the existing results files).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import bench_contention, bench_crash, bench_fanout, bench_overhead, bench_scale, bench_zombie
from .common import machine_info, package_versions
from .proc import RESULTS, log, save

BENCHES = {"overhead": bench_overhead, "scale": bench_scale, "fanout": bench_fanout,
           "contention": bench_contention, "crash": bench_crash, "zombie": bench_zombie}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="*", choices=sorted(BENCHES))
    ap.add_argument("--frameworks", nargs="*", help="re-run only these (e.g. polis); keep the others' results")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    info = {"machine": machine_info(), "packages": package_versions(),
            "mode": "quick" if a.quick else "full", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "loadavg_at_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "frameworks": a.frameworks or "all"}
    if a.frameworks:
        # a partial re-run: keep the record of the full run, add this one
        try:
            with open(RESULTS / "machine.json") as f:
                prev = json.load(f)
        except (OSError, ValueError):
            prev = {}
        info = {**prev, "partial_reruns": (prev.get("partial_reruns") or []) + [info]}
    save("machine", info)
    timings = {}
    for name in a.only or list(BENCHES):
        log(f"=== {name} ===")
        t = time.time()
        BENCHES[name].run(a.quick, frameworks=a.frameworks)
        timings[name] = time.time() - t
        log(f"=== {name} done in {timings[name]:.0f}s ===")
    if not a.no_report:
        from . import plots, report
        plots.main()
        report.main()
    if hasattr(os, "getloadavg"):
        try:
            with open(RESULTS / "machine.json") as f:
                m = json.load(f)
            key = "partial_reruns" if a.frameworks else None
            target = m["partial_reruns"][-1] if key else m
            target["loadavg_at_end"] = list(os.getloadavg())
            target["seconds"] = round(time.time() - t0)
            save("machine", m)
        except (OSError, ValueError, KeyError, IndexError):
            pass
    log(f"all done in {time.time() - t0:.0f}s: {timings}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
