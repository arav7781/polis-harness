"""Run every harness benchmark, then draw the charts and write the report.

    python -m bench.harnesses.run_all --quick   # a few minutes
    python -m bench.harnesses.run_all --full    # hours: the timed benchmarks run three times, in mixed order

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


REPEATED = ("overhead", "scale", "fanout")      # timings: several passes; the others repeat inside the benchmark


def merge_passes(name: str, passes: list) -> dict:
    """One result per cell from several passes: the run with the median time, with every pass's time beside it."""
    def median(cells: list, time_of) -> dict:
        ok = sorted((c for c in cells if c.get("ok")), key=time_of)
        if not ok:
            return cells[0]
        best = dict(ok[(len(ok) - 1) // 2])
        best["passes"] = [time_of(c) if c.get("ok") else None for c in cells]
        return best
    out = dict(passes[0], passes=len(passes), results={})
    for fw in passes[0]["results"]:
        got = [p["results"].get(fw) for p in passes if p["results"].get(fw)]
        if name == "overhead":
            out["results"][fw] = median(got, lambda c: c["tools_1"]["summary"]["median"])
        else:
            key = "n" if name == "scale" else "k"
            sizes = list(dict.fromkeys(c[key] for rows in got for c in rows if key in c))
            out["results"][fw] = [median([c for rows in got for c in rows if c.get(key) == s], lambda c: c["wall_s"])
                                  for s in sizes]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="*", choices=sorted(BENCHES))
    ap.add_argument("--frameworks", nargs="*", help="re-run only these (e.g. polis); keep the others' results")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--passes", type=int, default=0, help="repeat the timed benchmarks this often (default: 3, quick 1), "
                                                          "the harnesses in another order each time")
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
        n = (a.passes or (1 if a.quick else 3)) if name in REPEATED and not a.frameworks else 1
        got = []
        for i in range(n):
            os.environ["BENCH_ORDER"] = f"{name}/{i}"
            BENCHES[name].run(a.quick, frameworks=a.frameworks)
            if n > 1:
                with open(RESULTS / f"{name}.json") as f:
                    got.append(json.load(f))
                save(f"passes/{name}_{i + 1}", got[-1])
        if n > 1:
            save(name, merge_passes(name, got))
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
