"""Run every harness benchmark, then draw the charts and write the report.

    /home/claude/benchenv/bin/python -m bench.harnesses.run_all --quick   # a few minutes
    /home/claude/benchenv/bin/python -m bench.harnesses.run_all --full    # about 30-40 minutes

Results: bench/results/harnesses/*.json. Charts: docs/bench/*.png.
Report: docs/bench/HARNESSES.md. Use ``--only scale fanout`` to run a subset.
"""

from __future__ import annotations

import argparse
import sys
import time

from . import bench_contention, bench_crash, bench_fanout, bench_overhead, bench_scale, bench_zombie
from .common import machine_info, package_versions
from .proc import log, save

BENCHES = {"overhead": bench_overhead, "scale": bench_scale, "fanout": bench_fanout,
           "contention": bench_contention, "crash": bench_crash, "zombie": bench_zombie}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="*", choices=sorted(BENCHES))
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    save("machine", {"machine": machine_info(), "packages": package_versions(),
                     "mode": "quick" if a.quick else "full", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    timings = {}
    for name in a.only or list(BENCHES):
        log(f"=== {name} ===")
        t = time.time()
        BENCHES[name].run(a.quick)
        timings[name] = time.time() - t
        log(f"=== {name} done in {timings[name]:.0f}s ===")
    if not a.no_report:
        from . import plots, report
        plots.main()
        report.main()
    log(f"all done in {time.time() - t0:.0f}s: {timings}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
