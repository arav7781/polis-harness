"""Re-measure an older Polis next to the current one, on this machine, for
the report's before/after table.

    git archive 056dd5e | tar -x -C /tmp/polis_old
    /home/claude/benchenv/bin/python -m bench.harnesses.rerun_baseline --tree /tmp/polis_old --commit 056dd5e

Runs each tree's *own* benchmark workers (its Polis, its adapter) for Polis
only, old and new interleaved measurement by measurement (old, new, old,
new, ...), so both see the same machine conditions: overhead, scale at
1,000 / 5,000 / 10,000 agents, fan-out at K = 100 / 1,000, and the crash job.
Each measurement is a fresh process with that tree as the working
directory, so that tree's code is what gets imported. Writes
``bench/results/harnesses/polis_before_rerun.json`` (keys ``old`` and
``new``, each in the shape of ``polis_before.json``). The main results files
are not touched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from .common import offline_env
from .proc import RESULTS, log


def _worker(tree: str, args: list[str], timeout: float = 900) -> dict:
    out = subprocess.run([sys.executable, "-m", "bench.harnesses.worker", *args], cwd=tree, env=offline_env(),
                         capture_output=True, text=True, timeout=timeout)
    line = next((l for l in reversed(out.stdout.splitlines()) if l.startswith("RESULT ")), None)
    if line is None:
        return {"ok": False, "error": out.stderr[-800:]}
    return json.loads(line[len("RESULT "):])


def _crash(tree: str, reps: int) -> list[dict]:
    code = ("import json, sys, tempfile\n"
            "from bench.harnesses import bench_crash as b\n"
            "root = tempfile.mkdtemp(prefix='polis-oldcrash-')\n"
            f"rows = [b.one('polis', root, 200, 4, 0.05, i) for i in range({reps})]\n"
            "print('RESULT ' + json.dumps(rows, default=str))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=tree, env=offline_env(), capture_output=True, text=True,
                         timeout=1800)
    line = next((l for l in reversed(out.stdout.splitlines()) if l.startswith("RESULT ")), None)
    return json.loads(line[len("RESULT "):]) if line else []


def _measure(tree: str, quick: bool, what: str, arg) -> dict:
    if what == "overhead":
        r = _worker(tree, [arg, "overhead", "--runs", "100" if quick else "300"])
        if not r.get("ok"):
            return {}
        m1, m10 = r["tools_1"]["summary"]["median"], r["tools_10"]["summary"]["median"]
        return {"run_ms": m1 * 1000, "step_ms": (m10 - m1) / 9 * 1000, "run10_ms": m10 * 1000}
    if what == "scale":
        r = _worker(tree, ["polis", "scale", "--n", str(arg), "--latency", "0.05"])
        return {"wall_s": r["wall_s"], "peak_rss_mb": r["peak_rss_mb"]} if r.get("ok") else {}
    r = _worker(tree, ["polis", "fanout", "--k", str(arg), "--latency", "0.05"])
    return {"wall_s": r["wall_s"], "correct": r["correct"]} if r.get("ok") else {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="an extracted older checkout of this repo")
    ap.add_argument("--new-tree", default=str(RESULTS.parents[2]), help="the current tree (default: this repo)")
    ap.add_argument("--commit", default="?")
    ap.add_argument("--quick", action="store_true", help="fewer sizes, one crash repetition")
    a = ap.parse_args(argv)
    trees = {"old": os.path.abspath(a.tree), "new": os.path.abspath(a.new_tree)}
    started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    out: dict = {"what": f"Polis at commit {a.commit} (old) and the current tree (new), measured interleaved "
                         "on this machine with each tree's own benchmark workers",
                 "commit": a.commit, "when": f"at {started}",
                 "loadavg_at_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None}
    res = {k: {"overhead": {}, "scale": {}, "fanout": {}, "crash": {}} for k in trees}
    plan = [("overhead", fw) for fw in ("polis", "polis-core")]
    plan += [("scale", n) for n in ([1000] if a.quick else [1000, 5000, 10000])]
    plan += [("fanout", k) for k in ([100] if a.quick else [100, 1000])]
    for what, arg in plan:
        for name, tree in trees.items():
            log(f"{name} tree: {what} {arg}")
            res[name][what][str(arg)] = _measure(tree, a.quick, what, arg)
    reps = 1 if a.quick else 3
    crash = {k: [] for k in trees}
    for _ in range(reps):
        for name, tree in trees.items():
            log(f"{name} tree: crash")
            crash[name].extend(_crash(tree, 1))
    for name, rows in crash.items():
        res[name]["crash"] = {"done_twice": [r["done_twice"] for r in rows],
                              "restart_to_finish_s": [r["restart_to_finish_s"] for r in rows],
                              "total_with_crash_s": [r["total_with_crash_s"] for r in rows]}
    out.update(res)
    out["loadavg_at_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "polis_before_rerun.json", "w") as f:
        json.dump(out, f, indent=1)
    log(f"wrote {RESULTS / 'polis_before_rerun.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
