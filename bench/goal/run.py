"""Run the goal benchmark: every framework, every size, with and without crashes.

    python -m bench.goal.run --quick --seeds <a>          # N = 50, 200
    python -m bench.goal.run --full --seeds <a,b,c>       # N = 50, 200, 1,000

For every size, crash variant and seed the harnesses run in a shuffled order. One fresh process per (framework, N, crash, seed), under a watchdog (10 min,
12 GB). A framework that hits a limit is not run at larger N for that
variant. Raw results: bench/results/goal/<mode>.json (one record per run,
including failures). Then the charts and tables: bench/goal/report.py.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import psutil

from bench.harnesses.common import machine_info, offline_env, package_versions
from bench.harnesses.proc import kill_group, tree_rss_mb

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "bench" / "results" / "goal"
ORDER = ["polis", "polis-noresults", "polis-nodigests", "polis-http", "langgraph", "autogen", "crewai", "agents",
         "plain", "opencode", "dsh", "search"]
TIME_LIMIT_S = 600
MEM_LIMIT_MB = 12 * 1024


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def source_fingerprint() -> dict:
    """Which Polis code ran: the git HEAD plus a hash of the working tree's polis/*.py
    (other work on Engram was in progress while this benchmark ran)."""
    import hashlib
    h = hashlib.sha256()
    for p in sorted((REPO / "polis").rglob("*.py")):
        h.update(str(p.relative_to(REPO)).encode())
        h.update(p.read_bytes())
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip()
    except OSError:
        head = None
    return {"git_head": head, "polis_py_sha256": h.hexdigest()[:16]}


def run_one(fw: str, n: int, crash: float, seed: int) -> dict:
    cmd = [sys.executable, "-m", "bench.goal.worker", fw, "--n", str(n), "--crash", str(crash), "--seed", str(seed)]
    t0 = time.time()
    # own process group: OpenCode's server and SDK driver are counted by the watchdog
    # and stopped with the worker
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=offline_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    ps = psutil.Process(proc.pid)
    peak, stopped = 0.0, None
    while proc.poll() is None:
        peak = max(peak, tree_rss_mb(ps))
        if peak > MEM_LIMIT_MB:
            stopped = f"memory over {MEM_LIMIT_MB // 1024} GB"
        elif time.time() - t0 > TIME_LIMIT_S:
            stopped = f"over {TIME_LIMIT_S // 60} min"
        if stopped:
            kill_group(proc.pid)
            break
        time.sleep(0.2)
    out, err = proc.communicate()
    kill_group(proc.pid)
    line = next((x for x in reversed(out.splitlines()) if x.startswith("RESULT ")), None)
    if line is None:
        res = {"ok": False, "fw": fw, "n": n, "crash": crash, "seed": seed, "stopped": stopped,
               "error": stopped or f"exit {proc.returncode}", "stderr_tail": err[-1500:]}
    else:
        res = json.loads(line[len("RESULT "):])
        if not res.get("ok"):
            res["stderr_tail"] = err[-1500:]
    for k, v in (("fw", fw), ("n", n), ("crash", crash), ("seed", seed)):
        res.setdefault(k, v)
    res.update({"watchdog_peak_rss_mb": round(peak, 1), "wall_with_startup_s": round(time.time() - t0, 2)})
    return res


def retry_failed(mode: str, no_report: bool) -> int:
    path = RESULTS / f"{mode}.json"
    doc = json.load(open(path))
    order = {fw: i for i, fw in enumerate(ORDER)}
    # a failed record from an older runner may lack n / crash / seed: recover them from the grid
    seen = {(r.get("fw"), r.get("n"), float(r.get("crash", -1)), r.get("seed")) for r in doc["runs"] if r.get("ok")}
    grid = [(fw, n, c, s) for fw in ORDER for c in doc["crash_fracs"] for s in doc["seeds"] for n in doc["sizes"]
            if any(r.get("fw") == fw for r in doc["runs"])]
    todo = [k for k in grid if (k[0], k[1], float(k[2]), k[3]) not in seen]
    doc.setdefault("replaced_failures", []).extend(r for r in doc["runs"] if not r.get("ok"))
    doc["runs"] = [r for r in doc["runs"] if r.get("ok")]
    for fw, n, crash, seed in sorted(todo, key=lambda k: (order[k[0]], k[2], k[3], k[1])):
        r = run_one(fw, n, crash, seed)
        r["retried"] = True
        doc["runs"].append(r)
        log(f"retried {fw} N={n} crash={crash} seed={seed}: ok={r.get('ok')} accuracy {r.get('accuracy')} "
            f"lost {r.get('facts_lost')} {r.get('error') or ''}")
        with open(path, "w") as f:
            json.dump(doc, f, indent=1, default=str)
    doc["retried_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, default=str)
    if not no_report:
        from . import report
        report.main([mode])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="*", choices=ORDER)
    ap.add_argument("--seeds", default="", help="comma list; not 7, 11, 13, 101 or 102 for a result to publish: "
                                                   "those were used or seen while Polis was being changed")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-run only the runs of the existing results file that did not finish (e.g. after a "
                         "transient error), keeping every other record; the failed records are kept under "
                         "'replaced_failures'")
    a = ap.parse_args(argv)
    if a.retry_failed:
        return retry_failed("quick" if a.quick else "full", a.no_report)
    if not a.seeds:
        ap.error("--seeds is needed: pick worlds nobody has looked at")
    mode = "quick" if a.quick else "full"
    sizes = [50, 200] if a.quick else [50, 200, 1000]
    seeds = [int(x) for x in a.seeds.split(",")]
    crashes = [0.0, 0.1]
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{mode}.json"
    doc = {"mode": mode, "polis_source": source_fingerprint(), "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "machine": machine_info(),
           "packages": package_versions(), "sizes": sizes, "seeds": seeds, "crash_fracs": crashes,
           "time_limit_s": TIME_LIMIT_S, "mem_limit_mb": MEM_LIMIT_MB, "runs": []}
    t_all = time.time()
    capped: set = set()                       # (fw, crash) that hit a limit: no larger N
    for n in sizes:
        for crash in crashes:
            for seed in seeds:
                order = list(a.only or ORDER)
                random.Random(f"{seed}/{n}/{crash}").shuffle(order)          # no harness always goes first
                for fw in order:
                    if (fw, crash) in capped:
                        continue
                    r = run_one(fw, n, crash, seed)
                    doc["runs"].append(r)
                    with open(out_path, "w") as f:
                        json.dump(doc, f, indent=1, default=str)
                    if r.get("ok"):
                        r.setdefault("fw", fw)
                        log(f"{fw:9} N={n:5} crash={crash} seed={seed}: accuracy {r['accuracy']} coverage "
                            f"{r['coverage']} stale {r['stale_rate']} wrong {r['wrong_rate']} goal "
                            f"{r['goal_completion']} lost {r['facts_lost']} ({r['wall_with_startup_s']}s)")
                    else:
                        log(f"{fw:9} N={n:5} crash={crash} seed={seed}: FAILED {r.get('error')}")
                        if r.get("stopped"):
                            capped.add((fw, crash))
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    doc["seconds"] = round(time.time() - t_all, 1)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1, default=str)
    log(f"wrote {out_path} ({doc['seconds']}s)")
    if not a.no_report:
        from . import report
        report.main([mode])
    return 0


if __name__ == "__main__":
    sys.exit(main())
