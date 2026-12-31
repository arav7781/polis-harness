"""The goal benchmark with a small language model on this machine as every agent's model.

    python -m bench.slm.run_goal --model ollama/qwen2.5:1.5b                    # the default plan
    python -m bench.slm.run_goal --model ollama/qwen2.5:1.5b --sizes 20 --only polis,plain

Plan (default): every framework at N = 50, then 200, then 1,000 writer agents, with 32 question
agents (256 fact answers) at every size. One fresh process per run (``bench.goal.worker --model
...``). Every agent's model is the same local server, reached through ``bench/slm/gateway.py`` (one
answer per identical request; one tool call per turn). A run is stopped at ``--run-minutes``; before
a run starts, its time is projected from the seconds per model call of the framework's previous run
and the run is skipped, with the reason recorded, when the projection passes the run limit or the
time left of ``--total-hours``. A framework that hit a limit is not run at a larger N.

Results: bench/results/slm/goal.json (every run, failures and skips included). Then
``python -m bench.slm.report``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import psutil

from bench.goal.world import make_world
from bench.harnesses.common import machine_info, offline_env, package_versions

from .common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    PLUMBING_NOTE,
    REPO,
    is_plumbing,
    require_server,
    results_dir,
)

FRAMEWORKS = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]
SIZES = [50, 200, 1000]
QUESTIONS = 32


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def expected_calls(n: int, questions: int) -> int:
    w = make_world(n, 7, questions=questions)
    return int(3.1 * len(w.tasks)) + len(w.questions)


def run_one(fw: str, n: int, a, limit_s: float) -> dict:
    cmd = [sys.executable, "-m", "bench.goal.worker", fw, "--n", str(n), "--seed", str(a.seed), "--model", a.model,
           "--base-url", a.base_url, "--model-concurrency", str(a.model_concurrency), "--agents", str(a.agents),
           "--questions", str(a.questions)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=offline_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    ps = psutil.Process(proc.pid)
    peak, stopped = 0.0, None
    while proc.poll() is None:
        try:
            peak = max(peak, ps.memory_info().rss / (1024 * 1024))
        except psutil.Error:
            pass
        if time.time() - t0 > limit_s:
            stopped = f"over the run limit ({limit_s / 60:.0f} min)"
            proc.kill()
            break
        time.sleep(0.5)
    out, err = proc.communicate()
    line = next((x for x in reversed(out.splitlines()) if x.startswith("RESULT ")), None)
    if line is None:
        res = {"ok": False, "fw": fw, "n": n, "stopped": stopped, "error": stopped or f"exit {proc.returncode}",
               "stderr_tail": err[-1500:]}
    else:
        res = json.loads(line[len("RESULT "):])
        if not res.get("ok"):
            res["stderr_tail"] = err[-1500:]
    res.setdefault("fw", fw)
    res.setdefault("n", n)
    res.update({"watchdog_peak_rss_mb": round(peak, 1), "wall_with_startup_s": round(time.time() - t0, 2)})
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--only", default=",".join(FRAMEWORKS))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--questions", type=int, default=QUESTIONS, help="question agents, the same at every N")
    ap.add_argument("--append", action="store_true", help="keep the runs already in the results file")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model-concurrency", type=int, default=8, help="model requests in flight (match the "
                    "server's OLLAMA_NUM_PARALLEL)")
    ap.add_argument("--agents", type=int, default=64, help="agents running at once in a run")
    ap.add_argument("--run-minutes", type=float, default=30.0)
    ap.add_argument("--total-hours", type=float, default=3.0)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="goal.json")
    a = ap.parse_args(argv)
    info = require_server(a.model, a.base_url)
    out_path = results_dir(a.model, a.results_dir) / a.out
    only = [f for f in a.only.split(",") if f]
    plan = [(fw, int(n)) for n in a.sizes.split(",") if n for fw in only]      # every framework at one N, then the next
    doc = {"kind": "goal-slm", "model": a.model, "server": info, "machine": machine_info(),
           "packages": package_versions(), "seed": a.seed, "temperature": 0.0, "plan": plan,
           "model_concurrency": a.model_concurrency, "agents_in_flight": a.agents, "run_minutes": a.run_minutes, "questions": a.questions,
           "total_hours": a.total_hours, "note": PLUMBING_NOTE if is_plumbing(a.model) else "",
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "runs": []}
    if a.append and out_path.exists():
        prev = json.loads(out_path.read_text())
        doc["started"] = prev.get("started", doc["started"])
        doc["runs"] = [r for r in prev["runs"] if r.get("ok") and (r["fw"], r["n"]) not in set(plan)]
    t_all = time.time()
    per_call: dict = {}          # framework -> seconds per model call in its latest finished run
    capped: set = set()
    for fw, n in plan:
        left = a.total_hours * 3600 - (time.time() - t_all)
        limit = min(a.run_minutes * 60, left)
        calls = expected_calls(n, a.questions)
        proj = per_call.get(fw) and per_call[fw] * calls
        skip = None
        if fw in capped:
            skip = "a smaller N of this framework hit a limit"
        elif left <= 60:
            skip = "total time used up"
        elif proj and proj > limit:
            skip = f"projected {proj / 60:.0f} min ({calls:,} model calls at {per_call[fw]:.2f} s each) > {limit / 60:.0f} min left for it"
        if skip:
            doc["runs"].append({"ok": False, "fw": fw, "n": n, "skipped": skip, "expected_calls": calls})
            log(f"{fw:9} N={n:5}: skipped ({skip})")
            capped.add(fw)
            continue
        log(f"{fw:9} N={n:5}: start ({calls:,} model calls expected"
            + (f", about {proj / 60:.1f} min" if proj else "") + ")")
        r = run_one(fw, n, a, limit)
        r["expected_calls"] = calls
        doc["runs"].append(r)
        with open(out_path, "w") as f:
            json.dump(doc, f, indent=1, default=str)
        if r.get("ok"):
            m = r.get("model") or {}
            per_call[fw] = r["wall_with_startup_s"] / max(1, m.get("model_calls") or calls)
            log(f"{fw:9} N={n:5}: accuracy {r['accuracy']} goal {r['goal_completion']} coverage {r['coverage']} "
                f"stale {r['stale_rate']} unshared {r['tasks_unshared']} calls {m.get('model_calls')} repairs "
                f"{m.get('repairs', 0)} gave-up {m.get('writer_gave_up_format', 0)} ({r['wall_with_startup_s']:.0f}s)")
        else:
            capped.add(fw)
            log(f"{fw:9} N={n:5}: FAILED {r.get('error')}")
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    doc["seconds"] = round(time.time() - t_all, 1)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=1, default=str)
    log(f"wrote {out_path} ({doc['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
