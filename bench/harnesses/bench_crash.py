"""Benchmark 5: crash recovery of a 200-task job.

For each framework, in a fresh directory:

1. a reference run of the job with no crash (its wall time);
2. the job again, killed with SIGKILL as soon as half of the tasks have run
   their tool (the side-effect log reaches 100 lines);
3. the same command restarted, timed until it exits.

Then, from the side-effect log and the results file: tasks lost (no final
answer), tasks done twice (the tool's side effect happened more than once),
whether every answer is right, and the time from restart to finish. See
crashjob.py for what each framework uses to recover.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

from .common import expected_output, offline_env
from .proc import REPO, log, save_merged, selected

FRAMEWORKS = ["polis", "langgraph", "autogen", "crewai", "agents", "plain", "opencode", "dsh"]
RECOVERY = {
    "polis": "board + leases (SQLite), lease_ttl 2 s; run_task resumes the dead holder's session log",
    "langgraph": "checkpointer, one thread per task (file-backed InMemorySaver, see lg_filesaver.py)",
    "autogen": "none built in for a job (save_state/load_state is per agent conversation): rerun",
    "crewai": "none used (crew checkpoints exist in 1.15 but were not tested here): rerun",
    "agents": "none built in for a job (Sessions keep conversation history): rerun",
    "plain": "none: rerun",
    "opencode": "OpenCode's session storage (on disk); app resumes each task's session (continue, or start again)",
    "dsh": "DeepSeek Harness's session logs (JSONL on disk); app resumes each task's session (continue, or start again)",
}


def _lines(path: str) -> list[str]:
    try:
        with open(path) as f:
            return [l.split()[0] for l in f if l.strip()]
    except FileNotFoundError:
        return []


def _reap_group(pgid: int) -> None:
    """Wait until no process of the killed job's group is left (by pgid)."""
    import psutil
    for _ in range(100):
        left = []
        for q in psutil.process_iter(["pid"]):
            try:
                if os.getpgid(q.pid) == pgid:
                    left.append(q.pid)
            except (ProcessLookupError, PermissionError, psutil.Error):
                pass
        if not left:
            return
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)


def _job(fw: str, d: str, tasks: int, conc: int, latency: float) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "bench.harnesses.crashjob", fw, "--dir", d, "--tasks", str(tasks),
           "--conc", str(conc), "--latency", str(latency)]
    # its own process group, so the SIGKILL below also kills any process the job
    # started (OpenCode's server, its SDK driver and the model stub)
    return subprocess.Popen(cmd, cwd=str(REPO), env=offline_env(), stdout=subprocess.DEVNULL,
                            stderr=open(os.path.join(d, "stderr.log"), "a"), start_new_session=True)


def one(fw: str, root: str, tasks: int, conc: int, latency: float, rep: int) -> dict:
    # 1. reference run, no crash
    ref = tempfile.mkdtemp(prefix=f"{fw}-ref-", dir=root)
    t0 = time.time()
    p = _job(fw, ref, tasks, conc, latency)
    p.wait(timeout=600)
    ref_s = time.time() - t0

    # 2. run and SIGKILL at half
    d = tempfile.mkdtemp(prefix=f"{fw}-crash{rep}-", dir=root)
    eff = os.path.join(d, "effects.log")
    t0 = time.time()
    p = _job(fw, d, tasks, conc, latency)
    while p.poll() is None and len(_lines(eff)) < tasks // 2:
        time.sleep(0.005)
    killed_after = time.time() - t0
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
    p.wait()
    _reap_group(p.pid)
    at_kill = len(_lines(eff))

    # 3. restart and time it to the end
    t1 = time.time()
    p = _job(fw, d, tasks, conc, latency)
    rc = p.wait(timeout=600)
    restart_s = time.time() - t1

    counts = collections.Counter(_lines(eff))
    try:
        with open(os.path.join(d, "results.json")) as f:
            res = json.load(f)
    except FileNotFoundError:
        res = {"results": {}, "info": {"error": "no results file"}}
    want = [f"T{i:03d}" for i in range(tasks)]
    results = res["results"]
    return {
        "framework": fw, "rep": rep, "tasks": tasks, "conc": conc, "latency": latency,
        "recovery": RECOVERY[fw], "reference_s": ref_s, "killed_after_s": killed_after,
        "effects_at_kill": at_kill, "restart_exit": rc, "restart_to_finish_s": restart_s,
        "total_with_crash_s": killed_after + restart_s,
        "lost": sum(1 for t in want if t not in results),
        "done_twice": sum(1 for t in want if counts[t] >= 2),
        "max_times_done": max(counts.values()) if counts else 0,
        "never_done": sum(1 for t in want if counts[t] == 0),
        "wrong": sum(1 for t in want if t in results and results[t] != expected_output(t)),
        "correct": all(results.get(t) == expected_output(t) for t in want),
        "restart_info": res.get("info"),
    }


def run(quick: bool, frameworks=None) -> dict:
    reps = 1 if quick else 3
    tasks, conc, latency = 200, 4, 0.05
    root = tempfile.mkdtemp(prefix="polis-crashbench-")
    out = {"tasks": tasks, "conc": conc, "latency": latency, "reps": reps, "results": {}}
    for fw in selected(FRAMEWORKS, frameworks):
        rows = []
        for rep in range(reps):
            log(f"crash {fw} rep {rep}")
            r = one(fw, root, tasks, conc, latency, rep)
            log(f"  killed at {r['effects_at_kill']} effects, lost={r['lost']} twice={r['done_twice']} "
                f"correct={r['correct']} restart->finish {r['restart_to_finish_s']:.1f}s (ref {r['reference_s']:.1f}s)")
            rows.append(r)
        out["results"][fw] = rows
    save_merged("crash", out, frameworks)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
