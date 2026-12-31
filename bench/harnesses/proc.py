"""Run one measurement in a child process with a time limit and a memory
watchdog, and return its JSON result (or a record of why it stopped)."""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .common import offline_env

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "bench" / "results" / "harnesses"
TIME_LIMIT_S = 600          # 10 minutes per measurement
MEM_LIMIT_MB = 12 * 1024    # 12 GB


def run_worker(args: list[str], time_limit: float = TIME_LIMIT_S, mem_limit_mb: float = MEM_LIMIT_MB) -> dict:
    cmd = [sys.executable, "-m", "bench.harnesses.worker", *args]
    t0 = time.time()
    # its own process group: a worker may start other processes (OpenCode's server,
    # its SDK driver, the model stub); the watchdog counts their memory and kills
    # them all with the worker
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=offline_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    ps = psutil.Process(proc.pid)
    peak, stopped = 0.0, None
    while proc.poll() is None:
        peak = max(peak, tree_rss_mb(ps))
        if peak > mem_limit_mb:
            stopped = f"memory over {mem_limit_mb / 1024:.0f} GB"
        elif time.time() - t0 > time_limit:
            stopped = f"over {time_limit / 60:.0f} min"
        if stopped:
            kill_group(proc.pid)
            break
        time.sleep(0.2)
    out, err = proc.communicate()
    kill_group(proc.pid)                  # nothing the worker started outlives it
    line = next((l for l in reversed(out.splitlines()) if l.startswith("RESULT ")), None)
    if line is None:
        res = {"ok": False, "error": stopped or f"exit {proc.returncode}", "stopped": stopped,
               "stderr_tail": err[-1500:], "args": args}
    else:
        res = json.loads(line[len("RESULT "):])
    res["watchdog_peak_rss_mb"] = peak
    res["wall_with_startup_s"] = time.time() - t0
    res["args"] = args
    return res


def tree_rss_mb(ps) -> float:
    """RSS of a process and all its descendants, in MiB."""
    total = 0.0
    try:
        procs = [ps] + ps.children(recursive=True)
    except psutil.Error:
        return 0.0
    for q in procs:
        try:
            total += q.memory_info().rss / (1024 * 1024)
        except psutil.Error:
            pass
    return total


def kill_group(pgid: int) -> None:
    """SIGKILL every process of a process group (by its id), if any is left."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(data, f, indent=1, default=str)
    return p


def save_merged(name: str, data: dict, frameworks=None) -> Path:
    """``save``, but when only some ``frameworks`` were run, keep the other
    frameworks' rows from the existing results file (same parameters only)."""
    if frameworks:
        old_p = RESULTS / f"{name}.json"
        try:
            with open(old_p) as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict) and isinstance(old.get("results"), dict):
            merged = dict(old["results"])
            merged.update(data.get("results", {}))
            # keep the original order of frameworks
            order = list(old["results"]) + [k for k in data.get("results", {}) if k not in old["results"]]
            stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            rerun = {**(old.get("rerun") or {}), **{fw: stamp for fw in data.get("results", {})}}
            data = {**old, **{k: v for k, v in data.items() if k != "results"},
                    "results": {k: merged[k] for k in order if k in merged}, "rerun": rerun}
    return save(name, data)


def selected(all_frameworks, frameworks=None) -> list:
    """The frameworks to run: all of them, or the ones named (aliases: a name
    selects itself and its variants, so ``polis`` also selects ``polis-core``
    and ``polis-nofence``)."""
    out = [f for f in all_frameworks if not frameworks or any(f == x or f.startswith(x + "-") for x in frameworks)]
    if os.environ.get("BENCH_ORDER"):          # run_all: another order in every pass, so that none always goes first
        random.Random(os.environ["BENCH_ORDER"]).shuffle(out)
    return out


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
