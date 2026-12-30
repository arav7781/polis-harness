"""Run one measurement in a child process with a time limit and a memory
watchdog, and return its JSON result (or a record of why it stopped)."""

from __future__ import annotations

import json
import os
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
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=offline_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    ps = psutil.Process(proc.pid)
    peak, stopped = 0.0, None
    while proc.poll() is None:
        try:
            rss = ps.memory_info().rss / (1024 * 1024)
            peak = max(peak, rss)
        except psutil.Error:
            pass
        if peak > mem_limit_mb:
            stopped = f"memory over {mem_limit_mb / 1024:.0f} GB"
        elif time.time() - t0 > time_limit:
            stopped = f"over {time_limit / 60:.0f} min"
        if stopped:
            proc.kill()
            break
        time.sleep(0.2)
    out, err = proc.communicate()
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


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{name}.json"
    with open(p, "w") as f:
        json.dump(data, f, indent=1, default=str)
    return p


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
