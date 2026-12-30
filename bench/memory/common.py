"""Shared helpers for the memory benchmarks: paths, machine info, results I/O."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
import urllib.request
from typing import Any, Iterable, Optional, Sequence

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(REPO, "bench", "results", "memory")
CHARTS = os.path.join(REPO, "docs", "bench")


def data_root() -> str:
    """Where downloaded datasets live (never inside the repo)."""
    root = os.environ.get("POLIS_BENCHDATA") or os.path.join(os.path.expanduser("~"), "benchdata")
    root = os.path.abspath(root)
    if root == REPO or root.startswith(REPO + os.sep):
        raise SystemExit("POLIS_BENCHDATA must be outside the repository")
    return root


def fetch(url: str, dest: str, sha256: str) -> str:
    """Download ``url`` to ``dest`` once and check its SHA-256 (refuse a mismatch)."""
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
        os.replace(tmp, dest)
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sha256:
        raise SystemExit(f"checksum mismatch for {dest}: {h.hexdigest()} != {sha256} (delete it and retry, "
                         "or the upstream file changed)")
    return dest


def machine() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            mem_gb = round(int(f.readline().split()[1]) / 1024 / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    return {"cpu": cpu, "cpus": os.cpu_count(), "mem_gb": mem_gb, "os": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(), "implementation": platform.python_implementation()}


def machine_note() -> str:
    m = machine()
    return f"{m['cpu']}, {m['cpus']} vCPU, {m['mem_gb']} GB, {m['os']}, CPython {m['python']}"


def write_json(name: str, obj: Any, compact: bool = False) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        if compact:            # one row per line: large per-item files stay diffable and small
            f.write("[\n" + ",\n".join(json.dumps(x, separators=(",", ":"), default=str) for x in obj) + "\n]")
        else:
            json.dump(obj, f, indent=1, default=str)
        f.write("\n")
    return path


def read_json(name: str) -> Optional[Any]:
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def load() -> Optional[list]:
    """1, 5 and 15-minute load averages (other work on the machine skews timings)."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def stamp() -> dict:
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machine": machine(),
            "argv": sys.argv[1:], "loadavg": load()}


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
