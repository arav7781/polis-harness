"""Collect chaos-run outcomes for docs/TESTING.md.

When ``POLIS_CHAOS_REPORT`` names a file, every chaos test appends one JSON
line to it describing its seed and what happened; ``python -m
tests.chaos.report FILE`` prints a summary table.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections import defaultdict

_lock = threading.Lock()


def record(kind: str, data: dict) -> None:
    path = os.environ.get("POLIS_CHAOS_REPORT")
    if not path:
        return
    with _lock, open(path, "a") as f:
        f.write(json.dumps({"kind": kind, **data}) + "\n")


def summarize(path: str) -> dict:
    out: dict = defaultdict(lambda: defaultdict(int))
    for line in open(path):
        d = json.loads(line)
        k = d["kind"] + (f"/{d['durability']}" if "durability" in d else "")
        s = out[k]
        s["seeds"] += 1
        for f in ("kills", "freezes", "restarts", "tasks", "done", "stale_rejected", "stale_accepted",
                  "lost", "torn", "memory_corrupted", "reclaimed", "resumed"):
            if isinstance(d.get(f), (int, float)):
                s[f] += d[f]
        for r in d.get("rounds", ()):
            s["acked"] += r.get("acked", 0)
            s["stored"] += r.get("stored", 0)
        s["seconds"] += d.get("seconds", 0)
    return {k: dict(v) for k, v in out.items()}


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=1))
