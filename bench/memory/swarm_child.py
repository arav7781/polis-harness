"""One point of the swarm sweep, run in its own process by bench/memory/swarm.py.

Runs :func:`polis.engram_swarm.run_experiment` and adds the process's own
peak resident set size, read from ``/proc/self/status`` (``VmHWM``, the
high-water mark of this process's address space since it was exec'd).
``resource.getrusage(...).ru_maxrss``, which polis.engram_swarm reports as
``max_rss_mb``, is not usable here: Linux carries the parent's high-water
mark over a fork and exec into the child's ``ru_maxrss``, so a child of a
large driver process reports the driver's footprint. ``VmHWM`` belongs to the
new address space only.

    python -m bench.memory.swarm_child --agents N --budget B --seed S
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Optional


def vm_kb(field: str = "VmHWM") -> Optional[int]:
    """A ``/proc/self/status`` memory field in kB (None where /proc is missing)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.memory.swarm_child")
    ap.add_argument("--agents", type=int, required=True)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    from polis import engram_swarm
    base = vm_kb("VmRSS")
    r = asyncio.run(engram_swarm.run_experiment(a.agents, None, 8, None, a.budget, 256, a.seed, quiet=True))
    hwm = vm_kb("VmHWM")
    r["peak_rss_mb"] = round(hwm / 1024, 1) if hwm is not None else None
    r["rss_after_imports_mb"] = round(base / 1024, 1) if base is not None else None
    r["peak_rss_source"] = "/proc/self/status VmHWM of the child process"
    sys.stdout.write(json.dumps(r, default=str))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
