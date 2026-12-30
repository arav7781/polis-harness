"""Write path A/B: the engine before and after the group-commit redesign,
run back to back on the same machine, alternating per point.

    git archive 056dd5e polis | tar -x -C /tmp/oldtree        # the code before
    memenv/bin/python -m bench.memory.write_ab /tmp/oldtree   # -> bench/results/memory/write_ab.json

Each point runs in a fresh process whose ``sys.path`` puts one tree's
``polis`` first, then calls :func:`bench.memory.micro.write_point` (full
engine: catalog, hybrid index, change feed; local disk, 16 shards). Points:
durability group / sync / none at 1, 8, 64 and 256 writer threads on the
plain disk, and group / sync with every WAL fsync made 2 ms slower (a disk
without a write cache) with all threads writing one scope, i.e. one shard.
"""

from __future__ import annotations

import json
import subprocess
import sys

from .common import REPO, log, stamp, write_json


def _points() -> list:
    pts = []
    for dur in ("group", "sync", "none"):
        for th in (1, 8, 64, 256):
            total = 4096 if dur == "sync" else (2048 if (dur == "group" and th == 1) else 20000)
            pts.append([True, dur, th, total, 0.0, False])
    for dur in ("group", "sync"):
        for th in (1, 8, 64, 256):
            pts.append([True, dur, th, 1000 if th == 1 else 4000, 2.0, True])
    return pts


def _child(tree: str, cfg: list) -> None:
    sys.path.insert(0, tree)
    import polis
    assert polis.__file__.startswith(tree), polis.__file__
    from .micro import write_point
    idx, dur, th, total, slow, one = cfg
    r = write_point(th, dur, max(total, th), idx, fsync_extra_ms=slow, one_scope=one)
    sys.stdout.write(json.dumps(r) + "\n")


def run(old_tree: str) -> dict:
    out = []
    for cfg in _points():
        for name, tree in (("before", old_tree), ("after", REPO)):
            p = subprocess.run([sys.executable, "-m", "bench.memory.write_ab", "--child", tree, json.dumps(cfg)],
                               cwd=REPO, capture_output=True, text=True, timeout=1800)
            if p.returncode:
                raise RuntimeError(p.stderr[-2000:])
            r = json.loads(p.stdout.strip().splitlines()[-1])
            r["tree"] = name
            out.append(r)
            log(f"write a/b: {name:6s} {cfg}: {r['records_per_s']:,.0f} rec/s, "
                f"{r['wal_syncs'] / r['records']:.3f} fsyncs per record")
    rep = {"points": out, "old_tree": "commit 056dd5e (git archive)", **stamp()}
    write_json("write_ab.json", rep)
    return rep


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--child":
        _child(sys.argv[2], json.loads(sys.argv[3]))
    else:
        run(sys.argv[1])
