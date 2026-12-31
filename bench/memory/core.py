"""The Rust core against the Python index it replaces: same data, same answers, how much CPU.

    python -m bench.memory.core            # about 6 minutes on 4 vCPUs; needs polis_core installed
    python -m bench.memory.core --quick

Two measurements, each side in its own process, the sides taking turns:

* **index**: add N records (25 words each, a Zipf vocabulary of 20,000 words, 50 scopes), then hybrid
  searches with and without a scope filter. The answers of both sides are hashed and must be equal.
  The Rust side also runs with one thread, to tell the language's share from the cores' share.
* **goal**: the whole goal benchmark (bench/goal) with 1,000 writer agents, Polis with each index:
  what a user of the harness gets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time

from .common import REPO, log, mean, percentile, read_json, stamp, write_json

SIDES = {"python": {"POLIS_CORE": "python"}, "rust": {"POLIS_CORE": "rust"},
         "rust, 1 thread": {"POLIS_CORE": "rust", "RAYON_NUM_THREADS": "1"}}


def records(n: int):
    from polis.engram.model import HLC, Query, Record
    rng = random.Random(1)
    vocab = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 9))) for _ in range(20000)]
    cum, t = [], 0.0
    for i in range(len(vocab)):
        t += 1 / (i + 5)
        cum.append(t)
    recs = [Record.build(scope=f"run:{i % 50}", kind="episodic", content=" ".join(rng.choices(vocab, cum_weights=cum, k=25)),
                         writer="a", hlc=HLC.fmt(1_800_000_000_000 + i * 1000, 0, "n"), entities=[f"s:{i % 5000}"])
            for i in range(n)]
    qs = [Query(text=" ".join(rng.choices(vocab, cum_weights=cum, k=8)), k=10,
                scopes=[f"run:{rng.randrange(50)}"] if j % 2 else None) for j in range(200)]
    return recs, qs


def child_index(n: int) -> dict:
    from polis.engram.core import default_index
    recs, qs = records(n)
    idx = default_index()
    c, w = time.process_time(), time.perf_counter()
    idx.add_many(recs)
    out = {"backend": idx.backend, "n": n, "add_cpu_us": (time.process_time() - c) / n * 1e6,
           "add_wall_us": (time.perf_counter() - w) / n * 1e6}
    for q in qs[:20]:
        idx.search(q)
    h = hashlib.sha256()
    for name, part in (("all records", qs[0::2]), ("one scope", qs[1::2])):
        ms, c = [], time.process_time()
        for q in part:
            t = time.perf_counter()
            hits = idx.search(q)
            ms.append((time.perf_counter() - t) * 1000)
            h.update(repr([(x.record.id, x.score) for x in hits]).encode())
        out[name] = {"p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95),
                     "cpu_ms": (time.process_time() - c) / len(part) * 1000}
    out["answers_sha256"] = h.hexdigest()
    out["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def call(args: list[str], env: dict) -> tuple[str, float, float]:
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter()
    r = subprocess.run([sys.executable, *args], cwd=REPO, env={**os.environ, **env}, capture_output=True, text=True)
    wall = time.perf_counter() - t
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if r.returncode:
        raise SystemExit(f"{args} failed: {r.stderr[-1500:]}")
    return r.stdout, wall, (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime)


def run(quick: bool = False, out_name: str = "core.json") -> dict:
    sizes, reps, writers = ((1000, 5000), 1, 200) if quick else ((1000, 10_000, 100_000), 3, 1000)
    doc: dict = {"sizes": sizes, "reps": reps, "index": [], "goal": [], "goal_writers": writers, **stamp()}
    for n in sizes:
        for rep in range(reps if n < 100_000 else 1):
            for side, env in SIDES.items():
                out, _, _ = call(["-m", "bench.memory.core", "--child", str(n)], env)
                r = {"side": side, "rep": rep, **json.loads(out.strip().split("\n")[-1])}
                doc["index"].append(r)
                log(f"core: index N={n} {side}: add {r['add_cpu_us']:.0f} us, search {r['all records']['p50_ms']:.2f} / "
                    f"{r['one scope']['p50_ms']:.2f} ms")
        shas = {r["answers_sha256"] for r in doc["index"] if r["n"] == n}
        if len(shas) != 1:
            raise SystemExit(f"the two indexes gave different answers at N={n}")
    doc["identical_answers"] = True
    for rep in range(reps):
        for side in ("python", "rust"):
            out, wall, cpu = call(["-m", "bench.goal.worker", "polis", "--n", str(writers), "--seed", "7"], SIDES[side])
            res = json.loads(next(x for x in out.split("\n") if x.startswith("RESULT "))[7:])
            doc["goal"].append({"side": side, "rep": rep, "wall_s": wall, "cpu_s": cpu, "accuracy": res["accuracy"],
                                "goal_completion": res["goal_completion"], "seconds": res["seconds"]})
            log(f"core: goal N={writers} {side}: {wall:.1f} s wall, {cpu:.1f} s CPU, accuracy {res['accuracy']}")
    write_json(out_name, doc)
    return doc


def table(doc: dict | None = None) -> str:
    """The markdown table of docs/ENGRAM.md, from the results file."""
    doc = doc or read_json("core.json")
    if not doc:
        return "_not measured_"

    def m(side, n, *path):
        vals = []
        for r in doc["index"]:
            if r["side"] == side and r["n"] == n:
                for k in path:
                    r = r[k]
                vals.append(r)
        return mean(vals)

    rows = ["| what | Python | Rust, 1 thread | Rust, all cores | Python / Rust |", "|---|---|---|---|---|"]
    for n in doc["sizes"]:
        for label, path, unit in (("save a record (CPU)", ("add_cpu_us",), "us"),
                                  ("search all records, median", ("all records", "p50_ms"), "ms"),
                                  ("search one scope, median", ("one scope", "p50_ms"), "ms")):
            a, b, c = (m(s, n, *path) for s in ("python", "rust, 1 thread", "rust"))
            nd = 0 if unit == "us" else 2
            rows.append(f"| {n:,} records: {label} | {a:,.{nd}f} {unit} | {b:,.{nd}f} {unit} | {c:,.{nd}f} {unit} | "
                        f"{a / c:.1f}x |")
    for label, key in (("wall time", "wall_s"), ("CPU time", "cpu_s")):
        a, c = (mean(r[key] for r in doc["goal"] if r["side"] == s) for s in ("python", "rust"))
        rows.append(f"| goal benchmark, {doc['goal_writers']:,} writers: {label} | {a:.1f} s | | {c:.1f} s | {a / c:.1f}x |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m bench.memory.core")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--child", type=int)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.child:
        print(json.dumps(child_index(a.child)))
    elif a.table:
        print(table())
    else:
        print(table(run(a.quick, "core_quick.json" if a.quick else "core.json")))
