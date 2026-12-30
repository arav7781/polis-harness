"""Engram engine micro-benchmarks: write throughput, recall latency, crash recovery.

* **Write throughput**: records committed per second by 1, 8, 64 and 256
  writer threads, durability ``none`` / ``group`` / ``sync``, on local disk
  (a fresh temporary directory per point), 16 shards. Each thread writes
  unkeyed episodic records (~110 characters) to its own scope
  ``agent:w<i>``, so writes spread over the shards. Measured twice: the full
  engine (catalog + hybrid index + feed) and the log alone (``Engram(store)``
  without an index), which separates storage from indexing.
* **Recall latency vs memory size**: 1k, 10k and 100k synthetic records
  (Zipf-distributed vocabulary of 5,000 words, 100 run scopes, one entity per
  record) in one engine; p50 / p95 of ``engine.search`` over every scope and
  over one scope, and of ``recall`` with a 1,500-token budget. At 100k the
  index uses IVF for vectors (its ANN threshold is 20,000); we also report
  the IVF's recall@10 against exact vector search.
* **Crash recovery vs WAL size**: a child process writes N records with
  ``durability="group"`` and a memtable large enough that nothing leaves the
  WAL, then dies with ``os._exit`` (no close, no flush). The parent reopens
  copies of the directory and times (a) the log store's recovery (WAL
  replay) and (b) the full ``Engram.open`` (catalog rebuild and re-index),
  and checks that every acknowledged record is back. On a third copy a torn
  half frame is appended to one WAL first: recovery must cut it and keep the
  N records. (The child writes with durability ``none`` and fsyncs once at
  the end, which leaves the same WAL bytes as ``group`` but takes seconds,
  not minutes, at 200k records.)
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

from .common import REPO, load, log, mean, percentile, stamp, write_json

WORDS = None


def _vocab(n: int = 5000, seed: int = 3) -> list[str]:
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    out, seen = [], set()
    while len(out) < n:
        w = "".join(rng.choice(letters) for _ in range(rng.randint(3, 9)))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


class Corpus:
    """Deterministic synthetic memory records: Zipf word choice, an entity, a scope."""

    def __init__(self, seed: int = 5, vocab: int = 5000, scopes: int = 100):
        self.rng = random.Random(seed)
        self.words = _vocab(vocab)
        weights = [1.0 / (r + 1) ** 1.07 for r in range(vocab)]
        tot = sum(weights)
        self.cum = []
        acc = 0.0
        for w in weights:
            acc += w / tot
            self.cum.append(acc)
        self.scopes = [f"run:r{i:03d}" for i in range(scopes)]

    def word(self) -> str:
        import bisect
        return self.words[min(len(self.words) - 1, bisect.bisect_left(self.cum, self.rng.random()))]

    def record(self, i: int) -> tuple[str, str, tuple]:
        n = self.rng.randint(12, 22)
        text = " ".join(self.word() for _ in range(n))
        ent = f"item:i{i % 5000:04d}"
        return self.scopes[i % len(self.scopes)], f"{text} (item i{i % 5000:04d})", (ent,)


# -- write throughput ------------------------------------------------------------------------

def _writer_text(t: int, j: int) -> str:
    return (f"worker {t} observed step {j}: supplier status checked, invoice {t * 100000 + j} matched "
            f"against the purchase order and filed")


def write_point(threads: int, durability: str, total: int, index: bool, shards: int = 16) -> dict:
    from polis.engram import Actor, Engram
    from polis.engram.index import MemoryIndex
    from polis.engram.storage import open_store
    with tempfile.TemporaryDirectory(prefix="polis-membench-w-") as d:
        store = open_store(d, shards=shards, durability=durability)
        eng = Engram(store, index=MemoryIndex() if index else None)
        per = max(1, total // threads)
        actors = [Actor(agent_id=f"w{t}") for t in range(threads)]
        start = threading.Barrier(threads + 1)
        errors: list[BaseException] = []

        def work(t: int) -> None:
            a = actors[t]
            scope = f"agent:w{t}"
            start.wait()
            try:
                for j in range(per):
                    eng.remember(a, scope, "episodic", _writer_text(t, j))
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        ths = [threading.Thread(target=work, args=(t,)) for t in range(threads)]
        for th in ths:
            th.start()
        start.wait()
        t0 = time.perf_counter()
        for th in ths:
            th.join()
        dt = time.perf_counter() - t0
        st = store.stats()
        n = per * threads
        eng.close()
        if errors:
            raise errors[0]
    return {"threads": threads, "durability": durability, "index": index, "records": n, "seconds": round(dt, 3),
            "loadavg_after": load(),
            "records_per_s": round(n / dt, 1), "fsyncs": st["fsyncs"], "wal_syncs": st["wal_syncs"],
            "shards": shards}


def write_sweep(quick: bool) -> list[dict]:
    out = []
    for index in (True, False):
        for dur in ("none", "group", "sync"):
            for th in (1, 8, 64, 256):
                if quick:
                    total = 2000 if dur != "sync" else 512
                else:
                    total = 20000 if dur != "sync" else 4096
                    if dur == "group" and th == 1:
                        total = 2048          # one writer waits a group window per write
                total = max(total, th)
                r = write_point(th, dur, total, index)
                log(f"micro write: index={index} {dur:5s} threads={th:3d}: {r['records_per_s']:,.0f} rec/s")
                out.append(r)
    return out


def raw_store_point(threads: int, durability: str, total: int, shards: int = 16) -> dict:
    """The log store alone (no engine): threads call ``store.append`` directly, one record per call,
    so group commit can let concurrent appends to one shard share an fsync."""
    import hashlib
    from polis.engram.storage import open_store
    with tempfile.TemporaryDirectory(prefix="polis-membench-s-") as d:
        store = open_store(d, shards=shards, durability=durability)
        per = max(1, total // threads)
        start = threading.Barrier(threads + 1)

        def work(t: int) -> None:
            sh = t % shards
            start.wait()
            for j in range(per):
                rid = "m_" + hashlib.blake2b(f"{t}/{j}".encode(), digest_size=16).hexdigest()
                store.append(sh, [{"id": rid, "scope": f"agent:w{t}", "kind": "episodic",
                                   "content": _writer_text(t, j), "writer": f"w{t}", "hlc": f"{j:016d}"}])

        ths = [threading.Thread(target=work, args=(t,)) for t in range(threads)]
        for th in ths:
            th.start()
        start.wait()
        t0 = time.perf_counter()
        for th in ths:
            th.join()
        dt = time.perf_counter() - t0
        st = store.stats()
        store.close()
    n = per * threads
    return {"threads": threads, "durability": durability, "records": n, "seconds": round(dt, 3),
            "records_per_s": round(n / dt, 1), "wal_syncs": st["wal_syncs"], "shards": shards,
            "loadavg_after": load()}


def raw_store_sweep(quick: bool) -> list[dict]:
    out = []
    for dur in ("group", "sync"):
        for th in (1, 8, 64, 256):
            total = (2000 if quick else 20000) if th > 1 or dur == "sync" else (500 if quick else 2048)
            r = raw_store_point(th, dur, max(total, th))
            log(f"micro raw store: {dur:5s} threads={th:3d}: {r['records_per_s']:,.0f} rec/s, "
                f"{r['wal_syncs'] / r['records']:.3f} fsyncs per record")
            out.append(r)
    return out


# -- recall latency ------------------------------------------------------------------------

def latency_sweep(quick: bool, queries: int = 200) -> list[dict]:
    from polis.engram import Actor, Engram, Query, ScopeChain, recall
    sizes = (1000, 10000) if quick else (1000, 10000, 100000)
    out = []
    for size in sizes:
        corpus = Corpus()
        eng = Engram.open("mem://", shards=16, durability="none")
        actor = Actor(agent_id="bench")
        recs = []
        t0 = time.perf_counter()
        for i in range(size):
            scope, text, ents = corpus.record(i)
            recs.append((scope, text, ents))
            eng.remember(actor, scope, "episodic", text, entities=ents)
        build = time.perf_counter() - t0
        rng = random.Random(size)
        qs = []
        for _ in range(queries):
            scope, text, _ = recs[rng.randrange(size)]
            ws = text.split()[:-2]
            qs.append((scope, " ".join(rng.sample(ws, min(5, len(ws))))))
        lat = {"search_all_k10": [], "search_scope_k10": [], "recall_1500": []}
        for scope, q in qs[:20]:                         # warm-up
            eng.search(actor, Query(text=q, k=10))
        for scope, q in qs:
            t = time.perf_counter()
            eng.search(actor, Query(text=q, k=10))
            lat["search_all_k10"].append(time.perf_counter() - t)
            t = time.perf_counter()
            eng.search(actor, Query(text=q, scopes=[scope], k=10))
            lat["search_scope_k10"].append(time.perf_counter() - t)
            t = time.perf_counter()
            recall(eng, ScopeChain((scope,)), q, budget_tokens=1500, actor=actor)
            lat["recall_1500"].append(time.perf_counter() - t)
        # vector ANN quality (only meaningful once the IVF is on)
        idx = eng.index
        ivf_on = getattr(idx, "_ivf", None) is not None
        ann = []
        for _, q in qs[:100]:
            exact = [r.id for r, _ in idx.vector_search(Query(text=q, k=10), n=10, exact=True)]
            approx = [r.id for r, _ in idx.vector_search(Query(text=q, k=10), n=10)]
            if exact:
                ann.append(len(set(exact) & set(approx)) / len(exact))
        row = {"records": size, "build_s": round(build, 2), "build_records_per_s": round(size / build, 1),
               "ivf": ivf_on, "vector_recall@10_vs_exact": round(mean(ann), 4) if ann else None,
               "queries": len(qs), "loadavg_after": load()}
        for k, v in lat.items():
            row[k] = {"p50_ms": round(percentile(v, 50) * 1000, 2), "p95_ms": round(percentile(v, 95) * 1000, 2),
                      "mean_ms": round(mean(v) * 1000, 2)}
        log(f"micro latency: {size} records: search p50 {row['search_all_k10']['p50_ms']} ms, "
            f"recall p50 {row['recall_1500']['p50_ms']} ms (build {build:.1f}s)")
        out.append(row)
        eng.close()
    return out


# -- crash recovery ------------------------------------------------------------------------

CHILD_FLAG = "--crash-child"


def _crash_child(path: str, n: int) -> None:
    from polis.engram import Actor, Engram
    from polis.engram.storage import open_store
    # durability "none" plus one fsync at the end: the bytes are in the WAL either way, and the parent
    # only measures recovery; the crash is the process dying without close or flush
    store = open_store(path, shards=16, durability="none", flush_records=10 ** 9)
    eng = Engram(store, index=None)
    actors = [Actor(agent_id=f"w{t}") for t in range(8)]
    errs = []

    def work(t: int) -> None:
        try:
            for j in range(t, n, 8):
                eng.remember(actors[t], f"agent:w{t}", "episodic", _writer_text(t, j))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    store.sync()
    sys.stdout.write(f"acked {n - len(errs)}\n")
    sys.stdout.flush()
    os._exit(0 if not errs else 3)          # crash: no close, no memtable flush, no segment


def _wal_bytes(path: str) -> int:
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            if f == "wal.log":
                tot += os.path.getsize(os.path.join(root, f))
    return tot


def _segments(path: str) -> int:
    return sum(1 for _, _, files in os.walk(path) for f in files if f.endswith(".eng"))


def _recover(d: str) -> tuple[float, int]:
    from polis.engram.storage import open_store
    t0 = time.perf_counter()
    store = open_store(d, shards=16, durability="group", flush_records=10 ** 9)
    dt = time.perf_counter() - t0
    n = sum(store.last_seq(s) for s in range(store.shards))
    store.close()
    return dt, n


def recovery_point(n: int) -> dict:
    """One crashed directory, copied three ways: store recovery, full engine open, torn tail."""
    import shutil
    from polis.engram import Engram
    with tempfile.TemporaryDirectory(prefix="polis-membench-c-") as root:
        d = os.path.join(root, "crashed")
        p = subprocess.run([sys.executable, "-m", "bench.memory.micro", CHILD_FLAG, d, str(n)], cwd=REPO,
                           capture_output=True, text=True, timeout=1800)
        if p.returncode != 0:
            raise RuntimeError(f"crash child failed: {p.stderr[-2000:]}")
        wal = _wal_bytes(d)
        segs = _segments(d)
        copies = {k: os.path.join(root, k) for k in ("store", "engine", "torn")}
        for c in copies.values():
            shutil.copytree(d, c)
        t_store, recovered = _recover(copies["store"])
        t0 = time.perf_counter()
        eng = Engram.open(copies["engine"], shards=16, durability="group", flush_records=10 ** 9)
        t_engine = time.perf_counter() - t0
        indexed = len(eng.index)
        eng.close()
        w = sorted(os.path.join(r, f) for r, _, fs in os.walk(copies["torn"]) for f in fs
                   if f == "wal.log" and os.path.getsize(os.path.join(r, f)) > 0)[0]
        before = os.path.getsize(w)
        with open(w, "ab") as f:                 # a frame header promising 4 KB, then half of it
            f.write((4096).to_bytes(4, "little") + b"\x00\x00\x00\x00" + b"x" * 2048)
        t_torn, recovered_torn = _recover(copies["torn"])
    return {"records": n, "wal_mb": round(wal / 1e6, 2), "segments_before": segs,
            "store_recovery_s": round(t_store, 3), "engine_open_s": round(t_engine, 3),
            "recovered": recovered, "indexed": indexed, "lost": n - recovered,
            "torn_tail": {"store_recovery_s": round(t_torn, 3), "recovered": recovered_torn,
                          "lost": n - recovered_torn, "wal_bytes_before_tear": before},
            "replay_mb_per_s": round(wal / 1e6 / t_store, 1) if t_store else None,
            "child_acked": p.stdout.strip(), "loadavg_after": load()}


def recovery_sweep(quick: bool) -> list[dict]:
    out = []
    for n in ((1000, 10000) if quick else (1000, 10000, 50000, 100000, 200000)):
        r = recovery_point(n)
        log(f"micro recovery: {n} records: WAL {r['wal_mb']} MB, store {r['store_recovery_s']}s, "
            f"engine {r['engine_open_s']}s, lost {r['lost']}, torn-tail lost {r['torn_tail']['lost']}")
        out.append(r)
    return out


def run(quick: bool = False, out_name: str = "micro.json", parts: Optional[set] = None) -> dict:
    full = {"write", "rawstore", "latency", "recovery"}
    parts = parts or full
    rep: dict = {"quick": quick, **stamp()}
    if parts != full:                       # a partial re-run keeps the other parts' results
        from .common import read_json
        prev = read_json(out_name) or {}
        if prev.get("quick") == quick:
            rep = {**prev, **stamp()}
    if "write" in parts:
        rep["write_throughput"] = write_sweep(quick)
        write_json(out_name, rep)
    if "rawstore" in parts:
        rep["raw_store"] = raw_store_sweep(quick)
        write_json(out_name, rep)
    if "latency" in parts:
        rep["recall_latency"] = latency_sweep(quick)
        write_json(out_name, rep)
    if "recovery" in parts:
        rep["crash_recovery"] = recovery_sweep(quick)
    write_json(out_name, rep)
    return rep


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == CHILD_FLAG:
        _crash_child(sys.argv[2], int(sys.argv[3]))
    only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
    q = "--quick" in sys.argv
    run(quick=q, parts=set(only.split(",")) if only else None, out_name="micro_quick.json" if q else "micro.json")
