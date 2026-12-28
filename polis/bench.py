"""The benchmark the design doc promised.

    python -m polis.bench                                   # both parts, defaults
    python -m polis.bench --workers 8 16 32 64 --fault-rate 0.1 --tasks 200 \\
        --modes fenced naive --routing cv random --seeds 3 --csv out.csv

Part A, coordination under faults. N worker *threads* in one process, each
with its own Store handle, work through synthetic GST reconciliation
(``polis.gst``): one task per supplier-month, the months of one supplier
chained through shared memory (a month is posted only once the month before
it is verified, as a planner would). The agent is a deterministic stub
(``gst.reconcile`` plus a sleep). Each task attempt draws a fault with
probability ``--fault-rate``:

* ``crash``: the thread abandons the task silently, before the work or after
  its memory write and checkpoint, and moves on. The lease is never released.
* ``pause``: the thread sleeps past the lease TTL after the work and before
  writing memory and submitting, then carries on as if nothing happened
  (a zombie).
* ``duplicate``: the commit is sent twice.
* ``slow``: the work takes twice as long (heartbeats keep the lease alive).

Workers are deliberately trusting, like ``polis.worker``: a refused
heartbeat does not stop them. Protecting the work is the board's job.

``fenced`` runs the Polis board (fencing numbers, compare-and-set memory).
``naive`` runs the same board as plain locks with last-write-wins
(``Board(fencing=False)``, ``Memory(cas=False)``).

Part B, routing by CV vs random. A pool with a fraction of sloppy agents
(``gst.reconcile`` with ``error_rate``) works through independent tasks that
arrive at half the pool's capacity, so the router has a choice. Workers take
only tasks the router reserved for them. ``cv`` uses ``polis.cv.Router``;
``random`` uses ``Router(random_routing=True)``. Retirement and probation are
on in both.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from . import gst
from .board import Board, Rejected
from .cv import CV, Router
from .identity import Registry
from .journal import Journal
from .memory import Conflict, Memory
from .store import Store
from .verifier import Verifier

TASK_TYPE = "gst.reconcile"
FAULTS = ("crash", "pause", "duplicate", "slow")
BIG_BUDGET = 1e12


def _cost(payload: dict) -> float:
    """Simulated model cost of one attempt, as in ``polis.worker``."""
    return 50.0 * (len(payload["register"]) + len(payload["gstr2b"]))


class _Stats:
    """Per-run counters shared by the worker threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.c: Counter = Counter()

    def add(self, key: str, n: int = 1) -> None:
        with self.lock:
            self.c[key] += n


# ---------------------------------------------------------------------------
# Part A: coordination under faults
# ---------------------------------------------------------------------------

class _WorkerA(threading.Thread):
    def __init__(self, db: str, agent_id: str, idx: int, fenced: bool, lease_ttl: float,
                 fault_rate: float, work: tuple, pause_factor: float, seed: int,
                 stats: _Stats, no_claims: threading.Event):
        super().__init__(daemon=True, name=agent_id)
        self.db, self.agent_id, self.fenced = db, agent_id, fenced
        self.lease_ttl, self.fault_rate, self.work, self.pause_factor = lease_ttl, fault_rate, work, pause_factor
        self.rng = random.Random(f"{seed}-{idx}")
        self.stats, self.no_claims = stats, no_claims

    def run(self) -> None:
        store = Store(self.db)
        reg = Registry(store)
        board = Board(store, reg, lease_ttl=self.lease_ttl, fencing=self.fenced)
        self.board = board
        self.memory = Memory(store, board, cas=self.fenced)
        self.journal = Journal(store, board)
        self.s = reg.wake(self.agent_id)
        idle = 0.002
        try:
            while not self.no_claims.is_set():
                try:
                    lease = board.claim(self.s, [TASK_TYPE])
                except Rejected:
                    break  # retired or over budget: this identity is finished
                if lease is None:
                    time.sleep(idle * (1 + self.rng.random()))
                    idle = min(idle * 2, 0.03)
                    continue
                idle = 0.002
                fault = self.rng.choice(FAULTS) if self.rng.random() < self.fault_rate else None
                self.stats.add("attempts")
                if fault:
                    self.stats.add(f"fault_{fault}")
                try:
                    self._attempt(lease, fault)
                except Rejected as e:
                    self.stats.add(f"rejected_{e.reason}")
        finally:
            store.close()

    def _hb(self, lease) -> None:
        try:
            self.board.heartbeat(self.s, lease)
        except Rejected:
            self.stats.add("heartbeat_refused")  # a trusting worker carries on

    def _attempt(self, lease, fault: Optional[str]) -> None:
        s, board, memory, journal = self.s, self.board, self.memory, self.journal
        tid, payload = lease.task_id, lease.payload
        if fault == "crash" and self.rng.random() < 0.5:
            return  # dies before doing anything; the lease just runs out
        crash_late = fault == "crash"
        prior = journal.resume(tid)
        key = gst.memory_key(payload["gstin"])
        fact = memory.get(key)
        cp = prior["checkpoint"]
        if (cp is not None and fact is not None and isinstance(fact.source, dict)
                and fact.source.get("task") == tid and fact.version == cp.get("memory_version")):
            # an earlier holder did the work and its memory write landed: commit its checkpoint
            journal.append(s, lease, "resumed", {"from_fence": prior["checkpoint_fence"]})
            self.stats.add("resumed")
            result, cost = cp["result"], cp["cost"]
        else:
            t = self.rng.uniform(*self.work) * (2 if fault == "slow" else 1)
            steps = max(2, math.ceil(t / (self.lease_ttl / 3)))
            for _ in range(steps):  # the "model call", with heartbeats between steps
                time.sleep(t / steps)
                self._hb(lease)
            result, new_pending = gst.reconcile(payload, fact.value if fact else {})
            self.stats.add("work_units")
            cost = _cost(payload)
            if fault == "pause":
                time.sleep(self.lease_ttl * self.pause_factor)  # frozen past the lease: a zombie
                self.stats.add("zombie_woke")
            self._hb(lease)
            version = fact.version if fact else 0
            written = None
            for _ in range(20):  # compare-and-set; on conflict re-read and redo
                try:
                    written = memory.put(s, lease, key, new_pending, version,
                                         source={"task": tid, "fence": lease.fence, "based_on": version})
                    break
                except Conflict as c:
                    self.stats.add("memory_conflict")
                    version = c.current.version if c.current else 0
                    result, new_pending = gst.reconcile(payload, c.current.value if c.current else {})
            if written is None:
                return
            journal.append(s, lease, "checkpoint",
                           {"result": result, "cost": cost, "memory_version": written.version})
            if crash_late:
                return  # dies after its memory write, before committing
        self._hb(lease)
        board.submit(s, lease, result, cost)
        if fault == "duplicate":
            r = board.submit(s, lease, result, cost)
            self.stats.add(f"dup_{r}")


def _verify_loop(db: str, data: dict, lease_ttl: float, fenced: bool, stop: threading.Event,
                 cv_kw: dict, router_mode: Optional[str] = None, seed: int = 0,
                 workers: Optional[list] = None, gate_assigned: bool = False) -> None:
    store = Store(db)
    reg = Registry(store)
    cv = CV(store, reg, **cv_kw)
    board = Board(store, reg, lease_ttl=lease_ttl, fencing=fenced)
    v = Verifier(store, reg, board, cv, Journal(store, board), {TASK_TYPE: gst.make_check(data)})
    router = Router(board, cv, random_routing=(router_mode == "random"), seed=seed) if router_mode else None
    try:
        while not stop.is_set():
            v.run_once()
            if router is not None:
                board.reap()  # a reserved task whose holder went quiet goes back to the router
                now = store.now()
                busy = {r[0] for r in store._conn().execute(
                    "SELECT holder FROM tasks WHERE state='claimed' AND lease_expires>=?", (now,))}
                router.assign([w for w in workers if w not in busy], ttl=0.25)
            time.sleep(0.003)
        v.run_once()
    finally:
        store.close()


def _fresh_db(db_dir: Optional[str], tag: str) -> tuple[str, str]:
    d = tempfile.mkdtemp(prefix=f"polis-bench-{tag}-", dir=db_dir)
    return d, str(Path(d) / "bench.db")


def _done_ids(store: Store) -> set:
    return {r[0] for r in store._conn().execute("SELECT task_id FROM tasks WHERE state='done'")}


def run_faults(workers: int = 8, fault_rate: float = 0.1, tasks: int = 200, mode: str = "fenced",
               seed: int = 0, months: int = 4, lease_ttl: float = 0.2, work: tuple = (0.005, 0.020),
               pause_factor: float = 2.5, stall: Optional[float] = None, timeout: float = 120.0,
               db_dir: Optional[str] = None) -> dict:
    """One Part A run. Returns a flat dict of measurements."""
    fenced = mode == "fenced"
    suppliers = max(1, tasks // months)
    data = gst.generate(seed=seed, suppliers=suppliers, months=months, start_month=max(1, min(10, 13 - months)))
    total = suppliers * months
    stall = stall if stall is not None else max(5.0, 25 * lease_ttl)
    tmp, db = _fresh_db(db_dir, mode)
    store = Store(db)
    reg = Registry(store)
    board = Board(store, reg, lease_ttl=lease_ttl, fencing=fenced)
    names = [reg.create_root("worker", [f"task:{TASK_TYPE}"], BIG_BUDGET, agent_id=f"w{i:03d}")
             for i in range(workers)]
    stats = _Stats()
    stop_v, no_claims = threading.Event(), threading.Event()
    cv_kw = dict(probation_tasks=0, min_attempts=10 ** 9, retire_below=0.0)  # Part A: nobody retires
    vt = threading.Thread(target=_verify_loop, args=(db, data, lease_ttl, fenced, stop_v, cv_kw), daemon=True)
    vt.start()
    threads = [_WorkerA(db, n, i, fenced, lease_ttl, fault_rate, work, pause_factor, seed, stats, no_claims)
               for i, n in enumerate(names)]
    t0 = time.time()
    for g in data["suppliers"]:  # month 1 for every supplier
        p = data["periods"][0]
        board.post(TASK_TYPE, data["tasks"][(g, p)], task_id=gst.task_id(g, p))
    for th in threads:
        th.start()
    nxt = {g: 1 for g in data["suppliers"]}
    last_progress, last_done, finished_at = time.time(), -1, None
    while True:
        done = _done_ids(store)
        for g in data["suppliers"]:  # the planner: post month m+1 once month m is verified
            while nxt[g] < months and gst.task_id(g, data["periods"][nxt[g] - 1]) in done:
                p = data["periods"][nxt[g]]
                board.post(TASK_TYPE, data["tasks"][(g, p)], task_id=gst.task_id(g, p))
                nxt[g] += 1
        if len(done) >= total:
            finished_at = time.time()
            break
        if len(done) != last_done:
            last_done, last_progress = len(done), time.time()
        if time.time() - last_progress > stall or time.time() - t0 > timeout:
            break
        time.sleep(0.01)
    # throughput and redone work are measured up to the last verified task, so a
    # run that stalls on a task that can never pass is not charged for the wait
    elapsed = (finished_at or last_progress) - t0
    t_end = t0 + elapsed
    # drain: no new claims; let in-flight attempts (zombies included) finish, then verify what they sent
    no_claims.set()
    for th in threads:
        th.join(timeout=lease_ttl * pause_factor + 10)
    end = time.time() + 5
    while board.counts()["submitted"] and time.time() < end:
        time.sleep(0.01)
    stop_v.set()
    vt.join(timeout=10)
    r = _measure_a(store, data, board, total)
    claims_until = store._conn().execute(
        "SELECT COUNT(*) FROM events WHERE kind='claim' AND at<=?", (t_end,)).fetchone()[0]
    r.update(part="A", mode=mode, workers=workers, seed=seed, fault_rate=fault_rate, tasks=total,
             seconds=round(elapsed, 3), throughput=round(r["done"] / elapsed, 2) if elapsed else 0.0,
             attempts=claims_until, attempts_total=stats.c["attempts"], work_units=stats.c["work_units"],
             redone_attempts=claims_until - r["done"], wasted_work_units=stats.c["work_units"] - r["done"],
             resumed=stats.c["resumed"], zombies=stats.c["zombie_woke"],
             faults=sum(stats.c[f"fault_{f}"] for f in FAULTS))
    store.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return r


def _measure_a(store: Store, data: dict, board: Board, total: int) -> dict:
    conn = store._conn()
    tasks = board.tasks()
    check = gst.make_check(data)
    done = [t for t in tasks if t["state"] == "done"]
    wrong = sum(1 for t in done if not check(t["payload"], t["result"])[0])
    # memory writes accepted under a fence older than a later claim of the task (polis/audit.py)
    stale_mem = conn.execute(
        "SELECT COUNT(*) FROM memory m JOIN tasks t ON m.task_id=t.task_id"
        " WHERE m.fence < (SELECT MAX(e.fence) FROM events e WHERE e.kind='claim' AND e.task_id=m.task_id)"
        " AND m.written_at > (SELECT MIN(e.at) FROM events e WHERE e.kind='claim' AND e.task_id=m.task_id"
        "   AND e.fence = m.fence + 1)").fetchone()[0]
    done_twice = conn.execute(
        "SELECT COUNT(*) FROM (SELECT task_id FROM cv WHERE outcome='pass' GROUP BY task_id"
        " HAVING COUNT(*) > 1)").fetchone()[0]
    stale_rej = conn.execute(
        "SELECT COUNT(*) FROM events WHERE kind='stale_rejected' AND json_extract(detail,'$.op') IN"
        " ('submit','memory')").fetchone()[0]
    mem_bad = gst.memory_errors(data, Memory(store, board).latest("gst/"))
    return dict(
        done=len(done), lost=total - len(done),
        stale_commits_accepted=store.count_events("stale_accepted"),
        stale_memory_writes_accepted=int(stale_mem),
        stale_rejected=int(stale_rej),
        done_twice=int(done_twice), wrong_accepted=wrong,
        corrupt_suppliers=len(mem_bad),
        reclaimed=store.count_events("reclaimed") + store.count_events("reaped"),
        duplicate_ignored=store.count_events("duplicate_commit"),
        verify_failed=conn.execute("SELECT COUNT(*) FROM cv WHERE outcome='fail'").fetchone()[0],
    )


# ---------------------------------------------------------------------------
# Part B: routing by CV vs random
# ---------------------------------------------------------------------------

class _WorkerB(threading.Thread):
    def __init__(self, db: str, agent_id: str, idx: int, error_rate: float, lease_ttl: float,
                 work: tuple, seed: int, cv_kw: dict, stop: threading.Event):
        super().__init__(daemon=True, name=agent_id)
        self.db, self.agent_id, self.error_rate, self.lease_ttl, self.work = db, agent_id, error_rate, lease_ttl, work
        self.rng = random.Random(f"b-{seed}-{idx}")
        self.cv_kw, self.stop = cv_kw, stop

    def run(self) -> None:
        store = Store(self.db)
        reg = Registry(store)
        cv = CV(store, reg, **self.cv_kw)

        def gate(c, agent_id, row, held):  # only what the router reserved, within probation limits
            return row["assigned_to"] == agent_id and cv.gate(c, agent_id, row, held)

        board = Board(store, reg, lease_ttl=self.lease_ttl, fencing=True, gate=gate)
        memory = Memory(store, board, cas=True)
        s = reg.wake(self.agent_id)
        try:
            while not self.stop.is_set():
                try:
                    lease = board.claim(s, [TASK_TYPE])
                except Rejected:
                    break  # retired
                if lease is None:
                    time.sleep(0.002)
                    continue
                payload = lease.payload
                key = gst.memory_key(payload["gstin"])
                try:
                    time.sleep(self.rng.uniform(*self.work))
                    fact = memory.get(key)
                    result, pending = gst.reconcile(payload, fact.value if fact else {},
                                                    self.error_rate, self.rng)
                    memory.put(s, lease, key, pending, fact.version if fact else 0,
                               source={"task": lease.task_id, "fence": lease.fence})
                    board.submit(s, lease, result, _cost(payload))
                except (Rejected, Conflict):
                    continue
        finally:
            store.close()


def run_routing(workers: int = 16, routing: str = "cv", tasks: int = 200, seed: int = 0,
                sloppy_frac: float = 0.25, error_rate: float = 0.6, lease_ttl: float = 0.5,
                work: tuple = (0.005, 0.020), load: Optional[int] = None, timeout: float = 120.0,
                stall: float = 10.0, db_dir: Optional[str] = None) -> dict:
    """One Part B run. Returns a flat dict of measurements."""
    data = gst.generate(seed=seed, suppliers=tasks, months=1)
    p = data["periods"][0]
    load = load or max(1, workers // 2)
    rng = random.Random(f"pool-{seed}")
    names = [f"w{i:03d}" for i in range(workers)]
    n_sloppy = max(1, round(workers * sloppy_frac)) if sloppy_frac > 0 else 0
    sloppy = set(rng.sample(names, n_sloppy))
    tmp, db = _fresh_db(db_dir, f"route-{routing}")
    store = Store(db)
    reg = Registry(store)
    board = Board(store, reg, lease_ttl=lease_ttl)
    for n in names:
        reg.create_root("worker", [f"task:{TASK_TYPE}"], BIG_BUDGET, agent_id=n)
    cv_kw = dict(probation_tasks=1, min_attempts=5, retire_below=0.3)
    stop_v, stop_w = threading.Event(), threading.Event()
    vt = threading.Thread(target=_verify_loop, args=(db, data, lease_ttl, True, stop_v, cv_kw),
                          kwargs=dict(router_mode=routing, seed=seed, workers=names), daemon=True)
    threads = [_WorkerB(db, n, i, error_rate if n in sloppy else 0.0, lease_ttl, work, seed, cv_kw, stop_w)
               for i, n in enumerate(names)]
    for th in threads:
        th.start()
    vt.start()
    order = list(data["suppliers"])
    posted = 0
    t0 = last_progress = time.time()
    last_done = -1
    while time.time() - t0 < timeout and time.time() - last_progress < stall:
        c = board.counts()
        if c["done"] >= len(order):
            break
        if c["done"] != last_done:
            last_done, last_progress = c["done"], time.time()
        while posted < len(order) and posted - c["done"] < load:  # arrivals at half the pool's capacity
            g = order[posted]
            board.post(TASK_TYPE, data["tasks"][(g, p)], task_id=gst.task_id(g, p))
            posted += 1
        time.sleep(0.003)
    elapsed = time.time() - t0
    stop_w.set()
    for th in threads:
        th.join(timeout=5)
    stop_v.set()
    vt.join(timeout=10)
    r = _measure_b(store, board, sloppy, names)
    r.update(part="B", routing=routing, workers=workers, seed=seed, tasks=len(order), sloppy=len(sloppy),
             seconds=round(elapsed, 3))
    store.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return r


def _measure_b(store: Store, board: Board, sloppy: set, names: list) -> dict:
    conn = store._conn()
    verdicts = conn.execute(
        "SELECT task_id, agent_id, outcome, cost FROM cv WHERE outcome IN ('pass','fail') ORDER BY id").fetchall()
    first: dict = {}
    for v in verdicts:
        first.setdefault(v["task_id"], v["outcome"])
    done = board.counts()["done"]
    passed = sum(1 for v in verdicts if v["outcome"] == "pass")
    cost = sum(v["cost"] for v in verdicts)
    status = {r[0]: r[1] for r in conn.execute("SELECT agent_id, status FROM identities WHERE role='worker'")}
    return dict(
        done=done, verdicts=len(verdicts),
        first_pass_rate=round(sum(1 for o in first.values() if o == "pass") / len(first), 4) if first else 0.0,
        attempts_per_verified=round(len(verdicts) / done, 4) if done else float("inf"),
        cost_per_pass=round(cost / passed, 1) if passed else float("inf"),
        sloppy_share=round(sum(1 for v in verdicts if v["agent_id"] in sloppy) / len(verdicts), 4)
        if verdicts else 0.0,
        sloppy_retired=sum(1 for a in sloppy if status.get(a) == "retired"),
        good_retired=sum(1 for a in names if a not in sloppy and status.get(a) == "retired"),
    )


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _agg(vals: list) -> tuple:
    return statistics.fmean(vals), min(vals), max(vals)


def _fmt(vals: list, nd: int = 1) -> str:
    m, lo, hi = _agg(vals)
    if all(float(v).is_integer() for v in vals) and nd <= 1:
        cell = f"{m:.1f}" if not float(m).is_integer() else f"{int(m)}"
        return cell if lo == hi else f"{cell} ({int(lo)}-{int(hi)})"
    return f"{m:.{nd}f}" if lo == hi else f"{m:.{nd}f} ({lo:.{nd}f}-{hi:.{nd}f})"


def _table(headers: list, rows: list) -> str:
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    out = ["  ".join(str(h).rjust(w[i]) if i else str(h).ljust(w[i]) for i, h in enumerate(headers)),
           "  ".join("-" * x for x in w)]
    for r in rows:
        out.append("  ".join(str(c).rjust(w[i]) if i else str(c).ljust(w[i]) for i, c in enumerate(r)))
    return "\n".join(out)


A_COLS = [("done", "done", 1), ("lost", "lost", 1), ("stale commits acc", "stale_commits_accepted", 1),
          ("stale mem acc", "stale_memory_writes_accepted", 1), ("stale rejected", "stale_rejected", 1),
          ("done twice", "done_twice", 1), ("wrong acc", "wrong_accepted", 1),
          ("corrupt suppliers", "corrupt_suppliers", 1), ("tasks/s", "throughput", 1),
          ("redone attempts", "redone_attempts", 1), ("failed checks", "verify_failed", 1),
          ("resumed", "resumed", 1)]

B_COLS = [("1st-try pass", "first_pass_rate", 3), ("attempts/verified", "attempts_per_verified", 3),
          ("cost/pass", "cost_per_pass", 0), ("sloppy share", "sloppy_share", 3),
          ("sloppy retired", "sloppy_retired", 1), ("good retired", "good_retired", 1),
          ("done", "done", 1)]


def table_a(results: list) -> str:
    groups: dict = {}
    for r in results:
        groups.setdefault((r["mode"], r["workers"]), []).append(r)
    rows = []
    for (mode, w), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "fenced", kv[0][1])):
        rows.append([f"{mode} x{w}", f"{rs[0]['tasks']}"] + [_fmt([r[k] for r in rs], nd) for _, k, nd in A_COLS])
    return _table(["run", "tasks"] + [h for h, _, _ in A_COLS], rows)


def table_b(results: list) -> str:
    groups: dict = {}
    for r in results:
        groups.setdefault((r["routing"], r["workers"]), []).append(r)
    rows = []
    for (routing, w), rs in sorted(groups.items()):
        rows.append([f"{routing} x{w} ({rs[0]['sloppy']} sloppy)", f"{rs[0]['tasks']}"]
                    + [_fmt([r[k] for r in rs], nd) for _, k, nd in B_COLS])
    return _table(["routing", "tasks"] + [h for h, _, _ in B_COLS], rows)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="Polis benchmark: coordination under faults, and CV routing")
    ap.add_argument("--part", choices=["A", "B", "both"], default="both")
    ap.add_argument("--workers", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--fault-rate", type=float, default=0.1)
    ap.add_argument("--tasks", type=int, default=200)
    ap.add_argument("--months", type=int, default=4, help="Part A: months chained per supplier")
    ap.add_argument("--modes", nargs="+", choices=["fenced", "naive"], default=["fenced", "naive"])
    ap.add_argument("--routing", nargs="+", choices=["cv", "random"], default=["cv", "random"])
    ap.add_argument("--routing-workers", type=int, nargs="+", default=[16])
    ap.add_argument("--sloppy-frac", type=float, default=0.25)
    ap.add_argument("--error-rate", type=float, default=0.6)
    ap.add_argument("--lease-ttl", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--db-dir", default=None, help="where the per-run SQLite files go (default: system temp)")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    t_all = time.time()
    res_a, res_b = [], []
    if a.part in ("A", "both"):
        for w in a.workers:
            for mode in a.modes:
                for seed in range(a.seeds):
                    r = run_faults(w, a.fault_rate, a.tasks, mode, seed, months=a.months,
                                   lease_ttl=a.lease_ttl, db_dir=a.db_dir)
                    res_a.append(r)
                    print(f"  A {mode:<6} workers={w:<3} seed={seed}  done {r['done']}/{r['tasks']}"
                          f"  lost {r['lost']}  stale acc {r['stale_commits_accepted']}"
                          f"  corrupt {r['corrupt_suppliers']}  {r['seconds']}s", file=sys.stderr, flush=True)
        print(f"\nPart A: coordination under faults (fault rate {a.fault_rate}, lease TTL {a.lease_ttl}s, "
              f"{a.months} chained months, {a.seeds} seed(s); mean (min-max))\n")
        print(table_a(res_a))
    if a.part in ("B", "both"):
        for w in a.routing_workers:
            for routing in a.routing:
                for seed in range(a.seeds):
                    r = run_routing(w, routing, a.tasks, seed, a.sloppy_frac, a.error_rate, db_dir=a.db_dir)
                    res_b.append(r)
                    print(f"  B {routing:<6} workers={w:<3} seed={seed}  first-pass {r['first_pass_rate']}"
                          f"  attempts/verified {r['attempts_per_verified']}  {r['seconds']}s",
                          file=sys.stderr, flush=True)
        print(f"\nPart B: routing by CV vs random ({a.sloppy_frac:.0%} sloppy at error rate {a.error_rate}, "
              f"{a.seeds} seed(s); mean (min-max))\n")
        print(table_b(res_b))
    print(f"\ntotal {time.time() - t_all:.1f}s")
    if a.csv:
        rows = res_a + res_b
        keys: list = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys, restval="")
            wr.writeheader()
            wr.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
