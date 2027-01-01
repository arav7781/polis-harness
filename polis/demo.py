"""The crash and freeze demo.

    python -m polis.demo                 # fenced board (Polis)
    python -m polis.demo --naive         # the same run on plain locks

Starts a fleet of worker processes on synthetic GST reconciliation for two
months, then injects faults at the coordination level:

* kill -9 one worker mid-task, then restart its identity in a new process
  (a new epoch), which picks up from the task journal;
* SIGSTOP another worker mid-task and keep it frozen until both months are
  finished, then SIGCONT it. It wakes up holding a month-old view and tries
  to write its memory and commit. Polis rejects both as fenced. Plain locks
  accept them, and the supplier's remembered late filings are silently
  rolled back;
* one worker kills itself after checkpointing its first task but before
  committing; its successor commits from the journal without redoing it;
* one worker sends every commit twice (idempotence);
* one sloppy worker gets many answers wrong, so the CV routes work away
  from it and the verifier retires it.

The run ends with an audit of the invariants in docs/SPEC.md.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import gst
from .audit import audit, print_report
from .board import Board
from .cv import CV, Router
from .identity import Registry
from .journal import Journal
from .memory import Memory
from .server import BoardServer, wake_ticket
from .store import Store
from .verifier import Verifier


def _log(msg: str) -> None:
    print(f"\033[1m[harness]\033[0m {msg}", flush=True)


class Fleet:
    def __init__(self, address, secret: bytes, lease: float, work: float, quiet: bool):
        self.address, self.secret, self.lease, self.work, self.quiet = address, secret, lease, work, quiet
        self.procs: dict[str, subprocess.Popen] = {}
        self.extra: dict[str, list[str]] = {}

    def start(self, agent: str, *extra: str) -> None:
        host, port = self.address
        args = [sys.executable, "-m", "polis.worker", "--connect", f"{host}:{port}", "--agent", agent,
                "--lease", str(self.lease), "--work", str(self.work), *extra]
        self.extra[agent] = list(extra)
        out = subprocess.DEVNULL if self.quiet else None
        env = {**os.environ, "POLIS_WAKE_TICKET": wake_ticket(self.secret, agent)}
        self.procs[agent] = subprocess.Popen(args, stdout=out, stderr=None, env=env,
                                             cwd=str(Path(__file__).resolve().parent.parent))

    def all_dead(self, exclude=None) -> bool:
        return all(p.poll() is not None for a, p in self.procs.items() if a != exclude)

    def signal(self, agent: str, sig: int) -> None:
        os.kill(self.procs[agent].pid, sig)

    def stop_all(self) -> None:
        for p in self.procs.values():
            try:
                os.kill(p.pid, signal.SIGCONT)
                p.terminate()
            except ProcessLookupError:
                pass
        for p in self.procs.values():
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def holders(board: Board) -> dict[str, str]:
    """agent_id -> task_id for live claims."""
    now = board.store.now()
    return {t["holder"]: t["task_id"] for t in board.tasks("claimed")
            if t["lease_expires"] and t["lease_expires"] > now}


def wait_for(cond, timeout: float, step: float = 0.05) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return False


def run(workers: int = 16, suppliers: int = 48, months: int = 2, lease: float = 1.0, work: float = 0.4,
        naive: bool = False, db: str = "runs/demo.db", quiet: bool = False, seed: int = 7) -> dict:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        try:
            os.remove(db + suffix)
        except FileNotFoundError:
            pass
    data = gst.generate(seed=seed, suppliers=suppliers, months=months)
    store = Store(db)
    reg = Registry(store)
    cv = CV(store, reg, probation_tasks=1, min_attempts=4, retire_below=0.5)
    board = Board(store, reg, lease_ttl=lease, fencing=not naive, gate=cv.gate)
    memory = Memory(store, board, cas=not naive)
    journal = Journal(store, board)
    verifier = Verifier(store, reg, board, cv, journal, {"gst.reconcile": gst.make_check(data)})
    router = Router(board, cv)

    # The planner is the root identity; workers are spawned from it, so their
    # capabilities and budgets can only be narrower than its own.
    planner = reg.wake(reg.create_root("planner", ["task:gst.*", "spawn"], 10_000_000.0, agent_id="planner"))
    names = [reg.spawn(planner, "worker", ["task:gst.*"], 200_000.0, agent_id=f"w{i:02d}")
             for i in range(workers)]
    mode = "PLAIN LOCKS (comparison)" if naive else "POLIS (leases + fencing)"
    _log(f"mode: {mode}; {workers} workers spawned from the planner, {suppliers} suppliers x {months} months")

    secret = os.urandom(32)
    server = BoardServer(db, secret, lease_ttl=lease, fencing=not naive,
                         gate_factory=lambda st, rg: CV(st, rg, probation_tasks=1, min_attempts=4,
                                                        retire_below=0.5).gate).start()
    _log(f"board server listening on {server.address[0]}:{server.address[1]}; workers never open the database")
    fleet = Fleet(server.address, secret, lease, work, quiet)
    sloppy, dup, crasher = names[-1], names[-2], names[-3]
    for n in names:
        extra = []
        if n == sloppy:
            extra = ["--error-rate", "0.8"]
        elif n == dup:
            extra = ["--dup-submit"]
        elif n == crasher:
            extra = ["--crash-after-checkpoint"]
        fleet.start(n, *extra)

    stop = threading.Event()

    def verify_loop():
        v_store = Store(db)
        v_reg = Registry(v_store)
        v_cv = CV(v_store, v_reg, probation_tasks=1, min_attempts=4, retire_below=0.5)
        v_board = Board(v_store, v_reg, lease_ttl=lease, fencing=not naive, gate=v_cv.gate)
        v = Verifier(v_store, v_reg, v_board, v_cv, Journal(v_store, v_board),
                     {"gst.reconcile": gst.make_check(data)})
        v_router = Router(v_board, v_cv)
        while not stop.is_set():
            out = v.run_once()
            if out["retired"]:
                _log(f"verifier retired {out['retired']} agent(s) for a pass rate below the bar")
            v_board.reap()
            busy = set(holders(v_board))
            idle = [n for n in names if n not in busy]
            v_router.assign(idle, ttl=lease / 2)
            time.sleep(0.05)
        v_store.close()

    vt = threading.Thread(target=verify_loop, daemon=True)
    vt.start()
    t0 = time.time()
    killed = frozen = frozen_task = None
    fence_at_freeze = None
    try:
        for mi, p in enumerate(data["periods"]):
            ids = []
            for g in data["suppliers"]:
                payload = data["tasks"][(g, p)]
                ids.append(board.post("gst.reconcile", payload, task_id=gst.task_id(g, p)))
            _log(f"posted {len(ids)} tasks for {p}")
            if mi == 0:
                # wait for a moment when many tasks are in flight and two of the agents that
                # have no fault of their own hold one, then inject faults
                spared = (sloppy, dup, crasher)
                seen: dict = {}

                def ready():
                    seen.clear()
                    seen.update(holders(board))
                    return len(seen) >= 3 and sum(a not in spared for a in seen) >= 2
                if not wait_for(ready, 30):
                    raise RuntimeError("the workers did not pick up enough tasks within 30 s")
                h = dict(seen)
                cands = [a for a in h if a not in spared]
                killed, frozen = cands[0], cands[1]
                frozen_task = h[frozen]
                fence_at_freeze = board.task(frozen_task)["fence"]
                fleet.signal(killed, signal.SIGKILL)
                _log(f"FAULT kill -9 {killed} while it held {h[killed]}")
                fleet.signal(frozen, signal.SIGSTOP)
                _log(f"FAULT SIGSTOP {frozen} while it held {frozen_task} (fence {fence_at_freeze})")
                time.sleep(lease * 1.5)
                fleet.start(killed)
                _log(f"restarted identity {killed} in a new process (new epoch)")
            ok = wait_for(lambda: all(board.task(t)["state"] == "done" for t in ids)
                          or fleet.all_dead(exclude=frozen), 60)
            _log(f"{p}: {'all tasks verified' if ok else 'TIMED OUT'} ({time.time() - t0:.1f}s)")
            if mi == 0 and frozen_task:
                t = board.task(frozen_task)
                _log(f"{frozen_task} was reclaimed and finished by {t['result_by']} at fence {t['result_fence']}")
        # every month is done; now wake the zombie with its month-old view
        _log(f"SIGCONT {frozen}: it resumes believing it still holds {frozen_task} at fence {fence_at_freeze}")
        fleet.signal(frozen, signal.SIGCONT)
        wait_for(lambda: store.count_events("stale_rejected") > 0 or store.count_events("stale_accepted") > 0, 10)
        time.sleep(lease * 2)
        wait_for(lambda: board.counts()["submitted"] == 0, 10)
    finally:
        stop.set()
        vt.join(timeout=5)
        fleet.stop_all()
        server.stop()
    report = audit(store, data, board, memory, journal, cv)
    report.update(mode=mode, crasher=crasher, killed=killed, frozen=frozen, frozen_task=frozen_task, seconds=round(time.time() - t0, 1))
    print_report(report)
    store.close()
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Polis crash and freeze demo")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--suppliers", type=int, default=48)
    ap.add_argument("--months", type=int, default=2)
    ap.add_argument("--lease", type=float, default=1.0)
    ap.add_argument("--work", type=float, default=0.4)
    ap.add_argument("--naive", action="store_true", help="run on plain locks for comparison")
    ap.add_argument("--db", default="runs/demo.db")
    ap.add_argument("--quiet", action="store_true", help="hide worker output")
    a = ap.parse_args(argv)
    r = run(a.workers, a.suppliers, a.months, a.lease, a.work, a.naive, a.db, a.quiet)
    sys.exit(0 if r["invariants_hold"] or a.naive else 1)


if __name__ == "__main__":
    main()
