"""Multi-process chaos on the board (marked ``chaos``).

Each seed starts a board server (polis.server.BoardServer) and a fleet of
worker processes (polis.worker) on synthetic GST reconciliation
(polis.gst), with the verifier running alongside, exactly as polis.demo
does. A driver then picks random moments and random live workers to

* SIGKILL (and restart the identity in a new process a little later, which
  starts a new epoch),
* SIGSTOP for a random time, sometimes for longer than the rest of the run,
  then SIGCONT (the zombie carries on with a stale lease and stale memory),
* start a second copy of an identity while the first still runs (the old
  epoch dies),

until every task is done. At the end it wakes every frozen worker, gives the
zombies time to try their stale commits and memory writes, and checks with
polis.audit plus its own queries:

* every task is done, exactly once (one passing verdict per task);
* the result each task holds was committed under its last claim's fence,
  and no stale commit or stale memory write was accepted;
* every supplier's remembered facts are correct (polis.gst.memory_errors);
* every journal chain verifies.

``POLIS_CHAOS_SEEDS`` sets the number of seeds (default 10; nightly 50).
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import threading
from pathlib import Path
import time

import pytest

from polis import gst
from polis.audit import audit
from polis.board import Board
from polis.cv import CV, Router
from polis.demo import Fleet, holders, wait_for
from polis.identity import Registry
from polis.journal import Journal
from polis.memory import Memory
from polis.server import BoardServer, wake_ticket
from polis.store import Store
from polis.verifier import Verifier

from .report import record

pytestmark = pytest.mark.chaos

REPO = str(Path(__file__).resolve().parents[2])

SEEDS = int(os.environ.get("POLIS_CHAOS_SEEDS", "10"))
WORKERS, SUPPLIERS, MONTHS = 6, 16, 2
LEASE, WORK = 0.5, 0.2
STALL = float(os.environ.get("POLIS_CHAOS_STALL", "120"))   # seconds without finishing a month = stuck


def _cv(store, reg):
    # never retire for a low pass rate: under this much chaos the stale
    # commits would otherwise retire everyone and the test would measure the CV
    return CV(store, reg, probation_tasks=1, min_attempts=4, retire_below=0.0)


class ChaosFleet(Fleet):
    """Keeps every process it ever started, so none outlives the test."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.all: list[subprocess.Popen] = []
        self.frozen: dict[int, float] = {}       # pid -> SIGCONT time

    log_dir = None

    def start(self, agent: str, *extra: str) -> None:
        host, port = self.address
        args = [sys.executable, "-m", "polis.worker", "--connect", f"{host}:{port}", "--agent", agent,
                "--lease", str(self.lease), "--work", str(self.work), *extra]
        log = open(os.path.join(self.log_dir, f"{agent}-{len(self.all)}.log"), "wb")
        env = {**os.environ, "POLIS_WAKE_TICKET": wake_ticket(self.secret, agent)}
        self.procs[agent] = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO)
        log.close()
        self.all.append(self.procs[agent])

    def diagnose(self) -> str:
        """Which processes are alive, frozen or dead, and any worker tracebacks."""
        out = []
        for i, p in enumerate(self.all):
            st = "frozen" if p.pid in self.frozen else ("alive" if p.poll() is None else f"exit {p.returncode}")
            out.append(f"{p.args[6]}#{i} pid {p.pid}: {st}")
        for f in sorted(os.listdir(self.log_dir)):
            text = open(os.path.join(self.log_dir, f), errors="replace").read()
            if "Traceback" in text:
                out.append(f"--- {f}\n" + text[text.index("Traceback"):][-1500:])
        return "\n".join(out)

    def live(self) -> list[str]:
        return [a for a, p in self.procs.items() if p.poll() is None and p.pid not in self.frozen]

    def stop_everything(self) -> None:
        for p in self.all:
            for sig in (signal.SIGCONT, signal.SIGKILL):
                try:
                    os.kill(p.pid, sig)
                except ProcessLookupError:
                    pass
        for p in self.all:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


def _chaos(fleet: ChaosFleet, rng: random.Random, stop: threading.Event, counts: dict, run_end: list) -> None:
    pending_restart: list[tuple[float, str]] = []
    while not stop.is_set():
        time.sleep(rng.uniform(0.03, 0.25))
        now = time.time()
        for pid, until in list(fleet.frozen.items()):
            if now >= until and until != float("inf"):
                try:
                    os.kill(pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                del fleet.frozen[pid]
        for item in list(pending_restart):
            if now >= item[0]:
                pending_restart.remove(item)
                fleet.start(item[1])
                counts["restarts"] += 1
        live = fleet.live()
        if len(live) <= 1:
            continue          # keep someone working so the run finishes
        agent = rng.choice(live)
        p = fleet.procs[agent]
        action = rng.choices(["kill", "freeze", "double", "nothing"], [3, 3, 1, 3])[0]
        try:
            if action == "kill":
                os.kill(p.pid, signal.SIGKILL)
                counts["kills"] += 1
                pending_restart.append((now + rng.uniform(0, 2 * LEASE), agent))
            elif action == "freeze":
                os.kill(p.pid, signal.SIGSTOP)
                counts["freezes"] += 1
                # one in five stays frozen until the run is over: a true zombie
                fleet.frozen[p.pid] = float("inf") if rng.random() < 0.2 else now + rng.uniform(0.1, 4 * LEASE)
            elif action == "double":
                fleet.start(agent)        # a second copy wakes: the first one's epoch is dead
                counts["restarts"] += 1
        except ProcessLookupError:
            pass


def run_seed(tmp_path, seed: int, naive: bool = False) -> tuple[dict, dict]:
    """One chaos run. ``naive`` turns fencing and memory compare-and-set off
    (plain locks), the control that shows these checks have teeth."""
    rng = random.Random(seed)
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = str(tmp_path / "polis.db")
    data = gst.generate(seed=seed, suppliers=SUPPLIERS, months=MONTHS)
    store = Store(db)
    reg = Registry(store)
    cv = _cv(store, reg)
    board = Board(store, reg, lease_ttl=LEASE, gate=cv.gate, fencing=not naive)
    memory = Memory(store, board, cas=not naive)
    journal = Journal(store, board)
    planner = reg.wake(reg.create_root("planner", ["task:gst.*", "spawn"], 1e9, agent_id="planner"))
    names = [reg.spawn(planner, "worker", ["task:gst.*"], 1e8, agent_id=f"w{i:02d}") for i in range(WORKERS)]
    secret = os.urandom(32)
    server = BoardServer(db, secret, lease_ttl=LEASE, fencing=not naive,
                         gate_factory=lambda st, rg: _cv(st, rg).gate).start()
    fleet = ChaosFleet(server.address, secret, LEASE, WORK, quiet=True)
    fleet.log_dir = str(tmp_path / "logs")
    os.makedirs(fleet.log_dir, exist_ok=True)
    counts = {"kills": 0, "freezes": 0, "restarts": 0}
    stop_verify, stop_chaos = threading.Event(), threading.Event()

    def verify_loop():
        v_store = Store(db)
        v_reg = Registry(v_store)
        v_cv = _cv(v_store, v_reg)
        v_board = Board(v_store, v_reg, lease_ttl=LEASE, gate=v_cv.gate, fencing=not naive)
        v = Verifier(v_store, v_reg, v_board, v_cv, Journal(v_store, v_board), {"gst.reconcile": gst.make_check(data)})
        router = Router(v_board, v_cv)
        while not stop_verify.is_set():
            v.run_once()
            v_board.reap()
            busy = set(holders(v_board))
            router.assign([n for n in names if n not in busy], ttl=LEASE / 2)
            time.sleep(0.05)
        v_store.close()

    t0 = time.time()
    vt = threading.Thread(target=verify_loop, daemon=True)
    ct = threading.Thread(target=_chaos, args=(fleet, rng, stop_chaos, counts, []), daemon=True)
    try:
        for n in names:
            fleet.start(n)
        vt.start()
        ct.start()
        all_ids = []
        for p in data["periods"]:
            ids = [board.post("gst.reconcile", data["tasks"][(g, p)], task_id=gst.task_id(g, p))
                   for g in data["suppliers"]]
            all_ids += ids
            ok = wait_for(lambda: all(board.task(t)["state"] == "done" for t in ids), STALL)
            if not ok and not naive:
                stuck = [{k: board.task(t)[k] for k in ("task_id", "state", "fence", "holder", "assigned_to",
                                                        "attempts", "lease_expires")}
                         for t in ids if board.task(t)["state"] != "done"]
                raise AssertionError(f"seed {seed}: {p} not finished: {board.counts()}\nstuck: {stuck}\n"
                                     f"now {store.now()}\n{fleet.diagnose()}")
        stop_chaos.set()
        ct.join(timeout=5)
        # wake every zombie and let it try its stale commit and memory write
        for pid in list(fleet.frozen):
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        fleet.frozen.clear()
        time.sleep(LEASE * 3)
        wait_for(lambda: board.counts()["submitted"] == 0, 15)
    finally:
        stop_chaos.set()
        stop_verify.set()
        vt.join(timeout=10)
        fleet.stop_everything()
        server.stop()

    rep = audit(store, data, board, memory, journal, cv)
    conn = store._conn()
    # done exactly once: one passing verdict per task
    passes: dict[str, int] = {}
    for row in conn.execute("SELECT task_id, body FROM journal WHERE kind='verdict'"):
        if json.loads(row["body"]).get("passed"):
            passes[row["task_id"]] = passes.get(row["task_id"], 0) + 1
    twice = {t: n for t, n in passes.items() if n != 1}
    # the accepted result was committed under the task's last claim
    stale_results = [t["task_id"] for t in board.tasks("done") if t["result_fence"] != t["fence"]]
    store.close()

    outcome = {"seed": seed, "tasks": rep["tasks"], "done": rep["done"], **counts,
               "stale_rejected": rep["stale_commits_rejected"] + rep["stale_memory_writes_rejected"],
               "stale_accepted": rep["stale_commits_accepted"] + rep["stale_memory_writes_accepted"],
               "memory_corrupted": rep["suppliers_with_corrupted_memory"], "reclaimed": rep["reclaimed"],
               "resumed": rep["resumed_from_checkpoint"], "seconds": round(time.time() - t0, 1),
               "twice": twice, "stale_results": stale_results, "expected": len(all_ids)}
    return rep, outcome


@pytest.mark.parametrize("seed", range(SEEDS))
def test_board_survives_random_kills_and_freezes(tmp_path, seed):
    rep, out = run_seed(tmp_path, seed)
    record("board_chaos", {k: v for k, v in out.items() if k not in ("twice", "stale_results")})
    assert rep["invariants_hold"], {k: rep[k] for k in rep if k != "cvs"}
    assert rep["done"] == out["expected"] == SUPPLIERS * MONTHS
    assert not out["twice"], out["twice"]
    assert not out["stale_results"]
    assert rep["stale_commits_accepted"] == 0 and rep["stale_memory_writes_accepted"] == 0
    assert rep["suppliers_with_corrupted_memory"] == 0, rep["corrupted_suppliers"]
    assert out["kills"] + out["freezes"] > 0, "the driver injected no faults"


def test_control_plain_locks_fail_the_same_checks(tmp_path):
    """The same chaos on plain locks (no fencing, no memory CAS) must break an
    invariant within a few seeds; otherwise the checks above prove nothing."""
    broken = []
    for seed in range(1000, 1004):
        rep, out = run_seed(tmp_path / str(seed), seed, naive=True)
        record("board_chaos_control", {k: v for k, v in out.items() if k not in ("twice", "stale_results")})
        if not rep["invariants_hold"] or out["twice"] or out["stale_results"]:
            broken.append(seed)
            break
    assert broken, "plain locks survived the chaos: the chaos is too gentle to test fencing"
