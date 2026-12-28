"""Fault injection on real OS processes: kill -9, SIGSTOP/SIGCONT, two live
copies of one identity, duplicate commits. Each test runs a small fleet."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from polis import demo
from polis.board import Board
from polis.identity import Registry
from polis.store import Store

ROOT = str(Path(__file__).resolve().parent.parent)
pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="needs POSIX signals")


def test_polis_survives_kill_and_freeze(tmp_path):
    r = demo.run(workers=6, suppliers=12, months=2, lease=0.8, work=0.25,
                 db=str(tmp_path / "fenced.db"), quiet=True)
    assert r["invariants_hold"]
    assert r["not_done"] == 0 and r["wrong_results"] == 0
    assert r["stale_commits_rejected"] >= 1 and r["stale_commits_accepted"] == 0
    assert r["stale_memory_writes_accepted"] == 0 and r["suppliers_with_corrupted_memory"] == 0
    assert r["reclaimed"] >= 2
    assert r["duplicate_commits_ignored"] >= 1
    assert r["resumed_from_checkpoint"] >= 1


def test_plain_locks_let_the_zombie_corrupt_memory(tmp_path):
    r = demo.run(workers=6, suppliers=12, months=2, lease=0.8, work=0.25, naive=True,
                 db=str(tmp_path / "naive.db"), quiet=True)
    assert r["stale_commits_accepted"] >= 1
    assert r["suppliers_with_corrupted_memory"] >= 1
    assert not r["invariants_hold"]


def test_second_live_copy_shuts_the_first_out(tmp_path):
    from polis import gst
    from polis.server import BoardServer, wake_ticket
    db = str(tmp_path / "p.db")
    store = Store(db)
    reg = Registry(store)
    reg.create_root("worker", ["task:gst.*"], 1000.0, agent_id="w")
    board = Board(store, reg)
    data = gst.generate(suppliers=1, months=1)
    for (g, p), payload in data["tasks"].items():
        board.post("gst.reconcile", payload, task_id=gst.task_id(g, p))
    secret = os.urandom(32)
    server = BoardServer(db, secret, lease_ttl=0.6).start()
    host, port = server.address
    env = {**os.environ, "POLIS_WAKE_TICKET": wake_ticket(secret, "w")}

    def start(ticket_env=env):
        return subprocess.Popen([sys.executable, "-m", "polis.worker", "--connect", f"{host}:{port}",
                                 "--agent", "w", "--lease", "0.6", "--work", "2"], cwd=ROOT, env=ticket_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        intruder = start({**os.environ, "POLIS_WAKE_TICKET": "forged"})
        assert "bad_ticket" in intruder.communicate(timeout=20)[0]
        first = start()
        deadline = time.time() + 10
        while time.time() < deadline and board.counts()["claimed"] == 0:
            time.sleep(0.05)
        second = start()  # same identity, new process: epoch 2
        out1, _ = first.communicate(timeout=20)
        assert "stale_epoch" in out1
        deadline = time.time() + 20
        while time.time() < deadline and board.counts()["submitted"] == 0:
            time.sleep(0.05)
        second.terminate()
        second.communicate(timeout=10)
    finally:
        server.stop()
    t = board.tasks()[0]
    assert t["result_by"] == "w" and t["state"] == "submitted"
    assert store.count_events("protocol_rejected") >= 1
    assert reg.get("w")["epoch"] == 2
