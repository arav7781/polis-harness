"""Task dependencies, giving up failed tasks, results and schema migration."""

import sqlite3

import pytest

from polis import Board, Rejected, Store
from polis.store import SCHEMA
from tests.conftest import worker


def _done(board, s, task_id=None, result=None):
    lease = board.claim(s)
    assert lease is not None and (task_id is None or lease.task_id == task_id)
    board.submit(s, lease, result if result is not None else {"t": lease.task_id})
    with board.store.tx() as c:
        board.settle(c, lease.task_id, lease.fence, True)
    return lease


def test_deps_order_chain(board, reg):
    s = worker(reg)
    board.post("x", {}, task_id="C", deps=["B"])
    board.post("x", {}, task_id="B", deps=["A"])
    board.post("x", {}, task_id="A")
    assert sorted(board.blocked()) == ["B", "C"]
    la = board.claim(s)
    assert la.task_id == "A"
    assert board.claim(worker(reg, "other")) is None  # B and C wait
    board.submit(s, la, {"a": 1})
    assert board.claim(worker(reg, "o2")) is None  # submitted is not done
    with board.store.tx() as c:
        board.settle(c, "A", la.fence, True)
    assert _done(board, s, "B").task_id == "B"
    assert _done(board, s, "C").task_id == "C"
    assert board.counts()["done"] == 3
    assert board.results(["A", "B", "C", "nope"]) == {"A": {"a": 1}, "B": {"t": "B"}, "C": {"t": "C"}}
    assert board.task("C")["deps"] == ["B"]


def test_unposted_dependency_blocks(board, reg):
    s = worker(reg)
    board.post("x", {}, task_id="B", deps=["A"])
    assert board.claim(s) is None
    board.post("x", {}, task_id="A")
    assert board.claim(s).task_id == "A"


def test_failed_dependency_blocks_dependants(board, reg):
    s = worker(reg)
    board.post("x", {}, task_id="A")
    board.post("x", {}, task_id="B", deps=["A"])
    board.post("x", {}, task_id="C", deps=["B"])
    board.post("x", {}, task_id="D")
    la = board.claim(s)
    assert board.fail("A", "gave up") == ["A"]
    with pytest.raises(Rejected):  # the lease died with the task
        board.submit(s, la, {})
    t = board.task("A")
    assert t["state"] == "failed" and t["fail_reason"] == "gave up"
    assert board.claim(s).task_id == "D"
    assert board.claim(worker(reg, "o")) is None
    assert board.dead() == ["B", "C"]
    assert board.counts()["failed"] == 1
    assert board.results(["A"]) == {}
    assert board.fail("A", "again") == []  # already failed
    assert board.store.count_events("failed") == 1


def test_fail_cascade_and_from_states(board, reg):
    board.post("x", {}, task_id="A")
    board.post("x", {}, task_id="B", deps=["A"])
    board.post("x", {}, task_id="C", deps=["B", "Z"])
    s = worker(reg)
    board.claim(s)
    assert board.fail("A", "r", from_states=("open",)) == []  # claimed, not open
    assert sorted(board.fail("A", "r", cascade=True)) == ["A", "B", "C"]
    assert board.task("C")["fail_reason"] == "dependency B failed"
    assert board.dead() == []


def test_self_and_cyclic_deps_refused(board):
    with pytest.raises(ValueError):
        board.post("x", {}, task_id="A", deps=["A"])
    board.post("x", {}, task_id="B", deps=["A"])
    with pytest.raises(ValueError):
        board.post("x", {}, task_id="A", deps=["B"])
    assert board.task("A") is None


def test_migration_of_old_database(tmp_path, clock):
    path = str(tmp_path / "old.db")
    old_tasks = (SCHEMA.split("CREATE TABLE IF NOT EXISTS tasks (")[1].split(");")[0])
    old_tasks = "\n".join(l for l in old_tasks.splitlines()
                          if not l.strip().startswith(("deps", "fail_reason")))
    old_tasks = old_tasks.rstrip().rstrip(",")
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE tasks ({old_tasks})")
    conn.execute("INSERT INTO tasks(task_id, type, payload, state, created_at, updated_at)"
                 " VALUES ('old', 'x', '{}', 'open', 1, 1)")
    conn.commit()
    cols = {r[1] for r in conn.execute("PRAGMA table_info(tasks)")}
    assert "deps" not in cols
    conn.close()

    store = Store(path, clock=clock)
    cols = {r[1] for r in store._conn().execute("PRAGMA table_info(tasks)")}
    assert {"deps", "fail_reason"} <= cols
    from polis import Registry
    reg = Registry(store)
    board = Board(store, reg)
    assert board.task("old")["deps"] == []
    board.post("x", {}, task_id="new", deps=["old"])
    s = worker(reg)
    assert board.claim(s).task_id == "old"
    store.close()
    Store(path, clock=clock).close()  # opening again is a no-op
