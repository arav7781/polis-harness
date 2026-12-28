import sqlite3

import pytest

from polis import Board, Rejected
from polis.cv import CV, Router
from polis.journal import Journal
from polis.verifier import Verifier
from tests.conftest import worker


def even_check(payload, result):
    return (result["answer"] == payload["n"] * 2, "doubled")


def setup(store, reg, **kw):
    cv = CV(store, reg, **kw)
    board = Board(store, reg, lease_ttl=5, gate=cv.gate)
    j = Journal(store, board)
    v = Verifier(store, reg, board, cv, j, {"double": even_check})
    return cv, board, j, v


def do(board, s, answer_fn, cost=1.0):
    lease = board.claim(s)
    if lease is None:
        return None
    board.submit(s, lease, {"answer": answer_fn(lease.payload["n"])}, cost=cost)
    return lease


def test_only_the_verifier_writes_cvs(store, reg):
    cv, board, j, v = setup(store, reg)
    w = worker(reg, "w")
    with store.tx() as c, pytest.raises(PermissionError):
        cv.record(c, w, "w", "t1", "double", "pass")
    raw = sqlite3.connect(store.path)
    board.post("double", {"n": 1}, task_id="t1")
    do(board, w, lambda n: n * 2)
    v.run_once()
    with pytest.raises(sqlite3.DatabaseError):
        raw.execute("UPDATE cv SET outcome='pass'")
    with pytest.raises(sqlite3.DatabaseError):
        raw.execute("DELETE FROM cv")
    assert cv.verify_entries()


def test_verdicts_land_on_the_cv_and_journal(store, reg):
    cv, board, j, v = setup(store, reg, probation_tasks=0)
    good, bad = worker(reg, "good"), worker(reg, "bad")
    for i in range(4):
        board.post("double", {"n": i}, task_id=f"t{i}")
    do(board, good, lambda n: n * 2, cost=2)
    do(board, bad, lambda n: n * 3 + 1, cost=1)
    assert v.run_once()["passed"] == 1
    assert board.counts()["done"] == 1 and board.counts()["open"] == 3  # the failure reopened
    g, b = cv.record_for("good").by_type["double"], cv.record_for("bad").by_type["double"]
    assert (g.passed, g.attempted, g.cost_per_pass) == (1, 1, 2.0)
    assert (b.passed, b.attempted) == (0, 1)
    verdicts = [e for t in ("t0", "t1") for e in j.entries(t) if e["kind"] == "verdict"]
    assert len(verdicts) == 2


def test_stale_commits_show_on_the_cv(store, reg, clock):
    cv, board, j, v = setup(store, reg, probation_tasks=0)
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("double", {"n": 5}, task_id="t1")
    la = board.claim(a)
    clock.advance(6)
    do(board, b, lambda n: n * 2)
    with pytest.raises(Rejected):
        board.submit(a, la, {"answer": 10})
    out = v.run_once()
    assert out["stale"] == 1
    assert cv.record_for("a").stale == 1
    assert v.run_once()["stale"] == 0  # copied once only


def test_probation_limits_new_agents(store, reg):
    cv, board, j, v = setup(store, reg, probation_tasks=2)
    n = worker(reg, "new")
    board.post("double", {"n": 1}, task_id="risky", probation_ok=False)
    board.post("double", {"n": 2}, task_id="safe1")
    board.post("double", {"n": 3}, task_id="safe2")
    first = board.claim(n)
    assert first.task_id == "safe1"
    assert board.claim(n) is None  # one at a time while on probation
    board.submit(n, first, {"answer": 4})
    v.run_once()
    second = do(board, n, lambda x: x * 2)
    assert second.task_id == "safe2"
    v.run_once()
    assert not cv.on_probation("new")
    assert board.claim(n).task_id == "risky"


def test_bad_agents_are_retired(store, reg):
    cv, board, j, v = setup(store, reg, probation_tasks=0, min_attempts=3, retire_below=0.5)
    bad = worker(reg, "bad")
    for i in range(3):
        board.post("double", {"n": i}, task_id=f"t{i}")
        do(board, bad, lambda n: -1)
        v.run_once()
    assert reg.get("bad")["status"] == "retired"
    with pytest.raises(Rejected):
        board.claim(bad)


def test_router_sends_work_to_the_best_record(store, reg):
    cv, board, j, v = setup(store, reg, probation_tasks=0)
    good, bad = worker(reg, "good"), worker(reg, "bad")
    for i in range(3):  # build a record: good always right, bad always wrong
        board.post("double", {"n": i + 1}, task_id=f"g{i}")
        do(board, good, lambda n: n * 2)
        board.post("double", {"n": i + 1}, task_id=f"b{i}")
        do(board, bad, lambda n: n * 2 + 1)
        v.run_once()
    for t in board.tasks("open"):  # clear the reopened failures
        board.assign(t["task_id"], "good")
        do(board, good, lambda n: n * 2)
    v.run_once()
    assert board.counts()["open"] == 0
    assert cv.score("good", "double") > cv.score("bad", "double")
    board.post("double", {"n": 42}, task_id="next")
    assert Router(board, cv).assign(["bad", "good"]) == {"next": "good"}
    assert board.claim(bad) is None  # reserved for good
    assert board.claim(good).task_id == "next"


def test_cv_survives_restart(tmp_path, clock):
    from polis import Registry, Store
    path = str(tmp_path / "p.db")
    s1 = Store(path, clock=clock)
    r1 = Registry(s1)
    cv, board, j, v = setup(s1, r1, probation_tasks=0)
    w = worker(r1, "w")
    board.post("double", {"n": 3}, task_id="t1")
    do(board, w, lambda n: n * 2)
    v.run_once()
    s1.close()
    s2 = Store(path, clock=clock)
    cv2 = CV(s2, Registry(s2))
    assert cv2.record_for("w").by_type["double"].passed == 1
    assert cv2.verify_entries()
