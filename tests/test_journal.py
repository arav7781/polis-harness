import sqlite3

import pytest

from polis import Rejected
from polis.journal import Journal
from tests.conftest import worker


def test_successor_resumes_from_last_checkpoint(store, reg, board, clock):
    j = Journal(store, board)
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {"items": [1, 2, 3, 4]}, task_id="t1")
    la = board.claim(a)
    j.append(a, la, "step", {"item": 1})
    j.append(a, la, "checkpoint", {"done": [1, 2]})
    j.append(a, la, "step", {"item": 3})
    clock.advance(6)  # a dies
    lb = board.claim(b)
    r = j.resume("t1")
    assert r["checkpoint"] == {"done": [1, 2]}
    assert r["steps"] == [{"kind": "step", "body": {"item": 3}, "by": "a"}]
    assert r["holders"] == [("a", 1)]
    j.append(b, lb, "step", {"item": 4})
    assert [e["fence"] for e in j.entries("t1")] == [1, 1, 1, 2]


def test_zombie_cannot_append(store, reg, board, clock):
    j = Journal(store, board)
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    clock.advance(6)
    board.claim(b)
    with pytest.raises(Rejected):
        j.append(a, la, "step", {"late": True})
    assert j.entries("t1") == []


def test_tampering_breaks_the_chain(store, reg, board, tmp_path):
    j = Journal(store, board)
    a = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    for i in range(3):
        j.append(a, la, "step", {"i": i})
    assert j.verify("t1")
    raw = sqlite3.connect(store.path)
    with pytest.raises(sqlite3.DatabaseError):  # the store refuses edits
        raw.execute("UPDATE journal SET body='{\"i\":99}' WHERE seq=2")
    raw.execute("DROP TRIGGER journal_append_only_update")  # someone forces it
    raw.execute("UPDATE journal SET body='{\"i\":99}' WHERE seq=2")
    raw.commit()
    assert not j.verify("t1")
    with pytest.raises(ValueError):
        j.resume("t1")


def test_failed_verdict_discards_the_checkpoint(store, reg, board):
    j = Journal(store, board)
    a = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    j.append(a, la, "checkpoint", {"result": "wrong"})
    with store.tx() as c:
        j.append_system(c, "t1", "verifier", 1, la.fence, "verdict", {"passed": False})
    r = j.resume("t1")
    assert r["checkpoint"] is None and r["holders"] == [("a", 1)]
