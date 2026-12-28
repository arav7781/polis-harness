import pytest

from polis import Board, Registry, Rejected, Store
from polis.memory import Conflict, Memory
from tests.conftest import worker


def test_versions_are_kept_and_cite_what_they_replace(store, reg, board):
    m = Memory(store, board)
    a = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    f1 = m.put(a, la, "k", {"v": 1}, 0, {"doc": "register"})
    f2 = m.put(a, la, "k", {"v": 2}, 1, {"doc": "2b"})
    assert (f1.version, f2.version, f2.replaces) == (1, 2, 1)
    assert m.get("k").value == {"v": 2} and m.get("k", 1).value == {"v": 1}
    assert [f.value for f in m.history("k")] == [{"v": 1}, {"v": 2}]


def test_racing_writers_get_a_conflict_not_a_silent_overwrite(store, reg, board):
    m = Memory(store, board)
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    board.post("x", {}, task_id="t2")
    la, lb = board.claim(a), board.claim(b)
    m.put(a, la, "supplier/S1/status", "matched", 0, {"task": "t1"})
    with pytest.raises(Conflict) as e:
        m.put(b, lb, "supplier/S1/status", "mismatch", 0, {"task": "t2"})
    assert e.value.current.value == "matched"
    merged = m.update(b, lb, "supplier/S1/status", lambda old: f"{old}+reviewed", {"task": "t2"})
    assert merged.value == "matched+reviewed" and merged.replaces == 1
    assert store.count_events("memory_conflict") == 1


def test_zombie_memory_write_is_fenced(store, reg, board, clock):
    m = Memory(store, board)
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    clock.advance(6)
    lb = board.claim(b)
    m.put(b, lb, "k", "fresh", 0, {"task": "t1"})
    with pytest.raises(Rejected):
        m.put(a, la, "k", "stale", 1, {"task": "t1"})
    assert m.get("k").value == "fresh"


def test_writes_need_a_lease_or_seed_capability(store, reg, board):
    m = Memory(store, board)
    a = worker(reg, "a")
    with pytest.raises(Rejected):
        m.put(a, None, "k", 1, 0, {"doc": "x"})
    loader = reg.wake(reg.create_root("loader", ["memory:seed"], 1.0, agent_id="loader"))
    assert m.put(loader, None, "k", 1, 0, {"doc": "x"}).version == 1
    with pytest.raises(ValueError):
        m.put(loader, None, "k2", 1, 0, None)  # no source


def test_memory_survives_restart(tmp_path, clock):
    path = str(tmp_path / "p.db")
    s1 = Store(path, clock=clock)
    r1 = Registry(s1)
    b1 = Board(s1, r1)
    loader = r1.wake(r1.create_root("loader", ["memory:seed"], 1.0, agent_id="loader"))
    Memory(s1, b1).put(loader, None, "gst/S1/2026-11/pending", ["INV-7"], 0, {"doc": "gstr2b-2026-11"})
    s1.close()
    s2 = Store(path, clock=clock)  # a new harness process, months later
    m2 = Memory(s2, Board(s2, Registry(s2)))
    f = m2.get("gst/S1/2026-11/pending")
    assert f.value == ["INV-7"] and f.source == {"doc": "gstr2b-2026-11"}
    assert list(m2.latest("gst/S1/")) == ["gst/S1/2026-11/pending"]
