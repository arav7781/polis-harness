import pytest

from polis import Board, Rejected
from tests.conftest import worker


def test_claim_heartbeat_submit(board, reg, clock):
    s = worker(reg)
    board.post("x", {"n": 1}, task_id="t1")
    lease = board.claim(s)
    assert lease.task_id == "t1" and lease.fence == 1 and lease.payload == {"n": 1}
    clock.advance(4)
    lease = board.heartbeat(s, lease)
    clock.advance(4)  # 8s after claim, but the heartbeat extended it
    assert board.submit(s, lease, {"ok": True}, cost=1.0) == "accepted"
    t = board.task("t1")
    assert t["state"] == "submitted" and t["result"] == {"ok": True}
    assert board.claim(s) is None


def test_zombie_commit_is_fenced(board, reg, clock, store):
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    clock.advance(6)  # a froze; its lease ran out
    lb = board.claim(b)
    assert lb.task_id == "t1" and lb.fence == la.fence + 1
    with pytest.raises(Rejected) as e:
        board.submit(a, la, {"from": "zombie"})
    assert e.value.reason == "fenced"
    assert board.submit(b, lb, {"from": "b"}) == "accepted"
    with pytest.raises(Rejected):  # still fenced after b's commit
        board.submit(a, la, {"from": "zombie"})
    assert board.task("t1")["result"] == {"from": "b"}
    assert store.count_events("stale_rejected") == 2
    assert store.count_events("reclaimed") == 1


def test_expired_lease_cannot_commit_even_if_nobody_took_over(board, reg, clock):
    a = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    clock.advance(6)
    with pytest.raises(Rejected) as e:
        board.submit(a, la, {})
    assert e.value.reason == "expired"


def test_duplicate_commit_is_a_no_op(board, reg, store):
    a = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    assert board.submit(a, la, {"v": 1}, cost=2) == "accepted"
    assert board.submit(a, la, {"v": 1}, cost=2) == "duplicate"
    assert reg.get("a")["spent"] == 2  # charged once
    with pytest.raises(Rejected):  # a different result under the same fence is not a duplicate
        board.submit(a, la, {"v": 2})


def test_post_is_idempotent(board):
    board.post("x", {"a": 1}, task_id="t1")
    board.post("x", {"a": 2}, task_id="t1")
    assert len(board.tasks()) == 1 and board.task("t1")["payload"] == {"a": 1}


def test_backpressure(store, reg):
    board = Board(store, reg, lease_ttl=5, max_in_flight=2)
    ws = [worker(reg, f"w{i}") for i in range(3)]
    for i in range(5):
        board.post("x", {}, task_id=f"t{i}")
    assert board.claim(ws[0]) and board.claim(ws[1])
    assert board.claim(ws[2]) is None
    assert store.count_events("backpressure") == 1


def test_capabilities_limit_task_types(board, reg):
    s = worker(reg, "g", caps=("task:gst.*",))
    board.post("other", {}, task_id="t1")
    board.post("gst.reconcile", {}, task_id="t2")
    assert board.claim(s).task_id == "t2"


def test_no_budget_no_claim(board, reg):
    s = worker(reg, "a", budget=1.0)
    board.post("x", {}, task_id="t1")
    board.post("x", {}, task_id="t2")
    l1 = board.claim(s)
    with pytest.raises(Rejected) as e:
        board.submit(s, l1, {}, cost=5.0)
    assert e.value.reason == "over_budget"
    assert board.task("t1")["state"] == "open"
    with pytest.raises(Rejected):
        board.claim(s)


def test_reap_returns_expired_claims(board, reg, clock):
    a = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    board.claim(a)
    clock.advance(10)
    assert board.reap() == 1
    assert board.task("t1")["state"] == "open"


def test_assignment_reserves_then_lapses(board, reg, clock):
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    assert board.assign("t1", "b", ttl=3)
    assert board.claim(a) is None
    clock.advance(4)  # b never came
    assert board.claim(a).task_id == "t1"


def test_naive_board_lets_zombie_overwrite(store, reg, clock):
    """What plain lock files do: the comparison the benchmark measures."""
    board = Board(store, reg, lease_ttl=5, fencing=False)
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    la = board.claim(a)
    clock.advance(6)
    lb = board.claim(b)
    assert board.submit(b, lb, {"from": "b"}) == "accepted"
    assert board.submit(a, la, {"from": "zombie"}) == "accepted"
    assert board.task("t1")["result"] == {"from": "zombie"}
    assert store.count_events("stale_accepted") == 1


def test_fence_only_rises_over_many_reclaims(board, reg, clock):
    ws = [worker(reg, f"w{i}") for i in range(10)]
    board.post("x", {}, task_id="t1")
    fences = []
    for w in ws:
        fences.append(board.claim(w).fence)
        clock.advance(6)
    assert fences == sorted(fences) and len(set(fences)) == len(fences)
