import pytest

from polis.identity import IdentityError, caps_within, has_cap
from tests.conftest import worker


def test_wake_bumps_epoch_and_kills_old_copy(reg, board):
    s1 = worker(reg, "a")
    board.post("x", {}, task_id="t1")
    lease = board.claim(s1)
    s2 = reg.wake("a")  # a second copy of the same identity starts
    assert s2.epoch == s1.epoch + 1
    from polis import Rejected
    with pytest.raises(Rejected) as e:
        board.heartbeat(s1, lease)
    assert e.value.reason == "stale_epoch"
    with pytest.raises(Rejected):
        board.submit(s1, lease, {"r": 1})
    with pytest.raises(Rejected):
        board.claim(s1)


def test_capability_wildcards():
    assert has_cap(["task:*"], "task:gst.reconcile")
    assert not has_cap(["task:gst.*"], "task:other")
    assert caps_within(["task:gst.*"], ["task:*", "spawn"])
    assert not caps_within(["task:*"], ["task:gst.*"])
    assert not caps_within(["verify"], ["task:*"])


def test_spawn_only_narrows(reg):
    root = reg.create_root("planner", ["task:*", "spawn"], 100.0, agent_id="p")
    ps = reg.wake(root)
    c1 = reg.spawn(ps, "worker", ["task:gst.*"], 60.0)
    with pytest.raises(IdentityError):
        reg.spawn(ps, "worker", ["verify"], 10.0)  # wider capability
    with pytest.raises(IdentityError):
        reg.spawn(ps, "worker", ["task:gst.*"], 50.0)  # 60 + 50 > 100
    c2 = reg.spawn(ps, "worker", ["task:gst.*"], 40.0)
    kids = [reg.get(c1), reg.get(c2)]
    assert sum(k["budget"] for k in kids) <= reg.get(root)["budget"]
    assert all(k["depth"] == 1 and k["parent_id"] == root for k in kids)


def test_child_without_spawn_cannot_spawn(reg):
    root = reg.create_root("planner", ["task:*", "spawn"], 10.0, agent_id="p")
    child = reg.spawn(reg.wake(root), "worker", ["task:*"], 5.0)
    with pytest.raises(IdentityError):
        reg.spawn(reg.wake(child), "worker", ["task:*"], 1.0)


def test_depth_limit(store):
    from polis import Registry
    reg = Registry(store, max_depth=2)
    a = reg.create_root("p", ["task:*", "spawn"], 100.0, agent_id="a")
    b = reg.spawn(reg.wake(a), "p", ["task:*", "spawn"], 50.0)
    c = reg.spawn(reg.wake(b), "p", ["task:*", "spawn"], 20.0)
    with pytest.raises(IdentityError):
        reg.spawn(reg.wake(c), "p", ["task:*"], 5.0)


def test_orphans_reaped_with_their_leases(reg, board, clock):
    root = reg.create_root("planner", ["task:*", "spawn"], 100.0, agent_id="p")
    ps = reg.wake(root)
    child = reg.spawn(ps, "worker", ["task:*", "spawn"], 50.0, ttl=10)
    grandchild = reg.spawn(reg.wake(child), "worker", ["task:*"], 10.0, ttl=60)
    assert reg.get(grandchild)["deadline"] <= reg.get(child)["deadline"]
    gs = reg.wake(grandchild)
    board.post("x", {}, task_id="t1")
    assert board.claim(gs).task_id == "t1"
    clock.advance(11)
    reaped = reg.reap_orphans()
    assert set(reaped) == {child, grandchild}
    assert board.task("t1")["state"] == "open"
    with pytest.raises(IdentityError):
        reg.wake(grandchild)
