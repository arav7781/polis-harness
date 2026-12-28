from dataclasses import replace

import pytest

from polis.journal import Journal
from polis.memory import Memory
from polis.protocol import Bus, Envelope, ProtocolError, make
from tests.conftest import worker


@pytest.fixture
def bus(store, reg, board):
    return Bus(store, reg, board, Memory(store, board), Journal(store, board))


def test_signed_round_trip(bus, reg, board, store):
    s = worker(reg, "a")
    board.post("x", {"n": 1}, task_id="t1")
    r = bus.deliver(make(s, "claim"))
    lease = r["lease"]
    assert lease["task_id"] == "t1"
    body = {"fence": lease["fence"]}
    assert bus.deliver(make(s, "heartbeat", body, task_id="t1"))["ok"]
    assert bus.deliver(make(s, "journal", {**body, "kind": "step", "body": {"i": 1}}, task_id="t1"))["ok"]
    r = bus.deliver(make(s, "memory_put", {**body, "key": "k", "value": 1, "expected_version": 0,
                                          "source": {"task": "t1"}}, task_id="t1"))
    assert r == {"ok": True, "version": 1}
    r = bus.deliver(make(s, "memory_put", {**body, "key": "k", "value": 2, "expected_version": 0,
                                          "source": {"task": "t1"}}, task_id="t1"))
    assert r["reason"] == "conflict" and r["current"]["value"] == 1
    assert bus.deliver(make(s, "submit", {**body, "result": {"ok": 1}, "ref": ["k", 1]}, task_id="t1"))["status"] == "accepted"
    kinds = [e["kind"] for e in Journal(store, board).entries("t1")]
    assert kinds == ["msg:claim", "step", "msg:submit"]


def test_tampered_message_is_rejected(bus, reg, board):
    s = worker(reg, "a")
    env = make(s, "claim")
    bad = replace(env, body={"types": ["evil"]})
    with pytest.raises(ProtocolError) as e:
        bus.deliver(bad)
    assert e.value.reason == "bad_signature"
    assert Envelope.from_json(env.to_json()) == env


def test_forged_sender_is_rejected(bus, reg):
    a, b = worker(reg, "a"), worker(reg, "b")
    env = make(a, "claim")
    forged = replace(env, sender="b", epoch=b.epoch)
    with pytest.raises(ProtocolError) as e:
        bus.deliver(forged)
    assert e.value.reason == "bad_signature"


def test_old_copy_is_rejected_at_the_bus(bus, reg, store):
    old = worker(reg, "a")
    reg.wake("a")
    with pytest.raises(ProtocolError) as e:
        bus.deliver(make(old, "claim"))
    assert e.value.reason == "stale_epoch"
    assert store.count_events("protocol_rejected") == 1


def test_zombie_submit_via_bus_is_fenced(bus, reg, board, clock):
    a, b = worker(reg, "a"), worker(reg, "b")
    board.post("x", {}, task_id="t1")
    la = bus.deliver(make(a, "claim"))["lease"]
    clock.advance(6)
    lb = bus.deliver(make(b, "claim"))["lease"]
    assert lb["fence"] == la["fence"] + 1
    r = bus.deliver(make(a, "submit", {"fence": la["fence"], "result": {}}, task_id="t1"))
    assert r == {"ok": False, "reason": "fenced"}
