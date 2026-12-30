"""The board server (polis.server) over a real socket.

* Any line a client sends (random JSON, wrong shapes, forged or tampered
  envelopes, bad wake tickets) gets an ``ok: false`` reply and never takes
  the server down or changes the board.
* The real client (polis.server.Client) round-trips a whole task: wake,
  claim, heartbeat, submit, and a duplicate submit.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
from dataclasses import asdict, replace

import hypothesis.strategies as st
import pytest
from hypothesis import given

from polis.board import Board
from polis.identity import Registry, Session, new_key, pub_bytes
from polis.protocol import ProtocolError, make
from polis.server import BoardServer, Client, wake_ticket
from polis.store import Store

json_st = st.recursive(st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8),
                       lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=8), c, max_size=4),
                       max_leaves=12)


@pytest.fixture(scope="module")
def server():
    d = tempfile.TemporaryDirectory(prefix="polis-server-prop-")
    db = os.path.join(d.name, "polis.db")
    store = Store(db)
    reg = Registry(store)
    reg.create_root("worker", ["task:*"], 1e6, agent_id="w1")
    Board(store, reg).post("x", {"n": 1}, task_id="t1")
    secret = os.urandom(32)
    srv = BoardServer(db, secret, lease_ttl=30.0).start()
    yield srv, secret, store
    srv.stop()
    store.close()
    d.cleanup()


def _raw(addr, line: bytes) -> dict:
    with socket.create_connection(addr, timeout=10) as s:
        f = s.makefile("rwb")
        f.write(line.rstrip(b"\n") + b"\n")
        f.flush()
        return json.loads(f.readline())


def _session(srv, secret, agent="w1") -> tuple[Client, Session]:
    c = Client(*srv.address)
    key = new_key()
    r = c.request({"op": "wake", "agent_id": agent, "ticket": wake_ticket(secret, agent),
                   "pubkey": pub_bytes(key).hex()})
    assert r["ok"], r
    return c, Session(agent, r["epoch"], r["role"], frozenset(r["caps"]), key)


@given(req=json_st)
def test_random_requests_never_break_the_server(server, req):
    srv, secret, store = server
    before = store._conn().execute("SELECT state, fence FROM tasks WHERE task_id='t1'").fetchone()
    r = _raw(srv.address, json.dumps(req).encode())
    assert r["ok"] is False
    after = store._conn().execute("SELECT state, fence FROM tasks WHERE task_id='t1'").fetchone()
    assert tuple(before) == tuple(after)


@given(junk=st.binary(min_size=1, max_size=60).filter(lambda b: b"\n" not in b))
def test_garbage_lines_get_an_error_reply(server, junk):
    srv, _, _ = server
    r = _raw(srv.address, junk)
    assert r["ok"] is False


@given(field=st.sampled_from(["kind", "sender", "epoch", "task_id", "body", "msg_id"]), value=json_st)
def test_tampered_envelopes_are_refused(server, field, value):
    """Change one field of a correctly signed claim: the signature no longer
    matches, so the server must refuse it without acting."""
    srv, secret, store = server
    client, s = _session(srv, secret)
    env = make(s, "claim", {"types": ["nothing-real"]})
    bad = replace(env, **{field: value})
    if bad == env:
        return
    r = client.request({"envelope": asdict(bad)})
    assert r["ok"] is False


def test_bad_wake_ticket_is_refused(server):
    srv, secret, _ = server
    c = Client(*srv.address)
    r = c.request({"op": "wake", "agent_id": "w1", "ticket": wake_ticket(b"not the secret", "w1"),
                   "pubkey": pub_bytes(new_key()).hex()})
    assert r == {"ok": False, "reason": "bad_ticket"}


def test_client_round_trips_a_task(server):
    srv, secret, store = server
    client, s = _session(srv, secret)
    r = client.deliver(make(s, "claim", {"types": ["x"]}))
    assert r["ok"] and r["lease"]["task_id"] == "t1"
    lease = r["lease"]
    lb = {"fence": lease["fence"]}
    assert client.deliver(make(s, "heartbeat", lb, "t1"))["ok"]
    r = client.deliver(make(s, "submit", {**lb, "result": {"v": 1}, "cost": 0.0}, "t1"))
    assert r["ok"], r
    r2 = client.deliver(make(s, "submit", {**lb, "result": {"v": 1}, "cost": 0.0}, "t1"))
    assert r2["ok"] and r2.get("status") == "duplicate", r2
    # a second copy of the identity wakes: the first session's epoch is dead
    _, s2 = _session(srv, secret)
    assert s2.epoch == s.epoch + 1
    try:
        r3 = client.deliver(make(s, "heartbeat", lb, "t1"))
    except ProtocolError as e:
        r3 = {"ok": False, "reason": e.reason}
    assert r3["ok"] is False
