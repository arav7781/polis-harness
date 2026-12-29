"""Discovery: learned supplier facts mined from finished GST tasks (synthetic data)."""

from __future__ import annotations

import json

import pytest

from polis import gst as G
from polis.board import Board
from polis.identity import Registry
from polis.store import Store

store_mod = pytest.importorskip("polis.lex.store")
pytest.importorskip("polis.lex.runtime")

from polis.lex import discovery as D  # noqa: E402


def test_invoice_format():
    assert D.invoice_format("INV-0012") == "INV-<n:04>"
    assert D.invoice_format("inv/12") == "inv/<n>"
    assert D.invoice_format("INV 0100") == "INV <n:04>"
    assert D.invoice_format("Inv-00054") == "Inv-<n:05>"
    assert D.invoice_format("INV4") == "INV<n>"
    assert D.invoice_format("0") == "<n>"


@pytest.fixture
def world(tmp_path):
    s = Store(str(tmp_path / "polis.db"))
    reg = Registry(s)
    board = Board(s, reg, lease_ttl=30.0)
    aid = reg.create_root("worker", ["task:*", "memory"], 100.0, agent_id="w1")
    ident = reg.wake(aid)
    yield s, board, ident
    s.close()


def run_month(board, ident, data, period, fail=()):
    """Post and finish every task of ``period`` with the reference reconciler."""
    pending: dict = {}
    for g in data["suppliers"]:
        board.post("gst.reconcile", data["tasks"][(g, period)], task_id=G.task_id(g, period))
    while True:
        lease = board.claim(ident)
        if lease is None:
            break
        g = lease.payload["gstin"]
        result, pending[g] = G.reconcile(lease.payload, run_month.memory.get(g, {}))
        run_month.memory[g] = pending[g]
        board.submit(ident, lease, {"output": f"Done.\n```json\n{json.dumps(result)}\n```"})
        with board.store.tx() as c:
            board.settle(c, lease.task_id, lease.fence, lease.task_id not in fail)
        if lease.task_id in fail:
            board.fail(lease.task_id, "rejected by the verifier (test)")


def expected(data, periods):
    out = {}
    for g in data["suppliers"]:
        late, invoices = set(), 0
        for p in periods:
            invoices += len(data["tasks"][(g, p)]["register"])
            late.update(data["truth"][(g, p)]["late_cleared"])
        out[g] = round(len(late) / invoices, 4)
    return out


def test_discover_without_governance(world):
    s, board, ident = world
    lex = store_mod.LexStore(s)
    data = G.generate(seed=4, suppliers=5, months=2)
    run_month.memory = {}
    p1, p2 = data["periods"]
    run_month(board, ident, data, p1)
    run_month(board, ident, data, p2)
    reports = D.discover_gst(lex, board)
    assert len(reports) == 10 and all(r.ok for r in reports)
    rates = expected(data, [p1, p2])
    for g in data["suppliers"]:
        fmt = lex.get(f"gst/supplier/{g}/invoice_formats")
        assert fmt.status == "active" and fmt.tier == "learned" and fmt.kind == "fact"
        assert "INV-<n:04>" in fmt.spec["value"]["formats"]
        assert fmt.spec["value"]["formats"][0] == "INV-<n:04>"
        want = {D.invoice_format(b["inv"]) for p in (p1, p2) for b in data["tasks"][(g, p)]["gstr2b"]}
        assert set(fmt.spec["value"]["formats"]) == want
        task_refs = sorted(x.ref for x in fmt.sources if x.kind == "task")
        assert task_refs == sorted([G.task_id(g, p1), G.task_id(g, p2)])
        late = lex.get(f"gst/supplier/{g}/late_rate")
        assert late.spec["value"] == rates[g] and late.spec["value"] > 0  # every supplier files one late
        assert late.author == D.AUTHOR
    # idempotent: nothing new to write
    assert D.discover_gst(lex, board) == []
    assert D.discover_gst(lex, board.tasks()) == []
    assert lex.latest(f"gst/supplier/{data['suppliers'][0]}/late_rate").version == 1


def test_discover_through_governance_and_update(world):
    gov_mod = pytest.importorskip("polis.lex.governance")
    s, board, ident = world
    lex = store_mod.LexStore(s)
    gov = gov_mod.Governance(lex)
    data = G.generate(seed=8, suppliers=3, months=2)
    run_month.memory = {}
    p1, p2 = data["periods"]
    run_month(board, ident, data, p1)
    reports = D.discover_gst(lex, board, gov)
    assert len(reports) == 6 and all(r.ok for r in reports), [r.errors for r in reports]
    g = data["suppliers"][0]
    first = lex.latest(f"gst/supplier/{g}/late_rate")
    # a learned fact that passes its checks is verified and (default policy) active
    assert first.tier == "verified" and first.status == "active" and first.author == D.AUTHOR
    assert first.spec["value"] == 0.0  # nothing cleared yet: the late invoice arrives next month
    assert [x.ref for x in first.sources if x.kind == "task"] == [G.task_id(g, p1)]
    assert D.discover_gst(lex, board, gov) == []

    run_month(board, ident, data, p2)
    again = D.discover_gst(lex, board, gov)
    assert {r.key for r in again} >= {f"gst/supplier/{x}/late_rate" for x in data["suppliers"]}
    newer = lex.latest(f"gst/supplier/{g}/late_rate")
    assert newer.version == 2 and newer.spec["value"] == expected(data, [p1, p2])[g]
    assert sorted(x.ref for x in newer.sources if x.kind == "task") == sorted([G.task_id(g, p1), G.task_id(g, p2)])
    assert D.discover_gst(lex, board, gov) == []


def test_only_done_tasks_count(world):
    s, board, ident = world
    lex = store_mod.LexStore(s)
    data = G.generate(seed=2, suppliers=2, months=1)
    run_month.memory = {}
    p = data["periods"][0]
    failed = G.task_id(data["suppliers"][0], p)
    run_month(board, ident, data, p, fail={failed})
    D.discover_gst(lex, board)
    assert lex.latest(f"gst/supplier/{data['suppliers'][0]}/invoice_formats") is None
    assert lex.latest(f"gst/supplier/{data['suppliers'][1]}/invoice_formats") is not None
    # plain rows work too; other task types and unfinished rows are ignored
    rows = [{"task_id": "x", "type": "other", "state": "done", "payload": {}, "result": None},
            {"task_id": "y", "type": "gst.reconcile", "state": "open",
             "payload": data["tasks"][(data["suppliers"][0], p)], "result": None}]
    assert D.discover_gst(lex, rows) == []
