"""Tests for polis.plugins.tool_memory against the real store/board/memory/journal."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from polis.board import Board
from polis.identity import Registry
from polis.journal import Journal
from polis.kernel.services import ToolInvocation
from polis.kernel.types import ToolCall
from polis.memory import Memory
from polis.plugins import tool_memory
from polis.plugins.tool_memory import NO_CORE, NO_LEASE_PUT, Plugin
from polis.store import Store
from polis.testing import SimpleTools, make_ctx


class FakePolis:
    """Just the PolisCore methods tool_memory uses, over the real classes."""

    def __init__(self, store: Store):
        self.store = store
        self.registry = Registry(store)
        self.board = Board(store, self.registry, lease_ttl=5.0)
        self.memory = Memory(store, self.board)
        self.journal_store = Journal(store, self.board)
        self.cv = None

    async def memory_get(self, key: str) -> Any:
        return await asyncio.to_thread(self.memory.get, key)

    async def memory_put(self, identity, lease, key, value, expected_version, source):
        return await asyncio.to_thread(self.memory.put, identity, lease, key, value, expected_version, source)

    async def memory_latest(self, prefix: str) -> dict:
        return await asyncio.to_thread(self.memory.latest, prefix)

    async def journal(self, identity, lease, kind, body) -> dict:
        return await asyncio.to_thread(self.journal_store.append, identity, lease, kind, body)

    def counts(self) -> dict:
        return self.board.counts()


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    store = Store(str(tmp_path / "polis.db"), clock=clock)
    polis = FakePolis(store)
    yield SimpleNamespace(clock=clock, store=store, polis=polis)
    store.close()


def make_agent(polis: FakePolis, name: str, caps=("task:*",), lease=None):
    aid = polis.registry.create_root("worker", caps, 100.0, agent_id=name)
    ident = polis.registry.wake(aid)
    meta: dict = {}
    if lease is not None:
        meta["polis.lease"] = lease
    return SimpleNamespace(id=f"agent_{name}", identity=ident, meta=meta,
                           session=SimpleNamespace(id=f"ses_{name}"), workspace=None)


async def setup(polis: Optional[FakePolis]):
    tools = SimpleTools()
    services = {"tools": tools}
    if polis is not None:
        services["polis"] = polis
    root = await make_ctx(**services)
    child = await root.plugin(Plugin)
    return root, child, tools


async def call(tools: SimpleTools, agent, name: str, **args):
    inv = ToolInvocation(ToolCall("c1", name, args), tools.get(name), agent=agent)
    return await tools.execute(inv)


def test_registers_and_unregisters(env):
    async def go():
        root, child, tools = await setup(env.polis)
        names = {"memory_get", "memory_put", "memory_search", "memory_history", "journal_note", "board_status"}
        assert names <= set(tools.tools)
        assert tools.get("memory_put").permission == "memory"
        assert tools.get("journal_note").permission == "board"
        assert tools.get("board_status").permission == "board"
        await child.dispose()
        assert not (names & set(tools.tools))
    asyncio.run(go())


def test_get_put_and_default_source(env):
    async def go():
        p = env.polis
        p.board.post("t", {}, task_id="T1")
        agent = make_agent(p, "a")
        agent.meta["polis.lease"] = p.board.claim(agent.identity)
        _, _, tools = await setup(p)

        r = await call(tools, agent, "memory_get", key="k")
        assert not r.is_error and r.content.startswith("not found")

        r = await call(tools, agent, "memory_put", key="k", value={"x": 1}, expected_version=0)
        assert not r.is_error, r.content
        assert r.data["version"] == 1

        r = await call(tools, agent, "memory_get", key="k")
        d = json.loads(r.content)
        assert d["value"] == {"x": 1} and d["version"] == 1 and d["writer"] == "a"
        assert d["source"] == {"agent": "agent_a", "session": "ses_a", "task": "T1"}

        r = await call(tools, agent, "memory_put", key="k", value=[2], expected_version=1, source="invoice.pdf")
        assert r.data["version"] == 2
        r = await call(tools, agent, "memory_get", key="k", version=1)
        assert json.loads(r.content)["value"] == {"x": 1}
        r = await call(tools, agent, "memory_get", key="k")
        assert json.loads(r.content)["source"] == "invoice.pdf"
        r = await call(tools, agent, "memory_get", key="k", version=9)
        assert r.content.startswith("not found")
    asyncio.run(go())


def test_conflict_returns_current_version_and_value(env):
    async def go():
        p = env.polis
        p.board.post("t", {}, task_id="T1")
        p.board.post("t", {}, task_id="T2")
        a = make_agent(p, "a")
        a.meta["polis.lease"] = p.board.claim(a.identity)
        b = make_agent(p, "b")
        b.meta["polis.lease"] = p.board.claim(b.identity)
        _, _, tools = await setup(p)
        assert not (await call(tools, a, "memory_put", key="k", value="from-a", expected_version=0)).is_error
        r = await call(tools, b, "memory_put", key="k", value="from-b", expected_version=0)
        assert r.is_error and r.meta["conflict"] and r.meta["current_version"] == 1
        assert "current version is 1" in r.content and "from-a" in r.content
        r = await call(tools, b, "memory_put", key="k", value="merged", expected_version=1)
        assert not r.is_error and r.data["version"] == 2
        r = await call(tools, b, "memory_put", key="new", value=1, expected_version=3)
        assert r.is_error and "retry with expected_version 0" in r.content
    asyncio.run(go())


def test_fenced_after_takeover(env):
    async def go():
        p = env.polis
        p.board.post("t", {}, task_id="T1")
        a = make_agent(p, "a")
        a.meta["polis.lease"] = p.board.claim(a.identity)
        assert a.meta["polis.lease"].fence == 1
        env.clock.t += 10  # a's lease expires
        b = make_agent(p, "b")
        b.meta["polis.lease"] = p.board.claim(b.identity)
        assert b.meta["polis.lease"].fence == 2
        _, _, tools = await setup(p)

        r = await call(tools, a, "memory_put", key="k", value=1, expected_version=0)
        assert r.is_error
        assert r.content == "your lease on T1 was taken over (fence 2); stop and do not retry"
        assert r.meta["stop"] and a.meta["polis.lease_lost"] is True
        assert p.memory.get("k") is None

        r = await call(tools, a, "journal_note", text="still here")
        assert r.is_error and "taken over (fence 2)" in r.content and "do not retry" in r.content

        assert not (await call(tools, b, "memory_put", key="k", value=2, expected_version=0)).is_error
        assert not (await call(tools, b, "journal_note", text="took over")).is_error
        assert env.store.count_events("stale_rejected") >= 2
    asyncio.run(go())


def test_stale_epoch_and_expired(env):
    async def go():
        p = env.polis
        p.board.post("t", {}, task_id="T1")
        a = make_agent(p, "a")
        a.meta["polis.lease"] = p.board.claim(a.identity)
        _, _, tools = await setup(p)
        env.clock.t += 10  # expired, nobody took it yet
        r = await call(tools, a, "memory_put", key="k", value=1, expected_version=0)
        assert r.is_error and "expired" in r.content and "do not retry" in r.content
        p.registry.wake("a")  # a second copy of a woke: the old epoch is dead
        r = await call(tools, a, "journal_note", text="x")
        assert r.is_error and "newer copy" in r.content and "do not retry" in r.content
    asyncio.run(go())


def test_no_lease_seed_rule(env):
    async def go():
        p = env.polis
        _, _, tools = await setup(p)
        plain = make_agent(p, "plain")
        r = await call(tools, plain, "memory_put", key="doc/1", value="x", expected_version=0)
        assert r.is_error and r.content == NO_LEASE_PUT
        seeder = make_agent(p, "seeder", caps=("memory:seed",))
        r = await call(tools, seeder, "memory_put", key="doc/1", value="x", expected_version=0,
                       source={"document": "ledger.csv"})
        assert not r.is_error, r.content
        f = p.memory.get("doc/1")
        assert f.task_id is None and f.source == {"document": "ledger.csv"}
        noid = SimpleNamespace(id="agent_x", identity=None, meta={}, session=None)
        r = await call(tools, noid, "memory_put", key="doc/2", value="x", expected_version=0)
        assert r.is_error and "no Polis identity" in r.content
        r = await call(tools, plain, "memory_put", key="doc/2", value="x")
        assert r.is_error and "expected_version" in r.content
    asyncio.run(go())


def test_search_and_history(env):
    async def go():
        p = env.polis
        seeder = make_agent(p, "seeder", caps=("memory:seed",))
        for i in range(5):
            p.memory.put(seeder.identity, None, f"gst/a/{i}", {"n": i, "pad": "x" * 500}, 0, "seed")
        p.memory.put(seeder.identity, None, "other/z", 1, 0, "seed")
        for v in range(1, 4):
            p.memory.put(seeder.identity, None, "gst/a/0", {"n": 0, "v": v + 1}, v, "seed")
        _, _, tools = await setup(p)

        r = await call(tools, seeder, "memory_search", prefix="gst/a/", limit=3)
        d = json.loads(r.content)
        assert d["total"] == 5 and d["truncated"] and len(d["facts"]) == 3
        assert d["facts"][0]["key"] == "gst/a/0" and d["facts"][0]["version"] == 4
        assert d["facts"][1]["value"].endswith("…") and len(d["facts"][1]["value"]) <= 160
        r = await call(tools, seeder, "memory_search", prefix="nope/")
        assert json.loads(r.content)["facts"] == []

        r = await call(tools, seeder, "memory_history", key="gst/a/0", limit=2)
        d = json.loads(r.content)
        assert d["total"] == 4 and d["truncated"]
        assert [v["version"] for v in d["versions"]] == [4, 3]
        assert d["versions"][0]["replaces"] == 3 and d["versions"][0]["writer"] == "seeder"
        r = await call(tools, seeder, "memory_history", key="missing")
        assert not r.is_error and r.content.startswith("not found")
    asyncio.run(go())


def test_journal_note(env):
    async def go():
        p = env.polis
        p.board.post("t", {}, task_id="T1")
        a = make_agent(p, "a")
        _, _, tools = await setup(p)
        r = await call(tools, a, "journal_note", text="no task")
        assert r.is_error and "needs a board task" in r.content
        a.meta["polis.lease"] = p.board.claim(a.identity)
        r = await call(tools, a, "journal_note", text="matched 12 invoices")
        assert not r.is_error and r.data == {"task": "T1", "seq": 1, "kind": "note"}
        r = await call(tools, a, "journal_note", kind="checkpoint", text="halfway")
        assert r.data["seq"] == 2
        r = await call(tools, a, "journal_note", kind="verdict", text="pass")
        assert r.is_error and "kind must be one of" in r.content
        r = await call(tools, a, "journal_note", text="  ")
        assert r.is_error
        entries = p.journal_store.entries("T1")
        assert [e["kind"] for e in entries] == ["note", "checkpoint"]
        assert entries[0]["body"] == {"text": "matched 12 invoices"} and entries[0]["fence"] == 1
        assert p.journal_store.resume("T1")["checkpoint"] == {"text": "halfway"}
    asyncio.run(go())


def test_journal_attribute_object(env):
    """A core exposing ``journal`` as the Journal object (not a method) works too."""
    async def go():
        p = env.polis
        p.journal = p.journal_store  # instance attribute shadows the method
        p.board.post("t", {}, task_id="T1")
        a = make_agent(p, "a")
        a.meta["polis.lease"] = p.board.claim(a.identity)
        _, _, tools = await setup(p)
        r = await call(tools, a, "journal_note", kind="step", text="one")
        assert not r.is_error and r.data["seq"] == 1
    asyncio.run(go())


def test_board_status(env):
    async def go():
        p = env.polis
        for t in ("T1", "T2", "T3"):
            p.board.post("t", {}, task_id=t)
        a = make_agent(p, "a")
        lease = p.board.claim(a.identity)
        p.board.claim(a.identity)
        a.meta["polis.lease"] = lease
        b = make_agent(p, "b")
        p.board.claim(b.identity)
        _, _, tools = await setup(p)
        r = await call(tools, a, "board_status")
        d = json.loads(r.content)
        assert d["counts"]["claimed"] == 3 and d["counts"]["open"] == 0
        assert d["agent"] == "a"
        assert sorted(c["task"] for c in d["my_claims"]) == ["T1", "T2"]
        assert all(c["live"] for c in d["my_claims"])
        assert d["current_task"] == {"task": "T1", "fence": 1, "type": "t"}
        noid = SimpleNamespace(id="x", identity=None, meta={}, session=None)
        d = json.loads((await call(tools, noid, "board_status")).content)
        assert d["my_claims"] == [] and d["current_task"] is None
    asyncio.run(go())


def test_absent_polis(env):
    async def go():
        _, _, tools = await setup(None)
        agent = SimpleNamespace(id="x", identity=None, meta={}, session=None)
        for name, args in [("memory_get", {"key": "k"}),
                           ("memory_put", {"key": "k", "value": 1, "expected_version": 0}),
                           ("memory_search", {"prefix": ""}),
                           ("memory_history", {"key": "k"}),
                           ("journal_note", {"text": "x"}),
                           ("board_status", {})]:
            r = await call(tools, agent, name, **args)
            assert r.is_error and r.content == NO_CORE, name
    asyncio.run(go())


def test_requires_tools_service():
    async def go():
        root = await make_ctx()
        with pytest.raises(Exception):
            await root.plugin(Plugin)
    asyncio.run(go())


def test_polis_loaded_after_plugin(env):
    """The tools look the core up at call time, so load order does not matter."""
    async def go():
        tools = SimpleTools()
        root = await make_ctx(tools=tools)
        await root.plugin(Plugin)
        agent = SimpleNamespace(id="x", identity=None, meta={}, session=None)
        assert (await call(tools, agent, "memory_get", key="k")).content == NO_CORE
        root.provide("polis", env.polis)
        r = await call(tools, agent, "memory_get", key="k")
        assert not r.is_error and r.content.startswith("not found")
        assert tool_memory.lost_message  # exported helper
    asyncio.run(go())
