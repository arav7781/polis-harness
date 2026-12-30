"""EngramMemory: Studio's MemoryService and the executor's FlowMemory over
one Engram engine (in memory and on disk)."""

from __future__ import annotations

import asyncio
import threading

import pytest

from polis.engram import Engram, OpenPolicy
from polis.engram.consolidate import Consolidator
from polis.studio.executor import FlowMemory
from polis.studio.memory import EngramMemory, parent_scope


@pytest.fixture
def mem():
    eng = Engram.open("mem://", shards=8, durability="none", access=OpenPolicy())
    m = EngramMemory(eng, Consolidator(eng))
    yield m
    eng.close()


def test_is_a_flow_memory(mem):
    assert isinstance(mem, FlowMemory)


def test_remember_scan_newest_first_and_kinds(mem):
    async def main():
        a = await mem.remember("run:run_1", "episodic", {"text": "first"}, writer="flow:f:a", meta={"run_id": "run_1"})
        b = await mem.remember("run:run_1", "episodic", {"text": "second"}, writer="flow:f:b", meta={"run_id": "run_1"})
        c = await mem.remember("run:run_10", "semantic", "other run", writer="flow:f:c")
        return a, b, c
    a, b, c = asyncio.run(main())
    assert a.writer == "flow:f:a" and a.source == {"run_id": "run_1"}
    assert [r["id"] for r in mem.scan("run:run_1")] == [b.id, a.id]          # exact scope, newest first
    assert [r["id"] for r in mem.scan("run:")] == [c.id, b.id, a.id]          # prefix
    assert [r["id"] for r in mem.scan("", kind="semantic")] == [c.id]
    assert len(mem.scan("", limit=2)) == 2
    with pytest.raises(ValueError):
        mem.scan("", kind="nope")
    with pytest.raises(ValueError):
        mem.remember_sync("nowhere", "episodic", "x")
    with pytest.raises(ValueError):
        mem.remember_sync("run:r", "gossip", "x")
    st = mem.stats()
    assert st["records"] == 3 and st["by_kind"] == {"episodic": 2, "semantic": 1} and st["writers"] == 3
    assert mem.written_by("run_1") == {"run:run_1"}


def test_keyed_writes_are_cas_and_retry_under_contention(mem):
    errors = []

    def writer(n):
        try:
            for i in range(20):
                mem.remember_sync("team:ops", "semantic", {"by": n, "i": i}, key="status", writer=f"w{n}")
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=writer, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    hist = mem.engine.history("team:ops", "status")
    assert [h.version for h in hist] == list(range(1, 121))                  # no write lost or forked
    head = mem.scan("team:ops")
    assert len(head) == 1 and head[0]["version"] == 120
    detail = mem.record(head[0]["id"])
    assert len(detail["history"]) == 120 and detail["record"]["key"] == "status"


def test_recall_text_and_provenance_through_the_task(mem):
    async def agent(n):
        # what an executor agent does: recall, think, then write its answer
        ctx = await mem.recall_text(["run:run_7", "team:default", "org"], "supplier late filing", 400)
        return ctx, await mem.remember("run:run_7", "episodic", {"text": f"supplier {n} filed late"},
                                       writer=f"flow:f:a{n}", meta={"run_id": "run_7"})

    async def main():
        first = await agent(0)
        second = await agent(1)
        # a step that writes without recalling gets no parents
        alone = await mem.remember("run:run_7", "episodic", "no recall", writer="w")
        return first, second, alone
    (ctx0, r0), (ctx1, r1), alone = asyncio.run(main())
    assert ctx0["hits"] == 0 and r0.parents == ()
    assert ctx1["hits"] == 1 and "supplier 0 filed late" in ctx1["context"]
    assert r1.parents == (r0.id,)
    assert alone.parents == ()
    d0 = mem.record(r0.id)
    assert [c["id"] for c in d0["children"]] == [r1.id] and d0["parents"] == []
    assert [p["id"] for p in mem.record(r1.id)["parents"]] == [r0.id]
    assert 0 < d0["trust"] <= 1 and d0["history"] == []
    with pytest.raises(KeyError):
        mem.record("m_missing")


def test_concurrent_agents_keep_their_own_provenance(mem):
    """Agents running at once each cite what *they* recalled (the context
    variable is per asyncio task)."""
    async def main():
        await mem.remember("team:t", "semantic", "alpha facts about apples", writer="seed")
        await mem.remember("team:t", "semantic", "beta facts about bridges", writer="seed")

        async def agent(word):
            ctx = await mem.recall_text(["team:t"], word, 200)
            await asyncio.sleep(0.01)
            return ctx, await mem.remember("run:run_x", "episodic", word, writer=word)
        return await asyncio.gather(agent("apples"), agent("bridges"))
    (ca, ra), (cb, rb) = asyncio.run(main())
    texts = {r["id"]: r["content"] for r in mem.scan("team:t")}
    assert ra.parents and rb.parents                     # best hit first
    assert "apples" in texts[ra.parents[0]] and "bridges" in texts[rb.parents[0]]


def test_consolidate_builds_the_pyramid_and_scopes_show_digests(mem):
    for i in range(5):
        mem.remember_sync("run:run_9", "episodic", {"text": f"invoice {i} matched"}, writer="w",
                          meta={"run_id": "run_9"})
    mem.remember_sync("task:run_9.check", "episodic", "task note: one mismatch", writer="w", meta={"run_id": "run_9"})
    written = mem.consolidate_run("run_9", team="finance")
    assert {d.scope for d in written} == {"task:run_9.check", "run:run_9", "team:finance", "org"}
    assert mem.written_by("run_9") == set()
    scopes = {s["scope"]: s for s in mem.scopes()}
    assert "invoice" in scopes["run:run_9"]["digest"] and scopes["org"]["digest"]
    assert scopes["team:finance"]["digest"]
    # nothing new: no new digests
    assert mem.consolidate(["run:run_9"], team="finance") == []
    # an agent starting later in the team gets the digests first
    rc = mem.recall("invoice matched", scopes=["run:run_new", "team:finance", "org"], budget_tokens=500)
    assert rc["digests"] and rc["context"].startswith("## What the team knows")
    assert rc["tokens"] <= 500
    allover = mem.recall("mismatch", budget_tokens=300)
    assert any("mismatch" in str(h["record"]["content"]) for h in allover["hits"])
    with pytest.raises(ValueError):
        mem.recall("x", kinds=["nope"])


def test_parent_scope():
    assert parent_scope("task:run_1.node") == "run:run_1"
    assert parent_scope("run:run_1", "ops") == "team:ops"
    assert parent_scope("run:run_1") == "org"
    assert parent_scope("agent:flow_1.n", "ops") == "team:ops"
    assert parent_scope("team:ops") == "org"
    assert parent_scope("org") is None


def test_survives_reopen_on_disk(tmp_path):
    url = str(tmp_path / "engram")
    eng = Engram.open(url, shards=4, access=OpenPolicy())
    m = EngramMemory(eng, Consolidator(eng))
    r = m.remember_sync("run:run_1", "episodic", "kept", writer="w")
    k = m.remember_sync("team:x", "semantic", "v1", key="k", writer="w")
    eng.close()
    eng2 = Engram.open(url, shards=4, access=OpenPolicy())
    m2 = EngramMemory(eng2, Consolidator(eng2))
    assert m2.record(r.id)["record"]["content"] == "kept"
    k2 = m2.remember_sync("team:x", "semantic", "v2", key="k", writer="w")   # CAS picks up the stored head
    assert k2.version == 2 and k2.replaces == k.id
    eng2.close()
