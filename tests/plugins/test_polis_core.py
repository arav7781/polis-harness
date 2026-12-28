"""Tests for the polis_core plugin (service ``polis``)."""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Optional

import pytest

from polis.board import Lease, Rejected
from polis.identity import IdentityError, Session
from polis.kernel.services import PolisCore
from polis.kernel.types import AgentSpec
from polis.memory import Conflict
from polis.plugins import polis_core
from polis.testing import make_ctx


@dataclass
class FakeAgent:
    id: str
    spec: AgentSpec
    parent: Optional["FakeAgent"] = None
    identity: Any = None
    meta: dict = field(default_factory=dict)

    @property
    def depth(self) -> int:
        return 0 if self.parent is None else self.parent.depth + 1


async def _core(tmp_path, **cfg):
    events: list[dict] = []
    root = await make_ctx()
    root.on("board/event", events.append)
    await root.plugin(polis_core.Plugin, polis_core.Config(db=str(tmp_path / "p.db"), **cfg))
    return root, root.polis, events


def test_service_shape_and_default_db(tmp_path):
    async def main():
        root = await make_ctx()
        root.workspace = str(tmp_path)
        await root.plugin(polis_core.Plugin, polis_core.Config())
        p = root.polis
        assert isinstance(p, PolisCore)
        assert p.db_path == str(tmp_path / ".polis" / "polis.db")
        assert p.board.gate == p.cv.gate and p.board.lease_ttl == 30.0
        assert p.counts()["open"] == 0
        await root.dispose()
        assert not root.has("polis")
    asyncio.run(main())


def test_identity_narrowing_root_child_grandchild(tmp_path):
    async def main():
        root, p, _ = await _core(tmp_path, max_depth=2)
        a = FakeAgent("a-root", AgentSpec(name="planner", budget=100.0))
        s = await p.identity_for(a)
        assert isinstance(s, Session) and s.agent_id == "a-root" and s.role == "planner"
        assert s.caps == frozenset({"task:*", "spawn"})
        assert await p.identity_for(a) is s  # already set
        b = FakeAgent("b-child", AgentSpec(name="worker"), parent=a)
        sb = await p.identity_for(b)
        rb = p.registry.get("b-child")
        assert rb["parent_id"] == "a-root" and rb["budget"] == pytest.approx(50.0)
        assert rb["depth"] == 1 and sb.caps == frozenset({"task:*", "spawn"})
        # grandchild reaches max_depth: inherits caps minus spawn, a quarter of the budget
        c = FakeAgent("c-grand", AgentSpec(name="worker"), parent=b)
        sc = await p.identity_for(c)
        rc = p.registry.get("c-grand")
        assert rc["depth"] == 2 and rc["budget"] == pytest.approx(25.0)
        assert sc.caps == frozenset({"task:*"})
        # the grandchild cannot spawn
        with pytest.raises(IdentityError):
            await p.identity_for(FakeAgent("d", AgentSpec(name="w"), parent=c))
        # explicit narrowing works, widening is refused
        n = await p.identity_for(FakeAgent("n", AgentSpec(name="w", capabilities=["task:gst.*"],
                                                          budget=5.0), parent=a))
        assert n.caps == frozenset({"task:gst.*"})
        with pytest.raises(IdentityError):
            await p.identity_for(FakeAgent("w1", AgentSpec(name="w", capabilities=["verify"]), parent=a))
        with pytest.raises(IdentityError):
            await p.identity_for(FakeAgent("w2", AgentSpec(name="w", budget=1000.0), parent=a))
        # budgets handed to children never exceed the parent's
        ra = p.registry.get("a-root")
        assert ra["reserved"] == pytest.approx(55.0) and ra["reserved"] <= ra["budget"]
        # a seed agent gets memory:seed; a restart re-wakes at a new epoch
        seed = await p.identity_for(FakeAgent("seeder", AgentSpec(name="loader", meta={"seed": True})))
        assert seed.can("memory:seed")
        again = await p.identity_for(FakeAgent("a-root", AgentSpec(name="planner")))
        assert again.epoch == s.epoch + 1
        await root.dispose()
    asyncio.run(main())


def test_deps_ordering_through_service(tmp_path):
    async def main():
        root, p, events = await _core(tmp_path)
        s = await p.identity_for(FakeAgent("w", AgentSpec(name="worker")))
        await p.post("x", {"n": 3}, task_id="C", deps=["B"])
        await p.post("x", {"n": 2}, task_id="B", deps=["A"])
        await p.post("x", {"n": 1}, task_id="A")
        order = []
        while True:
            lease = await p.claim(s)
            if lease is None:
                break
            order.append(lease.task_id)
            await p.submit(s, lease, {"n": lease.payload["n"]})
            await p.verify({"x": lambda payload, result: (payload == result, "")})
        assert order == ["A", "B", "C"]
        assert await p.results(["A", "C"]) == {"A": {"n": 1}, "C": {"n": 3}}
        ops = [e["op"] for e in events]
        assert ops.count("post") == 3 and ops.count("claim") == 3 and ops.count("verdict") == 3
        await root.dispose()
    asyncio.run(main())


def test_verify_fails_after_max_attempts_and_blocks_dependants(tmp_path):
    async def main():
        root, p, events = await _core(tmp_path, max_attempts=2, probation_tasks=0)
        s = await p.identity_for(FakeAgent("w", AgentSpec(name="worker")))
        await p.post("x", {}, task_id="A")
        await p.post("x", {}, task_id="B", deps=["A"])
        checks = {"x": lambda payload, result: (result.get("ok", False), "need ok")}
        lease = await p.claim(s)
        await p.submit(s, lease, {"ok": False})
        r1 = await p.verify(checks)
        assert r1["failed"] == 1 and r1["failed_tasks"] == 0
        lease = await p.claim(s)
        assert lease.task_id == "A"
        await p.submit(s, lease, {"ok": False, "try": 2})
        r2 = await p.verify(checks)
        assert r2["failed"] == 1 and r2["failed_tasks"] == 1 and r2["failed_ids"] == ["A"]
        assert (await p.task("A"))["state"] == "failed"
        assert await p.claim(s) is None  # B depends on a failed task
        assert p.counts()["failed"] == 1
        assert any(e["op"] == "failed" and e["task_id"] == "A" for e in events)
        assert len(p.cv.entries("w")) == 2 and p.cv.verify_entries()
        await root.dispose()
    asyncio.run(main())


def test_keep_alive_holds_lease_and_reports_loss(tmp_path):
    async def main():
        ttl = 0.3
        root, p, events = await _core(tmp_path, lease_ttl=ttl)
        a = await p.identity_for(FakeAgent("a", AgentSpec(name="worker")))
        b = await p.identity_for(FakeAgent("b", AgentSpec(name="worker")))
        await p.post("x", {}, task_id="t1")
        await p.post("x", {}, task_id="t2")
        lease = await p.claim(a)
        async with p.keep_alive(a, lease) as ka:
            await asyncio.sleep(ttl * 3)  # far past the original expiry
            assert not ka.lost and ka.beats >= 3 and ka.lease.expires > lease.expires
        assert await p.submit(a, ka.lease, {"ok": 1}) == "accepted"

        lease2 = await p.claim(a)
        async with p.keep_alive(a, lease2) as ka2:
            ka2.pause()  # the worker freezes
            await asyncio.sleep(ttl * 1.5)
            taken = await p.claim(b)  # b reclaims the expired task
            assert taken is not None and taken.task_id == lease2.task_id and taken.fence == lease2.fence + 1
            ka2.resume()
            for _ in range(50):
                if ka2.lost:
                    break
                await asyncio.sleep(ttl / 6)
            assert ka2.lost and ka2.reason in ("fenced", "not_holder", "expired")
        with pytest.raises(Rejected):
            await p.submit(a, ka2.lease, {"zombie": True})
        assert any(e["op"] == "reject" for e in events)
        await root.dispose()
    asyncio.run(main())


def test_memory_fenced_writes(tmp_path):
    async def main():
        root, p, _ = await _core(tmp_path, lease_ttl=5.0)
        a = await p.identity_for(FakeAgent("a", AgentSpec(name="worker")))
        await p.post("x", {}, task_id="t1")
        lease = await p.claim(a)
        f = await p.memory_put(a, lease, "biz/k", {"v": 1}, 0, {"task": "t1"})
        assert f.version == 1
        with pytest.raises(Conflict):
            await p.memory_put(a, lease, "biz/k", {"v": 2}, 0, {"task": "t1"})
        f2 = await p.memory_put(a, lease, "biz/k", {"v": 2}, 1, {"task": "t1"})
        assert f2.version == 2 and f2.replaces == 1
        assert (await p.memory_get("biz/k")).value == {"v": 2}
        assert set(await p.memory_latest("biz/")) == {"biz/k"}
        e = await p.journal(a, lease, "checkpoint", {"step": 1})
        assert e["seq"] == 1 and p.journal.verify("t1")
        assert (await p.resume("t1"))["checkpoint"] == {"step": 1}
        with pytest.raises(Rejected):  # no lease and no memory:seed
            await p.memory_put(a, None, "biz/k", {"v": 3}, 2, {"x": 1})
        fake = Lease("t1", lease.fence - 1, "a", a.epoch, lease.expires)
        with pytest.raises(Rejected):  # stale fence
            await p.memory_put(a, fake, "biz/k", {"v": 3}, 2, {"x": 1})
        # a newer epoch of the same identity makes the old session's writes fail
        await p.identity_for(FakeAgent("a", AgentSpec(name="worker")))
        with pytest.raises(Rejected):
            await p.memory_put(a, lease, "biz/k", {"v": 3}, 2, {"x": 1})
        assert (await p.memory_get("biz/k")).version == 2
        await root.dispose()
    asyncio.run(main())


def test_concurrent_claims_get_distinct_tasks(tmp_path):
    async def main():
        root, p, _ = await _core(tmp_path, lease_ttl=30.0)
        for i in range(25):
            await p.post("x", {"i": i}, task_id=f"t{i:02d}")
        agents = [await p.identity_for(FakeAgent(f"w{i}", AgentSpec(name="worker"))) for i in range(20)]
        leases = await asyncio.gather(*(p.claim(s) for s in agents))
        ids = [l.task_id for l in leases if l is not None]
        assert len(ids) == 20 and len(set(ids)) == 20
        assert p.counts()["claimed"] == 20
        await root.dispose()
    asyncio.run(main())
