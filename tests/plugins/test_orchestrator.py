"""Tests for the orchestrator plugin (planner -> board -> workers -> verifier -> CV).

They use the real Polis core (store, registry, board, CV, verifier, memory,
journal) on a temporary database behind a small async ``FakePolis``, and
``FakeAgents`` whose agents return scripted outputs. No model is called.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Awaitable, Callable, Optional

import pytest

from polis.board import Board, Rejected
from polis.cv import CV
from polis.identity import Registry
from polis.journal import Journal
from polis.kernel.services import ToolInvocation
from polis.kernel.types import AgentResult, AgentSpec, ToolCall, Usage, new_id
from polis.memory import Memory
from polis.plugins.orchestrator import (QUARANTINE, Config, Plugin, normalize_tasks, parse_verdict,
                                        summarize)
from polis.store import Store
from polis.testing import MemorySession, SimpleTools, make_ctx
from polis.verifier import Verifier


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ fakes ---

class FakeKeepAlive:
    def __init__(self, polis: "FakePolis", identity: Any, lease: Any):
        self.polis, self.identity, self.lease = polis, identity, lease
        self.lost = False
        self._t: Optional[asyncio.Task] = None

    async def __aenter__(self) -> "FakeKeepAlive":
        tid = self.lease.task_id
        if tid in self.polis.lose_once:
            # Simulate a lease lost mid-run: expire it for real, so the task is
            # reclaimed under a higher fence, and report it lost.
            self.polis.lose_once.discard(tid)
            self.polis.lost_fences.append((tid, self.lease.fence))
            with self.polis.store.tx() as c:
                c.execute("UPDATE tasks SET lease_expires=? WHERE task_id=?", (self.polis.store.now() - 1, tid))
            self.lost = True
        else:
            self._t = asyncio.ensure_future(self._beat())
        return self

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(self.polis.board.lease_ttl / 3)
            try:
                self.lease = self.polis.board.heartbeat(self.identity, self.lease)
            except Rejected:
                self.lost = True
                return

    async def __aexit__(self, *exc: Any) -> None:
        if self._t is not None:
            self._t.cancel()


class FakePolis:
    """The PolisCore protocol over the real core modules (sync calls, inline)."""

    def __init__(self, path: str, lease_ttl: float = 2.0):
        self.store = Store(path)
        self.registry = Registry(self.store)
        self.cv = CV(self.store, self.registry, min_attempts=1000)
        self.deps: dict[str, list[str]] = {}
        self.board = Board(self.store, self.registry, lease_ttl=lease_ttl, gate=self._gate)
        self.memory = Memory(self.store, self.board)
        self.journal = Journal(self.store, self.board)
        self.verifier: Optional[Verifier] = None
        self.submits: list[tuple[str, int]] = []
        self.lose_once: set[str] = set()
        self.lost_fences: list[tuple[str, int]] = []

    def _gate(self, c, agent_id, row, held) -> bool:
        for d in self.deps.get(row["task_id"], ()):
            st = c.execute("SELECT state FROM tasks WHERE task_id=?", (d,)).fetchone()
            if st is None or st[0] != "done":
                return False
        return self.cv.gate(c, agent_id, row, held)

    async def identity_for(self, agent: Any) -> Any:
        return self.registry.wake(self.registry.create_root("worker", ["task:*"], 1e6))

    async def post(self, task_type: str, payload: Any, task_id: Optional[str] = None,
                   deps: Optional[list[str]] = None, probation_ok: bool = True) -> str:
        tid = self.board.post(task_type, payload, task_id=task_id, probation_ok=probation_ok)
        if deps:
            self.deps[tid] = list(deps)
        return tid

    async def claim(self, identity: Any, types: Optional[list[str]] = None) -> Any:
        return self.board.claim(identity, types)

    async def heartbeat(self, identity: Any, lease: Any) -> Any:
        return self.board.heartbeat(identity, lease)

    async def submit(self, identity: Any, lease: Any, result: Any, cost: float = 0.0) -> str:
        self.submits.append((lease.task_id, lease.fence))
        return self.board.submit(identity, lease, result, cost)

    def keep_alive(self, identity: Any, lease: Any) -> FakeKeepAlive:
        return FakeKeepAlive(self, identity, lease)

    async def verify(self, checks: dict) -> dict:
        if self.verifier is None:
            self.verifier = Verifier(self.store, self.registry, self.board, self.cv, self.journal, checks)
        self.verifier.checks = checks
        return self.verifier.run_once()

    def counts(self) -> dict:
        return self.board.counts()


Script = Callable[["FakeAgent", str], Awaitable[Any]]


class FakeAgent:
    def __init__(self, owner: "FakeAgents", spec: AgentSpec, parent: Any, identity: Any):
        self.owner = owner
        self.id = new_id("agent")
        self.spec = spec
        self.session = MemorySession({"agent": spec.name})
        self.parent = parent
        self.depth = (parent.depth + 1) if parent is not None else 0
        self.workspace = None
        self.identity = identity
        self.usage = Usage()
        self.steps = 0
        self.status = "idle"
        self.meta: dict = {}
        self.cancelled = False

    async def run(self, input: str) -> AgentResult:
        script = self.owner.scripts.get(self.spec.name)
        self.owner.active += 1
        self.owner.max_active = max(self.owner.max_active, self.owner.active)
        try:
            out = await script(self, input) if script else "ok"
        finally:
            self.owner.active -= 1
        if isinstance(out, AgentResult):
            return out
        self.status = "completed"
        return AgentResult(str(out), "completed", self.session.id, Usage(10, 5, cost=0.001), 1)

    def cancel(self) -> None:
        self.cancelled = True


class FakeAgents:
    def __init__(self, tools: SimpleTools):
        self.tools = tools
        self.scripts: dict[str, Script] = {}
        self._presets = {n: AgentSpec(name=n) for n in ("general", "planner", "worker", "verifier")}
        self.created: list[FakeAgent] = []
        self.active = 0
        self.max_active = 0

    def create(self, spec: AgentSpec, session: Any = None, parent: Any = None,
               workspace: Optional[str] = None, identity: Any = None) -> FakeAgent:
        a = FakeAgent(self, spec, parent, identity)
        self.created.append(a)
        return a

    def presets(self) -> dict[str, AgentSpec]:
        return dict(self._presets)

    def register_preset(self, spec: AgentSpec):
        self._presets[spec.name] = spec
        return lambda: self._presets.pop(spec.name, None)

    def by_role(self, name: str) -> list[FakeAgent]:
        return [a for a in self.created if a.spec.name == name]


TASK_RE = re.compile(r"Your task \(([^)]+)\)")


def task_of(prompt: str) -> str:
    m = TASK_RE.search(prompt)
    assert m, prompt
    return m.group(1)


async def setup(tmp_path, **cfg: Any):
    polis = FakePolis(str(tmp_path / "polis.db"))
    tools = SimpleTools()
    agents = FakeAgents(tools)
    root = await make_ctx(polis=polis, agents=agents, tools=tools)
    events: list[dict] = []
    root.on("orchestrator/progress", events.append)
    await root.plugin(Plugin, Config(**{"poll": 0.02, "verify_interval": 0.01, **cfg}))
    return root, polis, agents, tools, events


def echo_worker(calls: list, delay: float = 0.0, log: Optional[dict] = None) -> Script:
    async def script(agent: FakeAgent, prompt: str) -> Any:
        tid = task_of(prompt)
        start = time.monotonic()
        calls.append((tid, prompt))
        if delay:
            await asyncio.sleep(delay)
        if log is not None:
            log[tid] = (start, time.monotonic())
        return f"result-{tid}"
    return script


# ------------------------------------------------------------------ tests ---

def test_predefined_tasks_run_in_dependency_order(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        calls: list = []
        times: dict = {}
        agents.scripts["worker"] = echo_worker(calls, 0.02, times)
        tasks = [
            {"id": "a", "title": "A", "instructions": "do a"},
            {"id": "b", "title": "B", "instructions": "do b", "deps": ["a"]},
            {"id": "c", "title": "C", "instructions": "do c", "deps": ["a"]},
            {"id": "d", "title": "D", "instructions": "combine", "deps": ["b", "c"]},
            {"id": "e", "title": "E", "instructions": "independent"},
        ]
        report = await root.orchestrator.run("build it", workers=8, tasks=tasks)
        assert report["status"] == "completed", report
        assert report["done"] == 5 and report["failed"] == 0
        assert times["b"][0] >= times["a"][1] and times["c"][0] >= times["a"][1]
        assert times["d"][0] >= max(times["b"][1], times["c"][1])
        order = report["done_order"]
        assert order.index("a") < order.index("b") < order.index("d")
        assert order.index("c") < order.index("d")
        d_prompt = next(p for t, p in calls if t == "d")
        assert "result-b" in d_prompt and "result-c" in d_prompt and "build it" in d_prompt
        assert report["tasks"]["d"]["output"] == "result-d"
        assert report["results"]["d"] == "result-d"
        assert all(t["task_id"].startswith(report["run_id"] + ":") for t in report["tasks"].values())
        # every worker agent held a lease and knew its run
        workers = [a for a in agents.by_role("worker") if "polis.lease" in a.meta]
        assert len(workers) == 5 and all(a.identity is not None for a in workers)
        # the verifier wrote the CVs
        assert sum(c.get("passed", 0) for c in report["cv"].values()) == 5
        assert polis.cv.verify_entries()
        kinds = {e["event"] for e in events}
        assert {"run_started", "posted", "claimed", "submitted", "done", "run_finished"} <= kinds
        assert report["cost"] > 0
        await root.dispose()
    run(main())


def test_planner_posts_tasks_with_the_tool(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        calls: list = []
        agents.scripts["worker"] = echo_worker(calls)

        async def planner(agent: FakeAgent, prompt: str) -> Any:
            assert "Goal: write a report" in prompt
            plan = [{"id": "research", "title": "Research", "instructions": "find facts"},
                    {"id": "outline", "title": "Outline", "instructions": "outline it"},
                    {"id": "write", "title": "Write", "instructions": "write it", "deps": ["research", "outline"]}]
            inv = ToolInvocation(ToolCall("c1", "post_tasks", {"tasks": plan}), tools.get("post_tasks"), agent=agent)
            res = await tools.execute(inv)
            assert not res.is_error, res.content
            assert res.data["posted"] == ["research", "outline", "write"]
            bad = ToolInvocation(ToolCall("c2", "post_tasks", {"tasks": [{"id": "x", "title": "x",
                                 "instructions": "x", "deps": ["nope"]}]}), tools.get("post_tasks"), agent=agent)
            res2 = await tools.execute(bad)
            assert res2.is_error and "unknown task" in res2.content
            return "planned 3 tasks"
        agents.scripts["planner"] = planner

        report = await root.orchestrator.run("write a report", workers=4)
        assert report["status"] == "completed", report
        assert set(report["tasks"]) == {"research", "outline", "write"}
        assert report["planner"] == "completed"
        assert len(agents.by_role("planner")) == 1
        planner_agent = agents.by_role("planner")[0]
        # workers are children of the planner
        assert all(a.parent is planner_agent for a in agents.by_role("worker"))
        write_prompt = next(p for t, p in calls if t == "write")
        assert "result-research" in write_prompt and "result-outline" in write_prompt

        # outside a run the tool refuses
        lone = agents.create(AgentSpec(name="general"))
        res = await tools.execute(ToolInvocation(ToolCall("c3", "post_tasks", {"tasks": []}),
                                                 tools.get("post_tasks"), agent=lone))
        assert res.is_error
        await root.dispose()
    run(main())


def test_planner_without_tool_call_falls_back(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        agents.scripts["worker"] = echo_worker([])

        async def planner(agent, prompt):
            return 'Here is the plan:\n```json\n[{"id": "p", "title": "P", "instructions": "do p"}]\n```'
        agents.scripts["planner"] = planner
        report = await root.orchestrator.run("goal", workers=2)
        assert set(report["tasks"]) == {"p"} and report["done"] == 1
        await root.dispose()
    run(main())


def test_failing_result_reopens_and_passes_on_retry(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        seen: dict[str, int] = {}
        prompts: list = []

        async def worker(agent, prompt):
            tid = task_of(prompt)
            seen[tid] = seen.get(tid, 0) + 1
            prompts.append((tid, prompt))
            if tid == "flaky" and seen[tid] == 1:
                return AgentResult("", "error", agent.session.id, Usage(1, 1, cost=0.002), error="boom")
            if tid == "crashy" and seen[tid] == 1:
                raise RuntimeError("model went away")
            return f"result-{tid}"
        agents.scripts["worker"] = worker
        tasks = [{"id": "flaky", "title": "F", "instructions": "f"},
                 {"id": "crashy", "title": "C", "instructions": "c"},
                 {"id": "fine", "title": "OK", "instructions": "o"}]
        report = await root.orchestrator.run("g", workers=3, tasks=tasks)
        assert report["status"] == "completed", report
        assert seen == {"flaky": 2, "crashy": 2, "fine": 1}
        for tid in ("flaky", "crashy"):
            t = report["tasks"][tid]
            assert t["state"] == "done" and t["failures"] == 1 and t["attempts"] == 2
        retry = [p for t, p in prompts if t == "flaky"][1]
        assert "rejected by the verifier" in retry
        attempted = sum(c.get("attempted", 0) for c in report["cv"].values())
        passed = sum(c.get("passed", 0) for c in report["cv"].values())
        assert (attempted, passed) == (5, 3)
        await root.dispose()
    run(main())


def test_max_attempts_fails_task_and_blocks_dependents(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        seen: dict[str, int] = {}

        async def worker(agent, prompt):
            tid = task_of(prompt)
            seen[tid] = seen.get(tid, 0) + 1
            return "" if tid == "bad" else f"result-{tid}"
        agents.scripts["worker"] = worker
        tasks = [{"id": "bad", "title": "B", "instructions": "b"},
                 {"id": "child", "title": "C", "instructions": "c", "deps": ["bad"]},
                 {"id": "grandchild", "title": "G", "instructions": "g", "deps": ["child"]},
                 {"id": "ok", "title": "OK", "instructions": "o"}]
        report = await root.orchestrator.run("g", workers=4, tasks=tasks, max_attempts=2)
        assert report["status"] == "partial"
        t = report["tasks"]
        assert t["bad"]["state"] == "failed" and t["bad"]["failures"] == 2
        assert "empty output" in t["bad"]["reason"]
        assert t["child"]["state"] == "blocked" and t["grandchild"]["state"] == "blocked"
        assert t["ok"]["state"] == "done"
        assert seen.get("bad") == 2 and "child" not in seen
        assert (report["done"], report["failed"], report["blocked"]) == (1, 1, 2)
        # the failed task stays recoverable on the board, parked away from workers
        row = polis.board.task(t["bad"]["task_id"])
        if hasattr(polis.board, "fail"):   # a core with a failed state
            assert row["state"] == "failed"
            assert polis.board.task(t["child"]["task_id"])["state"] == "failed"
        else:
            assert row["state"] in ("open", "claimed")
            if row["state"] == "open":
                assert row["assigned_to"] == QUARANTINE
        assert "failed: bad" not in summarize(report)
        assert "[failed] bad" in summarize(report)
        await root.dispose()
    run(main())


def test_user_checks_by_task_type(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        n = {"x": 0}

        async def worker(agent, prompt):
            n["x"] += 1
            return "42" if n["x"] > 1 else "41"
        agents.scripts["worker"] = worker

        def check(payload, result):
            assert payload["title"] == "answer" and payload["run_id"]
            return (result["output"] == "42", "must be 42")
        report = await root.orchestrator.run("g", workers=1, task_type="math", checks={"math": check},
                                             tasks=[{"id": "q", "title": "answer", "instructions": "6*7"}])
        assert report["tasks"]["q"]["state"] == "done" and report["tasks"]["q"]["failures"] == 1
        assert report["tasks"]["q"]["type"] == "math"
        await root.dispose()
    run(main())


def test_llm_verifier_path(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        seen: dict[str, int] = {}

        async def worker(agent, prompt):
            tid = task_of(prompt)
            seen[tid] = seen.get(tid, 0) + 1
            if seen[tid] == 1:
                return "short" if tid == "x" else "garble-me"
            return f"a long and careful answer for {tid}"
        agents.scripts["worker"] = worker
        verdict_prompts: list = []

        async def verifier(agent, prompt):
            verdict_prompts.append(prompt)
            assert "Reply with only JSON" in prompt
            if "garble-me" in prompt:
                return "I think it is probably fine?"
            if "short" in prompt:
                return '```json\n{"passed": false, "reason": "too short"}\n```'
            return 'Verdict: {"passed": true, "reason": "complete"}'
        agents.scripts["verifier"] = verifier
        tasks = [{"id": "x", "title": "X", "instructions": "explain x"},
                 {"id": "y", "title": "Y", "instructions": "explain y"}]
        report = await root.orchestrator.run("g", workers=2, verifier="verifier", tasks=tasks)
        assert report["status"] == "completed", report
        assert seen == {"x": 2, "y": 2}
        assert report["tasks"]["x"]["failures"] == 1
        assert len(verdict_prompts) == 4 and len(agents.by_role("verifier")) == 4
        # the verifier's reason reached the CV-writing gate and the journal
        j = polis.journal.entries(report["tasks"]["x"]["task_id"])
        reasons = [e["body"]["reason"] for e in j if e["kind"] == "verdict"]
        assert reasons[0] == "too short" and reasons[-1] == "complete"
        jy = [e["body"] for e in polis.journal.entries(report["tasks"]["y"]["task_id"]) if e["kind"] == "verdict"]
        assert jy[0]["passed"] is False and "unparsable" in jy[0]["reason"]
        await root.dispose()
    run(main())


def test_thirty_workers_sixty_tasks_run_concurrently(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        calls: list = []
        delay = 0.08
        agents.scripts["worker"] = echo_worker(calls, delay)
        tasks = [{"id": f"t{i}", "title": f"T{i}", "instructions": f"do {i}"} for i in range(60)]
        t0 = time.monotonic()
        report = await root.orchestrator.run("big", workers=30, tasks=tasks)
        elapsed = time.monotonic() - t0
        assert report["status"] == "completed", report
        assert report["done"] == 60 and len(calls) == 60
        assert report["workers"]["spawned"] == 30
        assert report["workers"]["used"] >= 15
        assert agents.max_active >= 15                      # many agents in flight at once
        assert elapsed < 60 * delay / 2                     # far faster than serial (4.8 s)
        workers = {t["worker"] for t in report["tasks"].values()}
        assert len(workers) >= 15
        assert sum(c.get("passed", 0) for c in report["cv"].values()) == 60
        await root.dispose()
    run(main())


def test_lost_lease_result_is_dropped_not_submitted(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        calls: list = []
        agents.scripts["worker"] = echo_worker(calls, 0.1)
        tasks = [{"id": "x", "title": "X", "instructions": "x"}, {"id": "y", "title": "Y", "instructions": "y"}]
        polis.lose_once.add("run-fixed:x")
        report = await root.orchestrator.run("g", workers=2, tasks=tasks, run_id="run-fixed")
        assert report["status"] == "completed", report
        assert report["lost_leases"] == 1
        lost = polis.lost_fences[0]
        assert lost not in polis.submits                     # the fenced worker never submitted
        assert [f for t, f in polis.submits if t == "run-fixed:x"] == [lost[1] + 1]
        assert report["tasks"]["x"]["attempts"] == 2 and report["tasks"]["x"]["failures"] == 0
        assert [t for t, _ in calls].count("x") == 2
        # the lost worker's agent was cancelled early
        assert any(a.cancelled for a in agents.by_role("worker"))
        await root.dispose()
    run(main())


def test_resume_with_same_run_id_keeps_finished_work(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        calls: list = []
        agents.scripts["worker"] = echo_worker(calls)
        tasks = [{"id": "a", "title": "A", "instructions": "a"}, {"id": "b", "title": "B", "instructions": "b"}]
        r1 = await root.orchestrator.run("g", tasks=tasks, run_id="r1")
        assert r1["done"] == 2
        r2 = await root.orchestrator.run("g", tasks=tasks + [{"id": "c", "title": "C", "instructions": "c",
                                                              "deps": ["a"]}], run_id="r1")
        assert r2["done"] == 3 and [t for t, _ in calls] .count("a") == 1
        await root.dispose()
    run(main())


def test_orchestrate_tool_returns_summary(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        agents.scripts["worker"] = echo_worker([])
        caller = agents.create(AgentSpec(name="general"))
        inv = ToolInvocation(ToolCall("c1", "orchestrate", {"goal": "do the thing", "workers": 2,
                             "tasks": [{"id": "only", "title": "Only", "instructions": "go"}]}),
                             tools.get("orchestrate"), agent=caller)
        res = await tools.execute(inv)
        assert not res.is_error, res.content
        assert "1/1 tasks done" in res.content and "result-only" in res.content
        assert tools.get("orchestrate").permission == "spawn"
        assert tools.get("post_tasks").permission == "board"
        assert res.data["status"] == "completed"
        await root.dispose()
        assert tools.get("orchestrate") is None and not root.has("orchestrator")
    run(main())


def test_quarantine_parks_on_a_board_without_fail(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        polis.board.fail = None  # an older core: no failed state
        async def worker(agent, prompt):
            return ""
        agents.scripts["worker"] = worker
        report = await root.orchestrator.run("g", workers=2, max_attempts=1,
                                             tasks=[{"id": "bad", "title": "B", "instructions": "b"}])
        assert report["tasks"]["bad"]["state"] == "failed"
        row = polis.board.task(report["tasks"]["bad"]["task_id"])
        assert row["state"] in ("open", "claimed")
        if row["state"] == "open":
            assert row["assigned_to"] == QUARANTINE
        await root.dispose()
    run(main())


def test_core_given_up_task_is_reported_failed(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)
        if not hasattr(polis.board, "fail"):
            pytest.skip("core board has no failed state")
        orig = polis.verify

        async def verify_and_give_up(checks):
            out = await orig(checks)
            for t in polis.board.tasks("open"):
                if t["payload"].get("id") == "bad":
                    polis.board.fail(t["task_id"], "core gave up", cascade=True)
            return out
        polis.verify = verify_and_give_up

        async def worker(agent, prompt):
            return "" if task_of(prompt) == "bad" else "fine"
        agents.scripts["worker"] = worker
        tasks = [{"id": "bad", "title": "B", "instructions": "b"},
                 {"id": "kid", "title": "K", "instructions": "k", "deps": ["bad"]}]
        report = await root.orchestrator.run("g", workers=2, max_attempts=5, timeout=5, tasks=tasks)
        assert report["tasks"]["bad"]["state"] == "failed"
        assert report["tasks"]["bad"]["reason"] == "core gave up"
        assert report["tasks"]["kid"]["state"] == "blocked"
        assert report["status"] == "partial"
        await root.dispose()
    run(main())


def test_helpers():
    assert parse_verdict('{"passed": true, "reason": "ok"}') == (True, "ok")
    assert parse_verdict('blah ```json\n{"pass": "FAIL", "reason": "no"}\n``` blah') == (False, "no")
    assert parse_verdict("looks good")[0] is False
    assert parse_verdict("") [0] is False
    order = normalize_tasks([{"id": "b", "title": "b", "instructions": "b", "deps": ["a"]},
                             {"id": "a", "title": "a", "instructions": "a"}])
    assert [t["id"] for t in order] == ["a", "b"]
    with pytest.raises(ValueError, match="cycle"):
        normalize_tasks([{"id": "a", "deps": ["b"]}, {"id": "b", "deps": ["a"]}])
    with pytest.raises(ValueError, match="duplicate"):
        normalize_tasks([{"id": "a"}, {"id": "a"}])
    assert normalize_tasks(["just do it"])[0]["instructions"] == "just do it"


def test_local_dep_gating_when_polis_post_has_no_deps(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)

        async def old_post(task_type, payload, task_id=None, probation_ok=True):
            return polis.board.post(task_type, payload, task_id=task_id, probation_ok=probation_ok)
        polis.post = old_post  # an older core: no deps keyword, no board-side gating
        times: dict = {}
        agents.scripts["worker"] = echo_worker([], 0.02, times)
        tasks = [{"id": "a", "title": "A", "instructions": "a"},
                 {"id": "b", "title": "B", "instructions": "b", "deps": ["a"]}]
        report = await root.orchestrator.run("g", workers=4, tasks=tasks)
        assert report["status"] == "completed" and report["lazy_deps"] is True
        assert times["b"][0] >= times["a"][1]
        await root.dispose()
    run(main())


def test_run_stalls_cleanly_when_no_worker_gets_an_identity(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path)

        async def no_identity(agent):
            raise RuntimeError("parent has no budget")
        polis.identity_for = no_identity
        report = await root.orchestrator.run("g", workers=3, timeout=5,
                                             tasks=[{"id": "a", "title": "A", "instructions": "a"}])
        assert report["status"] == "stalled" and report["done"] == 0
        assert all("no budget" in c.get("error", "") for c in report["cv"].values()) or not report["cv"]
        await root.dispose()
    run(main())


def test_timeout_reports_unfinished_tasks(tmp_path):
    async def main():
        root, polis, agents, tools, events = await setup(tmp_path, drain_seconds=0.1)

        async def slow(agent, prompt):
            await asyncio.sleep(10)
            return "late"
        agents.scripts["worker"] = slow
        report = await root.orchestrator.run("g", workers=1, timeout=0.3,
                                             tasks=[{"id": "a", "title": "A", "instructions": "a"}])
        assert report["status"] == "timeout"
        assert report["tasks"]["a"]["state"] == "claimed"   # still recoverable on the board
        await root.dispose()
    run(main())
