"""Polis, run the way its own demos run it: ``Polis(profile="test")``.

The ``test`` profile is the full harness (core + tools + polis bundles:
durable JSONL session log per agent, system prompt assembly, approvals,
guard, compaction, Engram memory on ``mem://``, the board, telemetry) with
the scripted model ``polis.plugins.llm_scripted`` instead of a network
model. Our scripted behaviour is installed as a policy on that model, and
the simulated latency is awaited inside the policy, as in every other
adapter.

Agents are created with ``ctx.agents.create(spec, session=...)`` and run
with ``await agent.run(prompt)``. Fan-out uses Polis's own ``fan_out`` tool
(service ``subagents``). Shared state uses Engram (CAS keys, LWW, CRDT
counter/set) and the board's SQLite memory (CAS), through the agent tools
``remember`` and ``memory_put``.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from typing import Any

from .common import decide, prompt_for, sleep_latency, work

NAME = "Polis"


def _texts(req) -> tuple[str, list[str]]:
    from polis.plugins.llm_scripted import user_text
    return user_text(req), [m.content for m in req.messages if m.role == "tool"]


class Adapter:
    name = NAME
    profile = "test"

    def __init__(self, profile: str | None = None):
        if profile:
            self.profile = profile

    async def start(self, latency: float, subagent_limit: int = 20_000) -> None:
        from polis.kernel import Tool
        from polis.sdk import Polis
        self.latency = latency
        self.ws = tempfile.mkdtemp(prefix="polis-hbench-")
        settings = {"subagents": {"max_concurrency": subagent_limit, "max_children_per_agent": subagent_limit,
                                  "max_total": subagent_limit}}
        rows = None
        if self.profile == "core":                     # only the core bundle (for the overhead table)
            from polis.bundles import CORE
            from polis.kernel import apply_patch
            rows = apply_patch(list(CORE), [{"id": "llm", "use": "polis.plugins.llm_scripted"}])
        # the contention benchmark shares one org-scoped key, so agents get
        # write access to `org` (Engram's documented `agent_caps` knob)
        caps = ["mem:read:task:*", "mem:read:run:*", "mem:read:team:*", "mem:read:org", "mem:write:org"]
        patches = [] if rows is not None else [[{"id": "engram", "config": {"url": "mem://", "agent_caps": caps}}]]
        self.p = Polis(profile="test" if rows is None else "headless", rows=rows, workspace=self.ws,
                       settings=settings, patches=patches, yes=True)
        await self.p.start()
        ctx = self.ctx = self.p.ctx

        async def policy(req):
            await sleep_latency(self.latency)
            user, results = _texts(req)
            kind, out = self._policy(user, results)
            if kind == "final":
                return out
            name, args = out
            return {"tool": name, "args": args}

        self._policy = decide
        ctx.llm.register("bench", policy)
        ctx.llm.register("bench_child", policy)
        self._tools = [Tool("work", "Do the work for a task.",
                            {"type": "object", "properties": {"task": {"type": "string"}, "i": {"type": "integer"}},
                             "required": ["task", "i"]},
                            lambda a, inv: work(a["task"], a["i"]))]
        for t in self._tools:
            ctx.tools.register(t)

    async def stop(self) -> None:
        await self.p.close()

    def _spec(self, name: str = "bench", tools=("work",), **kw):
        from polis.kernel.types import AgentSpec
        return AgentSpec(name=name, instructions="Benchmark agent.", tools=list(tools), max_steps=64,
                         permission_preset="full-auto", **kw)

    async def _run(self, prompt: str, spec) -> str:
        ses = self.ctx.sessions.create(meta={"title": prompt[:40], "agent": spec.name})
        agent = self.ctx.agents.create(spec, session=ses, workspace=self.ws)
        res = await agent.run(prompt)
        if res.status != "completed":
            raise RuntimeError(f"polis agent ended {res.status}: {res.error}")
        return res.output

    async def run_agent(self, task: str, n_tools: int = 1) -> str:
        return await self._run(prompt_for(task, n_tools), self._spec())

    # -- fan-out: Polis's own fan_out tool --------------------------------------
    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        from polis.plugins.llm_scripted import last_tool_results, step

        async def lead(req):
            await sleep_latency(self.latency)
            if step(req) == 0:
                jobs = [{"agent": "bench_child", "prompt": prompt_for(f"{parent}-c{j}")} for j in range(k)]
                return {"tool": "fan_out", "args": {"jobs": jobs, "concurrency": k}}
            res = last_tool_results(req)
            return res[0].content if res else ""

        # collect each child's own final answer (the lead's model sees fan_out's
        # report, which compaction may spill to a file when it is long)
        children: list[str] = []

        def on_finish(agent, result=None):
            if getattr(agent, "depth", 0) >= 1 and result is not None:
                children.append(result.output)

        remove = self.ctx.llm.register("bench_lead", lead)
        off = self.ctx.on("agent/finish", on_finish)
        try:
            # identity budgets: a fixed slice per child (the default is half of
            # the parent's remaining budget per child, which K=100 children use up)
            self.ctx.agents.register_preset(self._spec("bench_child", budget=1e6))
            spec = self._spec("bench_lead", tools=("fan_out", "task", "work"), capabilities=["task:*", "spawn"],
                              budget=1e12)
            await self._run(f"Fan out {k} jobs.", spec)
        finally:
            remove()
            if callable(off):
                off()
        return children

    # -- shared-state contention -----------------------------------------------
    async def contention(self, n: int, mode: str) -> dict:
        """Modes: naive (Engram LWW blind write), cas_noretry, cas_retry (Engram
        compare-and-set), crdt (Engram counter + set), board_cas (board
        memory, CAS with retry)."""
        from polis.kernel import Tool
        from .contention import MAX_RETRIES, agent_id, atomic_policy, retry_policy, rmw_policy
        eng = self.ctx.get("engram")
        engine = eng.engine
        polis_core = self.ctx.get("polis")
        scope, key = "org", f"bench/shared/{mode}/{n}"
        board_key = f"bench/{mode}/{n}"
        tag = f"{mode}{n}"

        async def read_shared(a, inv):
            if mode == "board_cas":
                fact = await polis_core.memory_get(board_key)
                v = fact.value if fact else {"counter": 0, "items": []}
                return json.dumps({**v, "version": fact.version if fact else 0})
            head = engine.head(scope, key)
            v = head.content if head else {"counter": 0, "items": []}
            return json.dumps({**v, "version": head.version if head else 0})

        def add_shared(a, inv):
            # the CRDT path goes through the agent-facing `remember` tool logic
            eng.remember(inv.agent, a["delta"], key=key + "/counter", scope=scope, merge="counter")
            eng.remember(inv.agent, {"add": [a["item"]]}, key=key + "/items", scope=scope, merge="set")
            return "ok"

        rejected = {"n": 0}

        async def write_shared(a, inv):
            value = {"counter": a["counter"], "items": a["items"]}
            if mode == "naive":
                eng.remember(inv.agent, value, key=key, scope=scope, merge="lww")
                return "ok"
            if mode == "board_cas":
                ident = await polis_core.identity_for(inv.agent)   # memory:seed (no board task here)
                try:
                    await polis_core.memory_put(ident, None, board_key, value, int(a.get("version", 0)),
                                                {"bench": "contention"})
                    return "ok"
                except Exception as e:                        # a version conflict
                    rejected["n"] += 1
                    return f"conflict: {type(e).__name__}"
            from polis.engram import Conflict
            try:
                eng.remember(inv.agent, value, key=key, scope=scope, expected=int(a.get("version", 0)))
                return "ok"
            except Conflict:
                rejected["n"] += 1
                return "conflict"

        obj = {"type": "object", "properties": {}}
        tools = [Tool(f"read_shared_{tag}", "Read the shared value.", obj, read_shared, permission="memory"),
                 Tool(f"write_shared_{tag}", "Write the shared value.", obj, write_shared, permission="memory"),
                 Tool(f"add_shared_{tag}", "Add to the shared value.", obj, add_shared, permission="memory")]
        undo = [self.ctx.tools.register(t) for t in tools]
        base = {"naive": rmw_policy, "cas_noretry": rmw_policy, "cas_retry": retry_policy,
                "board_cas": retry_policy, "crdt": atomic_policy}[mode]
        noretry = mode == "cas_noretry"

        def pol(user, results):
            if noretry and len(results) == 1:   # send the version we read, but never retry
                cur = json.loads(results[0])
                return "tool", (f"write_shared_{tag}", {"counter": cur["counter"] + 1,
                                                 "items": cur["items"] + [agent_id(user)],
                                                 "version": cur["version"]})
            kind, out = base(user, results)
            if kind == "tool":
                name, args = out
                return kind, (f"{name}_{tag}", args)
            return kind, out

        old = self._policy
        self._policy = pol
        try:
            spec = self._spec("bench", tools=[t.name for t in tools], meta={"seed": True})
            spec.max_steps = 2 * MAX_RETRIES + 8
            await asyncio.gather(*(self._run(f"agent a{i} contention", spec) for i in range(n)))
        finally:
            self._policy = old
            for u in undo:
                u()
        if mode == "crdt":
            counter = engine.value(scope, key + "/counter")
            items = list(engine.value(scope, key + "/items") or [])
        elif mode == "board_cas":
            fact = await polis_core.memory_get(board_key)
            counter, items = fact.value["counter"], fact.value["items"]
        else:
            v = engine.value(scope, key)
            counter, items = v["counter"], v["items"]
        prim = {"naive": "Engram LWW key (blind write)", "cas_noretry": "Engram CAS key, no retry",
                "cas_retry": "Engram CAS key + retry on conflict", "crdt": "Engram CRDT counter + set",
                "board_cas": "board memory CAS + retry"}[mode]
        return {"counter": counter, "items": items, "rejected": rejected["n"], "primitive": prim}
