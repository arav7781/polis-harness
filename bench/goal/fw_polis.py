"""Polis: Engram through the engram plugin's automatic context and tools.

* Harness: ``Polis(profile="test")``, the full harness with the scripted
  model (as in bench/harnesses), with the Engram plugin configured for this
  goal: ``url="mem://"`` (in-memory; the default is an on-disk log),
  ``budget_tokens=1500`` (the automatic context's budget, the same budget as
  every other framework), read access to every team's and run's scope
  (``agent_caps``) and background consolidation off (``consolidate_every_s=0``;
  ``settle()`` runs it between phases instead, so timing cannot change what
  is consolidated).
* Who is who: every agent's meta names its team, run (one run per team) and
  task (``engram.team`` / ``engram.run`` / ``engram.task``, the plugin's
  documented explicit form; the board fills these itself when tasks run
  through the orchestrator).
* Writers: ``ctx.agents.create(spec, session=...)`` with the tools
  ``observe`` and Engram's own ``remember``: ``remember(content=<line>,
  key=<fact key>, entities=[<entity>], expected_version=0)``. A keyed write
  goes to the run scope and is compare-and-set, so a same-team correction
  gets a conflict that shows the current version, and writes again with
  that version (a new version of the same key; superseded versions never
  reach the context). A sloppy agent of another team writes in its own
  run's scope: a competing claim.
* Verdict: ``ctx.engram.on_verdict(task_id, passed)``, the call the board
  makes when its verifier rules on a task; trust follows verified outcomes,
  and claims about the same key are collapsed to the most trusted.
* Question agent: no tools; the plugin's ``engram`` system-prompt section
  (context pyramid digests + one search over every scope the agent may read,
  ranked, deduplicated, packed to 1,500 tokens) is all it gets.
* Crash: every turn is in the agent's session log; the successor is
  ``ctx.agents.resume(session_id)`` run with ``run(None)``, Polis's
  documented way to continue a session a dead process left behind.
"""

from __future__ import annotations

import re
import tempfile

from .base import Base
from .world import tokens

NAME = "Polis"
_CONFLICT = re.compile(r"the current version is (\d+)")
HEADER = "Engram, the collective memory"
PLAIN_HEADER = "What your team has found out (shared memory"


class Adapter(Base):
    name = NAME
    share_tool = "remember"
    #: single-setting ablations (documented Engram settings), to show where context budget goes:
    #: ``record_results=False``: no episodic "<agent> finished: <output>" record per finished task;
    #: ``spec.meta["engram.digests"]=False`` for question agents: no context-pyramid digests in their budget
    no_results = False
    no_digests = False
    #: "Polis (HTTP)": the same harness with its OpenAI-compatible model adapter
    #: (``polis.plugins.llm_openai``) against the scripted stub in this worker, as OpenCode
    http = False

    async def start(self, world, latency: float, workdir: str) -> None:
        from polis.kernel import Tool
        from polis.kernel.types import AgentSpec
        from polis.sdk import Polis
        self.common(world, latency)
        self.ws = tempfile.mkdtemp(prefix="goal-polis-", dir=workdir)
        engram_cfg = {"url": "mem://", "budget_tokens": 1500, "consolidate_every_s": 0,
                      "agent_caps": ["mem:read:task:*", "mem:read:run:*", "mem:read:team:*", "mem:read:org"]}
        if self.no_results:
            engram_cfg["record_results"] = False
        patches = [[{"id": "engram", "config": engram_cfg},
                    {"id": "lex", "disable": True}, {"id": "gst", "disable": True},
                    {"id": "telemetry", "disable": True}]]
        settings = {"guard": {"max_concurrent_requests": 512}}
        if self.http:
            from bench.harnesses.http_stub import Stub

            from .http import goal_policy
            self.stub = Stub(goal_policy(self))
            port = await self.stub.start()
            patches.append([{"id": "llm", "use": "polis.plugins.llm_openai",
                             "config": {"base_url": f"http://127.0.0.1:{port}/v1", "model": "scripted",
                                        "require_key": False, "max_concurrency": 512, "timeout": 600}}])
        self.p = Polis(profile="test", workspace=self.ws, settings=settings, patches=patches, yes=True)
        await self.p.start()
        ctx = self.ctx = self.p.ctx
        self.eng = ctx.engram
        adapter = self

        async def policy(req):
            users = [m.content for m in req.messages if m.role == "user"]
            results = [m.content for m in req.messages if m.role == "tool"]
            full = (req.system or "") + "\n" + "\n".join(str(m.content) for m in req.messages)
            kind, *rest = await adapter.turn(users, results, full)
            if kind == "final":
                if any("QUESTION:" in (u or "") for u in users):
                    adapter._systems[req.meta.get("agent_id")] = req.system or ""
                return rest[0]
            name, args = rest
            return {"tool": name, "args": args}

        self._systems: dict = {}
        if not self.http:
            ctx.llm.register("goal-writer", policy)
            ctx.llm.register("goal-analyst", policy)
        ctx.tools.register(Tool("observe", "Read the field report of a task (it can be read once).",
                                {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]},
                                lambda a, inv: adapter.observe(a["task"])))

        def on_tool(inv, res, *_):
            if inv.call.name == "remember" and not res.is_error:
                task = (getattr(inv.agent, "meta", None) or {}).get("engram.task")
                adapter.log_share(task, str(inv.call.arguments.get("content", "")))
        ctx.on("tools/called", on_tool)
        ctx.agents.register_preset(AgentSpec(name="goal-writer", instructions="You are a field agent.",
                                             tools=["observe", "remember"], max_steps=12,
                                             permission_preset="full-auto"))
        ctx.agents.register_preset(AgentSpec(name="goal-analyst", instructions="You are an analyst.", tools=[],
                                             max_steps=3, permission_preset="full-auto",
                                             meta={"engram.digests": False} if self.no_digests else {}))
        self.session_of: dict = {}

    # -- the share tool: Engram's remember, compare-and-set --------------------------------
    def share_args(self, report: dict, share_results: list) -> dict:
        args = {"content": report["line"], "key": report["key"], "entities": [report["entity"]],
                "importance": 0.6, "expected_version": 0}
        if share_results:
            m = _CONFLICT.search(share_results[-1])
            if m:
                args["expected_version"] = int(m.group(1))     # a correction replaces the version it was shown
        return args

    def llm_share_args(self, args: dict, task: str) -> dict:
        """A model's ``share(key, text, expected_version?)`` -> Engram's ``remember``: the entity is the
        one the key names (``kind/id/attr`` -> ``kind:id``); compare-and-set only when the model passed
        ``expected_version`` (without it a keyed write is a new version of the key)."""
        key = str(args.get("key", ""))
        parts = key.split("/")
        out = {"content": str(args.get("text", "")), "key": key, "importance": 0.6,
               "entities": [f"{parts[0]}:{parts[1]}"] if len(parts) >= 2 and parts[0] and parts[1] else []}
        if args.get("expected_version") is not None:
            out["expected_version"] = int(args["expected_version"])
        return out

    def share_done(self, share_results: list) -> bool:
        if not share_results:
            return False
        if share_results[-1].startswith("conflict") and len(share_results) < 4:
            return False
        return True

    def _meta(self, team: str, task_id: str) -> dict:
        return {"engram.team": team, "engram.run": f"run-{team}", "engram.task": task_id}

    async def run_worker(self, task) -> None:
        ses = self.ctx.sessions.create(meta={"title": task.id, "agent": "goal-writer"})
        self.session_of[task.id] = ses.id
        agent = self.ctx.agents.create("goal-writer", session=ses, workspace=self.ws)
        agent.meta.update(self._meta(task.team, task.id))
        res = await agent.run(self.world.worker_prompt(task))
        if res.status != "completed":
            raise RuntimeError(f"writer ended {res.status}: {res.error}")

    async def recover(self, task) -> None:
        agent = self.ctx.agents.resume(self.session_of[task.id], "goal-writer", workspace=self.ws)
        agent.meta.update(self._meta(task.team, task.id))
        res = await agent.run(None)
        if res.status != "completed":
            raise RuntimeError(f"successor ended {res.status}: {res.error}")

    async def verdict(self, task, passed: bool) -> None:
        self.eng.on_verdict(task.id, passed)

    async def settle(self) -> None:
        self.settled = self.eng.settle(max_ticks=200)

    async def ask(self, q) -> dict:
        agent = self.ctx.agents.create("goal-analyst", workspace=self.ws)
        agent.meta.update(self._meta(q.team, q.id))
        res = await agent.run(self.world.question_prompt(q))
        if res.status != "completed":
            raise RuntimeError(f"analyst ended {res.status}: {res.error}")
        system = self._systems.pop(agent.id, "")
        if self.http:                       # the stub saw the system prompt as the first message
            system = self.seen.get(q.id, {}).get("input", "")
        i = max(system.find(HEADER), system.find(PLAIN_HEADER))
        memory = ""
        if i >= 0:
            j = system.find("\n\nShared memory:\n- Memory facts", i)
            memory = system[i:j if j > 0 else len(system)].partition("\nQUESTION:")[0]
        return {"memory": memory, "memory_tokens": tokens(memory)}

    async def stop(self) -> None:
        await self.p.close()
        if self.http:
            await self.stub.stop()

    def notes(self) -> dict:
        return {"ablation": {"record_results": not self.no_results, "digests": not self.no_digests},
                "memory": "Engram (engram plugin): automatic context section, budget 1,500; writers use the "
                          "remember tool (keyed, compare-and-set)",
                "verdict": "engram.on_verdict (what the board's verifier triggers): trust + dispute collapse",
                "crash_recovery": "ctx.agents.resume(session_id) + run(None)",
                "model": ("llm_openai over HTTP to the scripted stub (killed call answered with HTTP 400)"
                          if self.http else "llm_scripted policy in process"),
                "settle": getattr(self, "settled", None), "engram_report": _brief(self.eng)}


def _brief(eng) -> dict:
    try:
        st = eng.engine.stats()
        return {"records": st.get("records")}
    except Exception:  # noqa: BLE001
        return {}


class NoResultsAdapter(Adapter):
    no_results = True


class NoDigestsAdapter(Adapter):
    no_digests = True


class HttpAdapter(Adapter):
    http = True
