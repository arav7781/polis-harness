"""DeepSeek Harness (``dsh`` through its official SDK): the team's notes reach every agent through
its workspace instructions (``AGENTS.md``, plugin ``dsh-agent-instructions``).

DeepSeek Harness has sessions (each with its own history, logged on disk), sub-agents, a Team mode
(a shared *task list* and messages between one lead's own sub-agents) and workspace instructions. It
ships no shared knowledge store for many independent sessions. So, as for OpenCode:

* Model: the scripted policy (``Base.turn``, as everywhere) behind an OpenAI-compatible stub inside
  this worker (``bench/goal/http.py``), reached through its ``dsh-llm-pi-ai`` plugin.
* Tools: ``observe`` and ``share`` from an MCP server on the same stub. One tool set serves the whole
  runtime (``sdk-minimal`` has no per-session tool filter), so question agents see the two tools as
  well; the scripted policy never calls them there.
* Shared knowledge: ``share`` appends the report's line to the team's notes (application code) and
  rewrites ``AGENTS.md`` in the workspace, which DeepSeek Harness puts into the first request of
  every new session. The file holds the newest notes that fit the 1,500-token budget, the same rule
  as the other chronological mechanisms.
* Verdict: the failed claim's note is removed and the file rewritten.
* Crash: the stub answers the killed call with an HTTP 400 (see ``bench/goal/http.py``); the turn
  ends with an error and the session keeps its history. The successor runs "Continue the task." on
  the same session.
* One runtime for the whole run; a session per writer task and per question agent.
"""

from __future__ import annotations

import os

from bench.harnesses import ds
from bench.harnesses.http_stub import Stub

from .base import Base
from .http import goal_policy
from .world import fit_tail, tokens

NAME = "DeepSeek Harness"
NOTES_FILE = "AGENTS.md"
HEADER = "Shared notes from the team (newest last):"


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        self.common(world, latency)
        self.notes_list: list = []           # (task, line)
        obj = lambda props, req: {"type": "object", "properties": props, "required": req}  # noqa: E731
        tools = {
            "observe": ("Read the field report of a task (it can be read once).",
                        obj({"task": {"type": "string"}}, ["task"]), lambda task: self.observe(task)),
            "share": ("Share a finding with the team.",
                      obj({"key": {"type": "string"}, "text": {"type": "string"}, "task": {"type": "string"}},
                          ["key", "text", "task"]), self._share),
        }
        self.stub = Stub(goal_policy(self), tools)
        port = await self.stub.start()
        self.project = os.path.join(workdir, "project")
        os.makedirs(self.project, exist_ok=True)
        self._render()
        rows = ds.patch(port, "You are an agent on a field team.", [
            {"id": "agent-instructions", "name": "@deepseek-ai/dsh-agent-instructions", "config": {"maxBytes": 65536}}])
        self.dsh = ds.DSH()
        await self.dsh.start(rows, project=self.project)

    def _render(self) -> None:
        lines = fit_tail([line for _, line in self.notes_list])
        tmp = os.path.join(self.project, ".notes.tmp")
        with open(tmp, "w") as f:
            f.write(HEADER + "\n" + "\n".join(lines) + "\n")
        os.replace(tmp, os.path.join(self.project, NOTES_FILE))

    def _share(self, key: str, text: str, task: str = "") -> str:
        self.notes_list.append((task, text))
        self.log_share(task, text)
        self._render()
        return "ok: shared"

    async def _run(self, op: str, sid: str, text: str) -> dict:
        r = await self.dsh.request(op, sessionID=sid, text=text)
        if r.get("error"):
            raise RuntimeError(f"dsh: {r['error']}")
        return r

    async def run_worker(self, task) -> None:
        await self._run("run", f"field-{task.id}", self.world.worker_prompt(task))

    async def recover(self, task) -> None:
        await self._run("continue", f"field-{task.id}", "Continue the task.")

    async def verdict(self, task, passed: bool) -> None:
        if not passed:
            self.notes_list = [(t, line) for t, line in self.notes_list if t != task.id]
            self._render()

    async def ask(self, q) -> dict:
        await self._run("run", f"question-{q.id}", self.world.question_prompt(q))
        full = self.seen.get(q.id, {}).get("input", "")
        i = full.find(HEADER)
        memory = ""
        if i >= 0:
            ends = [j for j in (full.find("</system-reminder>", i), full.find("QUESTION:", i)) if j > 0]
            memory = full[i:min(ends) if ends else len(full)]
        return {"memory": memory, "memory_tokens": tokens(memory)}

    async def stop(self) -> None:
        self.network = self.dsh.network_report()
        await self.dsh.stop()
        await self.stub.stop()

    def notes(self) -> dict:
        return {"memory": f"DeepSeek Harness workspace instructions ({NOTES_FILE}, in every session's first request) "
                          "holding the newest team notes that fit the budget; share/observe are MCP tools",
                "verdict": "failed claim's note removed, file rewritten",
                "crash_recovery": "DeepSeek Harness session log: successor continues the same session",
                "network": self.dsh.network_report(), "versions": ds.versions(),
                "stub_stats": dict(self.stub.stats)}
