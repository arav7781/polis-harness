"""OpenCode (``opencode serve`` through the official ``@opencode-ai/sdk``): the
team's notes reach every agent through OpenCode's documented ``instructions``
(rules files put into each agent's system prompt).

OpenCode is a coding-agent server, not a multi-agent framework: it has sessions
(each with its own history, kept on disk), agents defined in config, tools
(built-in, plugins, MCP), sub-agents through its ``task`` tool and project rules
(``AGENTS.md`` and the ``instructions`` config). It has no shared memory store
for many concurrent sessions. So:

* Model: the scripted policy (``Base.turn``, as everywhere) behind an
  OpenAI-compatible stub inside this worker (``bench/goal/http.py``), configured
  as a custom provider (``@ai-sdk/openai-compatible``, ``baseURL`` on 127.0.0.1).
* Tools: ``observe`` and ``share`` from an MCP server (``type: remote``) on the
  same stub; OpenCode shows them to the model as ``bench_observe`` /
  ``bench_share``. Writers run as the agent ``fieldagent`` (only those two
  tools on); question agents as ``analyst`` (every tool off).
* Shared knowledge: ``share`` appends the report's line to the team's notes
  (application code; OpenCode has no store for this) and rewrites
  ``TEAM_NOTES.md`` in the project directory, listed in the config's
  ``instructions``, so OpenCode puts it into every agent's system prompt. The
  file holds the newest notes that fit the 1,500-token budget (OpenCode does no
  ranking or budgeting of instruction files), the same rule as the other
  chronological mechanisms.
* Verdict: the failed claim's note is removed and the file rewritten.
* Crash: the stub answers the killed call with an HTTP 400 (see
  ``bench/goal/http.py``); OpenCode ends that prompt with an error and keeps the
  session (the ``observe`` call and its result are in it). The successor sends
  "Continue the task." to the same session (``session.prompt``), OpenCode's way
  to continue a conversation; the model sees the logged report and shares it.
* One OpenCode server for the whole run; a session per writer task and per
  question agent (``session.create`` + ``session.prompt``).
"""

from __future__ import annotations

import os

from bench.harnesses import oc
from bench.harnesses.http_stub import Stub

from .base import Base
from .http import goal_policy
from .world import fit_tail, tokens

NAME = "OpenCode"
NOTES_FILE = "TEAM_NOTES.md"
HEADER = "Shared notes from the team (newest last):"


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        self.common(world, latency)
        self.notes_list: list = []           # (task, line)
        self.session_of: dict = {}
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
        off = {"*": False}
        agents = {"fieldagent": {"mode": "primary", "description": "Field agent.", "prompt": "You are a field agent.",
                                 "tools": {**off, "bench_observe": True, "bench_share": True}},
                  "analyst": {"mode": "primary", "description": "Analyst.", "prompt": "You are an analyst.",
                              "tools": dict(off)}}
        self.oc = oc.OpenCode()
        await self.oc.start(oc.config(port, agents, {"instructions": [NOTES_FILE]}), project=self.project)

    def _render(self) -> None:
        lines = fit_tail([line for _, line in self.notes_list])
        tmp = os.path.join(self.project, NOTES_FILE + ".tmp")
        with open(tmp, "w") as f:
            f.write(HEADER + "\n" + "\n".join(lines) + "\n")
        os.replace(tmp, os.path.join(self.project, NOTES_FILE))

    def _share(self, key: str, text: str, task: str = "") -> str:
        self.notes_list.append((task, text))
        self.log_share(task, text)
        self._render()
        return "ok: shared"

    async def _prompt(self, op: str, **kw) -> dict:
        r = await self.oc.request(op, **kw)
        if r.get("error"):
            raise RuntimeError(f"opencode: {r['error']}")
        return r

    async def run_worker(self, task) -> None:
        r = await self.oc.request("run", title=f"field {task.id}", agent="fieldagent",
                                  text=self.world.worker_prompt(task))
        self.session_of[task.id] = r.get("sessionID")
        if r.get("error"):
            raise RuntimeError(f"opencode: {r['error']}")

    async def recover(self, task) -> None:
        await self._prompt("continue", sessionID=self.session_of[task.id], agent="fieldagent",
                           text="Continue the task.")

    async def verdict(self, task, passed: bool) -> None:
        if not passed:
            self.notes_list = [(t, line) for t, line in self.notes_list if t != task.id]
            self._render()

    async def ask(self, q) -> dict:
        await self._prompt("run", title=f"question {q.id}", agent="analyst", text=self.world.question_prompt(q))
        full = self.seen.get(q.id, {}).get("input", "")
        i = full.find(HEADER)
        memory = ""
        if i >= 0:
            j = full.find("\nInstructions from:", i)
            memory = full[i:j if j > 0 else len(full)]
            k = memory.find("QUESTION:")
            if k > 0:
                memory = memory[:k]
        return {"memory": memory, "memory_tokens": tokens(memory)}

    async def stop(self) -> None:
        self.network = self.oc.network_report()
        await self.oc.stop()
        await self.stub.stop()

    def notes(self) -> dict:
        return {"memory": f"OpenCode instructions file ({NOTES_FILE}, in every agent's system prompt) holding the "
                          "newest team notes that fit the budget; share/observe are MCP tools",
                "verdict": "failed claim's note removed, file rewritten",
                "crash_recovery": "OpenCode session storage: successor prompts the same session",
                "network": self.oc.network_report(), "versions": oc.versions(),
                "stub_stats": dict(self.stub.stats)}
