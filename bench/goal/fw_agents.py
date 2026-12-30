"""OpenAI Agents SDK: Sessions plus shared run context, as its docs show.

* Model: a custom ``agents.Model`` (as in bench/harnesses) applying the
  shared scripted policy; tracing disabled.
* Shared knowledge: the SDK has no shared long-term memory store; its
  documented ways to give agents data are the run *context* (any Python
  object passed as ``Runner.run(..., context=...)`` and reached by tools
  through ``RunContextWrapper``) and dynamic ``instructions`` (a function of
  that context). Writers' ``share`` tool appends to ``context.notes``; a
  question agent's instructions function puts the newest notes that fit the
  1,500-token budget in its system prompt (the SDK does no ranking; the
  hosted ``FileSearchTool`` / vector stores need the OpenAI API and are not
  usable offline).
* Sessions: every writer runs with its own ``SQLiteSession(task_id, db)``
  (the SDK's built-in session memory, on a file). A shared session as the
  team's notes was considered and not used: every run with that session
  would append its own messages to it, and every question agent would see
  the other agents' conversations.
* Verdict: the failed claim's note is removed from ``context.notes``.
* Crash: the session holds the conversation items saved so far; the
  successor runs ``Runner.run(agent, "Continue the task.", session=same)``,
  the documented way to continue a conversation.
"""

# (no `from __future__ import annotations`: the SDK reads tool type hints at runtime)

import json
import os
from dataclasses import dataclass, field

from .base import Base
from .world import fit_tail, tokens

NAME = "OpenAI Agents SDK"


@dataclass
class Shared:
    notes: list = field(default_factory=list)        # (task, line)


def _model_cls(adapter):
    from agents import Model, ModelResponse, Usage
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    def _text(c) -> str:
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
        return str(c or "")

    class ScriptedModel(Model):
        async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                               tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            users, results, parts = [], [], [system_instructions or ""]
            items = [{"role": "user", "content": input}] if isinstance(input, str) else input
            for item in items:
                d = item if isinstance(item, dict) else item.model_dump()
                if d.get("role") == "user":
                    users.append(_text(d.get("content")))
                    parts.append(users[-1])
                elif d.get("type") == "function_call_output":
                    out = d.get("output")
                    results.append(out if isinstance(out, str) else json.dumps(out))
                    parts.append(results[-1])
                else:
                    parts.append(_text(d.get("content")) or json.dumps(d.get("arguments", "")))
            kind, *rest = await adapter.turn(users, results, "\n".join(parts))
            n = len(results)
            if kind == "final":
                out = [ResponseOutputMessage(id=f"msg_{n}", role="assistant", status="completed", type="message",
                                             content=[ResponseOutputText(text=rest[0], type="output_text",
                                                                         annotations=[])])]
            else:
                name, args = rest
                out = [ResponseFunctionToolCall(arguments=json.dumps(args), call_id=f"call_{n}", name=name,
                                                type="function_call", id=f"fc_{n}", status="completed")]
            return ModelResponse(output=out, usage=Usage(), response_id=None)

        def stream_response(self, *a, **kw):
            raise NotImplementedError

    return ScriptedModel


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        from agents import Agent, RunContextWrapper, function_tool, set_tracing_disabled
        set_tracing_disabled(True)
        self.common(world, latency)
        self.shared = Shared()
        self.db = os.path.join(workdir, "sessions.sqlite")
        model = _model_cls(self)()
        adapter = self

        @function_tool(name_override="observe")
        def observe(task: str) -> str:
            """Read the field report of a task (it can be read once)."""
            return adapter.observe(task)

        @function_tool(name_override="share")
        def share(ctx: RunContextWrapper[Shared], key: str, text: str, task: str) -> str:
            """Share a finding with the team."""
            ctx.context.notes.append((task, text))
            adapter.log_share(task, text)
            return "ok: shared"

        def analyst_instructions(ctx: RunContextWrapper[Shared], agent) -> str:
            lines = fit_tail([line for _, line in ctx.context.notes])
            return "You are an analyst.\nShared notes from the team (newest last):\n" + "\n".join(lines)

        self.writer = Agent(name="field_agent", instructions="You are a field agent.", tools=[observe, share],
                            model=model)
        self.analyst = Agent(name="analyst", instructions=analyst_instructions, model=model)

    def _session(self, task):
        from agents import SQLiteSession
        return SQLiteSession(task.id, self.db)

    async def run_worker(self, task) -> None:
        from agents import Runner
        await Runner.run(self.writer, self.world.worker_prompt(task), context=self.shared,
                         session=self._session(task), max_turns=8)

    async def recover(self, task) -> None:
        from agents import Runner
        await Runner.run(self.writer, "Continue the task.", context=self.shared, session=self._session(task),
                         max_turns=8)

    async def verdict(self, task, passed: bool) -> None:
        if not passed:
            self.shared.notes = [(t, line) for t, line in self.shared.notes if t != task.id]

    async def ask(self, q) -> dict:
        from agents import Runner
        await Runner.run(self.analyst, self.world.question_prompt(q), context=self.shared, max_turns=2)
        full = self.seen.get(q.id, {}).get("input", "")
        i, j = full.find("Shared notes from the team"), full.find("QUESTION:")
        memory = full[i:j] if i >= 0 else ""
        return {"memory": memory, "memory_tokens": tokens(memory)}

    def notes(self) -> dict:
        return {"memory": "shared run context (context.notes) + dynamic instructions with the newest notes that "
                          "fit the budget; one SQLiteSession per writer task",
                "verdict": "failed claim removed from context.notes",
                "crash_recovery": "SQLiteSession: successor continues the task's session"}
