"""CrewAI (1.x): its unified ``Memory``, run offline, as its docs show.

* Model: a ``BaseLLM`` subclass (as in bench/harnesses) applying the shared
  scripted policy.
* Memory: one ``crewai.Memory`` shared by every crew, with its documented
  offline pieces: ``storage=<local LanceDB folder>``, ``embedder=<callable>``
  (the same offline hashing embedder Engram uses; the default embedder is
  OpenAI's API) and ``llm=<the scripted model>``. Memory uses an LLM for
  analysis (inferring scope and categories on save, consolidating similar
  records, distilling long queries, deeper exploration); with no real model
  those steps are switched off through Memory's own settings
  (``consolidation_threshold=1.0`` so no merge is attempted,
  ``query_analysis_threshold`` above any query length, ``exploration_budget=0``),
  and writes pass scope, categories and importance so no inference is needed.
  The scripted model counts any call that is not a benchmark turn
  (``memory_llm_calls`` in the results; it stays 0).
* Writers: a ``Crew`` per task (``Agent`` + ``Task``), tools ``observe`` and
  ``share``; ``share`` calls ``Memory.remember(text, scope="/facts/<team>",
  categories=["fact"], importance=0.6)``. Writer crews get no ``memory=``
  (it would also save an LLM-extracted summary of the task's result).
* Question agent: a ``Crew(memory=<read-only view of the same memory>)``.
  CrewAI's agent recalls memories for the task description before the model
  call (``Agent._retrieve_memory_context``: ``memory.recall(task.description,
  limit=5)``) and appends them to the task prompt. The limit of 5 is fixed in
  CrewAI's code, so at most 5 of the 8 needed facts can be in context.
  ``read_only=True`` keeps question agents from saving their answers.
* Setups ``recall`` and ``recall80``: the application calls ``memory.recall(question,
  limit=...)`` itself, as CrewAI's docs show for direct use, and puts the hits
  before the task, which lifts the limit of 5; a correction replaces the old
  memory through ``Memory.forget``.
* Verdict: ``Memory.forget(record_ids=[...])`` for the failed claim.
* Crash: CrewAI's automatic checkpointing
  (``Crew(checkpoint=CheckpointConfig(on_events=["tool_usage_finished"]))``,
  a checkpoint after every tool call) and, for the successor,
  ``Crew.from_checkpoint(CheckpointConfig(restore_from=<newest>))`` then
  ``akickoff()``, the documented resume.
"""

# (no `from __future__ import annotations`: pydantic reads field types at runtime)

import glob
import json
import os
import uuid
from typing import Any

from .base import Base
from .world import QUESTION_RE, TASK_RE, fit_head, tokens

NAME = "CrewAI"


def _llm_cls(adapter):
    from crewai.llms.base_llm import BaseLLM

    class ScriptedLLM(BaseLLM):
        def supports_function_calling(self) -> bool:
            return True

        def supports_stop_words(self) -> bool:
            return False

        def get_context_window_size(self) -> int:
            return 128_000

        async def _answer(self, messages) -> Any:
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            users = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
            results = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
            full = "\n".join(str(m.get("content", "")) for m in messages)
            if not any(TASK_RE.search(u) or QUESTION_RE.search(u) for u in users):
                adapter.memory_llm_calls += 1          # a memory-analysis call, not a benchmark turn
                return "{}"
            kind, *rest = await adapter.turn(users, results, full)
            if kind == "final":
                return rest[0]
            name, args = rest
            return [{"id": f"call_{len(results)}_{uuid.uuid4().hex[:6]}", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}]

        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
                 from_agent=None, response_model=None):
            import asyncio
            return asyncio.run(self._answer(messages))

        async def acall(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
                        from_agent=None, response_model=None):
            return await self._answer(messages)

    return ScriptedLLM


def _tool(name: str, description: str, fn, fields: dict):
    from crewai.tools import BaseTool
    from pydantic import create_model
    Args = create_model(f"{name}_args", **fields)

    class T(BaseTool):
        name: str = ""
        description: str = ""
        args_schema: Any = Args

        def _run(self, **kw) -> str:
            return fn(**kw)

    return T(name=name, description=description)


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        from crewai import Memory
        from polis.engram.embed import HashingEmbedder
        self.common(world, latency)
        self.memory_llm_calls = 0
        self.workdir = workdir
        self.llm = _llm_cls(self)(model="scripted")
        emb = HashingEmbedder(dim=384)
        knobs = dict(llm=self.llm, embedder=lambda texts: emb.embed(list(texts)), consolidation_threshold=1.0,
                     query_analysis_threshold=10 ** 9, exploration_budget=0)
        self.mem = Memory(storage=os.path.join(workdir, "lancedb"), **knobs)
        self.mem_ro = Memory(storage=self.mem._storage, read_only=True, **knobs)
        self.record_of: dict = {}
        self.record_at: dict = {}                    # (team, key) -> the newest record
        adapter = self

        def share(key: str, text: str, task: str) -> str:
            t = adapter.world.task(task)
            old = adapter.record_at.get((t.team, key))
            if adapter.setup != "auto" and old:           # a correction replaces the old memory
                adapter.mem.forget(record_ids=[old])
            rec = adapter.mem.remember(text, scope=f"/facts/{t.team}", categories=["fact"], importance=0.6)
            if rec is not None:
                adapter.record_of[task] = adapter.record_at[(t.team, key)] = rec.id
            adapter.log_share(task, text)
            return "ok: remembered"

        self.tools = [_tool("observe", "Read the field report of a task (it can be read once).",
                            lambda task: adapter.observe(task), {"task": (str, ...)}),
                      _tool("share", "Share a finding with the team memory.", share,
                            {"key": (str, ...), "text": (str, ...), "task": (str, ...)})]

    def _ckpt(self, task) -> str:
        return os.path.join(self.workdir, "ckpt", task.id)

    def _crew(self, prompt: str, tools, memory=None, checkpoint=None):
        from crewai import Agent, Crew, Task
        agent = Agent(role="field agent" if tools else "analyst", goal="Do the task.", backstory="A team member.",
                      llm=self.llm, tools=tools, verbose=False, allow_delegation=False, max_iter=8)
        task = Task(description=prompt, expected_output="The result.", agent=agent)
        kw = {"memory": memory} if memory is not None else {}
        if checkpoint is not None:
            kw["checkpoint"] = checkpoint
        return Crew(agents=[agent], tasks=[task], verbose=False, **kw)

    async def run_worker(self, task) -> None:
        from crewai.state.checkpoint_config import CheckpointConfig
        ck = CheckpointConfig(location=self._ckpt(task), on_events=["tool_usage_finished"])
        await self._crew(self.world.worker_prompt(task), self.tools, checkpoint=ck).akickoff()

    async def recover(self, task) -> None:
        from crewai import Crew
        from crewai.state.checkpoint_config import CheckpointConfig
        files = sorted(glob.glob(os.path.join(self._ckpt(task), "**", "*"), recursive=True), key=os.path.getmtime)
        files = [f for f in files if os.path.isfile(f)]
        self.recover_mode = getattr(self, "recover_mode", {})
        if files:
            try:
                crew = Crew.from_checkpoint(CheckpointConfig(restore_from=files[-1]))
                for ag in crew.agents:       # a custom model / tool class is not rebuilt from a checkpoint:
                    ag.llm = self.llm        # CrewAI says to set it again after restoring
                    ag.tools = self.tools
                self.recover_mode["from_checkpoint"] = self.recover_mode.get("from_checkpoint", 0) + 1
                await crew.akickoff()
                return
            except Exception as e:  # noqa: BLE001 - record why, then start again
                self.recover_mode["checkpoint_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        self.recover_mode["fresh"] = self.recover_mode.get("fresh", 0) + 1
        await self._crew(self.world.worker_prompt(task), self.tools).akickoff()

    async def verdict(self, task, passed: bool) -> None:
        if not passed and task.id in self.record_of:
            self.mem.forget(record_ids=[self.record_of[task.id]])

    async def ask(self, q) -> dict:
        text = self.world.question_prompt(q)
        if self.setup == "auto":
            await self._crew(text, [], memory=self.mem_ro).akickoff()
        else:
            hits = self.mem_ro.recall(text, limit=80 if self.setup == "recall80" else 300)
            lines = fit_head([f"- {h.record.content}" for h in hits])
            await self._crew("Relevant memories:\n" + "\n".join(lines) + "\n\n" + text, []).akickoff()
        full = self.seen.get(q.id, {}).get("input", "")
        i = full.find("Relevant memories:")
        memory = full[i:] if i >= 0 else ""
        return {"memory": memory, "memory_tokens": tokens(memory)}

    def notes(self) -> dict:
        return {"memory": "crewai.Memory (LanceDB on disk, Engram's hashing embedder, LLM analysis off); "
                          "agent recalls 5 memories for the task description",
                "verdict": "Memory.forget(record_ids)", "crash_recovery": "CheckpointConfig on tool_usage_finished, "
                "Crew.from_checkpoint", "memory_llm_calls": self.memory_llm_calls,
                "recover_modes": getattr(self, "recover_mode", {})}
