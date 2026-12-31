"""What every framework adapter of the goal benchmark shares: the scripted
model turn (one function, translated by each adapter into its framework's
model interface), the kill point of the crash variant, and bookkeeping.

An adapter implements:

* ``start(world, latency, workdir)`` / ``stop()``;
* ``run_worker(task)``: one writer agent run for the task, in the framework,
  with the tools ``observe`` and its own share tool (may raise ``Killed``);
* ``recover(task)``: the framework's documented way for a successor to finish
  a task whose agent died (resume a checkpointed thread or session where the
  framework has one; otherwise a fresh run);
* ``verdict(task, passed)``: apply the checker's verdict through the
  framework's memory API;
* ``settle()``: anything the framework does between phases (Polis:
  consolidation); default nothing;
* ``ask(question)``: one question agent run; returns
  ``{"memory": <the memory text the harness injected>, "answer": {...}}``.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from typing import Optional

from .world import GONE, QUESTION_RE, Killed, World, answer, task_of, writer_step


def is_observation(text: str) -> bool:
    t = (text or "").lstrip()
    return t.startswith(GONE[:9]) or (t.startswith("{") and '"line"' in t and '"key"' in t)


class Base:
    name = "?"
    setup = ""                                      # bench/goal/setups.py; set by the worker before start()
    share_tool = "share"

    def common(self, world: World, latency: float) -> None:
        from .world import FieldReports
        self.world = world
        self.reports = FieldReports(world)
        self.latency = latency
        self.killed: set = set()
        self.shares: dict = defaultdict(list)       # task -> values shared through the share tool
        self.seen: dict = {}                        # question id -> what its model saw and answered
        self.model_calls = 0
        self.model_policy = None                    # bench.goal.llm_policy.ModelPolicy for real-model runs

    # -- the scripted model --------------------------------------------------------------
    def share_args(self, report: dict, share_results: list) -> dict:
        """Arguments of the framework's share tool for a report."""
        return {"key": report["key"], "text": report["line"], "task": report["task"]}

    def share_done(self, share_results: list) -> bool:
        return bool(share_results)

    def llm_share_args(self, args: dict, task: str) -> dict:
        """Arguments of the framework's share tool for a model's ``share(key, text)`` call."""
        return {"key": str(args.get("key", "")), "text": str(args.get("text", "")), "task": task}

    async def turn(self, user_texts: list, results: list, full_input: str):
        """One model call. ``user_texts``: the user messages; ``results``: the
        tool results in the conversation, in order; ``full_input``: every
        character the model receives. Returns ("tool", name, args) or
        ("final", text)."""
        if self.model_policy is not None:           # a real model (bench/goal/llm_policy.py)
            return await self.model_policy.turn(self, user_texts, results, full_input)
        self.model_calls += 1
        await asyncio.sleep(self.latency)
        qm = next((QUESTION_RE.search(u) for u in user_texts if QUESTION_RE.search(u or "")), None)
        if qm:
            return "final", self.answer_question(qm.group(1), full_input)
        observed = [r for r in results if is_observation(r)]
        shared = [r for r in results if not is_observation(r)]
        task = task_of(user_texts)
        done = self.share_done(shared)
        if (task in self.world.doomed and task not in self.killed and observed
                and not observed[-1].startswith("NO REPORT") and not done):
            self.killed.add(task)
            raise Killed(task)
        kind, out = writer_step(user_texts, observed, done)
        if kind == "observe":
            return "tool", "observe", {"task": out}
        if kind == "share":
            return "tool", self.share_tool, self.share_args(out, shared)
        return "final", out

    def answer_question(self, qid: str, full_input: str) -> str:
        q = self._questions[qid]
        ans = answer(full_input, self.world.facts, q.facts)
        self.seen[qid] = {"input": full_input, "answer": ans}
        return json.dumps(ans, sort_keys=True)

    @property
    def _questions(self) -> dict:
        qs = getattr(self, "_qcache", None)
        if qs is None:
            qs = self._qcache = {q.id: q for q in self.world.questions}
        return qs

    # -- tools ---------------------------------------------------------------------------
    def observe(self, task: str) -> str:
        return self.reports.observe(task)

    def log_share(self, task: Optional[str], value: str) -> None:
        if task:
            self.shares[task].append(value)

    # -- defaults ------------------------------------------------------------------------
    async def settle(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def notes(self) -> dict:
        """What this adapter used, for the results file."""
        return {}
