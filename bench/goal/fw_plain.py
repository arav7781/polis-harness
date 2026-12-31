"""Baseline, no framework: a hand-written agent loop on asyncio and one
shared Python list of notes.

* Share: append the report's line to the shared list.
* Verdict: a failed claim's note is removed from the list (it is a plain list).
* Question agent: the system message holds the newest notes that fit the
  1,500-token budget ("last notes"), the usual hand-rolled shared scratchpad.
* Crash: nothing persists a dead agent's conversation; the successor starts
  the task again.
"""

from __future__ import annotations

import re

from .base import Base
from .world import Notes, fit_head, tokens

NAME = "Plain asyncio"


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        self.common(world, latency)
        self.store = Notes(self.setup or "log")

    def _share(self, key: str, text: str, task: str) -> str:
        self.store.add(task, self.world.task(task).team, key, text)
        self.log_share(task, text)
        return "ok: shared"

    async def _loop(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        tools = {"observe": lambda task: self.observe(task), "share": self._share}
        for _ in range(16):
            full = "\n".join(m["content"] for m in msgs)
            kind, *rest = await self.turn([user], [m["content"] for m in msgs if m["role"] == "tool"], full)
            if kind == "final":
                return rest[0]
            name, args = rest
            msgs.append({"role": "assistant", "content": f"call {name}({args})"})
            msgs.append({"role": "tool", "content": tools[name](**args)})
        raise RuntimeError("too many steps")

    async def run_worker(self, task) -> None:
        await self._loop("You are a field agent.", self.world.worker_prompt(task))

    async def recover(self, task) -> None:
        await self.run_worker(task)          # no persisted conversation: start again

    async def verdict(self, task, passed: bool) -> None:
        if not passed:
            self.store.drop(task.id)

    async def ask(self, q) -> dict:
        memory = self._memory(self.world.question_prompt(q))
        await self._loop("You are an analyst.\n" + memory, self.world.question_prompt(q))
        return {"memory": memory, "memory_tokens": tokens(memory)}

    def _memory(self, question: str) -> str:
        return "Shared notes (newest last):\n" + "\n".join(self.store.lines())

    def notes(self) -> dict:
        return {"memory": "shared Python list; question agents get the newest notes that fit the budget",
                "verdict": "failed claim's note removed from the list", "crash_recovery": "none (fresh run)"}


class SearchAdapter(Adapter):
    """The same loop with keyword search: one note per team and key, ranked by BM25 against the question.
    What a team gets from an afternoon of its own code, so that every harness has it to beat."""
    name = "Keyword search, no harness"

    async def start(self, world, latency: float, workdir: str) -> None:
        await super().start(world, latency, workdir)
        self.store = Notes("keyed")

    def _memory(self, question: str) -> str:
        from rank_bm25 import BM25Okapi
        words = lambda t: re.findall(r"[a-z0-9]+", t.lower())  # noqa: E731
        lines = [line for _, _, line in self.store.items]
        if not lines:
            return "Shared notes, best match first:"
        scores = BM25Okapi([words(line) for line in lines]).get_scores(words(question))
        best = [lines[i] for i in sorted(range(len(lines)), key=lambda i: (-scores[i], i))]
        limit = int(self.setup[3:]) if self.setup.startswith("top") else len(best)
        return "Shared notes, best match first:\n" + "\n".join(fit_head(best[:limit]))

    def notes(self) -> dict:
        return {**super().notes(), "memory": "shared Python list, one note per team and key, ranked by BM25"}
