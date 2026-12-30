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

from .base import Base
from .world import fit_tail, tokens

NAME = "Plain asyncio"


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        self.common(world, latency)
        self.notes_list: list = []          # (task, line)

    def _share(self, key: str, text: str, task: str) -> str:
        self.notes_list.append((task, text))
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
            self.notes_list = [(t, line) for t, line in self.notes_list if t != task.id]

    async def ask(self, q) -> dict:
        lines = fit_tail([line for _, line in self.notes_list])
        memory = "Shared notes (newest last):\n" + "\n".join(lines)
        await self._loop("You are an analyst.\n" + memory, self.world.question_prompt(q))
        return {"memory": memory, "memory_tokens": tokens(memory)}

    def notes(self) -> dict:
        return {"memory": "shared Python list; question agents get the newest notes that fit the budget",
                "verdict": "failed claim's note removed from the list", "crash_recovery": "none (fresh run)"}
