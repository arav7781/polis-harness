"""Baseline: no framework. A minimal hand-written agent loop on asyncio.

This is the floor: the least work any harness can do for "call the model,
run the tool it asked for, call the model again". It keeps the conversation
as a list of dicts, nothing else (no persistence, no events, no tracing).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .common import decide, prompt_for, sleep_latency, work

NAME = "Plain asyncio"


class Adapter:
    name = NAME

    async def start(self, latency: float) -> None:
        self.latency = latency

    async def stop(self) -> None:
        pass

    async def _model(self, messages: list[dict], policy=decide) -> tuple[str, Any]:
        await sleep_latency(self.latency)
        user = next(m["content"] for m in messages if m["role"] == "user")
        results = [m["content"] for m in messages if m["role"] == "tool"]
        return policy(user, results)

    async def _loop(self, prompt: str, tools: dict, policy=decide) -> str:
        messages: list[dict] = [{"role": "user", "content": prompt}]
        for _ in range(64):
            kind, out = await self._model(messages, policy)
            if kind == "final":
                return out
            name, args = out
            messages.append({"role": "assistant", "tool_call": {"name": name, "args": args}})
            res = tools[name](**args)
            if asyncio.iscoroutine(res):
                res = await res
            messages.append({"role": "tool", "content": res if isinstance(res, str) else json.dumps(res)})
        raise RuntimeError("too many steps")

    async def run_agent(self, task: str, n_tools: int = 1) -> str:
        return await self._loop(prompt_for(task, n_tools), {"work": work})

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        # the parent "spawns" k child loops with asyncio.gather, then merges
        await sleep_latency(self.latency)                   # parent's planning turn
        outs = await asyncio.gather(*(self.run_agent(f"{parent}-c{j}") for j in range(k)))
        await sleep_latency(self.latency)                   # parent's merge turn
        return list(outs)

    # -- shared-state contention ----------------------------------------------
    async def contention(self, n: int, mode: str) -> dict:
        from .contention import rmw_policy, atomic_policy
        state: dict[str, Any] = {"counter": 0, "items": []}
        lock = asyncio.Lock()

        def read_shared() -> str:
            return json.dumps({"counter": state["counter"], "items": list(state["items"])})

        def write_shared(counter: int, items: list) -> str:
            state["counter"], state["items"] = counter, items      # last write wins
            return "ok"

        async def add_shared(delta: int, item: str) -> str:
            async with lock:                                        # app-level lock: atomic update
                state["counter"] += delta
                state["items"].append(item)
            return "ok"

        tools = {"read_shared": read_shared, "write_shared": write_shared, "add_shared": add_shared}
        policy = rmw_policy if mode == "naive" else atomic_policy
        await asyncio.gather(*(self._loop(f"agent a{i} contention", tools, policy) for i in range(n)))
        return {"counter": state["counter"], "items": state["items"],
                "primitive": "none (dict)" if mode == "naive" else "asyncio.Lock (application code)"}
