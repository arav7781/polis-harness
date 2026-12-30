"""CrewAI (1.x), used as its docs show.

* Model: a ``BaseLLM`` subclass (CrewAI's documented custom-LLM interface),
  so no litellm/provider client and no network. It reports native function
  calling, returns OpenAI-style tool calls, and sleeps for the simulated
  latency. ``acall`` awaits ``asyncio.sleep``; the sync ``call`` (used when
  CrewAI runs a crew on a thread) uses ``time.sleep``.
* Agent: ``Agent(role, goal, backstory, llm, tools)`` + ``Task`` +
  ``Crew``, one crew per agent run, started with ``Crew.akickoff()`` (the
  native-async kickoff; ``kickoff_async`` wraps the sync kickoff in a
  thread).
* Telemetry: the documented opt-outs (CREWAI_DISABLE_TELEMETRY,
  OTEL_SDK_DISABLED, ...) are set by the runner, and the network guard in
  common.py refuses and records any outbound connection.
* Fan-out: ``Crew.akickoff_for_each(inputs)``, CrewAI's documented way to
  run a crew over many inputs concurrently, between a parent planning turn
  and a merge turn (as in the plain-asyncio baseline). An earlier version
  used a parent agent with K tool calls; CrewAI runs one turn's tool calls
  one after another, so that version was sequential and we dropped it as
  unfair to CrewAI.
"""

# (no `from __future__ import annotations`: pydantic reads field types at runtime)

import asyncio
import json
import time
import uuid
from typing import Any

from .common import decide, prompt_for, sleep_latency, work

NAME = "CrewAI"


def _make_llm_cls():
    from crewai.llms.base_llm import BaseLLM

    class ScriptedLLM(BaseLLM):
        latency: float = 0.0
        policy: Any = None

        def supports_function_calling(self) -> bool:
            return True

        def supports_stop_words(self) -> bool:
            return False

        def get_context_window_size(self) -> int:
            return 128_000

        def _answer(self, messages) -> Any:
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            user = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") in ("user", "system"))
            results = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
            kind, out = (self.policy or decide)(user, results)
            if kind == "final":
                return out
            calls = out if isinstance(out, list) else [out]
            return [{"id": f"call_{len(results)}_{j}_{uuid.uuid4().hex[:6]}", "type": "function",
                     "function": {"name": n, "arguments": json.dumps(a)}} for j, (n, a) in enumerate(calls)]

        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
                 from_agent=None, response_model=None):
            if self.latency:
                time.sleep(self.latency)
            return self._answer(messages)

        async def acall(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
                        from_agent=None, response_model=None):
            await sleep_latency(self.latency)
            return self._answer(messages)

    return ScriptedLLM


def _tool(name: str, description: str, fn, schema_fields: dict):
    """A CrewAI BaseTool built from a plain function (``@tool`` equivalent)."""
    from crewai.tools import BaseTool
    from pydantic import create_model
    Args = create_model(f"{name}_args", **schema_fields)

    class T(BaseTool):
        name: str = ""
        description: str = ""
        args_schema: Any = Args

        def _run(self, **kw) -> str:
            return fn(**kw)

    return T(name=name, description=description)


class Adapter:
    name = NAME

    async def start(self, latency: float) -> None:
        self.latency = latency
        self.LLM = _make_llm_cls()
        self.llm = self.LLM(model="scripted", latency=latency)
        self.work_tool = _tool("work", "Do the work for a task.", lambda task, i: work(task, i),
                               {"task": (str, ...), "i": (int, ...)})

    async def stop(self) -> None:
        pass

    def _crew(self, prompt: str, tools, llm=None, max_iter: int = 25):
        from crewai import Agent, Crew, Task
        agent = Agent(role="worker", goal="Do the task.", backstory="A benchmark agent.", llm=llm or self.llm,
                      tools=tools, verbose=False, allow_delegation=False, max_iter=max_iter)
        task = Task(description=prompt, expected_output="The result.", agent=agent)
        return Crew(agents=[agent], tasks=[task], verbose=False)

    async def _kick(self, crew) -> str:
        out = await crew.akickoff()
        return str(out.raw)

    async def run_agent(self, task: str, n_tools: int = 1) -> str:
        return await self._kick(self._crew(prompt_for(task, n_tools), [self.work_tool], max_iter=n_tools + 5))

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        # CrewAI's documented way to run one crew over many inputs at once:
        # Crew.akickoff_for_each (native async; one copy of the crew per input).
        await sleep_latency(self.latency)                       # parent's planning model turn
        child = self._crew(prompt_for("{task}"), [self.work_tool])
        outs = await child.akickoff_for_each(inputs=[{"task": f"{parent}-c{j}"} for j in range(k)])
        await sleep_latency(self.latency)                       # parent's merge model turn
        return [str(o.raw) for o in outs]

    async def contention(self, n: int, mode: str) -> dict:
        """naive: a shared dict read and written by tools over two steps.
        lock: CrewAI has no shared-state primitive for concurrent crews (its
        Memory needs an embedding model), so the best is an application
        threading.Lock inside one tool."""
        import threading
        from .contention import atomic_policy, rmw_policy
        state: dict[str, Any] = {"counter": 0, "items": []}
        lock = threading.Lock()

        def read_shared() -> str:
            return json.dumps({"counter": state["counter"], "items": list(state["items"])})

        def write_shared(counter: int, items: list) -> str:
            state["counter"], state["items"] = counter, items
            return "ok"

        def add_shared(delta: int, item: str) -> str:
            with lock:
                state["counter"] += delta
                state["items"].append(item)
            return "ok"

        tools = [_tool("read_shared", "Read the shared value.", read_shared, {}),
                 _tool("write_shared", "Write the shared value.", write_shared,
                       {"counter": (int, ...), "items": (list, ...)}),
                 _tool("add_shared", "Add to the shared value.", add_shared, {"delta": (int, ...), "item": (str, ...)})]
        llm = self.LLM(model="scripted", latency=self.latency, policy=rmw_policy if mode == "naive" else atomic_policy)
        await asyncio.gather(*(self._kick(self._crew(f"agent a{i} contention", tools, llm=llm)) for i in range(n)))
        return {"counter": state["counter"], "items": state["items"],
                "primitive": "shared dict" if mode == "naive" else "threading.Lock (application code)"}
