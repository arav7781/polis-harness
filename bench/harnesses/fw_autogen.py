"""AutoGen AgentChat (0.7), used as its docs show.

* Model: a custom ``ChatCompletionClient`` (the documented extension point)
  that applies the shared scripted behaviour and awaits the simulated
  latency in ``create``. ``ReplayChatCompletionClient`` was not used because
  it replays one fixed sequence for all callers, which breaks as soon as
  many agents share it concurrently.
* Agent: ``AssistantAgent`` with the tool, ``reflect_on_tool_use=True`` (so
  the model gets the tool result and writes the final answer, like every
  other framework here) and ``max_tool_iterations`` high enough for the
  scripted tool calls. A fresh agent per run (AssistantAgent keeps its
  conversation, so one instance per agent is the documented use).
* Fan-out: the parent's model returns K function calls in one turn; the
  AssistantAgent runs parallel tool calls concurrently; each call runs a new
  child AssistantAgent; the parent's reflection turn merges the results.
"""

# (no `from __future__ import annotations`: the SDK reads tool type hints at runtime)

import asyncio
import json
from typing import Any, AsyncGenerator, Mapping, Optional, Sequence, Union

from .common import decide, prompt_for, sleep_latency, work

NAME = "AutoGen"


def _make_client_cls():
    from autogen_core import FunctionCall
    from autogen_core.models import (ChatCompletionClient, CreateResult, FunctionExecutionResultMessage,
                                     ModelInfo, RequestUsage, UserMessage)

    class ScriptedClient(ChatCompletionClient):
        def __init__(self, latency: float, policy=None):
            self.latency, self.policy, self.calls = latency, policy or decide, 0

        async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                         extra_create_args={}, cancellation_token=None) -> CreateResult:
            self.calls += 1
            await sleep_latency(self.latency)
            user = next((m.content for m in messages if isinstance(m, UserMessage)), "")
            results = [r.content for m in messages if isinstance(m, FunctionExecutionResultMessage) for r in m.content]
            kind, out = self.policy(user if isinstance(user, str) else str(user), results)
            usage = RequestUsage(prompt_tokens=0, completion_tokens=0)
            if kind == "final":
                return CreateResult(finish_reason="stop", content=out, usage=usage, cached=False)
            calls = out if isinstance(out, list) else [out]
            return CreateResult(finish_reason="function_calls", usage=usage, cached=False,
                                content=[FunctionCall(id=f"call_{len(results)}_{j}", name=n, arguments=json.dumps(a))
                                         for j, (n, a) in enumerate(calls)])

        async def create_stream(self, messages, **kw) -> AsyncGenerator[Union[str, CreateResult], None]:
            yield await self.create(messages, **kw)

        async def close(self) -> None:
            pass

        def actual_usage(self):
            return RequestUsage(prompt_tokens=0, completion_tokens=0)

        def total_usage(self):
            return RequestUsage(prompt_tokens=0, completion_tokens=0)

        def count_tokens(self, messages, *, tools=[]) -> int:
            return 0

        def remaining_tokens(self, messages, *, tools=[]) -> int:
            return 1_000_000

        @property
        def capabilities(self):
            return self.model_info

        @property
        def model_info(self) -> ModelInfo:
            return ModelInfo(vision=False, function_calling=True, json_output=False, family="unknown",
                             structured_output=False, multiple_system_messages=True)

    return ScriptedClient


class Adapter:
    name = NAME

    async def start(self, latency: float) -> None:
        from autogen_core.tools import FunctionTool
        self.latency = latency
        self.Client = _make_client_cls()
        self.client = self.Client(latency)
        self.work_tool = FunctionTool(work, description="Do the work for a task.", name="work")

    async def stop(self) -> None:
        await self.client.close()

    def _agent(self, name: str, tools, client=None, iterations: int = 2):
        from autogen_agentchat.agents import AssistantAgent
        return AssistantAgent(name, model_client=client or self.client, tools=tools,
                              reflect_on_tool_use=True, max_tool_iterations=iterations)

    async def _run(self, agent, prompt: str) -> str:
        res = await agent.run(task=prompt)
        return res.messages[-1].content

    async def run_agent(self, task: str, n_tools: int = 1) -> str:
        return await self._run(self._agent("worker", [self.work_tool], iterations=n_tools + 1),
                               prompt_for(task, n_tools))

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        from autogen_core.tools import FunctionTool

        async def run_subagent(task: str) -> str:
            return await self.run_agent(task)

        sub_tool = FunctionTool(run_subagent, description="Run a sub-agent on a task.", name="run_subagent")

        def lead_policy(user, results):
            if not results:
                return "tool", [("run_subagent", {"task": f"{parent}-c{j}"}) for j in range(k)]
            return "final", "\n".join(results)

        lead = self._agent("lead", [sub_tool], client=self.Client(self.latency, lead_policy), iterations=1)
        out = await self._run(lead, f"Fan out {k} jobs.")
        return out.split("\n") if out else []

    async def contention(self, n: int, mode: str) -> dict:
        """naive: a shared Python object read and written by tools over two
        agent steps. memory: autogen_core ``ListMemory.add`` (append-only)
        per update; counter = number of entries."""
        from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
        from autogen_core.tools import FunctionTool
        from .contention import atomic_policy, rmw_policy
        state: dict[str, Any] = {"counter": 0, "items": []}
        memory = ListMemory(name="shared")

        def read_shared() -> str:
            return json.dumps({"counter": state["counter"], "items": list(state["items"])})

        def write_shared(counter: int, items: list[str]) -> str:
            state["counter"], state["items"] = counter, items
            return "ok"

        async def add_shared(delta: int, item: str) -> str:
            await memory.add(MemoryContent(content=json.dumps({"delta": delta, "item": item}),
                                           mime_type=MemoryMimeType.JSON))
            return "ok"

        tools = [FunctionTool(read_shared, description="Read the shared value.", name="read_shared"),
                 FunctionTool(write_shared, description="Write the shared value.", name="write_shared"),
                 FunctionTool(add_shared, description="Add to the shared value.", name="add_shared")]
        client = self.Client(self.latency, rmw_policy if mode == "naive" else atomic_policy)
        await asyncio.gather(*(self._run(self._agent(f"a{i}", tools, client=client, iterations=3),
                                         f"agent a{i} contention") for i in range(n)))
        if mode == "naive":
            return {"counter": state["counter"], "items": state["items"], "primitive": "shared Python object"}
        entries = [json.loads(c.content) for c in memory.content]
        return {"counter": sum(e["delta"] for e in entries), "items": [e["item"] for e in entries],
                "primitive": "ListMemory.add (append-only)"}
