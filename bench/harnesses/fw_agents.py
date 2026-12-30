"""OpenAI Agents SDK, used as its docs show.

* Model: a custom ``agents.Model`` (the documented way to plug in any
  model) returning Responses-format output items; tracing disabled with
  ``set_tracing_disabled(True)`` so nothing is exported.
* Agent: ``Agent(name, instructions, tools=[function_tool], model=...)`` run
  with ``Runner.run``. Agents are plain configuration, so one Agent object
  serves every concurrent run.
* Fan-out: "agents as tools": ``child.as_tool(...)``; the parent's model
  returns K calls to it in one turn, and the SDK runs function-tool calls of
  one turn concurrently.
"""

# (no `from __future__ import annotations`: the SDK reads tool type hints at runtime)

import asyncio
import json
from typing import Any

from .common import decide, prompt_for, sleep_latency, work

NAME = "OpenAI Agents SDK"


def _make_model_cls():
    from agents import Model, ModelResponse, Usage
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    class ScriptedModel(Model):
        def __init__(self, latency: float, policy=None):
            self.latency, self.policy, self.calls = latency, policy or decide, 0

        def _texts(self, input) -> tuple[str, list[str]]:
            if isinstance(input, str):
                return input, []
            user, results = "", []
            for item in input:
                d = item if isinstance(item, dict) else item.model_dump()
                if d.get("role") == "user" and not user:
                    c = d.get("content")
                    user = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c)
                elif d.get("type") == "function_call_output":
                    out = d.get("output")
                    results.append(out if isinstance(out, str) else json.dumps(out))
            return user, results

        async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                               tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            self.calls += 1
            await sleep_latency(self.latency)
            user, results = self._texts(input)
            kind, out = self.policy(user, results)
            if kind == "final":
                items = [ResponseOutputMessage(id=f"msg_{len(results)}", role="assistant", status="completed",
                                               type="message",
                                               content=[ResponseOutputText(text=out, type="output_text",
                                                                           annotations=[])])]
            else:
                calls = out if isinstance(out, list) else [out]
                items = [ResponseFunctionToolCall(arguments=json.dumps(a), call_id=f"call_{len(results)}_{j}",
                                                  name=n, type="function_call", id=f"fc_{len(results)}_{j}",
                                                  status="completed")
                         for j, (n, a) in enumerate(calls)]
            return ModelResponse(output=items, usage=Usage(), response_id=None)

        def stream_response(self, *a, **kw):
            raise NotImplementedError("not used in this benchmark")

    return ScriptedModel


class Adapter:
    name = NAME

    async def start(self, latency: float) -> None:
        from agents import Agent, function_tool, set_tracing_disabled
        set_tracing_disabled(True)
        self.latency = latency
        self.Model = _make_model_cls()

        @function_tool(name_override="work")
        def work_tool(task: str, i: int) -> str:
            """Do the work for a task."""
            return work(task, i)

        self.work_tool = work_tool
        self.agent = Agent(name="worker", instructions="Benchmark agent.", tools=[work_tool],
                           model=self.Model(latency))

    async def stop(self) -> None:
        pass

    async def run_agent(self, task: str, n_tools: int = 1, agent=None) -> str:
        from agents import Runner
        res = await Runner.run(agent or self.agent, prompt_for(task, n_tools), max_turns=n_tools + 4)
        return res.final_output

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        from agents import Agent, Runner
        sub = self.agent.as_tool(tool_name="run_subagent", tool_description="Run a sub-agent on a task.")

        def lead_policy(user, results):
            if not results:
                return "tool", [("run_subagent", {"input": prompt_for(f"{parent}-c{j}")}) for j in range(k)]
            return "final", "\n".join(results)

        lead = Agent(name="lead", instructions="Fan out.", tools=[sub], model=self.Model(self.latency, lead_policy))
        res = await Runner.run(lead, f"Fan out {k} jobs.", max_turns=4)
        return res.final_output.split("\n") if res.final_output else []

    async def contention(self, n: int, mode: str) -> dict:
        """naive: the run context object (RunContextWrapper.context) shared by
        all runs, read and written by tools over two steps. lock: the SDK has
        no shared-state primitive, so the best is an application asyncio.Lock
        inside one tool."""
        from agents import Agent, RunContextWrapper, Runner, function_tool
        from .contention import atomic_policy, rmw_policy
        shared: dict[str, Any] = {"counter": 0, "items": []}
        lock = asyncio.Lock()

        @function_tool
        def read_shared(ctx: RunContextWrapper[dict]) -> str:
            """Read the shared value."""
            return json.dumps({"counter": ctx.context["counter"], "items": list(ctx.context["items"])})

        @function_tool
        def write_shared(ctx: RunContextWrapper[dict], counter: int, items: list[str]) -> str:
            """Write the shared value."""
            ctx.context["counter"], ctx.context["items"] = counter, items
            return "ok"

        @function_tool
        async def add_shared(ctx: RunContextWrapper[dict], delta: int, item: str) -> str:
            """Add to the shared value."""
            async with lock:
                ctx.context["counter"] += delta
                ctx.context["items"].append(item)
            return "ok"

        agent = Agent(name="c", instructions="Contention.", tools=[read_shared, write_shared, add_shared],
                      model=self.Model(self.latency, rmw_policy if mode == "naive" else atomic_policy))
        await asyncio.gather(*(Runner.run(agent, f"agent a{i} contention", context=shared, max_turns=6)
                               for i in range(n)))
        return {"counter": shared["counter"], "items": shared["items"],
                "primitive": "shared run context" if mode == "naive" else "asyncio.Lock (application code)"}
