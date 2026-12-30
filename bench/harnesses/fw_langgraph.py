"""LangGraph, used as its docs show.

* Model: a minimal ``BaseChatModel`` subclass (the documented way to plug in
  a custom model) that applies the shared scripted behaviour and awaits the
  simulated latency in ``_agenerate``. ``bind_tools`` keeps the tool list.
* Agent: ``langgraph.prebuilt.create_react_agent`` (model node <-> ToolNode).
  It is marked deprecated in favour of ``langchain.agents.create_agent``,
  which lives in the ``langchain`` package (not installed here); the graph it
  builds is the same model/tools loop.
* One compiled graph, many invocations (``ainvoke``): that is how LangGraph
  runs many agents. No checkpointer unless a benchmark needs one (LangGraph's
  default), see bench_crash.py for the checkpointed runs.
* Fan-out: the documented map-reduce pattern, a ``StateGraph`` whose
  conditional edge returns ``Send("child", ...)`` per job; each child node
  runs the ReAct agent; results merge through an ``operator.add`` reducer.
"""

# (no `from __future__ import annotations`: LangGraph reads TypedDict hints at runtime)

import asyncio
import json
import operator
from typing import Annotated, Any, Optional, Sequence, TypedDict

from .common import decide, prompt_for, sleep_latency, work

NAME = "LangGraph"


def _make_model_cls():
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class ScriptedChatModel(BaseChatModel):
        """Applies a scripted policy; no network."""
        latency: float = 0.0
        policy: Any = None
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
            return self                      # the scripted policy already knows the tools

        def _answer(self, messages) -> ChatResult:
            self.calls += 1
            user = next((m.content for m in messages if isinstance(m, HumanMessage)), "")
            results = [m.content for m in messages if isinstance(m, ToolMessage)]
            kind, out = (self.policy or decide)(user, results)
            if kind == "final":
                msg = AIMessage(content=out)
            else:
                name, args = out
                msg = AIMessage(content="", tool_calls=[{"name": name, "args": args,
                                                         "id": f"call_{len(results)}", "type": "tool_call"}])
            return ChatResult(generations=[ChatGeneration(message=msg)])

        def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
            import time
            if self.latency:
                time.sleep(self.latency)
            return self._answer(messages)

        async def _agenerate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
            await sleep_latency(self.latency)
            return self._answer(messages)

    return ScriptedChatModel


class Adapter:
    name = NAME

    async def start(self, latency: float, checkpointer: Any = None) -> None:
        from langchain_core.tools import tool
        from langgraph.prebuilt import create_react_agent
        self.latency = latency
        self.Model = _make_model_cls()

        @tool("work")
        def work_tool(task: str, i: int) -> str:
            """Do the work for a task."""
            return work(task, i)

        self.work_tool = work_tool
        self.model = self.Model(latency=latency)
        self.checkpointer = checkpointer
        self.agent = create_react_agent(self.model, [work_tool], checkpointer=checkpointer)

    async def stop(self) -> None:
        pass

    async def run_agent(self, task: str, n_tools: int = 1, config: Optional[dict] = None) -> str:
        out = await self.agent.ainvoke({"messages": [("user", prompt_for(task, n_tools))]},
                                       config={"recursion_limit": 4 * n_tools + 10, **(config or {})})
        return out["messages"][-1].content

    # -- fan-out: map-reduce with Send ------------------------------------------
    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send

        class Parent(TypedDict):
            jobs: list
            results: Annotated[list, operator.add]
            merged: str

        class Job(TypedDict):
            task: str

        latency = self.latency

        async def plan(state: Parent):
            await sleep_latency(latency)                       # parent's planning model turn
            return {"jobs": [f"{parent}-c{j}" for j in range(k)]}

        def spawn(state: Parent):
            return [Send("child", {"task": t}) for t in state["jobs"]]

        async def child(job: Job):
            return {"results": [await self.run_agent(job["task"])]}

        async def merge(state: Parent):
            await sleep_latency(latency)                       # parent's merge model turn
            return {"merged": "\n".join(state["results"])}

        g = StateGraph(Parent)
        g.add_node("plan", plan)
        g.add_node("child", child)
        g.add_node("merge", merge)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", spawn, ["child"])
        g.add_edge("child", "merge")
        g.add_edge("merge", END)
        app = g.compile()
        out = await app.ainvoke({"jobs": [], "results": [], "merged": ""}, config={"recursion_limit": 50})
        return out["merged"].split("\n") if out["merged"] else []

    # -- shared-state contention ------------------------------------------------
    async def contention(self, n: int, mode: str) -> dict:
        """naive: N separate ReAct agent runs read-modify-write one item of a
        shared ``InMemoryStore`` (LangGraph's cross-thread store) through
        tools. reducer: one graph, N parallel ``Send`` branches each returning
        ``{"counter": 1, "items": [id]}`` merged by ``operator.add`` reducers.
        lastvalue: the same graph with plain (LastValue) channels, each branch
        writing ``counter + 1``."""
        if mode == "naive":
            return await self._store_rmw(n)
        return await self._graph_branches(n, reducer=(mode == "reducer"))

    async def _store_rmw(self, n: int) -> dict:
        from langchain_core.tools import tool
        from langgraph.config import get_store
        from langgraph.prebuilt import create_react_agent
        from langgraph.store.memory import InMemoryStore
        from .contention import rmw_policy
        store = InMemoryStore()
        ns, key = ("bench",), "shared"
        store.put(ns, key, {"counter": 0, "items": []})

        @tool("read_shared")
        def read_shared() -> str:
            """Read the shared value."""
            return json.dumps(get_store().get(ns, key).value)

        @tool("write_shared")
        def write_shared(counter: int, items: list) -> str:
            """Write the shared value."""
            get_store().put(ns, key, {"counter": counter, "items": items})
            return "ok"

        model = self.Model(latency=self.latency, policy=rmw_policy)
        agent = create_react_agent(model, [read_shared, write_shared], store=store)
        await asyncio.gather(*(agent.ainvoke({"messages": [("user", f"agent a{i} contention")]},
                                             config={"recursion_limit": 20}) for i in range(n)))
        v = store.get(ns, key).value
        return {"counter": v["counter"], "items": v["items"], "primitive": "InMemoryStore get/put (no CAS)"}

    async def _graph_branches(self, n: int, reducer: bool) -> dict:
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import Send

        if reducer:
            class S(TypedDict):
                counter: Annotated[int, operator.add]
                items: Annotated[list, operator.add]
        else:
            class S(TypedDict):          # LastValue channels: one writer per step allowed
                counter: int
                items: list

        latency = self.latency

        def spawn(state: S):
            return [Send("agent", {"aid": f"a{i}", "counter": state["counter"], "items": state["items"]})
                    for i in range(n)]

        async def agent(branch: dict):
            await sleep_latency(latency)          # model turn 1 (read)
            await sleep_latency(latency)          # model turn 2 (write)
            if reducer:
                return {"counter": 1, "items": [branch["aid"]]}
            return {"counter": branch["counter"] + 1, "items": branch["items"] + [branch["aid"]]}

        g = StateGraph(S)
        g.add_node("agent", agent)
        g.add_conditional_edges(START, spawn, ["agent"])
        g.add_edge("agent", END)
        app = g.compile()
        try:
            out = await app.ainvoke({"counter": 0, "items": []}, config={"recursion_limit": 10})
        except Exception as e:  # LangGraph refuses concurrent writes to a LastValue channel
            return {"counter": None, "items": [], "error": f"{type(e).__name__}: {str(e)[:160]}",
                    "primitive": "LastValue channels (default)"}
        return {"counter": out["counter"], "items": out["items"],
                "primitive": "state reducers (operator.add) on Send branches" if reducer
                else "LastValue channels (default)"}
