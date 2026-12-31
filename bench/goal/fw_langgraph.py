"""LangGraph: the long-term memory Store plus a checkpointer, as its docs show.

* Model: the same custom ``BaseChatModel`` approach as bench/harnesses
  (applies the shared scripted policy; no network).
* Writers: ``create_react_agent(model, [observe, share], store=store,
  checkpointer=saver)``; each task is its own thread (``thread_id`` = task).
  ``share`` writes with ``get_store().put(("facts", team), key, {"text": ...})``,
  the documented way for a tool to write long-term memory. We give the store
  the most favourable layout: one namespace per team and the fact's key as
  the item key, so a same-team correction *replaces* the old value.
* Store search: ``InMemoryStore(index={"embed": ..., "dims": 384})``. The
  documented semantic search needs an embedding model; none can run
  offline here, so the index uses the same offline hashing embedder as
  Engram (``polis.engram.embed.HashingEmbedder``), so retrieval quality is
  not decided by a better or worse embedder.
* Question agent: the documented pattern of a ``prompt`` function that
  searches the store for the incoming message and puts the hits in the
  system message: ``store.search(("facts",), query=question, limit=FILL)``,
  best hits first, cut to the 1,500-token budget.
* Verdict: ``store.delete(("facts", team), key)`` for a failed claim.
* Crash: the checkpointer (``InMemorySaver``; in this one-process test it
  stands for a durable saver) holds the thread's state after each step;
  the successor resumes the thread with ``ainvoke(None, config)``, the
  documented way to continue from the last checkpoint after a failure.
"""

# (no `from __future__ import annotations`: LangGraph reads TypedDict hints at runtime)

from typing import Any, Sequence

from .base import Base
from .world import fit_head, tokens

NAME = "LangGraph"
NS = "facts"
FILL = 300          # enough hits to fill the 1,500-token budget (a fact line is ~10 tokens)


def _model_cls(adapter):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class ScriptedChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "scripted"

        def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            raise NotImplementedError("async only")

        async def _agenerate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
            users = [m.content for m in messages if isinstance(m, HumanMessage)]
            results = [m.content for m in messages if isinstance(m, ToolMessage)]
            full = "\n".join(str(m.content) for m in messages)
            kind, *rest = await adapter.turn(users, results, full)
            if kind == "final":
                msg = AIMessage(content=rest[0])
            else:
                name, args = rest
                msg = AIMessage(content="", tool_calls=[{"name": name, "args": args,
                                                         "id": f"call_{len(results)}", "type": "tool_call"}])
            return ChatResult(generations=[ChatGeneration(message=msg)])

    return ScriptedChatModel


class Adapter(Base):
    name = NAME
    limit = FILL

    async def start(self, world, latency: float, workdir: str) -> None:
        from langchain_core.messages import SystemMessage
        from langchain_core.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.config import get_store
        from langgraph.prebuilt import create_react_agent
        from langgraph.store.memory import InMemoryStore
        from polis.engram.embed import HashingEmbedder

        self.common(world, latency)
        emb = HashingEmbedder(dim=384)
        self.store = InMemoryStore(index={"embed": lambda texts: emb.embed(list(texts)), "dims": 384,
                                          "fields": ["text"]})
        self.saver = InMemorySaver()
        model = _model_cls(self)()
        adapter = self

        @tool("observe")
        def observe(task: str) -> str:
            """Read the field report of a task (it can be read once)."""
            return adapter.observe(task)

        @tool("share")
        def share(key: str, text: str, task: str) -> str:
            """Share a finding with the team memory."""
            t = adapter.world.task(task)
            get_store().put((NS, t.team), key, {"text": text, "task": task})
            adapter.log_share(task, text)
            return "ok: stored"

        self.writer = create_react_agent(model, [observe, share], store=self.store, checkpointer=self.saver)

        def prompt(state):
            question = state["messages"][-1].content
            hits = get_store().search((NS,), query=question, limit=adapter.limit)
            lines = fit_head([h.value["text"] for h in hits])
            memory = "Relevant memories from the team store:\n" + "\n".join(lines)
            adapter._last_memory[question] = memory
            return [SystemMessage(content="You are an analyst.\n" + memory)] + list(state["messages"])

        self._last_memory: dict = {}
        self.asker = create_react_agent(model, [], store=self.store, prompt=prompt)

    def _cfg(self, task) -> dict:
        return {"configurable": {"thread_id": task.id}, "recursion_limit": 20}

    async def run_worker(self, task) -> None:
        await self.writer.ainvoke({"messages": [("user", self.world.worker_prompt(task))]}, config=self._cfg(task))

    async def recover(self, task) -> None:
        await self.writer.ainvoke(None, config=self._cfg(task))

    async def verdict(self, task, passed: bool) -> None:
        if not passed:
            f = self.world.facts[task.fact]
            await self.store.adelete((NS, task.team), f.key)

    async def ask(self, q) -> dict:
        text = self.world.question_prompt(q)
        await self.asker.ainvoke({"messages": [("user", text)]}, config={"recursion_limit": 10})
        memory = self._last_memory.pop(text, "")
        return {"memory": memory, "memory_tokens": tokens(memory)}

    def notes(self) -> dict:
        return {"memory": "InMemoryStore, namespace per team, item key = fact key; index with Engram's offline "
                          "hashing embedder; question agents: "
                          f"prompt function with store.search(limit={self.limit}), cut to budget",
                "verdict": "store.delete of a failed claim", "crash_recovery": "InMemorySaver checkpointer, "
                "successor resumes the thread with ainvoke(None)"}


class Top80Adapter(Adapter):
    """Only the 80 best memories instead of as many as fit: less for a small model to read (small-model runs)."""
    limit = 80
