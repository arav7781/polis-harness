"""AutoGen AgentChat (0.7): the ``Memory`` protocol with ``ListMemory``, as its docs show.

* Model: a custom ``ChatCompletionClient`` (as in bench/harnesses) applying
  the shared scripted policy.
* Writers: ``AssistantAgent`` with the tools ``observe`` and ``share``;
  ``share`` calls ``ListMemory.add(MemoryContent(...))`` on one ListMemory
  shared by the team (the memory AutoGen's docs use with ``memory=[...]``).
* Question agent: ``AssistantAgent(..., memory=[ListMemory(...)])``; before
  the model call the agent runs ``update_context``, which adds the memory as
  a system message. ListMemory has no ranking and no budget (it returns all
  entries, oldest first), and the token-limited model contexts
  (``TokenLimitedChatCompletionContext``) drop whole messages from the middle,
  which here would drop the memory message entirely; so each question agent
  gets a ListMemory holding the newest shared entries that fit the 1,500-token
  budget (``ListMemory(memory_contents=...)``).
* Setup ``vector``: ``ChromaDBVectorMemory`` from autogen-ext (``k=140``, about what fits the budget; a local
  folder, the same offline hashing embedder as LangGraph and CrewAI get). It has
  no call to delete one entry, so corrections and verdicts go through ChromaDB's
  own client on the same collection. autogen-ext's Redis and Mem0 memories need a
  server or a hosted model and are not used.
* Verdict: the failed claim's entry is removed through ``ListMemory.content``
  (documented as directly modifiable by applications).
* Crash: AutoGen keeps an agent's conversation in memory; ``save_state()`` is
  something the application calls after a run, so nothing of a run that died
  midway is saved. The successor is a new agent that starts the task again.
"""

# (no `from __future__ import annotations`: the SDK reads tool type hints at runtime)

import asyncio
import json
import os
import sys
from typing import AsyncGenerator, Union

from .base import Base
from .world import fit_tail, tokens

NAME = "AutoGen"


def _client_cls(adapter):
    from autogen_core import FunctionCall
    from autogen_core.models import (ChatCompletionClient, CreateResult, FunctionExecutionResultMessage,
                                     ModelInfo, RequestUsage, UserMessage)

    class ScriptedClient(ChatCompletionClient):
        async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                         extra_create_args={}, cancellation_token=None) -> CreateResult:
            users = [m.content for m in messages if isinstance(m, UserMessage) and isinstance(m.content, str)]
            results = [r.content for m in messages if isinstance(m, FunctionExecutionResultMessage) for r in m.content]
            full = "\n".join(str(getattr(m, "content", "")) for m in messages)
            kind, *rest = await adapter.turn(users, results, full)
            usage = RequestUsage(prompt_tokens=0, completion_tokens=0)
            if kind == "final":
                return CreateResult(finish_reason="stop", content=rest[0], usage=usage, cached=False)
            name, args = rest
            return CreateResult(finish_reason="function_calls", usage=usage, cached=False,
                                content=[FunctionCall(id=f"call_{len(results)}", name=name,
                                                      arguments=json.dumps(args))])

        async def create_stream(self, messages, **kw) -> AsyncGenerator[Union[str, CreateResult], None]:
            yield await self.create(messages, **kw)

        async def close(self) -> None:
            pass

        def actual_usage(self):
            return RequestUsage(prompt_tokens=0, completion_tokens=0)

        def total_usage(self):
            return RequestUsage(prompt_tokens=0, completion_tokens=0)

        def count_tokens(self, messages, *, tools=[]) -> int:
            return sum(tokens(str(getattr(m, "content", ""))) for m in messages)

        def remaining_tokens(self, messages, *, tools=[]) -> int:
            return 1_000_000

        @property
        def capabilities(self):
            return self.model_info

        @property
        def model_info(self):
            return ModelInfo(vision=False, function_calling=True, json_output=False, family="unknown",
                             structured_output=False, multiple_system_messages=True)

    return ScriptedClient


def _embedding():
    from chromadb import EmbeddingFunction

    from polis.engram.embed import HashingEmbedder
    emb = HashingEmbedder(dim=384)

    class Hashing(EmbeddingFunction):
        def __init__(self) -> None:
            pass

        def __call__(self, input):  # noqa: A002 - ChromaDB's name
            return emb.embed(list(input))

    return Hashing()


def vector_memory(workdir: str, k: int = 140):
    if os.environ.get("BENCH_CHROMADB") and os.environ["BENCH_CHROMADB"] not in sys.path:
        sys.path.insert(0, os.environ["BENCH_CHROMADB"])      # chromadb in its own folder: it needs a newer protobuf
    from autogen_ext.memory.chromadb import (ChromaDBVectorMemory, CustomEmbeddingFunctionConfig,
                                             PersistentChromaDBVectorMemoryConfig)
    return ChromaDBVectorMemory(PersistentChromaDBVectorMemoryConfig(
        collection_name="team", persistence_path=os.path.join(workdir, "chroma"), k=k,
        embedding_function_config=CustomEmbeddingFunctionConfig(function=_embedding)))


class Adapter(Base):
    name = NAME

    async def start(self, world, latency: float, workdir: str) -> None:
        if self.setup == "vector" and os.environ.get("BENCH_CHROMADB"):
            sys.path.insert(0, os.environ["BENCH_CHROMADB"])      # chromadb in its own folder: it needs a newer protobuf
        from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
        from autogen_core.tools import FunctionTool
        self.common(world, latency)
        self.client = _client_cls(self)()
        self.mem = vector_memory(workdir) if self.setup == "vector" else ListMemory(name="team_memory")
        self.lock = asyncio.Lock()
        adapter = self

        def observe(task: str) -> str:
            return adapter.observe(task)

        async def share(key: str, text: str, task: str) -> str:
            slot = f"{adapter.world.task(task).team}/{key}"
            async with adapter.lock:
                if adapter.setup != "log":                       # a correction replaces the old entry
                    adapter._remove(slot=slot)
                await adapter.mem.add(MemoryContent(content=text, mime_type=MemoryMimeType.TEXT,
                                                    metadata={"task": task, "slot": slot}))
            adapter.log_share(task, text)
            return "ok: added to memory"

        self.tools = [FunctionTool(observe, description="Read the field report of a task (once).", name="observe"),
                      FunctionTool(share, description="Share a finding with the team memory.", name="share")]

    def _writer(self):
        from autogen_agentchat.agents import AssistantAgent
        return AssistantAgent("field_agent", model_client=self.client, tools=self.tools,
                              reflect_on_tool_use=True, max_tool_iterations=4)

    async def run_worker(self, task) -> None:
        await self._writer().run(task=self.world.worker_prompt(task))

    async def recover(self, task) -> None:
        await self.run_worker(task)            # nothing of the dead run was saved

    def _remove(self, **where) -> None:
        (k, v), = where.items()
        if self.setup == "vector":
            if self.mem._collection is not None:
                self.mem._collection.delete(where={k: v})
        else:
            self.mem.content = [c for c in self.mem.content if (c.metadata or {}).get(k) != v]

    async def verdict(self, task, passed: bool) -> None:
        if not passed:
            self._remove(task=task.id)

    async def ask(self, q) -> dict:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_core.memory import ListMemory
        if self.setup == "vector":
            mine = self.mem
        else:
            entries = list(self.mem.content)
            keep = fit_tail([str(c.content) for c in entries])
            mine = ListMemory(name="analyst_view", memory_contents=entries[len(entries) - len(keep):])
        agent = AssistantAgent("analyst", model_client=self.client, memory=[mine])
        await agent.run(task=self.world.question_prompt(q))
        memory = self.seen.get(q.id, {}).get("input", "")
        i = memory.find("Relevant memory content")
        memory = memory[i:] if i >= 0 else ""
        j = memory.find("QUESTION:")
        memory = memory[:j] if j > 0 else memory
        return {"memory": memory, "memory_tokens": tokens(memory)}

    def notes(self) -> dict:
        return {"memory": "one shared ListMemory; question agents get memory=[ListMemory(newest entries that fit "
                          "the budget)] via update_context",
                "verdict": "failed claim removed via ListMemory.content", "crash_recovery": "none (fresh agent)"}
