"""Each harness's own agent loop, used the way its documentation shows, behind one small interface.

``await open_conversation(harness, client, instructions, tools, max_steps)``
returns a :class:`Conversation`; ``await conv.turn(user_text)`` runs the
harness's agent loop for one user turn (model calls and tool calls, as many
as the harness decides, at most ``max_steps`` model calls) and returns the
agent's reply text. The conversation keeps its history the harness's own
documented way:

==================  ===========================================================
Polis               one agent on one durable session; ``agent.run`` per turn
LangGraph           ``create_react_agent`` + ``InMemorySaver`` checkpointer, one ``thread_id``
AutoGen             one ``AssistantAgent`` (it keeps its model context across ``run`` calls),
                    ``reflect_on_tool_use=True``, ``max_tool_iterations=max_steps``
OpenAI Agents SDK   ``Agent`` + ``Runner.run(..., session=SQLiteSession(...))``
CrewAI              ``Agent.kickoff_async(messages)`` with the previous output's
                    ``messages`` carried into the next turn (CrewAI has no session object)
==================  ===========================================================

Tools are plain :class:`ToolDef` records (name, description, JSON Schema,
async function) converted to each framework's own tool type.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from .bridges import PolisLLM, make_agents_model, make_autogen_client, make_crewai_llm, make_langchain_model
from .llm import ModelClient

HARNESSES = ("polis", "langgraph", "autogen", "openai-agents", "crewai")
LABELS = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "openai-agents": "OpenAI Agents SDK",
          "crewai": "CrewAI", "full-context": "Full context (no harness)", "no-memory": "No memory (no harness)"}

TELEMETRY_OFF = {
    "CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_DISABLE_TRACKING": "true", "CREWAI_TRACING_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true", "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false",
    "OPENAI_AGENTS_DISABLE_TRACING": "1", "AUTOGEN_DISABLE_TELEMETRY": "1", "ANONYMIZED_TELEMETRY": "False",
}


def quiet_frameworks() -> None:
    """Each framework's documented telemetry/tracing opt-outs (set before the frameworks import)."""
    for k, v in TELEMETRY_OFF.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("CREWAI_STORAGE_DIR", tempfile.mkdtemp(prefix="crewai-bench-"))
    try:
        from agents import set_tracing_disabled
        set_tracing_disabled(True)
    except Exception:
        pass


@dataclass
class ToolDef:
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict], Awaitable[str]]


# -- JSON Schema -> pydantic (for frameworks that want a model class) -----------------------------------

_JSON_PY = {"string": str, "integer": int, "number": float, "boolean": bool, "object": dict}


def _py_type(prop: dict) -> Any:
    t = prop.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if t == "array":
        item = prop.get("items") or {}
        return list[_py_type(item)] if item else list
    return _JSON_PY.get(t, Any)


def args_model(name: str, schema: dict) -> Any:
    from pydantic import ConfigDict, Field, create_model
    props = (schema or {}).get("properties") or {}
    required = set((schema or {}).get("required") or [])
    fields = {}
    for k, p in props.items():
        desc = p.get("description")
        if k in required:
            fields[k] = (_py_type(p), Field(..., description=desc))
        else:
            fields[k] = (Optional[_py_type(p)], Field(None, description=desc))
    safe = "".join(ch if ch.isalnum() else "_" for ch in name)
    raw = json.loads(json.dumps(schema or {"type": "object", "properties": {}}))

    def exact(generated: dict) -> None:
        """What the model sees is the benchmark's own schema (enums, nested objects), not a paraphrase of it."""
        generated.clear()
        generated.update(json.loads(json.dumps(raw)))

    return create_model(f"{safe}_args", __config__=ConfigDict(json_schema_extra=exact), **fields)


def _clean(args: dict) -> dict:
    return {k: v for k, v in (args or {}).items() if v is not None}


# -- conversations -----------------------------------------------------------------------------

class Conversation:
    harness = ""

    async def turn(self, user_text: str) -> str:  # pragma: no cover
        raise NotImplementedError

    async def close(self) -> None:
        pass


async def polis_harness(client: ModelClient, engram: Optional[dict] = None, workspace: Optional[str] = None):
    """A started Polis harness (core + polis bundles, no fs/shell/web tools) whose ``llm`` is the bridge.

    The plugin row for ``llm`` stays the scripted model so loading never needs a key; the service is then
    replaced by :class:`PolisLLM`. Engram runs in memory (``mem://``)."""
    from polis.bundles import CORE, POLIS
    from polis.kernel import apply_patch
    from polis.sdk import Polis
    rows = apply_patch(list(CORE) + list(POLIS), [
        {"id": "llm", "use": "polis.plugins.llm_scripted"},
        {"id": "engram", "config": {"url": "mem://", "consolidate_every_s": 0.0, **(engram or {})}},
    ])
    ws = workspace or tempfile.mkdtemp(prefix="polis-official-ws-")
    p = Polis(rows=rows, workspace=ws, yes=True)
    await p.start()
    p.ctx.provide("llm", PolisLLM(client), replace=True)
    return p


class PolisConversation(Conversation):
    harness = "polis"

    def __init__(self, p: Any, agent: Any, own: bool):
        self.p, self.agent, self.own = p, agent, own

    @classmethod
    async def open(cls, client: ModelClient, instructions: str, tools: list[ToolDef], max_steps: int,
                   p: Any = None, meta: Optional[dict] = None) -> "PolisConversation":
        from polis.kernel import Tool
        from polis.kernel.types import AgentSpec
        own = p is None
        if own:
            p = await polis_harness(client)
        names = []
        for t in tools:
            async def handler(args: dict, inv: Any, _t: ToolDef = t) -> str:
                return await _t.fn(_clean(args))
            p.ctx.tools.register(Tool(t.name, t.description, t.parameters, handler, permission="none"))
            names.append(t.name)
        spec = AgentSpec(name="bench", instructions=instructions, tools=names, max_steps=max_steps,
                         permission_preset="full-auto")
        ses = p.ctx.sessions.create(meta={"title": "official benchmark", "agent": "bench"})
        agent = p.ctx.agents.create(spec, session=ses, workspace=p.workspace)
        agent.meta.update(meta or {})
        return cls(p, agent, own)

    async def turn(self, user_text: str) -> str:
        res = await self.agent.run(user_text)
        if res.status not in ("completed", "max_steps"):
            raise RuntimeError(f"polis agent ended {res.status}: {res.error}")
        return res.output or ""

    async def close(self) -> None:
        if self.own:
            await self.p.close()


class LangGraphConversation(Conversation):
    harness = "langgraph"

    @classmethod
    async def open(cls, client: ModelClient, instructions: str, tools: list[ToolDef], max_steps: int,
                   prompt: Any = None, store: Any = None) -> "LangGraphConversation":
        from langchain_core.tools import StructuredTool
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.prebuilt import create_react_agent
        self = cls()
        lc_tools = []
        for t in tools:
            async def run(_t: ToolDef = t, **kw: Any) -> str:
                return await _t.fn(_clean(kw))
            lc_tools.append(StructuredTool.from_function(coroutine=run, name=t.name, description=t.description,
                                                         args_schema=json.loads(json.dumps(t.parameters)),
                                                         infer_schema=False))
        self.agent = create_react_agent(make_langchain_model(client), lc_tools, prompt=prompt or instructions,
                                        checkpointer=InMemorySaver(), store=store)
        self.thread = uuid.uuid4().hex
        self.max_steps = max_steps
        return self

    async def turn(self, user_text: str, configurable: Optional[dict] = None) -> str:
        from langgraph.errors import GraphRecursionError
        try:
            out = await self.agent.ainvoke({"messages": [("user", user_text)]},
                                           config={"configurable": {"thread_id": self.thread, **(configurable or {})},
                                                   "recursion_limit": 2 * self.max_steps + 1})
        except GraphRecursionError:
            return ""
        content = out["messages"][-1].content
        return content if isinstance(content, str) else str(content)


class AutoGenConversation(Conversation):
    harness = "autogen"

    @classmethod
    async def open(cls, client: ModelClient, instructions: str, tools: list[ToolDef], max_steps: int,
                   memory: Optional[list] = None) -> "AutoGenConversation":
        from autogen_agentchat.agents import AssistantAgent
        from autogen_core.tools import BaseTool
        self = cls()

        def make(t: ToolDef) -> Any:
            Args = args_model(t.name, t.parameters)

            class T(BaseTool):
                def __init__(self) -> None:
                    super().__init__(Args, str, t.name, t.description)

                async def run(self, args: Any, cancellation_token: Any) -> str:
                    return await t.fn(_clean(args.model_dump()))

            return T()

        self.agent = AssistantAgent("assistant", model_client=make_autogen_client(client),
                                    tools=[make(t) for t in tools] or None, system_message=instructions,
                                    reflect_on_tool_use=bool(tools), max_tool_iterations=max(1, max_steps),
                                    memory=memory)
        return self

    async def turn(self, user_text: str) -> str:
        res = await self.agent.run(task=user_text)
        last = res.messages[-1] if res.messages else None
        content = getattr(last, "content", "")
        return content if isinstance(content, str) else str(content)


class AgentsSDKConversation(Conversation):
    harness = "openai-agents"

    @classmethod
    async def open(cls, client: ModelClient, instructions: str, tools: list[ToolDef], max_steps: int,
                   session: Any = None) -> "AgentsSDKConversation":
        from agents import Agent, FunctionTool, SQLiteSession
        self = cls()

        def make(t: ToolDef) -> Any:
            async def invoke(ctx: Any, args_json: str) -> str:
                try:
                    args = json.loads(args_json or "{}")
                except ValueError:
                    return f"Error: arguments are not valid JSON: {args_json[:200]}"
                return await t.fn(_clean(args if isinstance(args, dict) else {}))
            return FunctionTool(name=t.name, description=t.description, params_json_schema=t.parameters,
                                on_invoke_tool=invoke, strict_json_schema=False)

        self.agent = Agent(name="assistant", instructions=instructions, tools=[make(t) for t in tools],
                           model=make_agents_model(client))
        self.session = session if session is not None else SQLiteSession(uuid.uuid4().hex)
        self.max_steps = max_steps
        return self

    async def turn(self, user_text: str) -> str:
        from agents import Runner
        from agents.exceptions import MaxTurnsExceeded
        try:
            res = await Runner.run(self.agent, user_text, session=self.session, max_turns=self.max_steps)
        except MaxTurnsExceeded:
            return ""
        return str(res.final_output or "")

    async def close(self) -> None:
        close = getattr(self.session, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


class CrewAIConversation(Conversation):
    harness = "crewai"

    @classmethod
    async def open(cls, client: ModelClient, instructions: str, tools: list[ToolDef], max_steps: int,
                   memory: Any = None, role: str = "Assistant",
                   goal: str = "Help the user, following your instructions exactly.") -> "CrewAIConversation":
        from crewai import Agent
        from crewai.tools import BaseTool
        self = cls()

        def make(t: ToolDef) -> Any:
            Args = args_model(t.name, t.parameters)

            class T(BaseTool):
                name: str = t.name
                description: str = t.description
                args_schema: Any = Args

                def _run(self, **kw: Any) -> str:
                    from .bridges import _run_sync
                    return _run_sync(t.fn(_clean(kw)))

                async def _arun(self, **kw: Any) -> str:
                    return await t.fn(_clean(kw))

            return T()

        kw: dict = {"memory": memory} if memory is not None else {}
        self.agent = Agent(role=role, goal=goal, backstory=instructions, llm=make_crewai_llm(client),
                           tools=[make(t) for t in tools], verbose=False, allow_delegation=False,
                           max_iter=max(1, max_steps), **kw)
        self.history: list[dict] = []
        return self

    async def turn(self, user_text: str) -> str:
        msgs = self.history + [{"role": "user", "content": user_text}]
        out = await self.agent.kickoff_async(msgs)
        self.history = [dict(m) for m in (out.messages or []) if isinstance(m, dict) and m.get("role") != "system"]
        if not self.history or self.history[-1].get("role") != "assistant":
            self.history = msgs + [{"role": "assistant", "content": str(out.raw)}]
        return str(out.raw)


CONVERSATIONS = {"polis": PolisConversation, "langgraph": LangGraphConversation, "autogen": AutoGenConversation,
                 "openai-agents": AgentsSDKConversation, "crewai": CrewAIConversation}


async def open_conversation(harness: str, client: ModelClient, instructions: str, tools: list[ToolDef],
                            max_steps: int, **kw: Any) -> Conversation:
    try:
        cls = CONVERSATIONS[harness]
    except KeyError:
        raise SystemExit(f"unknown harness {harness!r}; have {', '.join(HARNESSES)}") from None
    return await cls.open(client, instructions, tools, max_steps, **kw)


async def to_thread(fn: Callable[..., Any], *a: Any) -> Any:
    return await asyncio.to_thread(fn, *a)
