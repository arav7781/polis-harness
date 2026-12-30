"""Model bridges: each harness's documented custom-model interface, forwarding to one ModelClient.

Every bridge does the same three things: turn the harness's own message and
tool objects into OpenAI Chat Completions dicts, call
:meth:`bench.official.llm.ModelClient.complete` (one provider, model,
temperature and output limit for everyone; the harness's own temperature or
max-token settings are ignored so they cannot differ), and turn the answer
back into the harness's own response type with the reported token usage.

* Polis: an object providing the kernel ``llm`` service (``complete(LLMRequest)``).
* LangGraph / LangChain: a ``BaseChatModel`` subclass (``_agenerate``, ``bind_tools``).
* AutoGen AgentChat 0.7: a ``ChatCompletionClient`` subclass.
* OpenAI Agents SDK: an ``agents.Model`` subclass (Responses-format items in and out,
  converted with the SDK's own ``chatcmpl_converter.Converter``).
* CrewAI 1.x: a ``BaseLLM`` subclass (``call`` / ``acall``; native function calling).

The framework imports happen inside the factory functions, so this module
imports without any framework installed.
"""

# (no `from __future__ import annotations`: pydantic-based frameworks read field types at runtime)

import asyncio
import contextvars
import json
import threading
from typing import Any, Sequence

from .llm import ChatResult, ModelClient


# -- Polis ------------------------------------------------------------------------------------

class PolisLLM:
    """The kernel ``llm`` service over a ModelClient (install with ``ctx.provide("llm", ..., replace=True)``)."""

    def __init__(self, client: ModelClient, purpose: str = "agent"):
        self.client = client
        self.purpose = purpose

    @property
    def default_model(self) -> str:
        return self.client.model

    async def complete(self, req: Any) -> Any:
        from polis.kernel.types import LLMResponse, Message, ToolCall, Usage
        from polis.plugins.llm_openai import parse_arguments, to_openai_messages, to_openai_tools
        messages = to_openai_messages(req.messages, req.system)
        tools = to_openai_tools(req.tools) if req.tools else []
        # Polis's own context compaction summaries are counted (and paid) as "compaction", not as agent
        # steps; like CrewAI's memory-analysis calls they are harness overhead outside the step limit.
        purpose = "compaction" if (req.meta or {}).get("purpose") == "compaction" else self.purpose
        res = await self.client.complete(messages, tools, purpose=purpose)
        calls = [ToolCall(c["id"], c["function"]["name"], parse_arguments(c["function"]["arguments"]))
                 for c in res.tool_calls]
        usage = Usage(res.input_tokens, res.output_tokens, res.cached_tokens, res.cost)
        return LLMResponse(Message("assistant", res.content, calls), usage,
                           "tool_use" if calls else "end_turn", res.model)


# -- LangChain / LangGraph ------------------------------------------------------------------------

def make_langchain_model(client: ModelClient, purpose: str = "agent") -> Any:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, convert_to_openai_messages
    from langchain_core.outputs import ChatGeneration, ChatResult as LCResult
    from langchain_core.utils.function_calling import convert_to_openai_tool

    class BridgeChatModel(BaseChatModel):
        """A LangChain chat model that forwards to the benchmark's shared ModelClient."""
        tools_schema: list = []
        bench_purpose: str = "agent"

        model_config = {"arbitrary_types_allowed": True}

        @property
        def _llm_type(self) -> str:
            return "polis-bench-bridge"

        def bind_tools(self, tools: Sequence[Any], **kwargs: Any):
            schema = [convert_to_openai_tool(t) for t in tools]
            return self.model_copy(update={"tools_schema": schema})

        async def _agenerate(self, messages, stop=None, run_manager=None, **kw) -> LCResult:
            oai = convert_to_openai_messages(list(messages))
            res = await _CLIENT[id(self.__class__)].complete(oai, self.tools_schema or None,
                                                             purpose=self.bench_purpose)
            calls = []
            for c in res.tool_calls:
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                except ValueError:
                    args = {"_raw": c["function"]["arguments"]}
                calls.append({"name": c["function"]["name"], "args": args if isinstance(args, dict) else {},
                              "id": c["id"], "type": "tool_call"})
            msg = AIMessage(content=res.content, tool_calls=calls,
                            usage_metadata={"input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                                            "total_tokens": res.input_tokens + res.output_tokens})
            return LCResult(generations=[ChatGeneration(message=msg)])

        def _generate(self, messages, stop=None, run_manager=None, **kw) -> LCResult:
            return _run_sync(self._agenerate(messages, stop=stop, **kw))

    _CLIENT[id(BridgeChatModel)] = client
    return BridgeChatModel(bench_purpose=purpose)


_CLIENT: dict = {}


def _run_sync(coro: Any) -> Any:
    """Run a coroutine from sync code (a framework calling a sync model method): on a fresh loop
    in a helper thread when a loop is already running here."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict = {}
    ctx = contextvars.copy_context()          # keep the item's ledger (bench.official.llm.LEDGER)

    def target() -> None:
        try:
            box["v"] = ctx.run(asyncio.run, coro)
        except BaseException as e:  # re-raised in the caller
            box["e"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join()
    if "e" in box:
        raise box["e"]
    return box["v"]


# -- AutoGen ------------------------------------------------------------------------------------

def autogen_to_openai(messages: Sequence[Any]) -> list[dict]:
    from autogen_core import FunctionCall
    from autogen_core.models import AssistantMessage, FunctionExecutionResultMessage, SystemMessage, UserMessage
    out: list[dict] = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content})
        elif isinstance(m, UserMessage):
            c = m.content
            out.append({"role": "user", "content": c if isinstance(c, str) else
                        " ".join(x for x in c if isinstance(x, str))})
        elif isinstance(m, AssistantMessage):
            if isinstance(m.content, list) and all(isinstance(x, FunctionCall) for x in m.content):
                out.append({"role": "assistant", "content": m.thought or None,
                            "tool_calls": [{"id": x.id, "type": "function",
                                            "function": {"name": x.name, "arguments": x.arguments}}
                                           for x in m.content]})
            else:
                out.append({"role": "assistant", "content": str(m.content)})
        elif isinstance(m, FunctionExecutionResultMessage):
            for r in m.content:
                out.append({"role": "tool", "tool_call_id": r.call_id, "name": r.name, "content": r.content})
    return out


def make_autogen_client(client: ModelClient, purpose: str = "agent") -> Any:
    from autogen_core import FunctionCall
    from autogen_core.models import ChatCompletionClient, CreateResult, ModelInfo, RequestUsage

    class BridgeClient(ChatCompletionClient):
        def __init__(self) -> None:
            self._total = RequestUsage(prompt_tokens=0, completion_tokens=0)
            self._last = RequestUsage(prompt_tokens=0, completion_tokens=0)

        async def create(self, messages, *, tools=[], tool_choice="auto", json_output=None,
                         extra_create_args={}, cancellation_token=None) -> CreateResult:
            schema = []
            for t in tools or []:
                s = t.schema if hasattr(t, "schema") else t
                schema.append({"type": "function", "function": {
                    "name": s["name"], "description": s.get("description", ""),
                    "parameters": s.get("parameters") or {"type": "object", "properties": {}}}})
            res = await client.complete(autogen_to_openai(messages), schema or None, purpose=purpose)
            usage = RequestUsage(prompt_tokens=res.input_tokens, completion_tokens=res.output_tokens)
            self._last = usage
            self._total = RequestUsage(prompt_tokens=self._total.prompt_tokens + res.input_tokens,
                                       completion_tokens=self._total.completion_tokens + res.output_tokens)
            if res.tool_calls:
                return CreateResult(finish_reason="function_calls", usage=usage, cached=False,
                                    thought=res.content or None,
                                    content=[FunctionCall(id=c["id"], name=c["function"]["name"],
                                                          arguments=c["function"]["arguments"] or "{}")
                                             for c in res.tool_calls])
            return CreateResult(finish_reason="stop", content=res.content, usage=usage, cached=False)

        async def create_stream(self, messages, **kw):
            yield await self.create(messages, **kw)

        async def close(self) -> None:
            pass

        def actual_usage(self):
            return self._last

        def total_usage(self):
            return self._total

        def count_tokens(self, messages, *, tools=[]) -> int:
            return len(json.dumps(autogen_to_openai(messages))) // 4

        def remaining_tokens(self, messages, *, tools=[]) -> int:
            return 1_000_000

        @property
        def capabilities(self):
            return self.model_info

        @property
        def model_info(self) -> ModelInfo:
            return ModelInfo(vision=False, function_calling=True, json_output=False, family="unknown",
                             structured_output=False, multiple_system_messages=True)

    return BridgeClient()


# -- OpenAI Agents SDK -----------------------------------------------------------------------------

def make_agents_model(client: ModelClient, purpose: str = "agent") -> Any:
    from agents import FunctionTool, Model, ModelResponse, Usage
    from agents.models.chatcmpl_converter import Converter
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    class BridgeModel(Model):
        async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                               tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
            msgs = Converter.items_to_messages(input)
            msgs = [dict(m) for m in msgs]
            if system_instructions:
                msgs.insert(0, {"role": "system", "content": system_instructions})
            schema = [dict(Converter.tool_to_openai(t)) for t in tools if isinstance(t, FunctionTool)]
            res = await client.complete(msgs, schema or None, purpose=purpose)
            items: list = []
            if res.content and not res.tool_calls:
                items.append(ResponseOutputMessage(id="msg_bridge", role="assistant", status="completed",
                                                   type="message",
                                                   content=[ResponseOutputText(text=res.content, type="output_text",
                                                                               annotations=[])]))
            for c in res.tool_calls:
                items.append(ResponseFunctionToolCall(arguments=c["function"]["arguments"] or "{}",
                                                      call_id=c["id"], name=c["function"]["name"],
                                                      type="function_call", id=f"fc_{c['id']}", status="completed"))
            usage = Usage(requests=1, input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                          total_tokens=res.input_tokens + res.output_tokens)
            return ModelResponse(output=items, usage=usage, response_id=None)

        def stream_response(self, *a, **kw):
            raise NotImplementedError("the benchmark runs without streaming")

    return BridgeModel()


# -- CrewAI ------------------------------------------------------------------------------------------

def make_crewai_llm(client: ModelClient, purpose: str = "agent") -> Any:
    from crewai.llms.base_llm import BaseLLM

    class BridgeLLM(BaseLLM):
        bench_purpose: str = "agent"

        def supports_function_calling(self) -> bool:
            return True

        def supports_stop_words(self) -> bool:
            return False

        def get_context_window_size(self) -> int:
            return 128_000

        async def _complete(self, messages, tools) -> Any:
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            schema = []
            for t in tools or []:
                if isinstance(t, dict) and "function" in t:
                    schema.append(t)
                elif isinstance(t, dict) and "name" in t:
                    schema.append({"type": "function", "function": t})
            res: ChatResult = await _CREW_CLIENT[id(self.__class__)].complete(
                [dict(m) for m in messages], schema or None, purpose=self.bench_purpose)
            if res.tool_calls:
                return [dict(c) for c in res.tool_calls]
            return res.content

        def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
                 from_agent=None, response_model=None):
            return _run_sync(self._complete(messages, tools))

        async def acall(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None,
                        from_agent=None, response_model=None):
            return await self._complete(messages, tools)

    _CREW_CLIENT[id(BridgeLLM)] = client
    return BridgeLLM(model=client.model, bench_purpose=purpose)


_CREW_CLIENT: dict = {}
