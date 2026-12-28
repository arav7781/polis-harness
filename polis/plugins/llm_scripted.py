"""A deterministic model (service ``llm``) for tests, demos and the ``test`` profile.

``ScriptedLLM`` implements the ``LLM`` protocol without any network. What it
answers is decided, per request, in this order:

1. **Script queue.** Responses queued with ``push(...)`` or loaded from the
   JSON file ``Config.script`` (a list, or ``{"responses": [...]}``) are
   consumed in order, one per call. This is for CLI demos: a fixed
   transcript the harness plays through.
2. **Policies.** ``register(name, fn)`` installs a policy and returns a
   remover. The policy is picked by ``req.meta["agent"]`` (the preset name
   the agent loop puts there), else ``req.meta["policy"]``, else the ``"*"``
   default policy. Registering a name twice stacks: the newest wins and
   removing it uncovers the previous one. A policy is
   ``fn(req) -> LLMResponse | Message | str | dict | list[dict] | None``,
   sync or async. ``None`` falls through to the built-in default; raising
   simulates a provider error.
3. **Built-in default.** Answers ``"OK"``; when the last message is a tool
   result it adds a one-line summary of the results since the last
   assistant turn.

Response shapes (also the JSON script shapes)::

    "plain text"
    {"text": "plain text"}                         # or {"content": ...}
    {"tool": "read_file", "args": {...}, "text": ""}   # one tool call
    [{"tool": "a", "args": {}}, {"tool": "b", "args": {}}]  # parallel calls
    {"tool_calls": [{"name": "a", "arguments": {}}], "content": ""}

Tool-call ids are derived from the conversation (not random), so a run is
reproducible and ``llm_replay`` keys stay stable across runs.

Usage is estimated as ``ceil(chars / 4)`` for the input (system prompt, every
message and tool-call arguments) and for the output. ``latency_seconds`` is
awaited with ``asyncio.sleep`` on every call, so many concurrent agents
overlap the way they would against a real provider (useful for swarm
demos and concurrency tests).

Helpers for writing policies: ``last_tool_results``, ``tool_results_by_name``,
``step``, ``user_text``, ``called``, ``tool_call``.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import inspect
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Deque, Iterable, Optional

from polis.kernel import Plugin as _Plugin
from polis.kernel.types import LLMRequest, LLMResponse, Message, StreamChunk, ToolCall, Usage

Policy = Callable[[LLMRequest], Any]

__all__ = ["ScriptedLLM", "Plugin", "Config", "estimate_tokens", "last_tool_results",
           "tool_results_by_name", "step", "user_text", "called", "tool_call"]


# -- helpers for policies ----------------------------------------------------

def last_tool_results(req: LLMRequest) -> list[Message]:
    """Tool-result messages that came after the last assistant message."""
    out: list[Message] = []
    for m in reversed(req.messages):
        if m.role == "assistant":
            break
        if m.role == "tool":
            out.append(m)
    out.reverse()
    return out


def tool_results_by_name(req: LLMRequest) -> dict[str, list[str]]:
    """Every tool result in the conversation, ``{tool name: [content, ...]}``
    in conversation order (``[-1]`` is the latest). Results without a name
    are matched to their call by ``tool_call_id``."""
    names: dict[str, str] = {}
    out: dict[str, list[str]] = {}
    for m in req.messages:
        if m.role == "assistant":
            for c in m.tool_calls:
                names[c.id] = c.name
        elif m.role == "tool":
            name = m.name or names.get(m.tool_call_id or "", "") or "?"
            out.setdefault(name, []).append(m.content)
    return out


def step(req: LLMRequest) -> int:
    """Number of assistant turns so far (0 on the first request)."""
    return sum(1 for m in req.messages if m.role == "assistant")


def user_text(req: LLMRequest) -> str:
    """The first real user message (a compaction summary is skipped when a
    later user message exists)."""
    users = [m for m in req.messages if m.role == "user"]
    for m in users:
        if not m.meta.get("compaction"):
            return m.content
    return users[0].content if users else ""


def called(req: LLMRequest, name: str) -> bool:
    """Whether the model already called tool ``name`` in this conversation."""
    return any(c.name == name for m in req.messages if m.role == "assistant" for c in m.tool_calls)


def tool_call(name: str, text: str = "", **args: Any) -> dict:
    """Shorthand for the one-tool-call response shape."""
    return {"tool": name, "args": args, "text": text}


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


def _request_text(req: LLMRequest) -> str:
    parts = [req.system]
    for m in req.messages:
        parts.append(m.content)
        for c in m.tool_calls:
            parts.append(c.name)
            parts.append(json.dumps(c.arguments, sort_keys=True, default=str))
    return "".join(p for p in parts if p)


def _message_text(m: Message) -> str:
    return m.content + "".join(c.name + json.dumps(c.arguments, sort_keys=True, default=str)
                               for c in m.tool_calls)


# -- shape conversion --------------------------------------------------------

def _call_id(req: LLMRequest, index: int, name: str, args: dict) -> str:
    last = req.messages[-1].content if req.messages else ""
    seed = json.dumps([len(req.messages), step(req), last, index, name, args],
                      sort_keys=True, default=str)
    return "call_" + hashlib.sha256(seed.encode()).hexdigest()[:12]


def _calls_from(items: Iterable[dict], req: LLMRequest) -> list[ToolCall]:
    calls = []
    for i, o in enumerate(items):
        name = o.get("tool") or o.get("name")
        if not name:
            raise TypeError(f"tool call needs 'tool' (or 'name'): {o!r}")
        args = o.get("args", o.get("arguments")) or {}
        if isinstance(args, str):  # OpenAI-style JSON string
            args = json.loads(args or "{}")
        calls.append(ToolCall(o.get("id") or _call_id(req, i, name, args), name, dict(args)))
    return calls


def to_message(out: Any, req: LLMRequest) -> Message:
    """Turn any supported response shape into an assistant ``Message``."""
    if isinstance(out, Message):
        return out
    if isinstance(out, str):
        return Message("assistant", out)
    if isinstance(out, list):
        text = "".join(o.get("text", "") for o in out if isinstance(o, dict))
        return Message("assistant", text, _calls_from(out, req))
    if isinstance(out, dict):
        if "tool" in out or "name" in out:
            return Message("assistant", out.get("text", "") or "", _calls_from([out], req))
        if "tool_calls" in out:
            return Message("assistant", out.get("content", out.get("text", "")) or "",
                           _calls_from(out["tool_calls"], req))
        if "text" in out or "content" in out:
            return Message("assistant", out.get("text", out.get("content", "")) or "")
    raise TypeError(f"cannot turn {out!r} into a scripted response")


def _default_policy(req: LLMRequest) -> str:
    results = last_tool_results(req) if req.messages and req.messages[-1].role == "tool" else []
    if not results:
        return "OK"
    bits = []
    for m in results:
        text = " ".join(m.content.split())
        bits.append(f"{m.name or 'tool'}: {text[:80]}{'...' if len(text) > 80 else ''}")
    return "OK. " + "; ".join(bits)


# -- the model ---------------------------------------------------------------

class ScriptedLLM:
    """Deterministic ``LLM``: a script queue, then per-preset policies."""

    def __init__(self, script: Optional[Iterable[Any]] = None, latency_seconds: float = 0.0,
                 model: str = "scripted", history: int = 1000,
                 on_stream: Optional[Callable[[StreamChunk, dict], None]] = None):
        self.queue: Deque[Any] = collections.deque(script or ())
        self.latency_seconds = float(latency_seconds or 0.0)
        self._model = model
        self._policies: dict[str, list[Policy]] = {}
        # a bounded log so a million-agent swarm does not keep every request
        self.requests: Deque[LLMRequest] = collections.deque(maxlen=history)
        self.calls = 0
        self.on_stream = on_stream

    @property
    def default_model(self) -> str:
        return self._model

    # policies ---------------------------------------------------------------
    def register(self, name: str, fn: Policy) -> Callable[[], None]:
        """Install policy ``fn`` for a preset/agent name, a ``meta["policy"]``
        value, or ``"*"``. Returns a remover."""
        stack = self._policies.setdefault(name, [])
        stack.append(fn)

        def remove() -> None:
            if fn in stack:
                stack.remove(fn)
            if not stack and self._policies.get(name) is stack:
                del self._policies[name]
        return remove

    def policies(self) -> list[str]:
        return list(self._policies)

    def policy_for(self, req: LLMRequest) -> Optional[Policy]:
        for key in (req.meta.get("agent"), req.meta.get("policy"), "*"):
            if key and self._policies.get(key):
                return self._policies[key][-1]
        return None

    def push(self, *responses: Any) -> None:
        """Queue responses to be returned in order before any policy."""
        self.queue.extend(responses)

    # LLM protocol -----------------------------------------------------------
    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls += 1
        self.requests.append(req)
        if self.latency_seconds > 0:
            await asyncio.sleep(self.latency_seconds)
        if self.queue:
            out = self.queue.popleft()
        else:
            fn = self.policy_for(req)
            out = None
            if fn is not None:
                out = fn(req)
                if inspect.isawaitable(out):
                    out = await out
            if out is None:
                out = _default_policy(req)
        return self._response(out, req)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.complete(req)
        meta = dict(req.meta)
        for piece in re.findall(r"\s*\S+", resp.message.content) or ([resp.message.content]
                                                                      if resp.message.content else []):
            chunk = StreamChunk(text=piece)
            self._emit(chunk, meta)
            yield chunk
        trailing = resp.message.content[len(resp.message.content.rstrip()):]
        if trailing and resp.message.content.strip():
            chunk = StreamChunk(text=trailing)
            self._emit(chunk, meta)
            yield chunk
        for c in resp.message.tool_calls:
            chunk = StreamChunk(tool_call=c)
            self._emit(chunk, meta)
            yield chunk
        final = StreamChunk(done=True, response=resp)
        self._emit(final, meta)
        yield final

    # internals ----------------------------------------------------------------
    def _emit(self, chunk: StreamChunk, meta: dict) -> None:
        if self.on_stream is not None:
            self.on_stream(chunk, meta)

    def _response(self, out: Any, req: LLMRequest) -> LLMResponse:
        if isinstance(out, LLMResponse):
            resp = out
            if not resp.model:
                resp.model = req.model or self._model
        else:
            msg = to_message(out, req)
            resp = LLMResponse(msg, stop_reason="tool_use" if msg.tool_calls else "end_turn",
                               model=req.model or self._model)
        if resp.usage.input_tokens == 0 and resp.usage.output_tokens == 0:
            resp.usage = Usage(estimate_tokens(_request_text(req)),
                               estimate_tokens(_message_text(resp.message)))
        return resp


def load_script(path: str) -> list[Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("responses", [])
    if not isinstance(data, list):
        raise ValueError(f"{path}: a script is a JSON list of responses")
    return data


# -- plugin ------------------------------------------------------------------

@dataclass
class Config:
    script: Optional[str] = None      # JSON file of responses, consumed in order
    latency_seconds: float = 0.0      # awaited per call (simulated model time)
    model: str = "scripted"


class Plugin(_Plugin):
    name = "llm_scripted"
    provides = ("llm",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = Config()
        elif isinstance(cfg, dict):
            cfg = Config(**cfg)
        script_path = cfg.script
        settings = self.ctx.get("settings")
        if script_path is None and settings is not None:
            try:
                script_path = settings.get("llm.script", None)
            except Exception:
                script_path = None
        script: list[Any] = []
        if script_path:
            if not os.path.isabs(script_path):
                base = getattr(self.ctx.root(), "workspace", None) or os.getcwd()
                script_path = os.path.join(base, script_path)
            script = load_script(script_path)
        ctx = self.ctx
        self.llm = ScriptedLLM(script, cfg.latency_seconds, cfg.model,
                               on_stream=lambda chunk, meta: ctx.emit("llm/stream", chunk, meta))
        ctx.provide("llm", self.llm, replace=True)
