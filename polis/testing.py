"""Small fakes for tests, so each plugin can be tested alone.

These are deliberately minimal. Real plugins must satisfy the same
protocols (``polis.kernel.services``); tests may load a real plugin next
to these fakes.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Callable, Iterable, Optional

from .kernel import Context, Plugin
from .kernel.services import Tool, ToolDenied, ToolInvocation
from .kernel.types import (ApprovalRequest, Decision, LLMRequest, LLMResponse, Message, SessionEvent,
                           StreamChunk, ToolCall, ToolResult, ToolSpec, Usage, EV_ASSISTANT,
                           EV_TOOL_RESULT, EV_USER, EV_SYSTEM, EV_COMPACTION, new_id)


class FakeLLM:
    """Returns queued responses, or calls ``fn(req) -> LLMResponse | Message | str``."""

    def __init__(self, responses: Iterable[Any] = (), fn: Optional[Callable[[LLMRequest], Any]] = None,
                 model: str = "fake-model"):
        self.queue = list(responses)
        self.fn = fn
        self.requests: list[LLMRequest] = []
        self._model = model

    @property
    def default_model(self) -> str:
        return self._model

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        if self.fn is not None:
            out = self.fn(req)
            if asyncio.iscoroutine(out):
                out = await out
        elif self.queue:
            out = self.queue.pop(0)
        else:
            out = "done"
        return to_response(out, self._model)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        resp = await self.complete(req)
        if resp.message.content:
            yield StreamChunk(text=resp.message.content)
        for c in resp.message.tool_calls:
            yield StreamChunk(tool_call=c)
        yield StreamChunk(done=True, response=resp)


def to_response(out: Any, model: str = "fake-model") -> LLMResponse:
    if isinstance(out, LLMResponse):
        return out
    if isinstance(out, Message):
        msg = out
    elif isinstance(out, str):
        msg = Message("assistant", out)
    elif isinstance(out, dict) and "tool" in out:  # {"tool": name, "args": {...}, "text": ""}
        msg = Message("assistant", out.get("text", ""),
                      [ToolCall(out.get("id") or new_id("call"), out["tool"], out.get("args", {}))])
    elif isinstance(out, list):  # several tool calls at once
        msg = Message("assistant", "", [ToolCall(o.get("id") or new_id("call"), o["tool"], o.get("args", {}))
                                        for o in out])
    else:
        raise TypeError(f"cannot turn {out!r} into a response")
    return LLMResponse(msg, Usage(10, 5), "tool_use" if msg.tool_calls else "end_turn", model)


def tool_call(name: str, **args: Any) -> dict:
    return {"tool": name, "args": args}


class MemorySession:
    def __init__(self, meta: Optional[dict] = None):
        self.id = new_id("ses")
        self._meta = dict(meta or {})
        self._events: list[SessionEvent] = []

    @property
    def meta(self) -> dict:
        return self._meta

    def append(self, type: str, data: dict) -> SessionEvent:
        ev = SessionEvent(type, data, self.id, len(self._events) + 1)
        self._events.append(ev)
        return ev

    def events(self, since_seq: int = 0) -> list[SessionEvent]:
        return [e for e in self._events if e.seq > since_seq]

    def messages(self) -> list[Message]:
        return project_messages(self._events)


def project_messages(events: list[SessionEvent]) -> list[Message]:
    """The model-visible projection of an event log (the contract every
    session backend follows): after the latest compaction, messages up to its
    ``through_seq`` are replaced by one summary message."""
    comp = None
    for e in events:
        if e.type == EV_COMPACTION:
            comp = e
    msgs: list[Message] = []
    if comp is not None:
        msgs.append(Message("user", f"[Summary of the earlier conversation]\n{comp.data['summary']}",
                            meta={"compaction": True}))
    cut = comp.data["through_seq"] if comp is not None else 0
    for e in events:
        if e.seq > cut and e.type in (EV_USER, EV_ASSISTANT, EV_TOOL_RESULT):
            msgs.append(Message.from_dict(e.data))
    return msgs


class MemorySessions:
    def __init__(self):
        self.all: dict[str, MemorySession] = {}

    def create(self, meta: Optional[dict] = None) -> MemorySession:
        s = MemorySession(meta)
        self.all[s.id] = s
        return s

    def open(self, session_id: str) -> MemorySession:
        return self.all[session_id]

    def list(self, parent: Optional[str] = None) -> list[dict]:
        return [{"id": s.id, **s.meta} for s in self.all.values()
                if parent is None or s.meta.get("parent_session") == parent]


class SimpleTools:
    """A tool registry with no approval and no pipeline events."""

    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self.tools[tool.name] = tool
        return lambda: self.tools.pop(tool.name, None)

    def get(self, name: str) -> Optional[Tool]:
        return self.tools.get(name)

    def specs(self, allowed: Optional[Iterable[str]] = None) -> list[ToolSpec]:
        allowed = list(allowed) if allowed is not None else None
        out = []
        for t in self.tools.values():
            if allowed is None or any(t.name == a or (a.endswith("*") and t.name.startswith(a[:-1]))
                                      for a in allowed):
                out.append(t.spec)
        return out

    async def execute(self, inv: ToolInvocation) -> ToolResult:
        t = inv.tool or self.tools.get(inv.call.name)
        if t is None:
            return ToolResult(f"unknown tool {inv.call.name}", is_error=True)
        try:
            r = t.handler(inv.call.arguments, inv)
            if asyncio.iscoroutine(r):
                r = await r
        except ToolDenied as e:
            return ToolResult(f"denied: {e}", is_error=True)
        except Exception as e:
            return ToolResult(f"{type(e).__name__}: {e}", is_error=True)
        return as_result(r)


def as_result(r: Any) -> ToolResult:
    if isinstance(r, ToolResult):
        return r
    if isinstance(r, str):
        return ToolResult(r)
    return ToolResult(json.dumps(r, default=str, ensure_ascii=False), data=r)


class AllowAll:
    async def check(self, req: ApprovalRequest) -> Decision:
        return Decision("allow", "test", "AllowAll")


def fake_plugin(**services: Any):
    """A plugin that provides the given services, for ``ctx.plugin(...)``."""
    def apply(ctx: Context, config: Any = None):
        for name, impl in services.items():
            ctx.provide(name, impl, replace=True)
    apply.__name__ = "fakes"
    return apply


async def make_ctx(**services: Any) -> Context:
    root = Context()
    root.workspace = None  # type: ignore[attr-defined]
    await root.plugin(fake_plugin(**services))
    return root
