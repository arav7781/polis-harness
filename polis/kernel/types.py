"""Shared data types. Every plugin speaks these; none may redefine them.

They are plain dataclasses with ``to_dict``/``from_dict`` so they can be
logged to the session event log and replayed.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

Role = Literal["system", "user", "assistant", "tool"]

# Ids are 48 random bits from the OS's CSPRNG, as before (uuid4().hex[:12]
# took the same 6 bytes from os.urandom). They are drawn from a pool filled
# 4 KiB at a time: one getrandom() call per ~680 ids instead of one per id,
# which matters on a busy event loop where every syscall can wait for the
# GIL. The pool is thrown away in a forked child, so parent and child never
# hand out the same ids.
_ID_BYTES = 6
_POOL_BYTES = 4096 - 4096 % _ID_BYTES
_id_lock = threading.Lock()
_id_pool = b""
_id_pos = 0


def _reset_id_pool() -> None:
    global _id_pool, _id_pos
    _id_pool, _id_pos = b"", 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_id_pool)


def new_id(prefix: str) -> str:
    global _id_pool, _id_pos
    with _id_lock:
        if _id_pos + _ID_BYTES > len(_id_pool):
            _id_pool, _id_pos = os.urandom(_POOL_BYTES), 0
        chunk = _id_pool[_id_pos:_id_pos + _ID_BYTES]
        _id_pos += _ID_BYTES
    return f"{prefix}_{chunk.hex()}"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ToolCall":
        return ToolCall(d["id"], d["name"], dict(d.get("arguments") or {}))


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None   # for role == "tool"
    name: Optional[str] = None           # tool name for role == "tool"
    meta: dict = field(default_factory=dict)  # never sent to the model

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Message":
        return Message(d["role"], d.get("content") or "",
                       [ToolCall.from_dict(c) for c in d.get("tool_calls") or []],
                       d.get("tool_call_id"), d.get("name"), dict(d.get("meta") or {}))


@dataclass
class ToolSpec:
    """What the model sees of a tool: a JSON Schema for its arguments."""
    name: str
    description: str
    parameters: dict  # JSON Schema object

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0.0  # in USD, as priced by the cost meter

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.input_tokens + o.input_tokens, self.output_tokens + o.output_tokens,
                     self.cached_tokens + o.cached_tokens, self.cost + o.cost)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LLMRequest:
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    model: Optional[str] = None       # None = the provider's default
    system: str = ""                  # assembled system prompt
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # session_id, agent_id, purpose ...


StopReason = Literal["end_turn", "tool_use", "max_tokens", "stop", "error", "cancelled"]


@dataclass
class LLMResponse:
    message: Message                  # role == "assistant"
    usage: Usage = field(default_factory=Usage)
    stop_reason: StopReason = "end_turn"
    model: str = ""
    raw: Any = None                   # provider payload, not logged


@dataclass
class StreamChunk:
    """A streaming delta. ``text`` deltas, then possibly tool calls, then
    exactly one final chunk with ``done=True`` and ``response`` set."""
    text: str = ""
    tool_call: Optional[ToolCall] = None
    done: bool = False
    response: Optional[LLMResponse] = None


Permission = Literal["read", "write", "exec", "network", "spawn", "memory", "board", "none"]


@dataclass
class ToolResult:
    content: str                      # what the model sees (may be truncated/spilled)
    is_error: bool = False
    data: Any = None                  # structured result for programs, not the model
    meta: dict = field(default_factory=dict)  # e.g. {"spilled_to": path, "truncated": True}


@dataclass
class ApprovalRequest:
    tool: str
    arguments: dict
    permission: Permission
    session_id: str = ""
    agent_id: str = ""
    reason: str = ""                  # why the tool wants this


@dataclass
class Decision:
    verdict: Literal["allow", "deny", "ask"]
    reason: str = ""
    by: str = ""                      # which policy/plugin decided


@dataclass
class SessionEvent:
    """One entry of a session's durable event log.

    Invariant (from dsh): anything the model sees must be reconstructable
    from the log. ``type`` is namespaced; core types are listed below."""
    type: str
    data: dict
    session_id: str = ""
    seq: int = 0
    ts: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: new_id("ev"))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "SessionEvent":
        return SessionEvent(d["type"], d.get("data") or {}, d.get("session_id", ""), d.get("seq", 0),
                            d.get("ts", 0.0), d.get("id") or new_id("ev"))


# Core session event types. Plugins may add their own under their own prefix.
EV_META = "session/meta"                 # data: {title, agent, parent_session, cwd, ...}
EV_SYSTEM = "message/system"             # data: {content}
EV_USER = "message/user"                 # data: Message.to_dict()
EV_ASSISTANT = "message/assistant"       # data: Message.to_dict() + {"usage": Usage}
EV_TOOL_RESULT = "message/tool"          # data: Message.to_dict() (role tool) + {"is_error"}
EV_COMPACTION = "context/compaction"     # data: {summary, replaces_through_seq}
EV_SUBAGENT = "subagent/spawned"         # data: {child_session, agent, task}
EV_SUBAGENT_DONE = "subagent/finished"   # data: {child_session, status, output}
EV_ERROR = "agent/error"                 # data: {error}
EV_STATUS = "agent/status"               # data: {status}


@dataclass
class AgentSpec:
    """How to build one agent (a preset)."""
    name: str = "agent"
    instructions: str = ""            # role-specific system prompt section
    model: Optional[str] = None
    tools: Optional[list[str]] = None # tool names (or "prefix*"); None = all allowed
    max_steps: int = 50
    max_cost: Optional[float] = None  # USD cap for this agent's own calls
    permission_preset: str = "workspace-write"
    capabilities: Optional[list[str]] = None  # Polis identity caps when spawned on the board
    budget: Optional[float] = None    # Polis identity budget (tokens or USD, per run config)
    meta: dict = field(default_factory=dict)


AgentStatus = Literal["completed", "max_steps", "cancelled", "error", "budget_exceeded"]


@dataclass
class AgentResult:
    output: str
    status: AgentStatus
    session_id: str
    usage: Usage = field(default_factory=Usage)
    steps: int = 0
    data: Any = None
    error: Optional[str] = None
