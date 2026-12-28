"""The capability seams: the service interfaces plugins provide and consume.

A seam is a name on the context (``ctx.llm``) plus the protocol below. Any
plugin may provide it; consumers depend only on the protocol. Service names
are fixed here so that plugins written in parallel fit together.

| name           | protocol           | default provider                    |
|----------------|--------------------|-------------------------------------|
| settings       | Settings           | polis.plugins.settings              |
| credentials    | Credentials        | polis.plugins.settings              |
| llm            | LLM                | polis.plugins.llm_openai (or scripted/replay) |
| cost           | CostMeter          | polis.plugins.cost                  |
| tools          | ToolRegistry       | polis.plugins.tools                 |
| approval       | Approval           | polis.plugins.approval              |
| sandbox        | Sandbox            | polis.plugins.sandbox               |
| sessions       | Sessions           | polis.plugins.session               |
| system_prompt  | SystemPrompt       | polis.plugins.system_prompt         |
| compaction     | Compaction         | polis.plugins.compaction            |
| skills         | Skills             | polis.plugins.skills                |
| agents         | Agents             | polis.plugins.agent_loop            |
| subagents      | Subagents          | polis.plugins.subagents             |
| polis          | PolisCore          | polis.plugins.polis_core (board, memory, journal, CV) |
| orchestrator   | Orchestrator       | polis.plugins.orchestrator          |
| telemetry      | (see module)       | polis.plugins.telemetry             |
| mcp            | MCP                | polis.plugins.mcp                   |

Event names (``ctx.on``) are listed in ``EVENTS``.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Optional, Protocol, runtime_checkable

from .types import (AgentResult, AgentSpec, ApprovalRequest, Decision, LLMRequest, LLMResponse,
                    Message, SessionEvent, StreamChunk, ToolCall, ToolResult, ToolSpec, Usage)

EVENTS = {
    # agent loop (polis.plugins.agent_loop)
    "agent/start": "serial(agent, input) when a run begins",
    "agent/pre-step": "serial(agent, step) before each model request",
    "agent/request": "waterfall(LLMRequest) -> LLMResponse; final calls ctx.llm.complete",
    "agent/request-error": "bail(agent, exc) -> 'retry' | None",
    "agent/response": "serial(agent, LLMResponse)",
    "agent/turn-stopping": "bail(agent, response) -> a Message to continue with, or None to stop",
    "agent/finish": "serial(agent, AgentResult)",
    # tool pipeline (polis.plugins.tools)
    "tools/pre-execute": "waterfall(ToolInvocation) -> ToolInvocation (rewrite args, or raise ToolDenied)",
    "tools/execute": "waterfall(ToolInvocation) -> ToolResult; final runs the handler",
    "tools/post-execute": "waterfall((ToolInvocation, ToolResult)) -> ToolResult (prune, spill)",
    # llm (providers)
    "llm/stream": "emit(StreamChunk, meta) for every streamed delta",
    # prompts and sessions
    "system-prompt/assemble": "waterfall(list[Section]) -> list[Section]",
    "session/event": "emit(SessionEvent) after every append (UI, telemetry)",
    "session/flush": "parallel(session_id)",
    # subagents
    "subagent/spawn": "waterfall(SpawnRequest) -> SpawnRequest",
    "subagent/finished": "emit(parent_session_id, AgentResult)",
    # board (polis core) and orchestrator
    "board/event": "emit(dict) for claims, commits, rejections",
    "orchestrator/progress": "emit(dict) run progress: posted, claimed, submitted, verdict, lost ...",
    # status and notifications emitted by plugins
    "agent/status": "emit(agent, status) on every status change",
    "approval/decision": "emit(ApprovalRequest, Decision)",
    "tools/called": "emit(ToolInvocation, ToolResult, seconds)",
    "cost/recorded": "emit(scope, model, Usage)",
    "context/compacted": "emit(agent, info)",
    "fs/changed": "emit(path, agent_id) after a file tool writes",
    "settings/changed": "emit(key, value)",
    "harness/ready": "serial(harness) after every plugin loaded",
    "harness/stopping": "serial(harness) before plugins unload",
    "plugin/loaded": "emit(name) after each plugin loads",
}


@runtime_checkable
class Settings(Protocol):
    def get(self, key: str, default: Any = None) -> Any: ...      # dotted keys: "llm.model"
    def section(self, name: str) -> dict: ...


@runtime_checkable
class Credentials(Protocol):
    def get(self, name: str) -> Optional[str]: ...                # e.g. "DEEPSEEK_API_KEY"


@runtime_checkable
class LLM(Protocol):
    async def complete(self, req: LLMRequest) -> LLMResponse: ...
    def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]: ...
    @property
    def default_model(self) -> str: ...


@runtime_checkable
class CostMeter(Protocol):
    def price(self, model: str, usage: Usage) -> float: ...       # USD
    def record(self, scope: str, model: str, usage: Usage) -> Usage: ...  # returns usage with cost
    def total(self, scope: Optional[str] = None) -> Usage: ...


class AgentStop(Exception):
    """Raised by a listener (guard, budget, cancel) to end a run cleanly."""

    def __init__(self, status: str, reason: str = ""):
        super().__init__(f"{status}: {reason}")
        self.status = status
        self.reason = reason


class ToolDenied(Exception):
    """Raised in the tool pipeline when a call must not run. The agent loop
    turns it into an error ToolResult the model can read."""


class Tool:
    """A tool: a spec for the model plus an async or sync handler.

    ``handler(args: dict, inv: ToolInvocation) -> ToolResult | str | Any``.
    A non-ToolResult return value is converted (str as-is, else JSON)."""

    def __init__(self, name: str, description: str, parameters: dict,
                 handler: Callable[..., Any], permission: str = "none",
                 timeout: Optional[float] = None, meta: Optional[dict] = None):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.permission = permission
        self.timeout = timeout
        self.meta = meta or {}

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)


class ToolInvocation:
    """One call flowing through the tool pipeline."""

    def __init__(self, call: ToolCall, tool: Optional[Tool], agent: Any = None,
                 session_id: str = "", workspace: Optional[str] = None):
        self.call = call
        self.tool = tool
        self.agent = agent          # the running Agent (has .spec, .session, .identity ...)
        self.session_id = session_id
        self.workspace = workspace  # root directory tools may touch
        self.meta: dict = {}


@runtime_checkable
class ToolRegistry(Protocol):
    def register(self, tool: Tool) -> Callable[[], None]: ...     # returns an unregister fn
    def get(self, name: str) -> Optional[Tool]: ...
    def specs(self, allowed: Optional[Iterable[str]] = None) -> list[ToolSpec]: ...
    async def execute(self, inv: ToolInvocation) -> ToolResult: ...  # full pipeline + approval


@runtime_checkable
class Approval(Protocol):
    async def check(self, req: ApprovalRequest) -> Decision: ...   # never returns "ask": resolves it


@runtime_checkable
class Sandbox(Protocol):
    async def run(self, argv: list[str] | str, cwd: str, timeout: float,
                  env: Optional[dict] = None, shell: bool = False) -> dict: ...
    # -> {"exit_code", "stdout", "stderr", "timed_out"}
    def resolve(self, workspace: str, path: str, write: bool = False) -> str: ...
    # absolute path inside the workspace, or raise ToolDenied


class Session(Protocol):
    id: str
    def append(self, type: str, data: dict) -> SessionEvent: ...
    def events(self, since_seq: int = 0) -> list[SessionEvent]: ...
    def messages(self) -> list[Message]: ...                      # model-visible projection
    @property
    def meta(self) -> dict: ...


@runtime_checkable
class Sessions(Protocol):
    def create(self, meta: Optional[dict] = None) -> Session: ...
    def open(self, session_id: str) -> Session: ...
    def list(self, parent: Optional[str] = None) -> list[dict]: ...


@runtime_checkable
class SystemPrompt(Protocol):
    def add(self, key: str, text: str | Callable[[Any], str], order: int = 50) -> Callable[[], None]: ...
    async def assemble(self, agent: Any) -> str: ...


@runtime_checkable
class Compaction(Protocol):
    def count_tokens(self, messages: list[Message], system: str = "") -> int: ...
    async def maybe_compact(self, agent: Any, messages: list[Message], system: str) -> list[Message]: ...


@runtime_checkable
class Skills(Protocol):
    def list(self) -> list[dict]: ...                             # [{name, description, path}]
    def load(self, name: str) -> str: ...                         # full SKILL.md body


class Agent(Protocol):
    id: str                  # unique per agent instance, e.g. "agent_ab12..."
    spec: AgentSpec
    session: Session
    parent: Optional["Agent"]
    depth: int               # 0 for a top-level agent, parent.depth + 1 for a subagent
    workspace: str           # directory its tools work in
    identity: Any            # polis.identity.Session (identity at an epoch) when on the board, else None
    usage: Usage             # this agent's own model usage so far
    steps: int
    status: str              # "idle" | "running" | AgentStatus
    meta: dict               # free space for plugins (namespaced keys: "todo", "guard", ...)
    async def run(self, input: str | Message) -> AgentResult: ...
    def cancel(self) -> None: ...


@runtime_checkable
class Agents(Protocol):
    def create(self, spec: AgentSpec, session: Optional[Session] = None, parent: Any = None,
               workspace: Optional[str] = None, identity: Any = None) -> Agent: ...
    def presets(self) -> dict[str, AgentSpec]: ...
    def register_preset(self, spec: AgentSpec) -> Callable[[], None]: ...


@runtime_checkable
class Subagents(Protocol):
    async def spawn(self, parent: Agent, spec: AgentSpec | str, task: str) -> AgentResult: ...
    async def fan_out(self, parent: Agent, jobs: list[tuple[AgentSpec | str, str]],
                      concurrency: Optional[int] = None) -> list[AgentResult]: ...


@runtime_checkable
class PolisCore(Protocol):
    """The Polis coordination core as a service (polis.plugins.polis_core).

    Wraps polis.store/identity/board/journal/memory/cv/verifier (all sync,
    SQLite) behind async methods that run them in a thread. Every model
    agent that works on the board has a Polis identity; a subagent's
    identity is spawned from its parent's, so it can only narrow."""
    store: Any
    registry: Any
    board: Any
    memory: Any
    journal: Any   # callable facade: ``await polis.journal(identity, lease, kind, body)``
                   # appends; ``.entries/.verify/.resume`` read (polis.journal.Journal)
    cv: Any
    async def identity_for(self, agent: Agent) -> Any: ...
    # -> polis.identity.Session; creates a root identity for depth-0 agents and
    #    spawns a narrowed child of the parent's identity for subagents
    async def post(self, task_type: str, payload: Any, task_id: Optional[str] = None,
                   deps: Optional[list[str]] = None, probation_ok: bool = True) -> str: ...
    async def claim(self, identity: Any, types: Optional[list[str]] = None) -> Any: ...  # Lease | None
    async def heartbeat(self, identity: Any, lease: Any) -> Any: ...
    async def submit(self, identity: Any, lease: Any, result: Any, cost: float = 0.0) -> str: ...
    def keep_alive(self, identity: Any, lease: Any) -> Any: ...
    # async context manager: heartbeats every lease_ttl/3 while the body runs;
    # its ``.lost`` becomes True if a heartbeat is refused
    async def verify(self, checks: dict) -> dict: ...   # one verifier round with the given checks
    async def memory_get(self, key: str) -> Any: ...    # polis.memory.Fact | None
    async def memory_put(self, identity: Any, lease: Any, key: str, value: Any,
                         expected_version: int, source: Any) -> Any: ...
    async def memory_latest(self, prefix: str) -> dict: ...
    def counts(self) -> dict: ...


@runtime_checkable
class Orchestrator(Protocol):
    async def run(self, goal: str, *, workers: int = 8, planner: str = "planner", worker: str = "worker",
                  verifier: Optional[str] = None, checks: Optional[dict] = None,
                  tasks: Optional[list[dict]] = None, parent: Any = None) -> dict: ...


@runtime_checkable
class MCP(Protocol):
    async def connect(self, name: str, command: list[str], env: Optional[dict] = None) -> list[str]: ...
    async def close(self, name: str) -> None: ...
