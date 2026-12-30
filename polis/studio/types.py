"""Polis Studio: shared types and service contracts.

Polis Studio is the no-code layer over the harness: people connect their own
models from many providers, draw agent flows, run them and watch them, and
browse the memory the agents build. The pieces:

* ``polis.studio.providers`` / ``vault`` / ``connections`` / ``router``:
  provider catalog, encrypted API keys, connections, and an LLM service that
  routes ``"<connection_id>/<model_id>"`` to the right provider client.
* ``polis.studio.flows`` / ``executor`` / ``runs`` / ``templates`` /
  ``state``: the flow graph, its validation, running it on the harness,
  run records and their event streams, starter templates, and the JSON
  document store Studio keeps its state in.
* ``polis.studio.api``: the HTTP API (FastAPI) over the four services below.

Every type here round-trips through ``to_dict()``/``from_dict()`` to the JSON
shapes in docs/STUDIO_API.md, which the Next.js app (studio/) mirrors in
``studio/src/lib/types.ts``. Change all three together.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, AsyncIterator, Optional, Protocol

NODE_TYPES = ("input", "agent", "swarm", "router", "tool", "memory", "rule", "approval", "output")
RUN_STATUSES = ("queued", "running", "waiting", "succeeded", "failed", "cancelled")
NODE_STATUSES = ("pending", "running", "waiting", "succeeded", "failed", "skipped", "cancelled")
EVENT_TYPES = ("run.started", "node.started", "node.output", "node.finished", "node.failed", "node.skipped",
               "agent.spawned", "agent.message", "tool.call", "memory.write", "memory.recall",
               "approval.requested", "approval.resolved", "run.finished", "log")
PROVIDER_STYLES = ("openai", "anthropic", "gemini", "azure", "bedrock")


class _Doc:
    def to_dict(self) -> dict:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, d: dict):
        names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in d.items() if k in names})


# -- providers and connections -------------------------------------------------

@dataclass
class ModelInfo(_Doc):
    id: str                                   # provider's model id, e.g. "gpt-4.1-mini"
    name: str = ""
    context: int = 0                          # tokens
    input_price: Optional[float] = None       # USD per million tokens
    output_price: Optional[float] = None
    tools: bool = True
    vision: bool = False


@dataclass
class ProviderField(_Doc):
    name: str                                 # "api_key", "base_url", "region", "deployment", ...
    label: str
    secret: bool = False
    required: bool = True
    placeholder: str = ""
    default: str = ""


@dataclass
class Provider(_Doc):
    id: str                                   # "openai", "anthropic", "gemini", "deepseek", ...
    name: str
    logo: str                                 # file in studio/public/providers/, e.g. "openai.svg"
    style: str                                # one of PROVIDER_STYLES (wire protocol)
    base_url: str = ""
    key_env: str = ""                         # env var the key can also come from
    docs_url: str = ""
    keys_url: str = ""                        # where a user gets a key
    local: bool = False                       # runs on the user's machine (Ollama, LM Studio)
    fields: list = field(default_factory=list)     # list[ProviderField] as dicts
    models: list = field(default_factory=list)     # list[ModelInfo] as dicts (curated defaults)
    tagline: str = ""


@dataclass
class Connection(_Doc):
    id: str                                   # "conn_..." ; model refs are "<id>/<model_id>"
    provider: str
    name: str
    base_url: str = ""
    extra: dict = field(default_factory=dict)        # non-secret settings (region, deployment, org)
    key_hint: str = ""                        # masked: "sk-...a1b2" ; the key itself never leaves the vault
    status: str = "untested"                  # untested | ok | error
    error: str = ""
    last_checked: Optional[float] = None
    models: list = field(default_factory=list)       # list[ModelInfo] dicts discovered by test()
    created_at: float = 0.0


@dataclass
class TestResult(_Doc):
    ok: bool
    latency_ms: float = 0.0
    models: list = field(default_factory=list)
    error: str = ""


# -- flows -----------------------------------------------------------------------

@dataclass
class Node(_Doc):
    id: str
    type: str                                 # one of NODE_TYPES
    label: str = ""
    position: dict = field(default_factory=lambda: {"x": 0, "y": 0})
    config: dict = field(default_factory=dict)


@dataclass
class Edge(_Doc):
    id: str
    source: str
    target: str
    source_handle: Optional[str] = None       # router branch name; None = "out"
    target_handle: Optional[str] = None


@dataclass
class Flow(_Doc):
    id: str
    name: str
    description: str = ""
    version: int = 1
    nodes: list = field(default_factory=list)  # list[Node] as dicts
    edges: list = field(default_factory=list)  # list[Edge] as dicts
    settings: dict = field(default_factory=dict)   # memory_team, budget_usd, max_agents, default_model
    created_at: float = 0.0
    updated_at: float = 0.0
    template: Optional[str] = None


@dataclass
class Issue(_Doc):
    message: str
    node_id: Optional[str] = None
    field: Optional[str] = None
    severity: str = "error"                   # error | warning


@dataclass
class Validation(_Doc):
    ok: bool
    issues: list = field(default_factory=list)  # list[Issue] dicts
    order: list = field(default_factory=list)   # node ids in execution order when ok


@dataclass
class Template(_Doc):
    id: str
    name: str
    description: str
    category: str                             # "finance", "research", "support", "engineering", ...
    flow: dict = field(default_factory=dict)  # a Flow dict without id/timestamps
    needs: list = field(default_factory=list) # e.g. ["a model that supports tools"]


# -- runs --------------------------------------------------------------------------

@dataclass
class NodeState(_Doc):
    status: str = "pending"
    output: Any = None
    error: str = ""
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    agents: int = 0                           # agents this node spawned
    tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class Run(_Doc):
    id: str
    flow_id: str
    flow_version: int
    status: str = "queued"
    inputs: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    error: str = ""
    nodes: dict = field(default_factory=dict)    # node_id -> NodeState dict
    created_at: float = 0.0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    agents_spawned: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    approvals: list = field(default_factory=list)  # [{id, node_id, message, status, decided_by, note}]


@dataclass
class RunEvent(_Doc):
    seq: int
    run_id: str
    ts: float
    type: str                                 # one of EVENT_TYPES
    node_id: Optional[str] = None
    data: dict = field(default_factory=dict)


# -- service contracts (what polis.studio.api calls) ----------------------------------

class ProviderService(Protocol):
    def catalog(self) -> list[Provider]: ...
    def list_connections(self) -> list[Connection]: ...
    def get_connection(self, conn_id: str) -> Connection: ...                  # KeyError if missing
    def create_connection(self, provider: str, name: str, secrets: dict, base_url: str = "",
                          extra: Optional[dict] = None) -> Connection: ...      # ValueError on bad input
    def update_connection(self, conn_id: str, name: Optional[str] = None, secrets: Optional[dict] = None,
                          base_url: Optional[str] = None, extra: Optional[dict] = None) -> Connection: ...
    def delete_connection(self, conn_id: str) -> None: ...
    async def test_connection(self, conn_id: str) -> TestResult: ...
    def models(self) -> list[dict]: ...      # [{ref, connection_id, provider, model: ModelInfo dict}]


class FlowService(Protocol):
    def list(self) -> list[Flow]: ...
    def get(self, flow_id: str) -> Flow: ...
    def create(self, data: dict) -> Flow: ...
    def update(self, flow_id: str, data: dict) -> Flow: ...      # bumps version
    def delete(self, flow_id: str) -> None: ...
    def validate(self, flow: Flow) -> Validation: ...
    def templates(self) -> list[Template]: ...
    def instantiate(self, template_id: str, name: Optional[str] = None) -> Flow: ...


class RunService(Protocol):
    async def start(self, flow_id: str, inputs: dict) -> Run: ...   # returns once queued; runs in background
    def get(self, run_id: str) -> Run: ...
    def list(self, flow_id: Optional[str] = None, limit: int = 50) -> list[Run]: ...
    async def cancel(self, run_id: str) -> Run: ...
    def events(self, run_id: str, since: int = 0) -> list[RunEvent]: ...
    def subscribe(self, run_id: str, since: int = 0) -> AsyncIterator[RunEvent]: ...   # ends after run.finished
    async def resolve_approval(self, run_id: str, approval_id: str, decision: str, by: str,
                               note: str = "") -> Run: ...


class MemoryService(Protocol):
    def stats(self) -> dict: ...                         # records, shards, scopes, bytes, by_kind
    def scopes(self) -> list[dict]: ...                  # [{scope, records, last_hlc, digest}]
    def recall(self, query: str, scopes: Optional[list] = None, kinds: Optional[list] = None,
               budget_tokens: int = 1500) -> dict: ...   # Packed as dict
    def record(self, record_id: str) -> dict: ...        # record + trust + parents + children
    def scan(self, scope: str = "", kind: Optional[str] = None, limit: int = 100) -> list[dict]: ...
