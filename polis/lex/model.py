"""Lex data model: business definitions that agents share.

Every definition is a typed, versioned record with an executable spec, test
examples and sources. Versions are immutable; a definition's lifecycle
(status, tier) is tracked beside it. See docs/LEX.md.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

KINDS = ("term", "concept", "relation", "function", "metric", "rule", "fact")
TIERS = ("learned", "verified", "governed")        # bronze, silver, gold
STATUSES = ("draft", "proposed", "active", "rejected", "deprecated")
TIER_RANK = {t: i for i, t in enumerate(TIERS)}

# What ``spec`` holds for each kind (validated by governance.auto_check):
SPEC_FIELDS = {
    "term": {"meaning": "str"},
    "concept": {"attributes": "dict[name -> type]", "key": "list[str] (identity attributes)"},
    "relation": {"from": "concept key", "to": "concept key", "cardinality": "1:1 | 1:n | n:n", "via": "str"},
    "function": {"params": "list[str]", "expr": "Lex expression over the params"},
    "metric": {"over": "concept key or dataset name", "expr": "Lex expression over `rows`",
               "unit": "str", "params": "list[str] (optional extra inputs)"},
    "rule": {"applies_to": "concept key", "expr": "boolean Lex expression over `row` (and params)",
             "params": "list[str] (optional)", "severity": "error | warn", "message": "str"},
    "fact": {"value": "any JSON", "subject": "str"},
}


@dataclass
class Source:
    kind: str          # doc | task | query | journal | human | definition | dataset | discovery
    ref: str           # path, task id, key@version, URL ...
    note: str = ""


@dataclass
class Example:
    """A test: evaluating the definition on ``input`` must give ``expect``.

    ``input`` is the environment: ``{"rows": [...]}`` for a metric,
    ``{"row": {...}}`` for a rule, ``{"s": "INV-01"}`` for a function with
    params ``["s"]``. Floats compare with tolerance 1e-6."""
    name: str
    input: dict
    expect: Any


@dataclass
class Definition:
    key: str                         # "<domain>/<name>", e.g. "gst/itc_eligible"
    kind: str
    title: str
    spec: dict = field(default_factory=dict)
    body: str = ""                   # explanation for people and models (markdown)
    synonyms: list[str] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)   # keys used via use("key", ...)
    tier: str = "learned"
    status: str = "draft"
    version: int = 0                 # assigned by the store
    author: str = ""                 # agent id, or "human:<name>"
    reviewed_by: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    meta: dict = field(default_factory=dict)

    @property
    def domain(self) -> str:
        return self.key.split("/", 1)[0] if "/" in self.key else ""

    @property
    def ref(self) -> str:
        return f"{self.key}@{self.version}"

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Definition":
        d = dict(d)
        d["examples"] = [e if isinstance(e, Example) else Example(**e) for e in d.get("examples") or []]
        d["sources"] = [s if isinstance(s, Source) else Source(**s) for s in d.get("sources") or []]
        allowed = {f for f in Definition.__dataclass_fields__}
        return Definition(**{k: v for k, v in d.items() if k in allowed})


@dataclass
class ExampleResult:
    name: str
    ok: bool
    got: Any = None
    expected: Any = None
    error: Optional[str] = None


@dataclass
class Disagreement:
    """Evidence that two definitions mean different things: they give
    different answers on the same sample inputs."""
    other: str                       # key@version compared against
    total: int                       # samples both could evaluate
    differ: int                      # samples where the answers differ
    examples: list[dict] = field(default_factory=list)  # up to 5 {input, ours, theirs}

    @property
    def rate(self) -> float:
        return self.differ / self.total if self.total else 0.0


@dataclass
class CheckReport:
    key: str
    version: int
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    examples: list[ExampleResult] = field(default_factory=list)
    conflicts: list[Disagreement] = field(default_factory=list)
    checked_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ImpactReport:
    key: str
    old_version: int
    new_version: int
    dependants: list[str] = field(default_factory=list)       # definitions using the key
    tasks: list[str] = field(default_factory=list)            # board tasks that used the old version
    changed_samples: Optional[Disagreement] = None            # old vs new on sample data
    reopened: list[str] = field(default_factory=list)         # tasks sent back for re-verification

    def to_dict(self) -> dict:
        return asdict(self)
