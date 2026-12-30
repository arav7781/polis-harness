"""Engram data model and the contracts between its parts.

This module is the single source of truth that the storage engine
(``polis.engram.storage``), the engine (``polis.engram.engine``), the indexes
and recall (``polis.engram.index``, ``polis.engram.recall``) and the
consolidation layer (``polis.engram.consolidate``) all build against.
Nothing here does I/O. See docs/ENGRAM.md for the design.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Optional, Protocol, Sequence, runtime_checkable

# -- vocabulary ----------------------------------------------------------------

KINDS = ("working", "episodic", "semantic", "procedural", "social", "digest")
MERGES = (None, "lww", "counter", "set")          # None = compare-and-set register (keyed) or plain append
SCOPE_ORDER = ("agent", "task", "run", "team", "org")   # inner -> outer

#: fields that go into a record's content hash (its id)
HASHED_FIELDS = ("scope", "kind", "key", "content", "parents", "links", "entities", "writer", "epoch",
                 "task_id", "fence", "source", "hlc", "merge", "tombstone", "importance", "confidence",
                 "valid_from", "valid_to", "ttl")


def canonical(obj: Any) -> bytes:
    """Deterministic JSON bytes (sorted keys, no spaces, UTF-8)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()


def content_id(fields: dict) -> str:
    """``m_`` + 32 hex chars of BLAKE2b over the canonical hashed fields."""
    body = {k: fields.get(k) for k in HASHED_FIELDS}
    return "m_" + hashlib.blake2b(canonical(body), digest_size=16).hexdigest()


# -- scopes --------------------------------------------------------------------

def scope_kind(scope: str) -> str:
    """``"task:abc"`` -> ``"task"``; ``"org"`` -> ``"org"``."""
    return scope.split(":", 1)[0]


def validate_scope(scope: str) -> str:
    k = scope_kind(scope)
    if k not in SCOPE_ORDER:
        raise ValueError(f"scope {scope!r} must start with one of {SCOPE_ORDER}")
    if k != "org" and (":" not in scope or not scope.split(":", 1)[1]):
        raise ValueError(f"scope {scope!r} needs a name after the colon")
    return scope


@dataclass(frozen=True)
class ScopeChain:
    """The scopes an agent reads, innermost first, e.g.
    ``agent:a1 > task:t9 > run:gst-2026-10 > team:recon > org``."""

    scopes: tuple[str, ...]

    @classmethod
    def of(cls, agent: Optional[str] = None, task: Optional[str] = None, run: Optional[str] = None,
           team: Optional[str] = None, org: bool = True) -> "ScopeChain":
        out = []
        for k, v in (("agent", agent), ("task", task), ("run", run), ("team", team)):
            if v:
                out.append(f"{k}:{v}")
        if org:
            out.append("org")
        return cls(tuple(out))

    def __iter__(self) -> Iterator[str]:
        return iter(self.scopes)

    def distance(self, scope: str) -> int:
        """0 for the innermost scope, growing outward; len(chain) if absent."""
        try:
            return self.scopes.index(scope)
        except ValueError:
            return len(self.scopes)


# -- hybrid logical clock ------------------------------------------------------

class HLC:
    """Hybrid logical clock. Timestamps are strings that sort correctly:
    ``"%015d.%06d.%s" % (physical_ms, counter, node)``."""

    def __init__(self, node: str = "n0", now=lambda: time.time()):
        self.node = node
        self._now = now
        self._l = 0
        self._c = 0
        self._lock = threading.Lock()

    @staticmethod
    def parse(ts: str) -> tuple[int, int, str]:
        p, c, n = ts.split(".", 2)
        return int(p), int(c), n

    @staticmethod
    def fmt(p: int, c: int, node: str) -> str:
        return "%015d.%06d.%s" % (p, c, node)

    #: the counter is formatted with 6 digits; past this it carries into the
    #: millisecond part, so the strings keep sorting in clock order
    MAX_COUNTER = 999_999

    def tick(self) -> str:
        with self._lock:
            pt = int(self._now() * 1000)
            if pt > self._l:
                self._l, self._c = pt, 0
            else:
                self._c += 1
                if self._c > self.MAX_COUNTER:
                    self._l, self._c = self._l + 1, 0
            return self.fmt(self._l, self._c, self.node)

    def observe(self, ts: str) -> str:
        """Merge a remote timestamp and return a new local one after it."""
        rp, rc, _ = self.parse(ts)
        with self._lock:
            pt = int(self._now() * 1000)
            l2 = max(self._l, rp, pt)
            if l2 == self._l == rp:
                c2 = max(self._c, rc) + 1
            elif l2 == self._l:
                c2 = self._c + 1
            elif l2 == rp:
                c2 = rc + 1
            else:
                c2 = 0
            if c2 > self.MAX_COUNTER:
                l2, c2 = l2 + 1, 0
            self._l, self._c = l2, c2
            return self.fmt(l2, c2, self.node)

    @staticmethod
    def millis(ts: str) -> int:
        return int(ts.split(".", 1)[0])


# -- records -------------------------------------------------------------------

@dataclass(frozen=True)
class Link:
    rel: str        # "about", "supports", "contradicts", "follows", "mentions", ...
    target: str     # record id, or "entity:<name>"


@dataclass(frozen=True)
class Record:
    """One immutable memory. ``id`` is the content hash of HASHED_FIELDS."""

    id: str
    scope: str
    kind: str
    content: Any                         # JSON value: text or an object
    writer: str                          # agent id ("human:<name>" for people)
    hlc: str
    key: Optional[str] = None            # keyed records form a versioned chain per (scope, key)
    parents: tuple[str, ...] = ()        # derived from these record ids (provenance DAG)
    links: tuple[Link, ...] = ()
    entities: tuple[str, ...] = ()       # normalised names: "supplier:27AAB...", "invoice:INV-9"
    epoch: int = 0
    task_id: Optional[str] = None
    fence: Optional[int] = None
    source: Any = None                   # where the claim came from (doc, tool, url, task)
    merge: Optional[str] = None          # None | lww | counter | set  (keyed only)
    tombstone: bool = False
    importance: float = 0.5              # 0..1, the writer's view
    confidence: float = 1.0              # 0..1 at write time; trust evolves in the engine, not here
    valid_from: Optional[float] = None   # world time the claim holds from (unix s)
    valid_to: Optional[float] = None
    ttl: Optional[float] = None          # seconds; working memory expires
    # -- set by the engine, outside the hash --
    seq: int = 0                         # per-shard commit sequence
    shard: int = 0
    version: int = 0                     # position in the key's chain (1..n); 0 for unkeyed
    replaces: Optional[str] = None       # previous head id of the key
    sig: Optional[str] = None            # hex Ed25519 signature of id by the writer's session key
    committed_at: float = 0.0            # engine wall clock (unix s)

    # ---- helpers ----
    def hashed(self) -> dict:
        d = self.to_dict()
        return {k: d.get(k) for k in HASHED_FIELDS}

    def to_dict(self) -> dict:
        return {
            "id": self.id, "scope": self.scope, "kind": self.kind, "content": self.content,
            "writer": self.writer, "hlc": self.hlc, "key": self.key, "parents": list(self.parents),
            "links": [[l.rel, l.target] for l in self.links], "entities": list(self.entities),
            "epoch": self.epoch, "task_id": self.task_id, "fence": self.fence, "source": self.source,
            "merge": self.merge, "tombstone": self.tombstone, "importance": self.importance,
            "confidence": self.confidence, "valid_from": self.valid_from, "valid_to": self.valid_to,
            "ttl": self.ttl, "seq": self.seq, "shard": self.shard, "version": self.version,
            "replaces": self.replaces, "sig": self.sig, "committed_at": self.committed_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Record":
        return cls(
            id=d["id"], scope=d["scope"], kind=d["kind"], content=d.get("content"), writer=d["writer"],
            hlc=d["hlc"], key=d.get("key"), parents=tuple(d.get("parents") or ()),
            links=tuple(Link(r, t) for r, t in (d.get("links") or ())),
            entities=tuple(d.get("entities") or ()), epoch=d.get("epoch", 0), task_id=d.get("task_id"),
            fence=d.get("fence"), source=d.get("source"), merge=d.get("merge"),
            tombstone=bool(d.get("tombstone", False)), importance=d.get("importance", 0.5),
            confidence=d.get("confidence", 1.0), valid_from=d.get("valid_from"), valid_to=d.get("valid_to"),
            ttl=d.get("ttl"), seq=d.get("seq", 0), shard=d.get("shard", 0), version=d.get("version", 0),
            replaces=d.get("replaces"), sig=d.get("sig"), committed_at=d.get("committed_at", 0.0),
        )

    @classmethod
    def build(cls, **fields: Any) -> "Record":
        """Make a record and compute its id from the hashed fields."""
        fields.setdefault("parents", ())
        fields.setdefault("links", ())
        fields.setdefault("entities", ())
        tmp = cls(id="", **fields)
        return replace(tmp, id=content_id(tmp.hashed()))

    def text(self) -> str:
        """Searchable text: string content, or the values of an object, plus the key."""
        parts = [self.key or ""]
        c = self.content
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, dict):
            for k, v in c.items():
                parts.append(f"{k} {v if isinstance(v, str) else json.dumps(v, default=str)}")
        elif c is not None:
            parts.append(json.dumps(c, default=str))
        return " ".join(p for p in parts if p)

    def tokens(self) -> int:
        """Rough token cost of putting this record in a prompt (4 chars ~ 1 token)."""
        return max(1, (len(self.text()) + 40) // 4)


# -- errors --------------------------------------------------------------------

class EngramError(Exception):
    pass


class Conflict(EngramError):
    """CAS lost: someone else moved the key's head. ``current`` is the head now."""

    def __init__(self, scope: str, key: str, expected: int, current: Optional[Record]):
        super().__init__(f"{scope}/{key}: expected version {expected}, found "
                         f"{current.version if current else 0}")
        self.scope, self.key, self.expected, self.current = scope, key, expected, current


class Fenced(EngramError):
    """A write carried a fence lower than one already accepted for its task."""


class Denied(EngramError):
    """The access policy refused the read or write."""


# -- who is acting -------------------------------------------------------------

@dataclass(frozen=True)
class Actor:
    """The caller of an engine operation. ``caps`` use polis.identity cap
    syntax (prefix ``*`` wildcards). ``sign`` signs bytes with the live
    session key, or is None for unsigned writers (tests, humans via API)."""

    agent_id: str
    epoch: int = 0
    caps: frozenset = frozenset({"mem:*"})
    sign: Any = None                   # Callable[[bytes], bytes] | None
    team: Optional[str] = None
    run: Optional[str] = None
    task: Optional[str] = None

    def chain(self) -> ScopeChain:
        return ScopeChain.of(agent=self.agent_id, task=self.task, run=self.run, team=self.team)


# -- contracts between parts ---------------------------------------------------

@runtime_checkable
class LogStore(Protocol):
    """Durable, sharded, append-only record log (polis.engram.storage).

    Records cross this boundary as plain dicts (``Record.to_dict()``). The
    store assigns ``seq`` (per shard, starting at 1, gap-free) and
    ``committed_at``, and returns the stored dicts. ``append`` is durable
    according to the store's durability mode when it returns, and is
    atomic per call: after a crash either all of a call's records are
    present or none are."""

    shards: int

    def append(self, shard: int, records: Sequence[dict]) -> list[dict]: ...
    def get(self, shard: int, record_id: str) -> Optional[dict]: ...
    def scan(self, shard: int, since_seq: int = 0) -> Iterator[dict]: ...   # seq order, > since_seq
    def by_key(self, shard: int, scope: str, key: str) -> list[dict]: ...    # chain, seq order
    def last_seq(self, shard: int) -> int: ...
    def compact(self, shard: int, drop=None) -> dict: ...    # drop(rec_dict)->bool; returns stats
    def flush(self) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class Embedder(Protocol):
    dim: int
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class Query:
    text: str = ""
    scopes: Optional[Sequence[str]] = None     # None = every scope the reader may see
    kinds: Optional[Sequence[str]] = None
    entities: Sequence[str] = ()
    key_prefix: Optional[str] = None
    as_of_hlc: Optional[str] = None            # only records with hlc <= this
    since_hlc: Optional[str] = None
    k: int = 10
    include_superseded: bool = False           # older versions of keyed records
    #: scopes innermost first for the scope-proximity prior (default: ``scopes``, read as a chain);
    #: an empty chain gives every record the same scope prior (for a filter that is not a chain,
    #: e.g. every scope a reader may read, where list order means nothing)
    chain: Optional[Sequence[str]] = None


@dataclass
class Hit:
    record: Record
    score: float
    why: dict = field(default_factory=dict)    # signal -> contribution, for explanations


@runtime_checkable
class Index(Protocol):
    """Rebuildable secondary indexes over records (polis.engram.index)."""

    def add(self, rec: Record) -> None: ...
    def supersede(self, old_id: str, new: Record) -> None: ...  # a keyed head moved
    def remove(self, record_id: str) -> None: ...                # tombstoned or expired
    def search(self, q: Query, trust: Optional[dict] = None) -> list[Hit]: ...
    def neighbours(self, record_id: str, depth: int = 1) -> list[str]: ...   # link/entity graph
    def __len__(self) -> int: ...


@dataclass
class Packed:
    """What recall returns: hits chosen under a token budget, and the
    context block an agent can paste into its prompt."""

    hits: list[Hit]
    context: str
    tokens: int
    budget: int
    dropped: int = 0                           # candidates that did not fit
    digests: list[Record] = field(default_factory=list)


@runtime_checkable
class EngramLike(Protocol):
    """The engine surface the consolidation, capsule and interest layers use.
    ``polis.engram.engine.Engram`` implements it."""

    hlc: HLC

    def remember(self, actor: Actor, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                 expected: Optional[int] = None, merge: Optional[str] = None,
                 parents: Iterable[str] = (), links: Iterable[Link] = (), entities: Iterable[str] = (),
                 importance: float = 0.5, confidence: float = 1.0, source: Any = None,
                 task_id: Optional[str] = None, fence: Optional[int] = None, ttl: Optional[float] = None,
                 valid_from: Optional[float] = None, valid_to: Optional[float] = None) -> Record: ...
    def get(self, record_id: str) -> Optional[Record]: ...
    def head(self, scope: str, key: str, as_of_hlc: Optional[str] = None) -> Optional[Record]: ...
    def history(self, scope: str, key: str) -> list[Record]: ...
    def scan(self, scope_prefix: str = "", kinds: Optional[Sequence[str]] = None,
             since_hlc: Optional[str] = None, as_of_hlc: Optional[str] = None,
             include_superseded: bool = False) -> Iterator[Record]: ...
    def forget(self, actor: Actor, record_id: str, reason: str = "") -> Record: ...
    def search(self, actor: Actor, q: Query) -> list[Hit]: ...
    def trust(self, record_id: str) -> float: ...
    def record_outcome(self, record_ids: Iterable[str], passed: bool, task_id: Optional[str] = None) -> None: ...
