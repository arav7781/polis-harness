"""Capsules: crash handoff of an agent's working context.

Agents die (docs/ENGRAM.md, first principle 3). A *capsule* is a signed,
content-hashed snapshot of everything an agent working on a task had in
view: the digests of every scope in its chain, its open items, the records
it pinned (read and relied on), the hits of its last recall and the latest
working and episodic records of its task, packed under a token budget.

The capsule is stored as a ``working`` record in ``task:<id>`` under key
``"capsule"`` (compare-and-set, so a later capsule replaces an earlier one
in a versioned chain and two writers cannot silently overwrite each other).
A successor calls :func:`load_capsule`, checks it with
:func:`verify_capsule` against the predecessor's session public key, and
pastes :func:`restore_context` into its prompt. ``restore_context`` is a
pure function of the capsule, so the successor sees *byte for byte* the
context its predecessor saw.

Open items are records tagged with entity ``engram:open``; one is closed by
a record that links to it with rel ``"closes"`` (see :func:`open_item` and
:func:`close_item`).

:class:`Pins` is the small helper an agent uses to remember which memories
it relied on, so the verifier's verdict on the task can move their trust
(``engine.record_outcome(pins.ids(), passed)``).
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Iterable, Optional, Sequence

from ..identity import verify_sig
from .consolidate import CLOSED, DIGEST_KEY, OPEN, estimate_tokens, render_value
from .model import Actor, Conflict, EngramLike, Hit, Link, Query, Record, canonical

CAPSULE_KEY = "capsule"
CAPSULE_VERSION = 1


def _entry(rec: Record, chars: int = 400) -> dict:
    """A compact, prompt-ready copy of a record."""
    return {"id": rec.id, "scope": rec.scope, "kind": rec.kind, "key": rec.key, "writer": rec.writer,
            "hlc": rec.hlc, "text": render_value(rec.content, chars)}


def _entry_tokens(e: dict) -> int:
    return estimate_tokens(f"- [{e['kind']} {e['id'][2:8]}] {e.get('key') or ''} {e['text']}")


@dataclass(frozen=True)
class Capsule:
    """A snapshot of an agent's working set for one task. ``hash`` covers
    every field but ``hash``, ``sig`` and ``signer``."""

    agent_id: str
    task_id: str
    epoch: int
    scopes: tuple[str, ...]
    digests: tuple = ()          # ({"scope", "id", "version", "text"}, ...) innermost first
    open_items: tuple = ()       # entries (see _entry)
    pins: tuple[str, ...] = ()   # ids the agent relied on, in pin order
    pinned: tuple = ()           # entries of the pinned records that fit the budget
    recall: tuple = ()           # entries of the recall hits that fit
    records: tuple = ()          # latest working/episodic entries of the task, oldest first
    recall_query: Optional[str] = None
    created_hlc: str = ""
    budget_tokens: int = 0
    tokens: int = 0
    format: int = CAPSULE_VERSION
    hash: str = ""
    sig: Optional[str] = None    # hex Ed25519 signature over hash
    signer: Optional[str] = None # who signed (agent id)

    def body(self) -> dict:
        d = asdict(self)
        for k in ("hash", "sig", "signer"):
            d.pop(k)
        return d

    def compute_hash(self) -> str:
        return "c_" + hashlib.blake2b(canonical(self.body()), digest_size=16).hexdigest()

    def intact(self) -> bool:
        """True if the content still matches its hash."""
        return bool(self.hash) and self.hash == self.compute_hash()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Capsule":
        tup = lambda xs: tuple(dict(x) if isinstance(x, dict) else x for x in (xs or ()))
        return cls(agent_id=d["agent_id"], task_id=d["task_id"], epoch=int(d.get("epoch", 0)),
                   scopes=tuple(d.get("scopes") or ()), digests=tup(d.get("digests")),
                   open_items=tup(d.get("open_items")), pins=tuple(d.get("pins") or ()),
                   pinned=tup(d.get("pinned")), recall=tup(d.get("recall")), records=tup(d.get("records")),
                   recall_query=d.get("recall_query"), created_hlc=d.get("created_hlc", ""),
                   budget_tokens=int(d.get("budget_tokens", 0)), tokens=int(d.get("tokens", 0)),
                   format=int(d.get("format", CAPSULE_VERSION)), hash=d.get("hash", ""), sig=d.get("sig"),
                   signer=d.get("signer"))


# -- open items -----------------------------------------------------------------------

def open_item(engine: EngramLike, actor: Actor, scope: str, text: str, **kw: Any) -> Record:
    """Record an open question / todo / blocker in ``scope``."""
    ents = tuple(kw.pop("entities", ())) + (OPEN,)
    return engine.remember(actor, scope, kw.pop("kind", "episodic"), text, entities=ents, **kw)


def close_item(engine: EngramLike, actor: Actor, scope: str, item_id: str, note: str = "closed", **kw: Any) -> Record:
    """Close an open item: a record tagged ``engram:closed`` linking rel ``closes`` to it."""
    return engine.remember(actor, scope, kw.pop("kind", "episodic"), note, entities=(CLOSED,),
                           links=(Link("closes", item_id),), parents=(item_id,), **kw)


def open_items(engine: EngramLike, scopes: Iterable[str]) -> list[Record]:
    """Open items of exactly these scopes, oldest first."""
    found: list[Record] = []
    closed: set[str] = set()
    for s in scopes:
        for r in engine.scan(s):
            if r.scope != s or r.tombstone:
                continue
            closed.update(l.target for l in r.links if l.rel == "closes")
            if OPEN in r.entities and CLOSED not in r.entities:
                found.append(r)
    return sorted((r for r in found if r.id not in closed), key=lambda r: r.hlc)


# -- pins -------------------------------------------------------------------------------

class Pins:
    """The memories an agent relied on. Thread-safe and order-preserving.

    >>> pins = Pins(engine)
    >>> rec = pins.read(some_id)        # get and pin
    >>> pins.pin_hits(hits)             # pin recall hits that went into the prompt
    >>> pins.report(passed=True)        # feeds engine.record_outcome(pins.ids(), True)
    """

    def __init__(self, engine: Optional[EngramLike] = None):
        self.engine = engine
        self._ids: dict[str, None] = {}
        self._lock = threading.Lock()

    def pin(self, rec_or_id: Any) -> str:
        rid = rec_or_id if isinstance(rec_or_id, str) else rec_or_id.id
        with self._lock:
            self._ids.setdefault(rid, None)
        return rid

    def pin_hits(self, hits: Iterable[Any]) -> None:
        for h in hits:
            self.pin(h.record if isinstance(h, Hit) else h)

    def read(self, record_id: str) -> Optional[Record]:
        rec = self.engine.get(record_id) if self.engine is not None else None
        if rec is not None:
            self.pin(rec)
        return rec

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._ids)

    def report(self, passed: bool, task_id: Optional[str] = None) -> None:
        """Tell the engine how the task that relied on these memories went."""
        if self.engine is not None and self._ids:
            self.engine.record_outcome(self.ids(), passed, task_id)

    def clear(self) -> None:
        with self._lock:
            self._ids.clear()

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, rid: str) -> bool:
        return rid in self._ids


# -- making, signing and storing capsules --------------------------------------------------

def make_capsule(engine: EngramLike, actor: Actor, task_id: str, scopes: Sequence[str],
                 recall_query: Optional[str] = None, budget_tokens: int = 2000,
                 pins: Optional[Iterable[str]] = None, max_records: int = 200,
                 digest_lookup: Optional[Callable[[str], Optional[Record]]] = None) -> Capsule:
    """Snapshot ``actor``'s context for ``task_id``.

    ``scopes`` is the agent's chain, innermost first (``actor.chain()``
    gives one); ``task:<task_id>`` is added if missing. Budget priority:
    digests (up to half the budget, innermost first), open items, pinned
    records, recall hits, then the latest task records (newest first, shown
    oldest first). ``pins`` is a list of ids or a :class:`Pins`; every pinned
    id is kept even when its text does not fit."""
    task_scope = f"task:{task_id}"
    chain = list(dict.fromkeys(list(scopes) + ([task_scope] if task_scope not in scopes else [])))
    lookup = digest_lookup or (lambda s: engine.head(s, DIGEST_KEY))
    used = 0

    def fits(cost: int, limit: int) -> bool:
        return used + cost <= limit

    digests = []
    for s in chain:
        d = lookup(s)
        if d is None or not isinstance(d.content, dict) or not d.content.get("text"):
            continue
        cost = estimate_tokens(d.content["text"])
        if fits(cost, budget_tokens // 2):
            digests.append({"scope": s, "id": d.id, "version": d.version, "text": d.content["text"]})
            used += cost

    def take(recs: Iterable[Record], seen: set[str]) -> list[dict]:
        nonlocal used
        out = []
        for r in recs:
            if r.id in seen:
                continue
            e = _entry(r)
            cost = _entry_tokens(e)
            if not fits(cost, budget_tokens):
                continue
            seen.add(r.id)
            out.append(e)
            used += cost
        return out

    seen: set[str] = set()
    inner = [s for s in chain if s.split(":", 1)[0] in ("agent", "task")]
    opens = take(open_items(engine, inner), seen)

    pin_ids = list(pins.ids() if isinstance(pins, Pins) else (pins or ()))
    pinned = take((r for r in (engine.get(i) for i in pin_ids) if r is not None), seen)

    recall: list[dict] = []
    if recall_query:
        hits = engine.search(actor, Query(text=recall_query, scopes=chain, k=20))
        recall = take((h.record for h in hits), seen)

    task_recs = [r for r in engine.scan(task_scope, kinds=["working", "episodic"])
                 if r.scope == task_scope and r.key != CAPSULE_KEY and not r.tombstone]
    task_recs.sort(key=lambda r: r.hlc, reverse=True)
    records = take(task_recs[:max_records], seen)
    records.sort(key=lambda e: e["hlc"])

    cap = Capsule(agent_id=actor.agent_id, task_id=task_id, epoch=actor.epoch, scopes=tuple(chain),
                  digests=tuple(digests), open_items=tuple(opens), pins=tuple(pin_ids), pinned=tuple(pinned),
                  recall=tuple(recall), records=tuple(records), recall_query=recall_query,
                  created_hlc=engine.hlc.tick(), budget_tokens=budget_tokens, tokens=used)
    return replace(cap, hash=cap.compute_hash())


def sign(capsule: Capsule, sign_fn: Callable[[bytes], bytes], signer: Optional[str] = None) -> Capsule:
    """Return the capsule signed over its hash (``sign_fn`` is e.g. ``Session.sign``)."""
    h = capsule.hash or capsule.compute_hash()
    return replace(capsule, hash=h, sig=sign_fn(h.encode()).hex(), signer=signer or capsule.agent_id)


def verify_capsule(capsule: Capsule, pubkey: bytes) -> bool:
    """True if the content matches its hash and the hash carries a valid
    Ed25519 signature by ``pubkey`` (raw 32 bytes)."""
    if not capsule.intact() or not capsule.sig:
        return False
    try:
        sig = bytes.fromhex(capsule.sig)
    except ValueError:
        return False
    return verify_sig(pubkey, sig, capsule.hash.encode())


def save_capsule(engine: EngramLike, actor: Actor, capsule: Capsule, fence: Optional[int] = None) -> Record:
    """Store the capsule as the head of ``task:<id>``/``capsule`` (CAS; one
    retry if another writer moved the head in between). ``fence`` is passed
    through so a zombie's capsule is refused like any other zombie write."""
    scope = f"task:{capsule.task_id}"
    for attempt in range(2):
        cur = engine.head(scope, CAPSULE_KEY)
        try:
            return engine.remember(actor, scope, "working", capsule.to_dict(), key=CAPSULE_KEY,
                                   expected=cur.version if cur else 0, merge=None,
                                   parents=[d["id"] for d in capsule.digests] + list(capsule.pins),
                                   task_id=capsule.task_id, fence=fence, importance=0.9,
                                   source={"capsule": capsule.hash})
        except Conflict:
            if attempt:
                raise
    raise AssertionError("unreachable")


def load_capsule(engine: EngramLike, task_id: str) -> Optional[Capsule]:
    """The latest capsule saved for a task, or None. Check it with
    :meth:`Capsule.intact` / :func:`verify_capsule` before trusting it."""
    rec = engine.head(f"task:{task_id}", CAPSULE_KEY)
    if rec is None or not isinstance(rec.content, dict):
        return None
    return Capsule.from_dict(rec.content)


def restore_context(capsule: Capsule) -> str:
    """The prompt block a successor pastes to continue with the same context.
    Deterministic: the same capsule always gives the same text."""
    out = [f"## Engram capsule for task {capsule.task_id}",
           f"(left by {capsule.agent_id}, epoch {capsule.epoch}, at {capsule.created_hlc}; "
           f"capsule {capsule.hash[:14]})"]
    if capsule.digests:
        out.append("\n### What the collective knows (outermost first)")
        for d in reversed(capsule.digests):
            out.append(f"[{d['scope']} digest v{d['version']}]\n{d['text']}")

    def section(title: str, entries: Sequence[dict]) -> None:
        if entries:
            out.append(f"\n### {title}")
            for e in entries:
                key = f"{e['key']}: " if e.get("key") else ""
                out.append(f"- [{e['kind']} {e['id'][2:8]} by {e['writer']}] {key}{e['text']}")

    section("Open items (still unresolved)", capsule.open_items)
    section("Memories you relied on (pinned)", capsule.pinned)
    if capsule.recall_query:
        section(f"Recall for: {capsule.recall_query}", capsule.recall)
    section("Recent task memory (oldest first)", capsule.records)
    missing = [p for p in capsule.pins if p not in {e["id"] for e in capsule.pinned}]
    if missing:
        out.append(f"\n(also pinned, not shown for budget: {', '.join(m[2:8] for m in missing)})")
    return "\n".join(out)
