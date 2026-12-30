"""Agent identities: lasting records, woken into short-lived sessions.

An identity is not a process. It can sleep for a month and cost nothing. When
a process starts acting for it, the process *wakes* it: the identity's epoch
goes up by one and the process gets a fresh Ed25519 key that only it holds.
Every later operation checks that epoch, so a crashed or frozen copy that
comes back cannot act: the *one live copy* rule.

Spawning only narrows: a child's capabilities are a subset of its parent's,
its budget is carved out of the parent's unspent budget, its depth is bounded
and its deadline is no later than its parent's.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives import serialization

from .store import Store, dumps

EPS = 1e-9


class IdentityError(Exception):
    """Raised when an identity operation would break a rule."""


@dataclass
class Principal:
    """Who is acting: an identity at one epoch, with its capabilities.

    The board, memory and journal only need this. The message bus builds one
    from a verified envelope; a live process holds a full ``Session``."""

    agent_id: str
    epoch: int
    role: str
    caps: frozenset

    def can(self, cap: str) -> bool:
        return has_cap(self.caps, cap)


@dataclass
class Session(Principal):
    """What a live process holds while acting for an identity.

    The private key never touches the store, and never needs to be shown to a
    model: the harness signs on the agent's behalf.
    """

    _key: Ed25519PrivateKey = field(repr=False, default=None)  # type: ignore[assignment]

    def sign(self, data: bytes) -> bytes:
        return self._key.sign(data)


def has_cap(caps: Iterable[str], cap: str) -> bool:
    """``caps`` may contain exact names or prefixes ending in ``*``
    (``task:*`` covers ``task:gst.reconcile``)."""
    for c in caps:
        if c == cap or c == "*":
            return True
        if c.endswith("*") and cap.startswith(c[:-1]):
            return True
    return False


def caps_within(child: Iterable[str], parent: Iterable[str]) -> bool:
    parent = list(parent)
    for c in child:
        if c == "*" and "*" not in parent:
            return False
        probe = c[:-1] if c.endswith("*") else c
        if c.endswith("*"):
            # a child wildcard must be covered by an equal or wider parent wildcard
            if not any(p == "*" or (p.endswith("*") and probe.startswith(p[:-1])) for p in parent):
                return False
        elif not has_cap(parent, c):
            return False
    return True


def new_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def pub_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def verify_sig(pubkey: bytes, sig: bytes, data: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(pubkey).verify(sig, data)
        return True
    except Exception:
        return False


# Per database file: identity id -> how many committed changes its budget
# columns have had in this process (its creation, a spawn reserving from it,
# a charge, a retire).
# Lets ``Registry.remaining`` answer a per-step budget check from memory.
_ROW_VERSIONS: dict[str, dict[str, int]] = {}
_ROW_LOCK = threading.Lock()


class Registry:
    #: a cached budget answer is re-read at least this often, so a change made
    #: by another process (none of the shipped tools makes one) is seen too
    budget_cache_s = 5.0

    def __init__(self, store: Store, max_depth: int = 8):
        self.store = store
        self.max_depth = max_depth
        key = os.path.abspath(str(getattr(store, "path", "")))
        with _ROW_LOCK:
            self._versions = _ROW_VERSIONS.setdefault(key, {})
        self._budget_cache: dict[str, tuple[int, float, Optional[float]]] = {}

    def _touched(self, *agent_ids: Optional[str], created: Optional[tuple[str, float]] = None) -> None:
        """Mark rows as changed once the current transaction commits.
        ``created=(agent_id, budget)``: that row was just inserted with this
        budget and nothing spent or reserved, so its remaining budget is known."""
        ids = [a for a in agent_ids if a]

        def bump() -> None:
            with _ROW_LOCK:
                for a in ids:
                    self._versions[a] = self._versions.get(a, 0) + 1
                if created is not None:
                    a, budget = created
                    self._budget_cache[a] = (self._versions.get(a, 0), time.monotonic(), float(budget))
        hook = getattr(self.store, "after_commit", None)
        if hook is None:
            bump()
        else:
            hook(bump)

    def remaining(self, agent_id: str) -> Optional[float]:
        """``budget - spent - reserved`` of an identity (None if unknown), read
        from the store once and then from memory until the row changes (any
        creation, spawn, charge or retire made in this process bumps its version)
        or ``budget_cache_s`` passes."""
        now = time.monotonic()
        ver = self._versions.get(agent_id, 0)
        hit = self._budget_cache.get(agent_id)
        if hit is not None and hit[0] == ver and now - hit[1] < self.budget_cache_s:
            return hit[2]
        row = self.get(agent_id)
        if row is None:
            val = None
        else:
            budget = row["budget"]
            val = None if budget is None else \
                float(budget) - float(row["spent"] or 0.0) - float(row["reserved"] or 0.0)
        if len(self._budget_cache) > 100_000:
            self._budget_cache.clear()
        if self._versions.get(agent_id, 0) == ver:     # nothing committed while we read
            self._budget_cache[agent_id] = (ver, now, val)
        return val

    # -- creation -----------------------------------------------------------
    def create_root(self, role: str, caps: Iterable[str], budget: float,
                    deadline: Optional[float] = None, agent_id: Optional[str] = None) -> str:
        agent_id = agent_id or f"{role}-{secrets.token_hex(4)}"
        with self.store.tx() as c:
            c.execute(
                "INSERT INTO identities(agent_id, parent_id, role, caps, budget, depth, deadline, status, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (agent_id, None, role, dumps(sorted(set(caps))), float(budget), 0, deadline,
                 "active", self.store.now()),
            )
            self.store.event(c, "identity_created", agent_id, role=role, parent=None)
            self._touched(agent_id, created=(agent_id, float(budget)))
        return agent_id

    def spawn(self, parent: Session, role: str, caps: Iterable[str], budget: float,
              ttl: Optional[float] = None, agent_id: Optional[str] = None) -> str:
        """Create a child identity. The child is asleep until woken."""
        caps = sorted(set(caps))
        with self.store.tx() as c:
            p = self._current(c, parent)
            if not has_cap(json.loads(p["caps"]), "spawn"):
                raise IdentityError("parent may not spawn")
            if not caps_within(caps, json.loads(p["caps"])):
                raise IdentityError("child capabilities must be within the parent's")
            if p["depth"] + 1 > self.max_depth:
                raise IdentityError("spawn depth limit reached")
            available = p["budget"] - p["spent"] - p["reserved"]
            if budget <= 0 or budget > available + EPS:
                raise IdentityError(f"budget {budget} exceeds parent's available {available:.4f}")
            now = self.store.now()
            deadline = p["deadline"]
            if ttl is not None:
                deadline = now + ttl if deadline is None else min(deadline, now + ttl)
            agent_id = agent_id or f"{role}-{secrets.token_hex(4)}"
            c.execute("UPDATE identities SET reserved = reserved + ? WHERE agent_id=?",
                      (float(budget), p["agent_id"]))
            c.execute(
                "INSERT INTO identities(agent_id, parent_id, role, caps, budget, depth, deadline, status, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (agent_id, p["agent_id"], role, dumps(caps), float(budget), p["depth"] + 1,
                 deadline, "active", now),
            )
            self.store.event(c, "identity_created", agent_id, role=role, parent=p["agent_id"])
            self._touched(agent_id, p["agent_id"], created=(agent_id, float(budget)))
        return agent_id

    # -- waking -------------------------------------------------------------
    def wake(self, agent_id: str) -> Session:
        """Start a new epoch. Every earlier epoch of this identity is now dead."""
        key = Ed25519PrivateKey.generate()
        p = self.wake_with_key(agent_id, pub_bytes(key))
        return Session(p.agent_id, p.epoch, p.role, p.caps, key)

    def wake_with_key(self, agent_id: str, pubkey: bytes) -> Principal:
        """Wake for a process that made its own key pair (the private key
        never leaves that process). Used by the board server."""
        with self.store.tx() as c:
            row = c.execute("SELECT * FROM identities WHERE agent_id=?", (agent_id,)).fetchone()
            if row is None:
                raise IdentityError(f"unknown identity {agent_id}")
            if row["status"] != "active":
                raise IdentityError(f"{agent_id} is {row['status']}")
            if row["deadline"] is not None and self.store.now() > row["deadline"]:
                raise IdentityError(f"{agent_id} is past its deadline")
            epoch = row["epoch"] + 1
            c.execute("UPDATE identities SET epoch=?, pubkey=? WHERE agent_id=?",
                      (epoch, pubkey, agent_id))
            c.execute("INSERT INTO epoch_keys(agent_id, epoch, pubkey, woken_at) VALUES (?,?,?,?)",
                      (agent_id, epoch, pubkey, self.store.now()))
            self.store.event(c, "wake", agent_id, epoch)
        return Principal(agent_id, epoch, row["role"], frozenset(json.loads(row["caps"])))

    # -- checks used by every other module ----------------------------------
    def _current(self, c: sqlite3.Connection, s: Session) -> sqlite3.Row:
        return check_current(self.store, c, s)

    def get(self, agent_id: str) -> Optional[sqlite3.Row]:
        return self.store._conn().execute(
            "SELECT * FROM identities WHERE agent_id=?", (agent_id,)).fetchone()

    def pubkey(self, agent_id: str, epoch: int) -> Optional[bytes]:
        """The public key an identity used at a given epoch (for checking old
        signatures, such as CV entries written by an earlier verifier epoch)."""
        row = self.store._conn().execute(
            "SELECT pubkey FROM epoch_keys WHERE agent_id=? AND epoch=?", (agent_id, epoch)).fetchone()
        return bytes(row[0]) if row else None

    def children(self, agent_id: str) -> list[str]:
        return [r[0] for r in self.store._conn().execute(
            "SELECT agent_id FROM identities WHERE parent_id=?", (agent_id,))]

    # -- budget -------------------------------------------------------------
    def charge(self, c: sqlite3.Connection, agent_id: str, cost: float) -> bool:
        """Add ``cost`` to ``agent_id``'s spend. Returns False if that takes it
        over its budget (the spend is still recorded: it was spent)."""
        row = c.execute("SELECT budget, spent, reserved FROM identities WHERE agent_id=?",
                        (agent_id,)).fetchone()
        c.execute("UPDATE identities SET spent = spent + ? WHERE agent_id=?", (float(cost), agent_id))
        self._touched(agent_id)
        return row["spent"] + cost <= row["budget"] - row["reserved"] + EPS

    # -- retirement ---------------------------------------------------------
    def retire(self, agent_id: str, reason: str = "retired") -> list[str]:
        """Retire an identity and all its descendants, release their leases."""
        with self.store.tx() as c:
            return self._retire(c, agent_id, reason)

    def _retire(self, c: sqlite3.Connection, agent_id: str, reason: str) -> list[str]:
        done: list[str] = []
        stack = [agent_id]
        while stack:
            a = stack.pop()
            row = c.execute("SELECT status FROM identities WHERE agent_id=?", (a,)).fetchone()
            if row is None:
                continue
            if row["status"] == "active":
                c.execute("UPDATE identities SET status='retired' WHERE agent_id=?", (a,))
                self._touched(a)
                c.execute(
                    "UPDATE tasks SET state='open', holder=NULL, holder_epoch=NULL, lease_expires=NULL,"
                    " updated_at=? WHERE holder=? AND state='claimed'",
                    (self.store.now(), a),
                )
                self.store.event(c, "retired", a, reason=reason)
                done.append(a)
            stack.extend(r[0] for r in c.execute(
                "SELECT agent_id FROM identities WHERE parent_id=?", (a,)))
        return done

    def reap_orphans(self) -> list[str]:
        """Retire every identity past its deadline, with all its descendants."""
        now = self.store.now()
        with self.store.tx() as c:
            due = [r[0] for r in c.execute(
                "SELECT agent_id FROM identities WHERE status='active' AND deadline IS NOT NULL"
                " AND deadline < ?", (now,))]
            out: list[str] = []
            for a in due:
                out.extend(self._retire(c, a, "deadline passed"))
            return out


def check_current(store: Store, c: sqlite3.Connection, s: Principal) -> sqlite3.Row:
    """Raise unless ``s`` is the live epoch of an active identity."""
    row = c.execute("SELECT * FROM identities WHERE agent_id=?", (s.agent_id,)).fetchone()
    if row is None:
        raise IdentityError(f"unknown identity {s.agent_id}")
    if row["epoch"] != s.epoch:
        raise StaleEpoch(f"{s.agent_id} epoch {s.epoch} is stale (current {row['epoch']})")
    if row["status"] != "active":
        raise IdentityError(f"{s.agent_id} is {row['status']}")
    return row


class StaleEpoch(IdentityError):
    """An older copy of an identity tried to act after a newer one woke."""
