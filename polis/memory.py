"""Shared memory: versioned facts, each with its source.

Nothing is ever overwritten. A write names the version it expects to replace
(compare-and-set); if someone else wrote first, the writer gets a ``Conflict``
carrying the current fact and must re-read and decide. Writes made for a task
are fenced with that task's lease, so a zombie cannot write stale facts.

Because facts live in the store, they survive every crash and restart and can
carry business state from one month's run to the next.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional

from .board import Board, Lease, Rejected
from .identity import IdentityError, Session, check_current
from .store import Store, dumps


@dataclass(frozen=True)
class Fact:
    key: str
    version: int
    value: Any
    writer: str
    epoch: int
    task_id: Optional[str]
    source: Any
    replaces: int
    written_at: float


class Conflict(Exception):
    """Someone wrote first. ``current`` is the fact as it now stands."""

    def __init__(self, key: str, expected: int, current: Optional[Fact]):
        super().__init__(f"{key}: expected version {expected}, found {current.version if current else 0}")
        self.current = current


def _fact(row) -> Fact:
    return Fact(row["key"], row["version"], json.loads(row["value"]), row["writer"], row["epoch"],
                row["task_id"], json.loads(row["source"]), row["replaces"], row["written_at"])


class Memory:
    def __init__(self, store: Store, board: Board, cas: bool = True):
        self.store = store
        self.board = board
        self.cas = cas  # False = last-write-wins, only for the comparison baseline

    def get(self, key: str, version: Optional[int] = None) -> Optional[Fact]:
        conn = self.store._conn()
        if version is None:
            row = conn.execute("SELECT * FROM memory WHERE key=? ORDER BY version DESC LIMIT 1",
                               (key,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM memory WHERE key=? AND version=?", (key, version)).fetchone()
        return _fact(row) if row else None

    def history(self, key: str) -> list[Fact]:
        return [_fact(r) for r in self.store._conn().execute(
            "SELECT * FROM memory WHERE key=? ORDER BY version", (key,))]

    def keys(self, prefix: str = "") -> list[str]:
        return [r[0] for r in self.store._conn().execute(
            "SELECT DISTINCT key FROM memory WHERE key LIKE ? ORDER BY key", (prefix.replace("%", r"\%") + "%",))]

    def latest(self, prefix: str) -> dict[str, Fact]:
        """The latest version of every key under ``prefix``."""
        rows = self.store._conn().execute(
            "SELECT m.* FROM memory m JOIN (SELECT key, MAX(version) v FROM memory WHERE key LIKE ? GROUP BY key) x"
            " ON m.key=x.key AND m.version=x.v ORDER BY m.key", (prefix + "%",)).fetchall()
        return {r["key"]: _fact(r) for r in rows}

    def put(self, s: Session, lease: Optional[Lease], key: str, value: Any,
            expected_version: int, source: Any) -> Fact:
        """Write a new version of ``key``.

        ``lease`` is the task this write is for; ``None`` is allowed only for
        sessions holding ``memory:seed`` (loading source documents).
        ``source`` must say where the value came from."""
        if not source:
            raise ValueError("every fact must name its source")
        try:
            with self.store.tx() as c:
                if lease is None:
                    try:
                        check_current(self.store, c, s)
                    except IdentityError as e:
                        raise Rejected("identity", str(e)) from None
                    if not s.can("memory:seed"):
                        raise Rejected("no_lease", "writes need a task lease or memory:seed")
                elif self.board.fencing:
                    self.board._check_lease(c, s, lease, self.store.now(), op="memory")
                row = c.execute("SELECT * FROM memory WHERE key=? ORDER BY version DESC LIMIT 1",
                                (key,)).fetchone()
                current = row["version"] if row else 0
                if self.cas and current != expected_version:
                    self.store.event(c, "memory_conflict", s.agent_id, s.epoch,
                                     lease.task_id if lease else None, lease.fence if lease else None,
                                     key=key, expected=expected_version, found=current)
                    conflict = Conflict(key, expected_version, _fact(row) if row else None)
                else:
                    conflict = None
                    version = current + 1
                    now = self.store.now()
                    c.execute(
                        "INSERT INTO memory(key, version, value, writer, epoch, task_id, fence, source, replaces,"
                        " written_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (key, version, dumps(value), s.agent_id, s.epoch, lease.task_id if lease else None,
                         lease.fence if lease else None, dumps(source), current, now),
                    )
            if conflict is not None:
                raise conflict
            return self.get(key, version)  # type: ignore[return-value]
        except Rejected as e:
            self.board.record_rejection(e)
            raise

    def update(self, s: Session, lease: Optional[Lease], key: str, fn, source: Any,
               default: Any = None, retries: int = 20) -> Fact:
        """Read-modify-write with retry on conflict: ``fn(old_value) -> new``."""
        for _ in range(retries):
            cur = self.get(key)
            try:
                return self.put(s, lease, key, fn(cur.value if cur else default),
                                cur.version if cur else 0, source)
            except Conflict:
                continue
        raise RuntimeError(f"gave up on {key} after {retries} conflicts")
