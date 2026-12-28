"""The task board: claims that expire, fencing numbers, idempotent commits.

A worker claims a task and gets a lease ``(task_id, fence)``. The fence is a
number that rises by one on every claim of that task. The worker keeps the
lease alive with heartbeats. If it goes silent the lease expires and the next
claim of the task gets a larger fence. When the silent worker comes back and
submits, its fence is old and the board rejects the commit: the classic
fencing-token fix from distributed systems, applied to agent work.

``fencing=False`` turns the board into a plain lock with last-write-wins, the
way lock files behave. It exists only so the benchmark and demo can measure
what fencing prevents.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Optional

from .identity import IdentityError, Registry, Session, StaleEpoch, check_current
from .store import Store, dumps


class BoardError(Exception):
    pass


class Rejected(BoardError):
    """A claim, heartbeat or commit that the rules refuse."""

    def __init__(self, reason: str, detail: str = "", event: Optional[dict] = None):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.event = event  # recorded after the refused transaction rolls back


@dataclass(frozen=True)
class Lease:
    task_id: str
    fence: int
    agent_id: str
    epoch: int
    expires: float
    task_type: str = ""
    payload: Any = None


# A gate decides whether an agent may take a task (used by the CV router for
# probation). It gets the open transaction, the agent id, the task row and how
# many tasks the agent already holds.
Gate = Callable[[sqlite3.Connection, str, sqlite3.Row, int], bool]


def result_hash(result: Any) -> str:
    return hashlib.sha256(dumps(result).encode()).hexdigest()


class Board:
    def __init__(self, store: Store, registry: Registry, lease_ttl: float = 5.0,
                 max_in_flight: Optional[int] = None, fencing: bool = True,
                 gate: Optional[Gate] = None):
        self.store = store
        self.registry = registry
        self.lease_ttl = lease_ttl
        self.max_in_flight = max_in_flight
        self.fencing = fencing
        self.gate = gate

    # -- posting ------------------------------------------------------------
    def post(self, task_type: str, payload: Any, task_id: Optional[str] = None,
             parent_task: Optional[str] = None, probation_ok: bool = True) -> str:
        """Post a task. Posting the same ``task_id`` twice is a no-op."""
        task_id = task_id or f"t-{secrets.token_hex(6)}"
        now = self.store.now()
        with self.store.tx() as c:
            c.execute(
                "INSERT OR IGNORE INTO tasks(task_id, type, payload, parent_task, state, probation_ok,"
                " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (task_id, task_type, dumps(payload), parent_task, "open", int(probation_ok), now, now),
            )
        return task_id

    def assign(self, task_id: str, agent_id: str, ttl: Optional[float] = None) -> bool:
        """Reserve an open task for one agent (the CV router uses this).
        The reservation lapses after ``ttl`` so a dead agent cannot block it."""
        ttl = self.lease_ttl if ttl is None else ttl
        with self.store.tx() as c:
            cur = c.execute(
                "UPDATE tasks SET assigned_to=?, assign_expires=?, updated_at=? WHERE task_id=? AND state='open'",
                (agent_id, self.store.now() + ttl, self.store.now(), task_id),
            )
            return cur.rowcount == 1

    # -- claiming -----------------------------------------------------------
    def claim(self, s: Session, types: Optional[Iterable[str]] = None) -> Optional[Lease]:
        """Claim one task. Returns None when there is nothing this agent may take."""
        now = self.store.now()
        types = list(types) if types is not None else None
        with self.store.tx() as c:
            ident = self._live(c, s)
            if ident["budget"] - ident["spent"] - ident["reserved"] <= 0:
                raise Rejected("over_budget", f"{s.agent_id} has no budget left")
            if self.max_in_flight is not None:
                n = c.execute(
                    "SELECT COUNT(*) FROM tasks WHERE (state='claimed' AND lease_expires>=?) OR state='submitted'",
                    (now,)).fetchone()[0]
                if n >= self.max_in_flight:
                    self.store.event(c, "backpressure", s.agent_id, s.epoch, in_flight=n)
                    return None
            held = c.execute(
                "SELECT COUNT(*) FROM tasks WHERE holder=? AND state='claimed' AND lease_expires>=?",
                (s.agent_id, now)).fetchone()[0]
            q = ("SELECT * FROM tasks WHERE (state='open' OR (state='claimed' AND lease_expires<?))"
                 " AND (assigned_to IS NULL OR assigned_to=? OR assign_expires<?)")
            args: list[Any] = [now, s.agent_id, now]
            if types is not None:
                if not types:
                    return None
                q += " AND type IN (%s)" % ",".join("?" * len(types))
                args += types
            q += " ORDER BY (assigned_to IS ?) DESC, created_at, task_id LIMIT 64"
            args.append(s.agent_id)
            for row in c.execute(q, args).fetchall():
                if not s.can(f"task:{row['type']}"):
                    continue
                if self.gate is not None and not self.gate(c, s.agent_id, row, held):
                    continue
                return self._take(c, s, row, now)
            return None

    def _take(self, c: sqlite3.Connection, s: Session, row: sqlite3.Row, now: float) -> Lease:
        fence = row["fence"] + 1
        expires = now + self.lease_ttl
        if row["state"] == "claimed":  # its lease ran out: take it over
            self.store.event(c, "reclaimed", row["holder"], row["holder_epoch"], row["task_id"],
                             row["fence"], by=s.agent_id)
        c.execute(
            "UPDATE tasks SET state='claimed', fence=?, holder=?, holder_epoch=?, lease_expires=?,"
            " attempts=attempts+1, assigned_to=NULL, assign_expires=NULL, updated_at=? WHERE task_id=?",
            (fence, s.agent_id, s.epoch, expires, now, row["task_id"]),
        )
        self.store.event(c, "claim", s.agent_id, s.epoch, row["task_id"], fence)
        return Lease(row["task_id"], fence, s.agent_id, s.epoch, expires, row["type"],
                     json.loads(row["payload"]))

    # -- heartbeats ---------------------------------------------------------
    def heartbeat(self, s: Session, lease: Lease) -> Lease:
        """Extend a lease. Raises ``Rejected`` if the task is no longer yours."""
        now = self.store.now()
        try:
            with self.store.tx() as c:
                self._check_lease(c, s, lease, now, op="heartbeat")
                expires = now + self.lease_ttl
                c.execute("UPDATE tasks SET lease_expires=?, updated_at=? WHERE task_id=?",
                          (expires, now, lease.task_id))
                return replace(lease, expires=expires)
        except Rejected as e:
            self.record_rejection(e)
            raise

    # -- committing ---------------------------------------------------------
    def submit(self, s: Session, lease: Lease, result: Any, cost: float = 0.0) -> str:
        """Commit a result for checking. Returns ``"accepted"``,
        ``"duplicate"`` (same result, same fence: nothing changes) or
        ``"over_budget"`` (the spend took the agent past its budget, so the
        result is dropped and the task reopened). Raises ``Rejected`` for a
        stale or otherwise invalid commit."""
        try:
            r = self._submit(s, lease, result, cost)
            if r == "over_budget":
                raise Rejected("over_budget", f"{s.agent_id} spent past its budget")
            return r
        except Rejected as e:
            self.record_rejection(e)
            raise

    def _submit(self, s: Session, lease: Lease, result: Any, cost: float) -> str:
        now = self.store.now()
        h = result_hash(result)
        with self.store.tx() as c:
            row = c.execute("SELECT * FROM tasks WHERE task_id=?", (lease.task_id,)).fetchone()
            if row is None:
                raise Rejected("unknown_task", lease.task_id)
            if (row["state"] in ("submitted", "done") and row["result_fence"] == lease.fence
                    and row["result_hash"] == h and row["result_by"] == s.agent_id):
                self.store.event(c, "duplicate_commit", s.agent_id, s.epoch, lease.task_id, lease.fence)
                return "duplicate"
            if self.fencing:
                self._check_lease(c, s, lease, now, op="submit", row=row)
            else:
                self._check_naive(c, s, lease, row)
            if not self.registry.charge(c, s.agent_id, cost):
                # The spend happened and is recorded; the result is not accepted.
                self.store.event(c, "over_budget", s.agent_id, s.epoch, lease.task_id, lease.fence,
                                 task_type=row["type"], cost=cost)
                self._reopen(c, lease.task_id, now)
                return "over_budget"
            c.execute(
                "UPDATE tasks SET state='submitted', result=?, result_hash=?, result_fence=?, result_by=?,"
                " cost=?, lease_expires=NULL, updated_at=? WHERE task_id=?",
                (dumps(result), h, lease.fence, s.agent_id, float(cost), now, lease.task_id),
            )
            self.store.event(c, "submit", s.agent_id, s.epoch, lease.task_id, lease.fence)
            return "accepted"

    def _check_naive(self, c: sqlite3.Connection, s: Session, lease: Lease, row: sqlite3.Row) -> None:
        """Plain lock semantics: anyone who ever held the task may write; the
        last write wins. Records when that lets a stale commit through."""
        if lease.fence > row["fence"] or lease.task_id != row["task_id"]:
            raise Rejected("bad_lease", "never issued")
        if lease.fence < row["fence"] or row["state"] not in ("claimed",):
            self.store.event(c, "stale_accepted", s.agent_id, s.epoch, lease.task_id, lease.fence,
                             current_fence=row["fence"], state=row["state"])

    def _check_lease(self, c: sqlite3.Connection, s: Session, lease: Lease, now: float,
                     op: str, row: Optional[sqlite3.Row] = None) -> sqlite3.Row:
        try:
            check_current(self.store, c, s)
        except StaleEpoch as e:
            raise Rejected("stale_epoch", str(e), _stale(s, lease, op, "stale_epoch")) from None
        except IdentityError as e:
            raise Rejected("identity", str(e)) from None
        if row is None:
            row = c.execute("SELECT * FROM tasks WHERE task_id=?", (lease.task_id,)).fetchone()
        if row is None:
            raise Rejected("unknown_task", lease.task_id)
        if row["fence"] != lease.fence:
            raise Rejected("fenced", f"fence {lease.fence} < current {row['fence']}",
                           _stale(s, lease, op, "fenced", current_fence=row["fence"], task_type=row["type"]))
        if row["state"] != "claimed" or row["holder"] != s.agent_id or row["holder_epoch"] != s.epoch:
            raise Rejected("not_holder", f"task is {row['state']}",
                           _stale(s, lease, op, "not_holder", state=row["state"], task_type=row["type"]))
        if row["lease_expires"] is None or row["lease_expires"] < now:
            raise Rejected("expired", "lease ran out",
                           _stale(s, lease, op, "expired", task_type=row["type"]))
        return row

    def record_rejection(self, e: Rejected) -> None:
        """Write the event for a refused operation in its own transaction
        (the operation's own transaction was rolled back)."""
        if e.event is None:
            return
        ev = dict(e.event)
        with self.store.tx() as c:
            self.store.event(c, ev.pop("kind"), ev.pop("agent_id"), ev.pop("epoch"),
                             ev.pop("task_id"), ev.pop("fence"), **ev)

    # -- verdicts (called by the verifier) ----------------------------------
    def settle(self, c: sqlite3.Connection, task_id: str, fence: int, passed: bool) -> sqlite3.Row:
        row = c.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if row is None or row["state"] != "submitted" or row["result_fence"] != fence:
            raise Rejected("not_submitted", f"{task_id} fence {fence}")
        now = self.store.now()
        if passed:
            c.execute("UPDATE tasks SET state='done', updated_at=? WHERE task_id=?", (now, task_id))
        else:
            self._reopen(c, task_id, now)
        return row

    def _reopen(self, c: sqlite3.Connection, task_id: str, now: float) -> None:
        c.execute(
            "UPDATE tasks SET state='open', holder=NULL, holder_epoch=NULL, lease_expires=NULL,"
            " updated_at=? WHERE task_id=?", (now, task_id))

    # -- housekeeping -------------------------------------------------------
    def reap(self) -> int:
        """Return expired claims to ``open``. Claims also take over expired
        tasks directly, so this is an optimisation, not a correctness need."""
        now = self.store.now()
        with self.store.tx() as c:
            rows = c.execute(
                "SELECT task_id, holder, holder_epoch, fence FROM tasks WHERE state='claimed' AND lease_expires<?",
                (now,)).fetchall()
            for r in rows:
                self.store.event(c, "reaped", r["holder"], r["holder_epoch"], r["task_id"], r["fence"])
                self._reopen(c, r["task_id"], now)
            return len(rows)

    def task(self, task_id: str) -> Optional[dict]:
        row = self.store._conn().execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return _task_dict(row) if row else None

    def tasks(self, state: Optional[str] = None) -> list[dict]:
        conn = self.store._conn()
        rows = (conn.execute("SELECT * FROM tasks WHERE state=? ORDER BY created_at, task_id", (state,))
                if state else conn.execute("SELECT * FROM tasks ORDER BY created_at, task_id"))
        return [_task_dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        out = {"open": 0, "claimed": 0, "submitted": 0, "done": 0}
        for st, n in self.store._conn().execute("SELECT state, COUNT(*) FROM tasks GROUP BY state"):
            out[st] = n
        return out

    def _live(self, c: sqlite3.Connection, s: Session) -> sqlite3.Row:
        try:
            return check_current(self.store, c, s)
        except StaleEpoch as e:
            raise Rejected("stale_epoch", str(e)) from None
        except IdentityError as e:
            raise Rejected("identity", str(e)) from None


def _stale(s: Session, lease: Lease, op: str, why: str, **kw: Any) -> dict:
    return dict(kind="stale_rejected", agent_id=s.agent_id, epoch=s.epoch, task_id=lease.task_id,
                fence=lease.fence, op=op, why=why, **kw)


def _task_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["payload"] = json.loads(d["payload"])
    d["result"] = json.loads(d["result"]) if d["result"] is not None else None
    return d
