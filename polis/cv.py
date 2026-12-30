"""The agent CV: a track record of checked work, written only by the verifier.

An agent's description of itself cannot be trusted, so tasks go to the
identities whose past results checked out. Each CV entry is signed by the
verifier's current-epoch key and stored in an append-only table (the store
refuses updates and deletes).

Routing, probation and retirement all read the CV:

* score = (passed + 1) / (attempted + 2) per task type, ties broken by lower
  cost per passed task;
* an agent with fewer than ``probation_tasks`` checked results holds one task
  at a time and only tasks marked ``probation_ok``;
* an agent whose pass rate is below ``retire_below`` on every type where it
  has at least ``min_attempts`` results is retired.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .board import Board
from .identity import IdentityError, Registry, Session, check_current, verify_sig
from .store import Store, dumps

OUTCOMES = ("pass", "fail", "stale", "over_budget")


@dataclass
class TypeRecord:
    attempted: int = 0
    passed: int = 0
    failed: int = 0
    cost_passed: float = 0.0
    cost_total: float = 0.0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.attempted if self.attempted else 0.0

    @property
    def score(self) -> float:
        return (self.passed + 1) / (self.attempted + 2)

    @property
    def cost_per_pass(self) -> float:
        return self.cost_total / self.passed if self.passed else float("inf")


@dataclass
class Record:
    agent_id: str
    by_type: dict = field(default_factory=dict)
    stale: int = 0
    over_budget: int = 0

    @property
    def checked(self) -> int:
        return sum(t.attempted for t in self.by_type.values())


def _entry_bytes(agent_id, task_id, task_type, outcome, cost, verifier_id, verifier_epoch, at, event_id) -> bytes:
    return dumps(dict(agent_id=agent_id, task_id=task_id, task_type=task_type, outcome=outcome,
                      cost=round(float(cost), 9), verifier_id=verifier_id,
                      verifier_epoch=verifier_epoch, at=at, event_id=event_id)).encode()


class CV:
    def __init__(self, store: Store, registry: Registry, probation_tasks: int = 3,
                 min_attempts: int = 5, retire_below: float = 0.3):
        self.store = store
        self.registry = registry
        self.probation_tasks = probation_tasks
        self.min_attempts = min_attempts
        self.retire_below = retire_below

    # -- writing (verifier only) -------------------------------------------
    def record(self, c: sqlite3.Connection, verifier: Session, agent_id: str, task_id: Optional[str],
               task_type: Optional[str], outcome: str, cost: float = 0.0,
               event_id: Optional[int] = None) -> None:
        if not verifier.can("verify"):
            raise PermissionError(f"{verifier.agent_id} may not write CVs")
        check_current(self.store, c, verifier)
        if outcome not in OUTCOMES:
            raise ValueError(outcome)
        at = self.store.now()
        sig = verifier.sign(_entry_bytes(agent_id, task_id, task_type, outcome, cost,
                                         verifier.agent_id, verifier.epoch, at, event_id))
        c.execute(
            "INSERT OR IGNORE INTO cv(agent_id, task_id, task_type, outcome, cost, verifier_id, verifier_epoch,"
            " at, event_id, sig) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (agent_id, task_id, task_type, outcome, float(cost), verifier.agent_id, verifier.epoch, at,
             event_id, sig),
        )

    # -- reading ------------------------------------------------------------
    def entries(self, agent_id: Optional[str] = None) -> list[dict]:
        conn = self.store._conn()
        rows = (conn.execute("SELECT * FROM cv WHERE agent_id=? ORDER BY id", (agent_id,)) if agent_id
                else conn.execute("SELECT * FROM cv ORDER BY id"))
        return [dict(r) for r in rows]

    def verify_entries(self) -> bool:
        """Every entry carries a valid signature from a verifier identity."""
        for e in self.entries():
            pub = self.registry.pubkey(e["verifier_id"], e["verifier_epoch"])
            ident = self.registry.get(e["verifier_id"])
            if pub is None or ident is None or "verify" not in ident["caps"]:
                return False
            data = _entry_bytes(e["agent_id"], e["task_id"], e["task_type"], e["outcome"], e["cost"],
                                e["verifier_id"], e["verifier_epoch"], e["at"], e["event_id"])
            if not verify_sig(pub, bytes(e["sig"]), data):
                return False
        return True

    def record_for(self, agent_id: str, c: Optional[sqlite3.Connection] = None) -> Record:
        conn = c or self.store._conn()
        rec = Record(agent_id)
        for r in conn.execute("SELECT task_type, outcome, cost FROM cv WHERE agent_id=?", (agent_id,)):
            if r["outcome"] == "stale":
                rec.stale += 1
                continue
            if r["outcome"] == "over_budget":
                rec.over_budget += 1
                continue
            t = rec.by_type.setdefault(r["task_type"], TypeRecord())
            t.attempted += 1
            t.cost_total += r["cost"]
            if r["outcome"] == "pass":
                t.passed += 1
                t.cost_passed += r["cost"]
            else:
                t.failed += 1
        return rec

    def score(self, agent_id: str, task_type: str, c: Optional[sqlite3.Connection] = None) -> tuple:
        t = self.record_for(agent_id, c).by_type.get(task_type, TypeRecord())
        return (t.score, -t.cost_per_pass if t.passed else float("-inf"))

    # -- policies -----------------------------------------------------------
    def on_probation(self, agent_id: str, c: Optional[sqlite3.Connection] = None) -> bool:
        return self.record_for(agent_id, c).checked < self.probation_tasks

    def gate(self, c: sqlite3.Connection, agent_id: str, task_row: sqlite3.Row, held: int) -> bool:
        """Board gate: probation limits."""
        if self.on_probation(agent_id, c):
            return held == 0 and bool(task_row["probation_ok"])
        return True

    def should_retire(self, agent_id: str) -> bool:
        judged = [t for t in self.record_for(agent_id).by_type.values() if t.attempted >= self.min_attempts]
        return bool(judged) and all(t.pass_rate < self.retire_below for t in judged)

    def best(self, task_type: str, candidates: Iterable[str]) -> Optional[str]:
        cands = list(candidates)
        if not cands:
            return None
        return max(cands, key=lambda a: (self.score(a, task_type), a))


class Router:
    """Routes open tasks to idle agents by CV (the planner's assignment step)."""

    def __init__(self, board: Board, cv: CV, random_routing: bool = False, seed: int = 0):
        import random
        self.board = board
        self.cv = cv
        self.random_routing = random_routing
        self.rng = random.Random(seed)

    def assign(self, idle: Iterable[str], ttl: Optional[float] = None) -> dict[str, str]:
        idle = [a for a in idle if self._active(a)]
        out: dict[str, str] = {}
        now = self.board.store.now()
        for t in self.board.tasks("open"):
            if not idle:
                break
            held_for = t.get("assigned_to")
            if held_for and (t.get("assign_expires") or 0) >= now:
                continue      # still reserved: let it run out, never renew it (a dead agent would keep it forever)
            # an agent that let its reservation lapse without claiming gets no second one in a row
            eligible = [a for a in idle if a != held_for and self._may_take(a, t)]
            if not eligible:
                continue
            pick = self.rng.choice(eligible) if self.random_routing else self.cv.best(t["type"], eligible)
            if pick and self.board.assign(t["task_id"], pick, ttl):
                out[t["task_id"]] = pick
                idle.remove(pick)
        return out

    def _active(self, agent_id: str) -> bool:
        row = self.cv.registry.get(agent_id)
        return row is not None and row["status"] == "active"

    def _may_take(self, agent_id: str, task: dict) -> bool:
        from .identity import has_cap
        import json
        caps = json.loads(self.cv.registry.get(agent_id)["caps"])
        if not has_cap(caps, f"task:{task['type']}"):
            return False
        if self.cv.on_probation(agent_id) and not task["probation_ok"]:
            return False
        return True
