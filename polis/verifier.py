"""The verifier gate: a result counts only after its check passes.

The verifier is the only identity that writes CVs. Each round it checks
every submitted task, settles it (done, or reopened on failure), records the
outcome on the worker's CV and in the task journal, copies stale and
over-budget events from the board into the CV, and retires agents whose
record has fallen below the bar.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from .board import Board, Rejected
from .cv import CV
from .identity import Registry, Session
from .journal import Journal
from .store import Store

# A check gets the task payload and the result and returns (passed, reason).
Check = Callable[[Any, Any], tuple]


class Verifier:
    def __init__(self, store: Store, registry: Registry, board: Board, cv: CV, journal: Journal,
                 checks: dict[str, Check], agent_id: str = "verifier"):
        self.store = store
        self.registry = registry
        self.board = board
        self.cv = cv
        self.journal = journal
        self.checks = checks
        if registry.get(agent_id) is None:
            registry.create_root("verifier", ["verify"], 1.0, agent_id=agent_id)
        self.session: Session = registry.wake(agent_id)

    def run_once(self) -> dict[str, int]:
        out = {"passed": 0, "failed": 0, "stale": 0, "over_budget": 0, "retired": 0}
        for t in self.board.tasks("submitted"):
            check = self.checks.get(t["type"])
            if check is None:
                continue
            try:
                ok, reason = check(t["payload"], t["result"])
            except Exception as e:  # a crashing check is a failed result
                ok, reason = False, f"check raised {type(e).__name__}: {e}"
            with self.store.tx() as c:
                try:
                    self.board.settle(c, t["task_id"], t["result_fence"], ok)
                except Rejected:
                    continue  # settled concurrently
                self.cv.record(c, self.session, t["result_by"], t["task_id"], t["type"],
                               "pass" if ok else "fail", t["cost"] or 0.0)
                self.journal.append_system(c, t["task_id"], self.session.agent_id, self.session.epoch,
                                           t["result_fence"], "verdict",
                                           {"passed": ok, "reason": reason, "worker": t["result_by"]})
            out["passed" if ok else "failed"] += 1
        out.update(self._sweep_events())
        for agent in self._workers():
            if self.cv.should_retire(agent):
                self.registry.retire(agent, "pass rate below the bar")
                out["retired"] += 1
        return out

    def _sweep_events(self) -> dict[str, int]:
        """Copy refused commits from the board's events into the CVs."""
        n = {"stale": 0, "over_budget": 0}
        rows = self.store._conn().execute(
            "SELECT e.* FROM events e LEFT JOIN cv ON cv.event_id = e.id"
            " WHERE e.kind IN ('stale_rejected','over_budget') AND cv.id IS NULL ORDER BY e.id").fetchall()
        for e in rows:
            d = json.loads(e["detail"])
            outcome = "stale" if e["kind"] == "stale_rejected" else "over_budget"
            if outcome == "stale" and d.get("op") != "submit":
                continue  # a zombie's heartbeat or memory write; its commit is what counts
            with self.store.tx() as c:
                self.cv.record(c, self.session, e["agent_id"], e["task_id"], d.get("task_type"), outcome,
                               d.get("cost", 0.0), event_id=e["id"])
            n[outcome] += 1
        return n

    def _workers(self) -> list[str]:
        return [r[0] for r in self.store._conn().execute(
            "SELECT agent_id FROM identities WHERE status='active' AND role != 'verifier'")]
