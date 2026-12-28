"""Per-task journals: append-only, hash-chained, replayable.

The journal is the handover note. A worker records each step as it goes, and
a ``checkpoint`` whenever it has a state a successor could restart from. If
the worker dies, the next holder calls ``resume`` and continues from the last
checkpoint instead of starting over. Each entry's hash covers the previous
entry's hash, so changing any entry after the fact breaks the chain.

Appends are fenced like commits: a zombie whose lease was taken over cannot
add to the journal.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any, Optional

from .board import Board, Lease, Rejected
from .identity import Session
from .store import Store, dumps

GENESIS = "0" * 64


def _hash(prev: str, entry: dict) -> str:
    return hashlib.sha256((prev + dumps(entry)).encode()).hexdigest()


class Journal:
    def __init__(self, store: Store, board: Board):
        self.store = store
        self.board = board

    def append(self, s: Session, lease: Lease, kind: str, body: Any) -> dict:
        """Append an entry as the current holder of ``lease``."""
        try:
            with self.store.tx() as c:
                if self.board.fencing:
                    self.board._check_lease(c, s, lease, self.store.now(), op="journal")
                return self._append(c, lease.task_id, s.agent_id, s.epoch, lease.fence, kind, body)
        except Rejected as e:
            self.board.record_rejection(e)
            raise

    def append_system(self, c: sqlite3.Connection, task_id: str, agent_id: str, epoch: int,
                      fence: int, kind: str, body: Any) -> dict:
        """Append inside an existing transaction (used by the bus and the
        verifier, which have already checked the sender)."""
        return self._append(c, task_id, agent_id, epoch, fence, kind, body)

    def _append(self, c: sqlite3.Connection, task_id: str, agent_id: str, epoch: int,
                fence: int, kind: str, body: Any) -> dict:
        last = c.execute("SELECT seq, hash FROM journal WHERE task_id=? ORDER BY seq DESC LIMIT 1",
                         (task_id,)).fetchone()
        seq, prev = (last["seq"] + 1, last["hash"]) if last else (1, GENESIS)
        entry = dict(task_id=task_id, seq=seq, agent_id=agent_id, epoch=epoch, fence=fence,
                     kind=kind, body=body, at=self.store.now())
        h = _hash(prev, entry)
        c.execute(
            "INSERT INTO journal(task_id, seq, agent_id, epoch, fence, kind, body, at, prev_hash, hash)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (task_id, seq, agent_id, epoch, fence, kind, dumps(body), entry["at"], prev, h),
        )
        entry.update(prev_hash=prev, hash=h)
        return entry

    def entries(self, task_id: str) -> list[dict]:
        rows = self.store._conn().execute(
            "SELECT * FROM journal WHERE task_id=? ORDER BY seq", (task_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["body"] = json.loads(d["body"])
            out.append(d)
        return out

    def verify(self, task_id: str) -> bool:
        """True if every entry still hashes to the chain that was written."""
        prev = GENESIS
        for e in self.entries(task_id):
            core = {k: e[k] for k in ("task_id", "seq", "agent_id", "epoch", "fence", "kind", "body", "at")}
            if e["prev_hash"] != prev or _hash(prev, core) != e["hash"]:
                return False
            prev = e["hash"]
        return True

    def resume(self, task_id: str) -> dict:
        """What a successor needs: the last checkpoint and every step after it."""
        if not self.verify(task_id):
            raise ValueError(f"journal for {task_id} fails its hash chain")
        entries = self.entries(task_id)
        checkpoint: Optional[dict] = None
        after: list[dict] = []
        for e in entries:
            if e["kind"] == "checkpoint":
                checkpoint, after = e, []
            elif e["kind"] == "verdict" and not e["body"].get("passed"):
                checkpoint, after = None, []  # the verifier rejected that work: start clean
            else:
                after.append(e)
        return {
            "checkpoint": checkpoint["body"] if checkpoint else None,
            "checkpoint_fence": checkpoint["fence"] if checkpoint else None,
            "steps": [{"kind": e["kind"], "body": e["body"], "by": e["agent_id"]} for e in after],
            "holders": sorted({(e["agent_id"], e["fence"]) for e in entries if e["kind"] != "verdict"},
                              key=lambda x: x[1]),
        }
