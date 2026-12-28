"""Signed, typed messages between agents and the harness.

Agents never chat freely. Every message is an envelope
``msg_id, kind, sender, epoch, task_id, in_reply_to, body, sig`` signed with
the sender's current-epoch Ed25519 key over the canonical JSON of the other
fields. The bus rejects a bad signature, a sender whose epoch is not current
(a stale copy) and a kind the sender's capabilities do not allow. Accepted
messages about a task are appended to that task's journal, so the journal is
also a replayable record of the conversation. Large results travel by
reference (a memory key and version), not by copy.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .board import Board, Lease, Rejected
from .identity import Principal, Registry, Session, verify_sig
from .journal import Journal
from .memory import Conflict, Memory
from .store import Store, dumps

KINDS = ("claim", "heartbeat", "submit", "memory_put", "memory_get", "journal", "resume", "handoff", "note")


@dataclass(frozen=True)
class Envelope:
    msg_id: str
    kind: str
    sender: str
    epoch: int
    task_id: Optional[str]
    in_reply_to: Optional[str]
    body: Any
    sig: str = ""

    def signing_bytes(self) -> bytes:
        d = asdict(self)
        d.pop("sig")
        return dumps(d).encode()

    def to_json(self) -> str:
        return dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Envelope":
        return Envelope(**json.loads(s))


def make(s: Session, kind: str, body: Any = None, task_id: Optional[str] = None,
         in_reply_to: Optional[str] = None) -> Envelope:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind}")
    env = Envelope(f"m-{secrets.token_hex(8)}", kind, s.agent_id, s.epoch, task_id, in_reply_to, body)
    return Envelope(**{**asdict(env), "sig": s.sign(env.signing_bytes()).hex()})


class ProtocolError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Bus:
    """Verifies envelopes and dispatches them to the board, memory and journal."""

    def __init__(self, store: Store, registry: Registry, board: Board, memory: Memory, journal: Journal):
        self.store = store
        self.registry = registry
        self.board = board
        self.memory = memory
        self.journal = journal

    def _principal(self, env: Envelope) -> Principal:
        row = self.registry.get(env.sender)
        if row is None:
            raise ProtocolError("unknown_sender")
        if row["epoch"] != env.epoch:
            self._reject(env, "stale_epoch")
        pub = self.registry.pubkey(env.sender, env.epoch)
        if pub is None or not verify_sig(pub, bytes.fromhex(env.sig), env.signing_bytes()):
            self._reject(env, "bad_signature")
        if row["status"] != "active":
            self._reject(env, "retired")
        return Principal(env.sender, env.epoch, row["role"], frozenset(json.loads(row["caps"])))

    def _reject(self, env: Envelope, reason: str) -> None:
        with self.store.tx() as c:
            self.store.event(c, "protocol_rejected", env.sender, env.epoch, env.task_id, None,
                             reason=reason, msg_kind=env.kind)
        raise ProtocolError(reason)

    def deliver(self, env: Envelope) -> dict:
        p = self._principal(env)
        b = env.body or {}
        try:
            if env.kind == "claim":
                lease = self.board.claim(p, b.get("types"))  # type: ignore[arg-type]
                if lease is None:
                    return {"ok": True, "lease": None}
                self._log(lease.task_id, p, lease.fence, env)
                return {"ok": True, "lease": {"task_id": lease.task_id, "fence": lease.fence,
                                              "expires": lease.expires, "type": lease.task_type,
                                              "payload": lease.payload}}
            if env.kind == "memory_get":
                f = self.memory.get(b["key"], b.get("version"))
                return {"ok": True, "fact": None if f is None else {"version": f.version, "value": f.value,
                                                                    "source": f.source}}
            lease = self._lease(env, p)
            if env.kind == "heartbeat":
                nl = self.board.heartbeat(p, lease)  # type: ignore[arg-type]
                return {"ok": True, "expires": nl.expires}
            if env.kind == "submit":
                r = self.board.submit(p, lease, b["result"], b.get("cost", 0.0))  # type: ignore[arg-type]
                self._log(lease.task_id, p, lease.fence, env)
                return {"ok": True, "status": r}
            if env.kind == "memory_put":
                try:
                    f = self.memory.put(p, lease, b["key"], b["value"], b["expected_version"],  # type: ignore[arg-type]
                                        b["source"])
                except Conflict as c:
                    cur = c.current
                    return {"ok": False, "reason": "conflict",
                            "current": None if cur is None else {"version": cur.version, "value": cur.value}}
                return {"ok": True, "version": f.version}
            if env.kind == "journal":
                e = self.journal.append(p, lease, b["kind"], b["body"])  # type: ignore[arg-type]
                return {"ok": True, "seq": e["seq"]}
            if env.kind == "resume":
                return {"ok": True, "resume": self.journal.resume(lease.task_id)}
            if env.kind in ("handoff", "note"):
                with self.store.tx() as c:
                    self.board._check_lease(c, p, lease, self.store.now(), op=env.kind)  # type: ignore[arg-type]
                    self.journal.append_system(c, lease.task_id, p.agent_id, p.epoch, lease.fence,
                                               f"msg:{env.kind}", {"msg_id": env.msg_id, "body": b})
                return {"ok": True}
        except Rejected as e:
            return {"ok": False, "reason": e.reason}
        raise ProtocolError(f"unhandled kind {env.kind}")

    def _lease(self, env: Envelope, p: Principal) -> Lease:
        b = env.body or {}
        if env.task_id is None or "fence" not in b:
            raise ProtocolError("missing_lease")
        return Lease(env.task_id, int(b["fence"]), p.agent_id, p.epoch, 0.0)

    def _log(self, task_id: str, p: Principal, fence: int, env: Envelope) -> None:
        body = {"msg_id": env.msg_id}
        if env.kind == "submit":
            body["result_ref"] = (env.body or {}).get("ref")
        with self.store.tx() as c:
            self.journal.append_system(c, task_id, p.agent_id, p.epoch, fence, f"msg:{env.kind}", body)
