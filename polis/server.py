"""The board server: the only process that touches the store.

Workers never open the database. They send signed envelopes over a socket
(one JSON object per line) and get one JSON reply per line. This matters for
crash safety: a worker frozen with SIGSTOP, or killed with -9, can never be
holding a database lock, because it never takes one. Only the server's own
short transactions do, and none of them waits on a client.

The transport needs no trust of its own: every envelope is signed with the
sender's current-epoch key and checked by the bus.

Waking an identity is the one unsigned request, since the process has no key
registered yet. It must carry a wake ticket, an HMAC of the agent id under the
server's secret, which the launcher hands to the process it starts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import socket
import socketserver
import threading
from typing import Optional

from .board import Board
from .identity import IdentityError, Registry
from .journal import Journal
from .memory import Memory
from .protocol import Bus, Envelope, ProtocolError
from .store import Store, dumps


def wake_ticket(secret: bytes, agent_id: str) -> str:
    return hmac.new(secret, agent_id.encode(), hashlib.sha256).hexdigest()


class BoardServer:
    def __init__(self, db: str, secret: bytes, lease_ttl: float = 1.0, fencing: bool = True,
                 gate_factory=None, host: str = "127.0.0.1", port: int = 0,
                 max_in_flight: Optional[int] = None):
        self.db, self.secret, self.lease_ttl, self.fencing = db, secret, lease_ttl, fencing
        self.gate_factory = gate_factory
        self.max_in_flight = max_in_flight
        self._local = threading.local()
        server = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    self._serve()
                except (ConnectionResetError, BrokenPipeError):
                    return          # the worker died mid-request (kill -9): nothing to answer

            def _serve(self):
                for line in self.rfile:
                    try:
                        reply = server.handle(json.loads(line))
                    except Exception as e:  # never let one bad request kill the server
                        reply = {"ok": False, "reason": "server_error", "detail": f"{type(e).__name__}: {e}"}
                    try:
                        self.wfile.write((dumps(reply) + "\n").encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return

        class TCP(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.tcp = TCP((host, port), Handler)
        self.address = self.tcp.server_address
        self._thread: Optional[threading.Thread] = None

    def _bus(self) -> tuple[Bus, Registry]:
        b = getattr(self._local, "bus", None)
        if b is None:
            store = Store(self.db)
            reg = Registry(store)
            gate = self.gate_factory(store, reg) if self.gate_factory else None
            board = Board(store, reg, lease_ttl=self.lease_ttl, fencing=self.fencing, gate=gate,
                          max_in_flight=self.max_in_flight)
            b = (Bus(store, reg, board, Memory(store, board, cas=self.fencing), Journal(store, board)), reg)
            self._local.bus = b
        return b

    def handle(self, req: dict) -> dict:
        bus, reg = self._bus()
        if req.get("op") == "wake":
            aid = req["agent_id"]
            if not hmac.compare_digest(req.get("ticket", ""), wake_ticket(self.secret, aid)):
                return {"ok": False, "reason": "bad_ticket"}
            try:
                p = reg.wake_with_key(aid, bytes.fromhex(req["pubkey"]))
            except IdentityError as e:
                return {"ok": False, "reason": "identity", "detail": str(e)}
            return {"ok": True, "epoch": p.epoch, "role": p.role, "caps": sorted(p.caps)}
        try:
            return bus.deliver(Envelope(**req["envelope"]))
        except ProtocolError as e:
            return {"ok": False, "protocol_error": e.reason, "reason": e.reason}

    def start(self) -> "BoardServer":
        self._thread = threading.Thread(target=self.tcp.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.tcp.shutdown()
        self.tcp.server_close()


class Client:
    """A worker's connection to the board server (one socket per thread)."""

    def __init__(self, host: str, port: int, timeout: float = 30.0):
        self.host, self.port, self.timeout = host, port, timeout
        self._local = threading.local()

    def _io(self):
        io = getattr(self._local, "io", None)
        if io is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            io = (sock, sock.makefile("rwb"))
            self._local.io = io
        return io

    def request(self, req: dict) -> dict:
        for attempt in range(2):
            sock, f = self._io()
            try:
                f.write((dumps(req) + "\n").encode())
                f.flush()
                line = f.readline()
                if not line:
                    raise ConnectionError("server closed the connection")
                return json.loads(line)
            except (OSError, ConnectionError):
                self._local.io = None
                if attempt:
                    raise
        raise ConnectionError("unreachable")

    def deliver(self, env: Envelope) -> dict:
        from dataclasses import asdict
        r = self.request({"envelope": asdict(env)})
        if "protocol_error" in r:
            raise ProtocolError(r["protocol_error"])
        return r
