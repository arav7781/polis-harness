"""A worker process: one identity, woken into one OS process.

Run as ``python -m polis.worker --connect HOST:PORT --agent ID`` with the wake
ticket in ``POLIS_WAKE_TICKET``. It never opens the database: everything it
does is a signed message to the board server, so freezing or killing it can
never leave a database lock held. It is deliberately trusting: it does
not stop when a heartbeat fails, and after a freeze it carries straight on and
tries to commit. Protecting the work is the board's job, not the worker's
good behaviour, which is exactly what the fault demo shows.

The model call is stubbed: ``polis.gst.reconcile`` plus a sleep, so no paid
API is needed.
"""

from __future__ import annotations

import argparse
import os
import random
import signal
import sys
import threading
import time
from typing import Optional

from . import gst
from .identity import Session, new_key, pub_bytes
from .protocol import ProtocolError, make
from .server import Client


class Worker:
    def __init__(self, client: Client, agent_id: str, ticket: str, lease_ttl: float, work: float,
                 error_rate: float = 0.0, dup_submit: bool = False, crash_after_checkpoint: bool = False,
                 log=print):
        self.client = client
        key = new_key()  # the private key never leaves this process
        r = client.request({"op": "wake", "agent_id": agent_id, "ticket": ticket,
                            "pubkey": pub_bytes(key).hex()})
        if not r["ok"]:
            raise ProtocolError(r["reason"])
        self.session = Session(agent_id, r["epoch"], r["role"], frozenset(r["caps"]), key)
        self.lease_ttl = lease_ttl
        self.work = work
        self.error_rate = error_rate
        self.dup_submit = dup_submit
        self.crash_after_checkpoint = crash_after_checkpoint
        self.log = log
        self.rng = random.Random(f"{agent_id}-{self.session.epoch}")
        self._lease: Optional[dict] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._heartbeats, daemon=True).start()
        self.say(f"woke at epoch {self.session.epoch} (pid {os.getpid()})")

    def say(self, msg: str) -> None:
        self.log(f"[{self.session.agent_id}#{self.session.epoch}] {msg}", flush=True)

    def send(self, kind: str, body=None, task_id=None) -> dict:
        return self.client.deliver(make(self.session, kind, body, task_id))

    # -- heartbeats on their own thread ------------------------------------
    def _heartbeats(self) -> None:
        # a separate store handle: SQLite connections are per thread
        while not self._stop.wait(self.lease_ttl / 3):
            with self._lock:
                lease = self._lease
            if lease is None:
                continue
            try:
                r = self.send("heartbeat", {"fence": lease["fence"]}, lease["task_id"])
            except ProtocolError as e:
                r = {"ok": False, "reason": e.reason}
            if not r["ok"]:
                self.say(f"heartbeat refused on {lease['task_id']} ({r['reason']})")
                with self._lock:
                    if self._lease is lease:
                        self._lease = None

    # -- main loop ----------------------------------------------------------
    def run(self) -> None:
        idle = 0.02
        while not self._stop.is_set():
            r = self.send("claim", {"types": ["gst.reconcile"]})
            lease = r.get("lease") if r["ok"] else None
            if lease is None:
                time.sleep(idle)
                continue
            with self._lock:
                self._lease = lease
            try:
                self.do_task(lease)
            finally:
                with self._lock:
                    self._lease = None

    def do_task(self, lease: dict) -> None:
        tid, fence, payload = lease["task_id"], lease["fence"], lease["payload"]
        lb = {"fence": fence}
        prior = self.send("resume", lb, tid)["resume"]
        earlier = [h for h in prior["holders"] if h[1] < fence]
        key = gst.memory_key(payload["gstin"])
        fact = self.send("memory_get", {"key": key})["fact"]
        cp = prior["checkpoint"]
        if (cp is not None and fact is not None and fact["source"].get("task") == tid
                and fact["version"] == cp.get("memory_version")):
            # The previous holder finished the work and its memory write
            # landed before it died: commit its checkpoint, skip the model call.
            self.say(f"took over {tid} at fence {fence} from {earlier}; resuming from its checkpoint")
            self.send("journal", {**lb, "kind": "resumed",
                                  "body": {"from_fence": prior["checkpoint_fence"]}}, tid)
            result, cost, version = cp["result"], cp["cost"], cp["memory_version"] - 1
        else:
            if earlier:
                self.say(f"took over {tid} at fence {fence} from {earlier}; redoing from the journal start")
            result, cost, version = self._work(tid, fence, payload, key, fact)
            self.send("journal", {**lb, "kind": "checkpoint",
                                  "body": {"result": result, "cost": cost, "memory_version": version + 1}}, tid)
            if self.crash_after_checkpoint:
                self.say(f"FAULT: dying with SIGKILL after checkpointing {tid}, before committing")
                os.kill(os.getpid(), signal.SIGKILL)
        r = self.send("submit", {**lb, "result": result, "cost": cost, "ref": [key, version + 1]}, tid)
        if r["ok"]:
            self.say(f"committed {tid} at fence {fence}")
            if self.dup_submit:
                r2 = self.send("submit", {**lb, "result": result, "cost": cost}, tid)
                self.say(f"sent the same commit again: {r2.get('status', r2.get('reason'))}")
        else:
            self.say(f"commit for {tid} at fence {fence} REJECTED ({r['reason']})")

    def _work(self, tid: str, fence: int, payload: dict, key: str, fact: Optional[dict]):
        lb = {"fence": fence}
        pending = fact["value"] if fact else {}
        version = fact["version"] if fact else 0
        self.send("journal", {**lb, "kind": "step", "body": {"read": key, "version": version}}, tid)
        time.sleep(self.work)  # the "model call"; a freeze usually lands here
        result, new_pending = gst.reconcile(payload, pending, self.error_rate, self.rng)
        cost = 50.0 * (len(payload["register"]) + len(payload["gstr2b"]))
        for _ in range(20):  # compare-and-set; on conflict re-read and redo
            r = self.send("memory_put", {**lb, "key": key, "value": new_pending, "expected_version": version,
                                         "source": {"task": tid, "fence": fence, "based_on": version}}, tid)
            if r["ok"]:
                break
            if r.get("reason") != "conflict":
                self.say(f"memory write for {tid} at fence {fence} REJECTED ({r['reason']})")
                break
            version = r["current"]["version"]
            result, new_pending = gst.reconcile(payload, r["current"]["value"], self.error_rate, self.rng)
        return result, cost, version

    def stop(self, *_):
        self._stop.set()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--connect", required=True, help="HOST:PORT of the board server")
    ap.add_argument("--agent", required=True)
    ap.add_argument("--lease", type=float, default=1.0)
    ap.add_argument("--work", type=float, default=0.3)
    ap.add_argument("--error-rate", type=float, default=0.0)
    ap.add_argument("--dup-submit", action="store_true")
    ap.add_argument("--crash-after-checkpoint", action="store_true")
    a = ap.parse_args(argv)
    host, port = a.connect.rsplit(":", 1)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        w = Worker(Client(host, int(port)), a.agent, os.environ.get("POLIS_WAKE_TICKET", ""),
                   a.lease, a.work, a.error_rate, a.dup_submit, a.crash_after_checkpoint)
        w.run()
    except ProtocolError as e:  # retired, or a newer copy of this identity woke
        print(f"[{a.agent}] stopping: {e.reason}", flush=True)
        sys.exit(0)


if __name__ == "__main__":
    main()
