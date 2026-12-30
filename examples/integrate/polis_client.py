"""A small client for the Polis Studio HTTP API, standard library only.

Copy this file into any Python service (Python 3.9+, no dependencies) to
start flows, follow their events, answer approvals and read shared memory.
The API is described in docs/STUDIO_API.md; every call sends
``Authorization: Bearer <token>``.

    from polis_client import StudioClient

    c = StudioClient("http://127.0.0.1:8080", token)
    run = c.start_run(flow_id, {"question": "..."})
    for ev in c.stream(run["id"]):                 # server-sent events
        if ev["type"] == "approval.requested":
            c.approve(run["id"], ev["data"]["approval_id"], note="ok from my app")
    print(c.get_run(run["id"])["outputs"])
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator, Optional

__all__ = ["StudioClient", "StudioError"]

DONE = ("succeeded", "failed", "cancelled")


class StudioError(RuntimeError):
    def __init__(self, status: int, message: str, detail: Any = None):
        super().__init__(f"{status}: {message}")
        self.status, self.message, self.detail = status, message, detail


class StudioClient:
    def __init__(self, base_url: str, token: str, timeout: float = 30.0):
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        # talk to the backend directly (no proxy) when it is on this machine
        handlers = []
        host = urllib.parse.urlparse(self.base).hostname or ""
        if host in ("127.0.0.1", "localhost", "::1"):
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    # -- plumbing --------------------------------------------------------------------
    def _request(self, method: str, path: str, body: Any = None, timeout: Optional[float] = None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
            "Accept": "application/json"})
        try:
            return self._opener.open(req, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read() or b"{}")
            except ValueError:
                err = {}
            raise StudioError(e.code, err.get("error") or e.reason, err.get("detail")) from None

    def call(self, method: str, path: str, body: Any = None) -> Any:
        with self._request(method, path, body) as resp:
            return json.loads(resp.read() or b"null")

    # -- flows and runs ------------------------------------------------------------------
    def health(self) -> dict:
        return self.call("GET", "/api/health")

    def create_flow(self, flow: dict) -> dict:
        return self.call("POST", "/api/flows", flow)

    def find_flow(self, name: str) -> Optional[dict]:
        return next((f for f in self.call("GET", "/api/flows") if f["name"] == name), None)

    def ensure_flow(self, flow: dict) -> dict:
        """The flow with this name, created on first use (handy at service start-up)."""
        return self.find_flow(flow["name"]) or self.create_flow(flow)

    def start_run(self, flow_id: str, inputs: dict) -> dict:
        return self.call("POST", f"/api/flows/{flow_id}/runs", {"inputs": inputs})

    def get_run(self, run_id: str) -> dict:
        return self.call("GET", f"/api/runs/{run_id}")

    def wait(self, run_id: str, timeout: float = 600.0, poll: float = 0.5,
             until: tuple = DONE) -> dict:
        deadline = time.time() + timeout
        while True:
            run = self.get_run(run_id)
            if run["status"] in until:
                return run
            if time.time() > deadline:
                raise TimeoutError(f"run {run_id} still {run['status']} after {timeout}s")
            time.sleep(poll)

    def events(self, run_id: str, since: int = 0) -> list:
        return self.call("GET", f"/api/runs/{run_id}/events?since={since}")

    def stream(self, run_id: str, since: int = 0, timeout: float = 600.0) -> Iterator[dict]:
        """Yield each event of a run as it happens (server-sent events) until the run ends.

        When the stream closes (the run ended, or the connection dropped) it
        catches up with ``GET /events?since=<last seq>``, so no event is missed,
        and reconnects if the run is still going."""
        last = since
        while True:
            try:
                with self._request("GET", f"/api/runs/{run_id}/stream?since={last}", timeout=timeout) as resp:
                    data: list[str] = []
                    for raw in resp:
                        line = raw.decode("utf-8").rstrip("\r\n")
                        if line.startswith("event: end"):
                            break
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip())
                        elif not line and data:
                            ev = json.loads("\n".join(data))
                            data = []
                            last = max(last, int(ev.get("seq", last)))
                            yield ev
                            if ev.get("type") == "run.finished":
                                return
            except (OSError, urllib.error.URLError):
                pass                                    # dropped: catch up and reconnect below
            for ev in self.events(run_id, last):
                last = max(last, int(ev.get("seq", last)))
                yield ev
                if ev.get("type") == "run.finished":
                    return
            if self.get_run(run_id)["status"] in DONE:
                return

    def approve(self, run_id: str, approval_id: str, note: str = "") -> dict:
        return self.call("POST", f"/api/runs/{run_id}/approvals/{approval_id}",
                         {"decision": "approve", "note": note})

    def reject(self, run_id: str, approval_id: str, note: str = "") -> dict:
        return self.call("POST", f"/api/runs/{run_id}/approvals/{approval_id}",
                         {"decision": "reject", "note": note})

    def cancel(self, run_id: str) -> dict:
        return self.call("POST", f"/api/runs/{run_id}/cancel")

    # -- shared memory (Engram) ----------------------------------------------------------
    def recall(self, query: str, scopes: Optional[list] = None, budget_tokens: int = 800) -> dict:
        body: dict = {"query": query, "budget_tokens": budget_tokens}
        if scopes:
            body["scopes"] = scopes
        return self.call("POST", "/api/memory/recall", body)

    def scan(self, scope: str, kind: Optional[str] = None, limit: int = 100) -> list:
        q = {"scope": scope, "limit": limit, **({"kind": kind} if kind else {})}
        return self.call("GET", "/api/memory/scan?" + urllib.parse.urlencode(q))

    # -- models -------------------------------------------------------------------------
    def add_connection(self, provider: str, name: str, secrets: Optional[dict] = None,
                       base_url: str = "", extra: Optional[dict] = None) -> dict:
        return self.call("POST", "/api/connections", {"provider": provider, "name": name,
                                                      "secrets": secrets or {}, "base_url": base_url,
                                                      "extra": extra or {}})

    def test_connection(self, conn_id: str) -> dict:
        return self.call("POST", f"/api/connections/{conn_id}/test")

    def models(self) -> list:
        return self.call("GET", "/api/models")
