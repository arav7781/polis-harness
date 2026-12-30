"""(c) Trigger flows from your systems: a webhook receiver.

A small FastAPI service you run next to your stack. Your helpdesk, CRM or CI
posts a signed webhook; the service starts a Polis flow and answers at once
with the run id; when the run ends it posts the result back to your system
(a callback URL), so nothing waits on a long HTTP request.

    pip install fastapi uvicorn
    POLIS_URL=http://127.0.0.1:8080 POLIS_TOKEN=... WEBHOOK_SECRET=... PORT=9000 \\
        python examples/integrate/04_webhook_trigger.py
    # or: python examples/integrate/04_webhook_trigger.py --selftest   (what the tests run)

Sender side: ``X-Signature: sha256=<hex HMAC-SHA256 of the raw body with WEBHOOK_SECRET>``
(the GitHub / Stripe style; adapt ``verify`` to your sender's scheme).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import threading
import urllib.request
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polis_client import StudioClient  # noqa: E402  (the stdlib client next to this file)

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request  # noqa: E402

POLIS_URL = os.environ.get("POLIS_URL", "http://127.0.0.1:8080")
POLIS_TOKEN = os.environ.get("POLIS_TOKEN", "")
SECRET = os.environ.get("WEBHOOK_SECRET", "")
MODEL = os.environ.get("MODEL", "demo/scripted")

# The flow this service runs; created on first use, found by name afterwards.
TRIAGE_FLOW = {
    "name": "Ticket triage (webhook)",
    "settings": {"memory_team": "support"},
    "nodes": [
        {"id": "ticket", "type": "input", "label": "Ticket",
         "config": {"fields": [{"name": "subject", "type": "text", "required": True},
                               {"name": "body", "type": "text", "required": True}]}},
        {"id": "route", "type": "router", "label": "Category",
         "config": {"routes": [{"handle": "refund", "when": 'contains(lower(input.subject + " " + input.body), "refund")'}],
                    "default": "else"}},
        {"id": "refund", "type": "agent", "label": "Refund agent",
         "config": {"model": MODEL, "instructions": "Draft a refund reply.",
                    "prompt": "{{input.subject}}: {{input.body}}",
                    "memory": {"read": ["team"], "write": "team", "recall_budget": 600}}},
        {"id": "general", "type": "agent", "label": "General agent",
         "config": {"model": MODEL, "instructions": "Draft a helpful reply.",
                    "prompt": "{{input.subject}}: {{input.body}}",
                    "memory": {"read": ["team"], "write": "team", "recall_budget": 600}}},
        {"id": "reply", "type": "output", "label": "Reply",
         "config": {"template": "{{refund.output}}{{general.output}}"}}],
    "edges": [{"id": "e1", "source": "ticket", "target": "route"},
              {"id": "e2", "source": "route", "target": "refund", "source_handle": "refund"},
              {"id": "e3", "source": "route", "target": "general", "source_handle": "else"},
              {"id": "e4", "source": "refund", "target": "reply"},
              {"id": "e5", "source": "general", "target": "reply"}],
}

app = FastAPI(title="Polis webhook trigger")
polis = StudioClient(POLIS_URL, POLIS_TOKEN)
_flow_id: Optional[str] = None
_lock = threading.Lock()


def flow_id() -> str:
    global _flow_id
    with _lock:
        if _flow_id is None:
            _flow_id = polis.ensure_flow(TRIAGE_FLOW)["id"]
        return _flow_id


def verify(raw: bytes, signature: Optional[str]) -> None:
    if not SECRET:
        raise HTTPException(500, "WEBHOOK_SECRET is not set")
    want = "sha256=" + hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
    if not signature or not hmac.compare_digest(want, signature):
        raise HTTPException(401, "bad signature")


def deliver(run_id: str, callback: Optional[str], ticket_id: str) -> None:
    """Wait for the run, then hand the result back to your system."""
    run = polis.wait(run_id, timeout=900)
    result = {"ticket_id": ticket_id, "run_id": run_id, "status": run["status"],
              "reply": run["outputs"].get("reply"), "error": run.get("error", "")}
    if callback:
        req = urllib.request.Request(callback, data=json.dumps(result).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30).close()


@app.post("/hooks/ticket")
async def ticket_hook(request: Request, background: BackgroundTasks,
                      x_signature: Optional[str] = Header(None)) -> dict:
    raw = await request.body()
    verify(raw, x_signature)
    event = json.loads(raw)
    run = polis.start_run(flow_id(), {"subject": event["subject"], "body": event["body"]})
    background.add_task(deliver, run["id"], event.get("callback_url"), str(event.get("id", "")))
    return {"accepted": True, "run_id": run["id"]}


@app.get("/runs/{run_id}")
def run_status(run_id: str) -> dict:
    run = polis.get_run(run_id)
    return {"status": run["status"], "outputs": run["outputs"]}


# -- self test: start this service and a fake "your system" callback, post a signed webhook ------------

def _selftest() -> int:
    import http.server
    import socket
    import time

    import uvicorn

    global SECRET
    SECRET = SECRET or "example-secret"
    got: list = []

    class Callback(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()

        def log_message(self, *a):
            pass

    cb = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Callback)
    threading.Thread(target=cb.serve_forever, daemon=True).start()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(body: dict, secret: str) -> tuple[int, dict]:
        raw = json.dumps(body).encode()
        sig = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/hooks/ticket", data=raw, method="POST",
                                     headers={"Content-Type": "application/json", "X-Signature": sig})
        try:
            with opener.open(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, {}

    status, _ = post({"id": "T-1", "subject": "x", "body": "y"}, "wrong-secret")
    print("bad signature ->", status)
    assert status == 401
    events = [{"id": "T-100", "subject": "Refund please", "body": "Order 77 arrived broken, refund it."},
              {"id": "T-101", "subject": "Password", "body": "How do I reset my password?"}]
    for ev in events:
        ev["callback_url"] = f"http://127.0.0.1:{cb.server_address[1]}/polis-result"
        status, body = post(ev, SECRET)
        print("webhook", ev["id"], "->", status, body)
        assert status == 200 and body["run_id"].startswith("run_")
    deadline = time.time() + 60
    while len(got) < 2 and time.time() < deadline:
        time.sleep(0.1)
    for r in sorted(got, key=lambda r: r["ticket_id"]):
        print("callback", r["ticket_id"], r["status"], "|", (r["reply"] or "")[:70])
    assert len(got) == 2 and all(r["status"] == "succeeded" for r in got)
    by_id = {r["ticket_id"]: r for r in got}
    assert "refund reply" in by_id["T-100"]["reply"] and "helpful reply" in by_id["T-101"]["reply"]
    server.should_exit = True
    cb.shutdown()
    print("OK 04_webhook_trigger")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "9000")))
