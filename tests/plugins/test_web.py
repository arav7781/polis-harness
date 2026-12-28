"""Tests for the web plugin: HTTP API, auth, origin checks, SSE, approvals."""

from __future__ import annotations

import asyncio
import http.client
import json
import time
import urllib.request
from typing import Any, Optional

import pytest

from polis.kernel.types import AgentResult, AgentSpec, ApprovalRequest, SessionEvent, Usage, new_id
from polis.plugins import web
from polis.testing import MemorySessions, make_ctx


# -- fakes --------------------------------------------------------------------
class FakeAgent:
    def __init__(self, owner: "FakeAgents", spec: AgentSpec, session: Any):
        self.owner = owner
        self.id = new_id("agent")
        self.spec = spec
        self.session = session
        self.parent = None
        self.depth = 0
        self.workspace = "."
        self.identity = None
        self.usage = Usage()
        self.steps = 0
        self.status = "idle"
        self.meta: dict = {}
        self.cancelled = False

    def _append(self, type: str, data: dict) -> None:
        ev = self.session.append(type, data)
        self.owner.ctx.emit("session/event", ev)

    async def run(self, input: str) -> AgentResult:
        self.status = "running"
        self._append("message/user", {"role": "user", "content": input})
        for _ in range(self.owner.delay_steps):
            if self.cancelled:
                self.status = "cancelled"
                return AgentResult("", "cancelled", self.session.id)
            await asyncio.sleep(0.05)
        self.steps += 1
        self.usage = self.usage + Usage(10, 5, 0, 0.001)
        self._append("message/assistant", {"role": "assistant", "content": f"echo: {input}",
                                           "tool_calls": [], "usage": Usage(10, 5, 0, 0.001)})
        self.status = "completed"
        return AgentResult(f"echo: {input}", "completed", self.session.id, self.usage, self.steps)

    def cancel(self) -> None:
        self.cancelled = True


class FakeAgents:
    def __init__(self, sessions: MemorySessions):
        self.sessions = sessions
        self.ctx: Any = None
        self.created: list[FakeAgent] = []
        self.delay_steps = 0

    def create(self, spec: AgentSpec, session: Any = None, parent: Any = None,
               workspace: Optional[str] = None, identity: Any = None) -> FakeAgent:
        a = FakeAgent(self, spec, session or self.sessions.create({"agent": spec.name}))
        self.created.append(a)
        return a

    def presets(self) -> dict:
        return {"general": AgentSpec(name="general"), "worker": AgentSpec(name="worker")}

    def register_preset(self, spec: AgentSpec):
        return lambda: None


class FakeBoard:
    def tasks(self) -> list[dict]:
        return [{"task_id": "t1", "task_type": "gst", "state": "done", "fence": 1},
                {"task_id": "t2", "task_type": "gst", "state": "open", "fence": 0}]


class FakePolis:
    board = FakeBoard()

    def counts(self) -> dict:
        return {"open": 1, "claimed": 0, "submitted": 0, "done": 1}


class FakeApproval:
    def __init__(self):
        self.asker = None

    def set_asker(self, fn):
        self.asker = fn


# -- helpers ------------------------------------------------------------------
async def start(**cfg: Any):
    sessions = MemorySessions()
    agents = FakeAgents(sessions)
    approval = FakeApproval()
    ctx = await make_ctx(sessions=sessions, agents=agents, polis=FakePolis(), approval=approval)
    agents.ctx = ctx
    config = web.Config(port=0, print_url=False, **cfg)
    await ctx.plugin(web.Plugin, config)
    svc = ctx.web
    await svc.wait_started()
    return ctx, svc, sessions, agents, approval


def _request(port: int, method: str, path: str, body: Any = None, headers: Optional[dict] = None,
             token: Optional[str] = None, cookie: Optional[str] = None) -> tuple[int, dict, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    h = dict(headers or {})
    if token:
        h["Authorization"] = f"Bearer {token}"
    if cookie:
        h["Cookie"] = f"polis_token={cookie}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=data, headers=h)
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        conn.close()


async def req(svc, method: str, path: str, body: Any = None, auth: bool = True, **kw: Any):
    token = svc.token if auth else None
    return await asyncio.to_thread(_request, svc.port, method, path, body, kw.pop("headers", None),
                                   token, kw.pop("cookie", None))


async def get_json(svc, path: str) -> Any:
    status, _, body = await req(svc, "GET", path)
    assert status == 200, body
    return json.loads(body)


async def until(pred, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not met in time")


# -- tests --------------------------------------------------------------------
def test_auth_required_and_token_cookie():
    async def main():
        ctx, svc, *_ = await start()
        try:
            assert svc.url.startswith(f"http://127.0.0.1:{svc.port}/?token=")
            status, h, _ = await req(svc, "GET", "/api/info", auth=False)
            assert status == 401 and "bearer" in h.get("www-authenticate", "").lower()
            status, _, _ = await req(svc, "GET", "/api/info", auth=False, cookie="wrong")
            assert status == 401
            status, _, _ = await req(svc, "GET", "/?token=nope", auth=False)
            assert status == 401
            status, h, _ = await req(svc, "GET", f"/?token={svc.token}", auth=False)
            assert status == 302 and h["location"] == "/"
            assert f"polis_token={svc.token}" in h["set-cookie"] and "HttpOnly" in h["set-cookie"]
            status, _, body = await req(svc, "GET", "/api/info", auth=False, cookie=svc.token)
            assert status == 200
            info = json.loads(body)
            assert "web" in info["services"] and "sessions" in info["services"]
            assert info["presets"] == ["general", "worker"]
            assert "fakes" in info["plugins"] and "web" in info["plugins"]
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_origin_and_host_checks():
    async def main():
        ctx, svc, *_ = await start()
        try:
            status, _, _ = await req(svc, "GET", "/api/info", headers={"Origin": "http://evil.example"})
            assert status == 403
            status, _, _ = await req(svc, "POST", "/api/sessions", {"prompt": "x"},
                                     headers={"Origin": "http://evil.example"})
            assert status == 403
            status, _, _ = await req(svc, "GET", "/api/info", headers={"Host": f"evil.example:{svc.port}"})
            assert status == 403  # DNS rebinding
            status, _, _ = await req(svc, "GET", "/", headers={"Host": "attacker.test"})
            assert status == 403
            status, _, _ = await req(svc, "GET", "/api/info",
                                     headers={"Origin": f"http://127.0.0.1:{svc.port}"})
            assert status == 200
            status, _, _ = await req(svc, "GET", "/api/info", headers={"Host": f"localhost:{svc.port}"})
            assert status == 200
            status, _, _ = await req(svc, "GET", "/api/info", headers={"Sec-Fetch-Site": "cross-site"})
            assert status == 403
            # POSTs must be JSON (an HTML form cannot send this cross-site)
            status, _, _ = await req(svc, "POST", "/api/sessions", {"prompt": "x"},
                                     headers={"Content-Type": "text/plain"})
            assert status == 415
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_refuses_non_loopback_bind():
    async def main():
        ctx = await make_ctx()
        server = web.WebServer(ctx, web.Config(host="0.0.0.0", port=0, print_url=False))
        with pytest.raises(PermissionError):
            await server.start()
        assert not server.running
        await ctx.dispose()
    asyncio.run(main())


def test_static_files_served():
    async def main():
        ctx, svc, *_ = await start()
        try:
            status, h, body = await req(svc, "GET", "/", auth=False)
            assert status == 200 and h["content-type"].startswith("text/html")
            assert b"/app.js" in body and "default-src 'self'" in h["content-security-policy"]
            status, h, body = await req(svc, "GET", "/app.js", auth=False)
            assert status == 200 and "javascript" in h["content-type"] and b"EventSource" in body
            status, h, _ = await req(svc, "GET", "/style.css", auth=False)
            assert status == 200 and h["content-type"].startswith("text/css")
            status, _, _ = await req(svc, "GET", "/../web.py", auth=False)
            assert status == 404
            status, _, _ = await req(svc, "GET", "/api/nope")
            assert status == 404
            # plain urllib works too (no proxy)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            r = await asyncio.to_thread(opener.open, f"http://127.0.0.1:{svc.port}/style.css", None, 5)
            assert r.status == 200
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_session_create_list_get_and_continue():
    async def main():
        ctx, svc, sessions, agents, _ = await start()
        try:
            status, _, body = await req(svc, "POST", "/api/sessions", {"prompt": "hello there", "agent": "worker"})
            assert status == 202, body
            out = json.loads(body)
            sid, aid = out["session_id"], out["agent_id"]
            assert agents.created[0].spec.name == "worker"
            await until(lambda: len(sessions.open(sid).events()) == 2)
            listing = await get_json(svc, "/api/sessions")
            row = next(r for r in listing["sessions"] if r["id"] == sid)
            assert row["title"] == "hello there" and row["agent"] == "worker" and row["agent_id"] == aid
            detail = await get_json(svc, f"/api/sessions/{sid}")
            assert [e["type"] for e in detail["events"]] == ["message/user", "message/assistant"]
            assert detail["events"][1]["data"]["content"] == "echo: hello there"
            assert detail["usage"]["input_tokens"] == 10
            since = await get_json(svc, f"/api/sessions/{sid}?since=1")
            assert len(since["events"]) == 1
            # continue the same session (reuses the idle agent)
            status, _, body = await req(svc, "POST", f"/api/sessions/{sid}/messages", {"prompt": "again"})
            assert status == 202 and json.loads(body)["agent_id"] == aid
            await until(lambda: len(sessions.open(sid).events()) == 4)
            # errors
            assert (await req(svc, "GET", "/api/sessions/ses_missing"))[0] == 404
            assert (await req(svc, "POST", "/api/sessions", {"prompt": ""}))[0] == 400
            assert (await req(svc, "POST", "/api/sessions", {"prompt": "x", "agent": "nope"}))[0] == 400
            assert (await req(svc, "DELETE", "/api/sessions"))[0] == 405
            agents_out = await get_json(svc, "/api/agents")
            assert agents_out["agents"][0]["id"] == aid
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_cancel_and_busy_session():
    async def main():
        ctx, svc, sessions, agents, _ = await start()
        agents.delay_steps = 100  # about 5 seconds unless cancelled
        try:
            status, _, body = await req(svc, "POST", "/api/sessions", {"prompt": "long job"})
            out = json.loads(body)
            status, _, _ = await req(svc, "POST", f"/api/sessions/{out['session_id']}/messages", {"prompt": "x"})
            assert status == 409
            status, _, body = await req(svc, "POST", f"/api/agents/{out['agent_id']}/cancel", {})
            assert status == 200 and json.loads(body)["cancelled"]
            await until(lambda: agents.created[0].status == "cancelled")
            assert (await req(svc, "POST", "/api/agents/agent_nope/cancel", {}))[0] == 404
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_board_endpoint():
    async def main():
        ctx, svc, *_ = await start()
        try:
            b = await get_json(svc, "/api/board")
            assert b["available"] and b["counts"]["done"] == 1
            assert [t["task_id"] for t in b["tasks"]] == ["t2", "t1"]  # most recent first
        finally:
            await ctx.dispose()
    asyncio.run(main())


def _read_sse(port: int, token: str, want: str, timeout: float = 5.0) -> list[str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", "/api/events", headers={"Cookie": f"polis_token={token}"})
    r = conn.getresponse()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/event-stream")
    lines: list[str] = []
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            line = r.fp.readline().decode("utf-8").rstrip("\n")
            lines.append(line)
            if line.startswith("data:") and want in line:
                break
    finally:
        conn.close()
    return lines


def test_sse_receives_events():
    async def main():
        ctx, svc, *_ = await start()
        try:
            status, _, _ = await req(svc, "GET", "/api/events", auth=False)
            assert status == 401
            reader = asyncio.ensure_future(asyncio.to_thread(_read_sse, svc.port, svc.token, "hello-sse"))
            await until(lambda: len(svc._clients) == 1)
            ctx.emit("session/event", SessionEvent("message/user", {"role": "user", "content": "hello-sse"},
                                                   "ses_x", 1))
            ctx.emit("board/event", {"kind": "commit", "task_id": "t1"})
            lines = await asyncio.wait_for(reader, 6)
            assert "event: hello" in lines
            assert "event: session/event" in lines
            data = json.loads(next(l for l in lines if "hello-sse" in l)[len("data: "):])
            assert data["type"] == "message/user" and data["session_id"] == "ses_x"
            # events emitted from another thread are delivered too
            before = set(svc._clients)
            reader = asyncio.ensure_future(asyncio.to_thread(_read_sse, svc.port, svc.token, "from-thread"))
            await until(lambda: bool(svc._clients - before))
            await asyncio.to_thread(svc.broadcast, "board/event", {"kind": "from-thread"})
            lines = await asyncio.wait_for(reader, 6)
            assert "event: board/event" in lines
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_approval_round_trip():
    async def main():
        ctx, svc, _, _, approval = await start()
        try:
            assert approval.asker == svc.ask
            ask = asyncio.ensure_future(approval.asker(ApprovalRequest("shell", {"cmd": "ls"}, "exec",
                                                                       "ses_1", "agent_1", "list files")))
            await until(lambda: len(svc._approvals) == 1)
            pending = (await get_json(svc, "/api/approvals"))["approvals"]
            assert pending[0]["tool"] == "shell" and pending[0]["arguments"] == {"cmd": "ls"}
            pid = pending[0]["id"]
            assert (await req(svc, "POST", f"/api/approvals/{pid}", {"verdict": "maybe"}))[0] == 400
            status, _, _ = await req(svc, "POST", f"/api/approvals/{pid}", {"verdict": "always"})
            assert status == 200
            decision = await asyncio.wait_for(ask, 3)
            assert decision.verdict == "allow"
            assert (await req(svc, "POST", f"/api/approvals/{pid}", {"verdict": "allow"}))[0] == 404
            # "always" remembers the tool
            again = await approval.asker(ApprovalRequest("shell", {"cmd": "pwd"}, "exec"))
            assert again.verdict == "allow"
            # deny, and timeout -> deny
            ask = asyncio.ensure_future(svc.ask(ApprovalRequest("http", {}, "network")))
            await until(lambda: len(svc._approvals) == 1)
            pid = next(iter(svc._approvals))
            await req(svc, "POST", f"/api/approvals/{pid}", {"verdict": "deny"})
            assert (await asyncio.wait_for(ask, 3)).verdict == "deny"
            svc.config.approval_timeout = 0.1
            assert (await svc.ask(ApprovalRequest("http", {}, "network"))).verdict == "deny"
        finally:
            await ctx.dispose()
    asyncio.run(main())


def test_keep_alive_and_dispose_stops_server():
    async def main():
        ctx, svc, *_ = await start()
        port = svc.port

        def two_requests() -> list[int]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            out = []
            for _ in range(2):
                conn.request("GET", "/api/info", headers={"Authorization": f"Bearer {svc.token}"})
                r = conn.getresponse()
                r.read()
                out.append(r.status)
            conn.close()
            return out
        assert await asyncio.to_thread(two_requests) == [200, 200]
        # an open SSE connection must not keep the server alive
        sse = asyncio.ensure_future(asyncio.to_thread(_read_sse, port, svc.token, "never", 3.0))
        await until(lambda: len(svc._clients) == 1)
        await ctx.dispose()
        assert not svc.running and ctx.get("web") is None
        await asyncio.wait_for(sse, 5)
        with pytest.raises(OSError):
            await asyncio.to_thread(_request, port, "GET", "/", None, None, None, None)
    asyncio.run(main())
