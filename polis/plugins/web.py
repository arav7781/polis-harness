"""Web UI and HTTP API for the Polis harness (plugin ``web``, service ``web``).

A small, dependency-free HTTP/1.1 server built on ``asyncio.start_server``
that serves a single-page UI (``polis/web/``) and a JSON API, in the spirit of
the DeepSeek Harness (dsh) web UI at ``127.0.0.1:3080``.

Security model (a local developer tool, not a public web service):

* It binds to loopback only; a non-loopback host is refused unless
  ``Config.allow_remote`` is set.
* A random token is generated every time the server starts. Every ``/api``
  request must carry ``Authorization: Bearer <token>`` or the ``polis_token``
  cookie. Opening ``/?token=<token>`` sets that cookie (HttpOnly,
  SameSite=Strict) and redirects to ``/``. The full URL is logged and, by
  default, printed to stderr.
* The ``Host`` header must name the bound host (stops DNS rebinding), and an
  ``Origin`` header, when present, must match it (stops cross-site requests).
  POSTs must be ``application/json`` so plain HTML forms cannot reach them.

API (JSON unless noted)::

    GET  /api/info                      plugins, services, workspace, model, presets
    GET  /api/sessions[?parent=ID]      ctx.sessions.list() + live agent status
    GET  /api/sessions/{id}[?since=N]   meta + events (+ usage summary)
    POST /api/sessions                  {prompt, agent?, title?} -> {session_id, agent_id}
    POST /api/sessions/{id}/messages    {prompt} -> {session_id, agent_id}
    GET  /api/agents                    agents started from the web UI
    POST /api/agents/{id}/cancel
    GET  /api/board                     polis counts + recent tasks
    GET  /api/approvals                 pending approval prompts
    POST /api/approvals/{id}            {verdict: allow|deny|always}
    GET  /api/events                    text/event-stream: session/event, board/event,
                                        agent/status, approval/pending, approval/resolved,
                                        llm/stream

The service (``ctx.web``) exposes ``url``, ``port``, ``token``, ``host``,
``start()``, ``stop()``, ``wait_started()`` and ``broadcast(event, data)``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hmac
import inspect
import ipaddress
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlsplit

from polis.kernel import Context, Plugin as _Plugin
from polis.kernel.types import AgentSpec, ApprovalRequest, Decision, new_id

log = logging.getLogger("polis.web")

STATIC_DIR = Path(__file__).resolve().parent.parent / "web"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
REASONS = {200: "OK", 201: "Created", 202: "Accepted", 204: "No Content", 302: "Found",
           400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found",
           405: "Method Not Allowed", 409: "Conflict", 411: "Length Required",
           413: "Payload Too Large", 415: "Unsupported Media Type",
           431: "Request Header Fields Too Large", 500: "Internal Server Error",
           501: "Not Implemented", 503: "Service Unavailable"}
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; "
                                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
                                "base-uri 'none'; form-action 'self'"),
}
VERDICTS = ("allow", "deny", "always")


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 3080                  # 0 = ephemeral
    autostart: bool = True
    allow_remote: bool = False        # allow binding a non-loopback address
    allowed_hosts: list[str] = field(default_factory=list)  # extra Host header names
    print_url: bool = True            # print the URL with token to stderr on start
    default_preset: str = "general"
    approval_timeout: float = 300.0   # seconds before a pending approval is denied
    register_asker: bool = True       # register the web asker with ctx.approval
    max_body: int = 1_000_000
    max_header: int = 65_536
    idle_timeout: float = 60.0        # keep-alive idle timeout
    sse_ping: float = 15.0
    sse_queue: int = 2000             # per-client buffered events before it is dropped
    stream_tokens: bool = True        # forward llm/stream deltas to the UI
    recent_tasks: int = 50


class HTTPError(Exception):
    def __init__(self, status: int, message: str = ""):
        super().__init__(message or REASONS.get(status, ""))
        self.status = status
        self.message = message or REASONS.get(status, "")


@dataclass
class Request:
    method: str
    target: str
    path: str
    query: dict[str, str]
    version: str
    headers: dict[str, str]          # lower-cased names
    body: bytes = b""

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)

    def json(self) -> dict:
        if not self.body:
            return {}
        try:
            v = json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise HTTPError(400, "body is not valid JSON") from None
        if not isinstance(v, dict):
            raise HTTPError(400, "body must be a JSON object")
        return v

    @property
    def keep_alive(self) -> bool:
        conn = self.header("connection").lower()
        if self.version == "HTTP/1.0":
            return conn == "keep-alive"
        return conn != "close"


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)


def jsonable(v: Any) -> Any:
    """Best-effort conversion of harness objects to JSON-safe values."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [jsonable(x) for x in v]
    to_dict = getattr(v, "to_dict", None)
    if callable(to_dict):
        try:
            return jsonable(to_dict())
        except Exception:
            pass
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return jsonable(dataclasses.asdict(v))
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return str(v)


def dumps(v: Any) -> str:
    return json.dumps(jsonable(v), ensure_ascii=False, separators=(",", ":"))


def json_response(data: Any, status: int = 200) -> Response:
    return Response(status, dumps(data).encode("utf-8"),
                    {"Content-Type": "application/json; charset=utf-8"})


def is_loopback(host: str) -> bool:
    if host.lower() in ("localhost", "localhost."):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def split_hostport(value: str) -> tuple[str, Optional[int]]:
    value = value.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return value, None
        host, rest = value[1:end], value[end + 1:]
        port = rest[1:] if rest.startswith(":") else ""
    elif value.count(":") == 1:
        host, port = value.split(":")
    else:
        host, port = value, ""
    try:
        return host, int(port) if port else None
    except ValueError:
        return host, -1


async def _maybe(v: Any) -> Any:
    if inspect.isawaitable(v):
        return await v
    return v


class _Client:
    """One SSE subscriber."""

    def __init__(self, size: int):
        self.queue: asyncio.Queue = asyncio.Queue(size)
        self.overflow = False


class _Pending:
    def __init__(self, pid: str, req: ApprovalRequest, fut: asyncio.Future, created: float):
        self.id = pid
        self.req = req
        self.future = fut
        self.created = created

    def to_dict(self) -> dict:
        r = self.req
        return {"id": self.id, "tool": r.tool, "arguments": jsonable(r.arguments),
                "permission": r.permission, "session_id": r.session_id,
                "agent_id": r.agent_id, "reason": r.reason, "created": self.created}


class WebServer:
    """The ``web`` service."""

    def __init__(self, ctx: Context, config: Config):
        self.ctx = ctx
        self.config = config
        self.host = config.host
        self.port = config.port
        self.token = ""
        self._server: Optional[asyncio.base_events.Server] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[int] = None
        self._ready = asyncio.Event()
        self._start_error: Optional[BaseException] = None
        self._conns: set[asyncio.StreamWriter] = set()
        self._clients: set[_Client] = set()
        self._agents: dict[str, Any] = {}             # agent_id -> Agent
        self._runs: dict[str, asyncio.Task] = {}      # agent_id -> run task
        self._session_agent: dict[str, str] = {}      # session_id -> last agent_id
        self._approvals: dict[str, _Pending] = {}
        self._always: set[tuple[str, str]] = set()    # (tool, permission) allowed for good
        self._event_seq = 0
        self._started_at = 0.0
        self._lock = asyncio.Lock()

    # -- lifecycle -------------------------------------------------------------
    @property
    def url(self) -> str:
        host = self.host if ":" not in self.host else f"[{self.host}]"
        return f"http://{host}:{self.port}/?token={self.token}" if self.token else ""

    @property
    def base_url(self) -> str:
        host = self.host if ":" not in self.host else f"[{self.host}]"
        return f"http://{host}:{self.port}"

    @property
    def running(self) -> bool:
        return self._server is not None

    async def start(self) -> str:
        """Bind the server and return its URL (with token)."""
        async with self._lock:
            if self._server is not None:
                return self.url
            try:
                if not is_loopback(self.config.host) and not self.config.allow_remote:
                    raise PermissionError(f"web: refusing to bind non-loopback host {self.config.host!r}; "
                                          "set allow_remote = true to allow it")
                self._loop = asyncio.get_running_loop()
                self._loop_thread = threading.get_ident()
                self.token = secrets.token_urlsafe(24)
                server = await asyncio.start_server(self._handle, self.config.host, self.config.port,
                                                    limit=self.config.max_header + 1024)
                self._server = server
                sock = server.sockets[0] if server.sockets else None
                if sock is not None:
                    self.port = sock.getsockname()[1]
                self._started_at = time.time()
                self._start_error = None
            except BaseException as e:
                self._start_error = e
                self._ready.set()
                raise
            self._ready.set()
        log.info("Polis web UI at %s", self.url)
        if self.config.print_url:
            print(f"Polis web UI: {self.url}", file=sys.stderr, flush=True)
        return self.url

    async def wait_started(self, timeout: float = 10.0) -> str:
        await asyncio.wait_for(self._ready.wait(), timeout)
        if self._start_error is not None:
            raise self._start_error
        return self.url

    async def stop(self) -> None:
        """Close the listener, every open connection and pending approvals."""
        server, self._server = self._server, None
        for p in list(self._approvals.values()):
            if not p.future.done():
                p.future.set_result(Decision("deny", "web server stopped", "web"))
        self._approvals.clear()
        for c in list(self._clients):
            c.overflow = True
            try:
                c.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        if server is not None:
            server.close()
        for w in list(self._conns):
            try:
                w.close()
            except Exception:
                pass
        if server is not None:
            try:
                await asyncio.wait_for(server.wait_closed(), 2.0)
            except (asyncio.TimeoutError, Exception):
                pass
        self.token = ""
        self._ready = asyncio.Event()

    # -- events -> SSE ---------------------------------------------------------
    def broadcast(self, event: str, data: Any) -> None:
        """Send an event to every SSE client. Safe to call from any thread."""
        loop = self._loop
        if loop is None or not self._clients:
            return
        if threading.get_ident() != self._loop_thread:
            try:
                loop.call_soon_threadsafe(self._broadcast, event, data)
            except RuntimeError:
                pass
            return
        self._broadcast(event, data)

    def _broadcast(self, event: str, data: Any) -> None:
        self._event_seq += 1
        try:
            payload = dumps(data)
        except Exception as e:  # never break the emitter
            payload = dumps({"error": f"unserializable event: {e}"})
        frame = f"id: {self._event_seq}\nevent: {event}\ndata: {payload}\n\n".encode("utf-8")
        for c in list(self._clients):
            if c.overflow:
                continue
            try:
                c.queue.put_nowait(frame)
            except asyncio.QueueFull:
                c.overflow = True  # a slow client is dropped; it resyncs on reconnect

    def on_session_event(self, ev: Any) -> None:
        self.broadcast("session/event", ev)

    def on_board_event(self, ev: Any) -> None:
        self.broadcast("board/event", ev)

    def on_stream(self, chunk: Any, meta: Any = None) -> None:
        if not self.config.stream_tokens:
            return
        text = getattr(chunk, "text", "")
        if not text:
            return
        meta = meta if isinstance(meta, dict) else {}
        self.broadcast("llm/stream", {"text": text, "session_id": meta.get("session_id", ""),
                                      "agent_id": meta.get("agent_id", "")})

    def _status(self, agent: Any, status: str, **extra: Any) -> None:
        sess = getattr(agent, "session", None)
        self.broadcast("agent/status", {
            "agent_id": getattr(agent, "id", ""), "session_id": getattr(sess, "id", ""),
            "status": status, "agent": getattr(getattr(agent, "spec", None), "name", ""),
            "usage": jsonable(getattr(agent, "usage", None)), **extra})

    def on_agent_start(self, agent: Any, _input: Any = None) -> None:
        self._status(agent, "running")

    def on_agent_finish(self, agent: Any, result: Any = None) -> None:
        self._status(agent, getattr(result, "status", None) or getattr(agent, "status", "finished"))

    # -- approvals ---------------------------------------------------------------
    async def ask(self, req: ApprovalRequest) -> Decision:
        """Asker for ``ctx.approval``: wait for the UI's decision (timeout denies)."""
        if (req.tool, req.permission) in self._always:
            return Decision("allow", "always allowed from the web UI", "web")
        if self._server is None:
            return Decision("deny", "web UI is not running", "web")
        loop = asyncio.get_running_loop()
        pending = _Pending(new_id("appr"), req, loop.create_future(), time.time())
        self._approvals[pending.id] = pending
        self.broadcast("approval/pending", pending.to_dict())
        try:
            return await asyncio.wait_for(asyncio.shield(pending.future), self.config.approval_timeout)
        except asyncio.TimeoutError:
            self.broadcast("approval/resolved", {"id": pending.id, "verdict": "deny", "reason": "timeout"})
            return Decision("deny", "no answer from the web UI in time", "web")
        finally:
            self._approvals.pop(pending.id, None)

    def resolve_approval(self, pid: str, verdict: str) -> dict:
        if verdict not in VERDICTS:
            raise HTTPError(400, "verdict must be allow, deny or always")
        p = self._approvals.get(pid)
        if p is None or p.future.done():
            raise HTTPError(404, "no such pending approval")
        if verdict == "always":
            self._always.add((p.req.tool, p.req.permission))
            dec = Decision("allow", "always (web UI)", "always")  # the approval plugin caches by="always"
        elif verdict == "allow":
            dec = Decision("allow", "allowed in the web UI", "web")
        else:
            dec = Decision("deny", "denied in the web UI", "web")
        p.future.set_result(dec)
        self.broadcast("approval/resolved", {"id": pid, "verdict": verdict})
        return {"id": pid, "verdict": verdict}

    # -- agents --------------------------------------------------------------------
    def _spec(self, preset: Optional[str]) -> AgentSpec:
        agents = self.ctx.get("agents")
        presets: dict = {}
        if agents is not None and hasattr(agents, "presets"):
            try:
                presets = dict(agents.presets() or {})
            except Exception:
                presets = {}
        name = preset or self.config.default_preset
        if name in presets:
            return presets[name]
        if preset and presets:
            raise HTTPError(400, f"unknown agent preset {preset!r}; have {sorted(presets)}")
        return AgentSpec(name=name)

    def _workspace(self) -> str:
        return getattr(self.ctx.root(), "workspace", None) or os.getcwd()

    def _track(self, agent: Any, prompt: str) -> None:
        aid = getattr(agent, "id", None) or new_id("agent")
        self._agents[aid] = agent
        sid = getattr(getattr(agent, "session", None), "id", "")
        if sid:
            self._session_agent[sid] = aid
        task = asyncio.ensure_future(self._run(agent, prompt))
        undo = self.ctx.effect(task.cancel)  # cancelled if the plugin is disposed
        self._runs[aid] = task

        def done(_t: asyncio.Task) -> None:
            undo()
            if self._runs.get(aid) is _t:
                del self._runs[aid]
        task.add_done_callback(done)

    async def _run(self, agent: Any, prompt: str) -> None:
        self._status(agent, "running")
        try:
            result = await agent.run(prompt)
        except asyncio.CancelledError:
            self._status(agent, "cancelled")
            raise
        except Exception as e:
            log.exception("web: agent %s failed", getattr(agent, "id", "?"))
            self._status(agent, "error", error=f"{type(e).__name__}: {e}")
            return
        self._status(agent, getattr(result, "status", "completed"),
                     output=getattr(result, "output", ""), error=getattr(result, "error", None))

    def _busy(self, session_id: str) -> bool:
        aid = self._session_agent.get(session_id)
        return bool(aid and aid in self._runs and not self._runs[aid].done())

    async def create_session(self, prompt: str, preset: Optional[str], title: Optional[str]) -> dict:
        agents = self.ctx.get("agents")
        sessions = self.ctx.get("sessions")
        if agents is None:
            raise HTTPError(503, "no agents service is loaded")
        spec = self._spec(preset)
        session = None
        if sessions is not None:
            session = sessions.create({"title": (title or prompt).strip().splitlines()[0][:80],
                                       "agent": spec.name, "source": "web", "cwd": self._workspace()})
        agent = agents.create(spec, session=session, workspace=self._workspace())
        self._track(agent, prompt)
        return {"session_id": getattr(agent.session, "id", getattr(session, "id", "")),
                "agent_id": agent.id}

    async def continue_session(self, session_id: str, prompt: str) -> dict:
        agents = self.ctx.get("agents")
        if agents is None:
            raise HTTPError(503, "no agents service is loaded")
        session = self._open(session_id)
        if self._busy(session_id):
            raise HTTPError(409, "an agent is still running on this session")
        agent = None
        aid = self._session_agent.get(session_id)
        if aid and aid in self._agents:
            agent = self._agents[aid]
        elif hasattr(agents, "resume"):
            agent = await self._resume(agents, session)
        if agent is None:
            preset = (getattr(session, "meta", None) or {}).get("agent")
            try:
                spec = self._spec(preset)
            except HTTPError:
                spec = self._spec(None)
            agent = agents.create(spec, session=session, workspace=self._workspace())
        self._track(agent, prompt)
        return {"session_id": session_id, "agent_id": agent.id}

    async def _resume(self, agents: Any, session: Any) -> Any:
        fn = agents.resume
        try:
            params = list(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            params = []
        arg = session.id if params and params[0] in ("session_id", "sid", "id") else session
        try:
            return await _maybe(fn(arg))
        except Exception:
            log.exception("web: agents.resume failed; starting a new agent on the session")
            return None

    def cancel_agent(self, agent_id: str) -> dict:
        agent = self._agents.get(agent_id)
        agents = self.ctx.get("agents")
        if agent is None and agents is not None and callable(getattr(agents, "get", None)):
            try:
                agent = agents.get(agent_id)  # e.g. a subagent the UI did not start
            except Exception:
                agent = None
        if agent is None:
            raise HTTPError(404, "no such agent")
        cancel = getattr(agent, "cancel", None)
        if callable(cancel):
            cancel()
        else:
            t = self._runs.get(agent_id)
            if t is not None:
                t.cancel()
        self._status(agent, "cancelling")
        return {"agent_id": agent_id, "cancelled": True}

    def _agent_info(self, aid: str, a: Any) -> dict:
        return {"id": aid, "session_id": getattr(getattr(a, "session", None), "id", ""),
                "agent": getattr(getattr(a, "spec", None), "name", ""),
                "status": "running" if aid in self._runs else getattr(a, "status", "idle"),
                "steps": getattr(a, "steps", 0), "depth": getattr(a, "depth", 0),
                "usage": jsonable(getattr(a, "usage", None))}

    # -- data for the API ------------------------------------------------------------
    def _open(self, session_id: str) -> Any:
        sessions = self.ctx.get("sessions")
        if sessions is None:
            raise HTTPError(503, "no sessions service is loaded")
        try:
            return sessions.open(session_id)
        except (KeyError, FileNotFoundError, LookupError, ValueError):
            raise HTTPError(404, "no such session") from None

    def info(self) -> dict:
        root = self.ctx.root()
        llm = self.ctx.get("llm")
        settings = self.ctx.get("settings")
        model = None
        if settings is not None:
            try:
                model = settings.get("llm.model")
            except Exception:
                model = None
        if not model and llm is not None:
            model = getattr(llm, "default_model", None)
        presets: list[str] = []
        agents = self.ctx.get("agents")
        if agents is not None and hasattr(agents, "presets"):
            try:
                presets = sorted(agents.presets() or {})
            except Exception:
                presets = []
        cost = self.ctx.get("cost")
        total = None
        if cost is not None and hasattr(cost, "total"):
            try:
                total = jsonable(cost.total())
            except Exception:
                total = None
        return {"name": "polis", "plugins": root.loaded(), "services": sorted(root.services),
                "workspace": getattr(root, "workspace", None) or os.getcwd(), "model": model,
                "presets": presets, "default_preset": self.config.default_preset,
                "cost": total, "board": self.ctx.get("polis") is not None,
                "started_at": self._started_at}

    def sessions_list(self, parent: Optional[str]) -> dict:
        sessions = self.ctx.get("sessions")
        if sessions is None:
            return {"sessions": []}
        rows = [dict(r) for r in sessions.list(parent)] if parent else [dict(r) for r in sessions.list()]
        for r in rows:
            sid = r.get("id", "")
            aid = self._session_agent.get(sid)
            if aid:
                r["agent_id"] = aid
                r["running"] = aid in self._runs
        return {"sessions": jsonable(rows)}

    def session_detail(self, session_id: str, since: int) -> dict:
        s = self._open(session_id)
        events = [jsonable(e) for e in s.events(since)]
        usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "cost": 0.0}
        for e in events:
            u = (e.get("data") or {}).get("usage") if e.get("type") == "message/assistant" else None
            if isinstance(u, dict):
                for k in usage:
                    try:
                        usage[k] += u.get(k) or 0
                    except TypeError:
                        pass
        aid = self._session_agent.get(session_id)
        return {"id": s.id, "meta": jsonable(s.meta), "events": events, "usage": usage,
                "agent_id": aid, "running": bool(aid and aid in self._runs)}

    async def board(self) -> dict:
        polis = self.ctx.get("polis")
        if polis is None:
            return {"available": False, "counts": {}, "tasks": []}
        counts: Any = {}
        try:
            counts = await _maybe(polis.counts())
        except Exception as e:
            counts = {"error": str(e)}
        tasks: list = []
        board = getattr(polis, "board", None)
        if board is not None and hasattr(board, "tasks"):
            try:
                tasks = list(await _maybe(board.tasks()))[-self.config.recent_tasks:][::-1]
            except Exception as e:
                log.debug("web: board.tasks() failed: %s", e)
        return {"available": True, "counts": jsonable(counts), "tasks": jsonable(tasks)}

    # -- HTTP --------------------------------------------------------------------
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._conns.add(writer)
        try:
            while True:
                try:
                    req = await asyncio.wait_for(self._read_request(reader), self.config.idle_timeout)
                except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                    return
                except HTTPError as e:
                    await self._write(writer, self._error(e.status, e.message), keep_alive=False)
                    return
                if req is None:
                    return
                if req.path == "/api/events" and req.method == "GET":
                    try:
                        self._check(req)
                    except HTTPError as e:
                        await self._write(writer, self._error(e.status, e.message), keep_alive=False)
                        return
                    await self._sse(writer)
                    return
                try:
                    resp = await self._dispatch(req)
                except HTTPError as e:
                    resp = self._error(e.status, e.message)
                except Exception as e:  # a bug must not kill the server
                    log.exception("web: handler failed for %s %s", req.method, req.path)
                    resp = self._error(500, f"{type(e).__name__}: {e}")
                keep = req.keep_alive and self._server is not None
                await self._write(writer, resp, keep_alive=keep, head=req.method == "HEAD")
                if not keep:
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("web: connection error", exc_info=True)
        finally:
            self._conns.discard(writer)
            try:
                writer.close()
            except Exception:
                pass

    async def _read_request(self, reader: asyncio.StreamReader) -> Optional[Request]:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
        except asyncio.IncompleteReadError as e:
            if not e.partial.strip():
                return None
            raise HTTPError(400, "incomplete request")
        except asyncio.LimitOverrunError:
            raise HTTPError(431)
        if len(raw) > self.config.max_header:
            raise HTTPError(431)
        try:
            text = raw.decode("iso-8859-1")
        except UnicodeDecodeError:  # pragma: no cover - latin-1 decodes anything
            raise HTTPError(400)
        lines = text.split("\r\n")
        parts = lines[0].split(" ")
        if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
            raise HTTPError(400, "bad request line")
        method, target, version = parts
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            name, sep, value = line.partition(":")
            if not sep or not name or name != name.strip():
                raise HTTPError(400, "bad header")
            key = name.lower()
            if key in headers and key in ("host", "content-length", "origin", "authorization"):
                raise HTTPError(400, f"duplicate {name} header")
            headers[key] = value.strip()
        if "transfer-encoding" in headers:
            raise HTTPError(501, "chunked request bodies are not supported")
        body = b""
        if "content-length" in headers:
            cl = headers["content-length"]
            if not cl.isdigit():
                raise HTTPError(400, "bad Content-Length")
            n = int(cl)
            if n > self.config.max_body:
                raise HTTPError(413)
            body = await reader.readexactly(n) if n else b""
        elif method == "POST":
            body = b""
        split = urlsplit(target)
        query = {k: v[-1] for k, v in parse_qs(split.query, keep_blank_values=True).items()}
        return Request(method.upper(), target, unquote(split.path) or "/", query, version, headers, body)

    def _allowed_hosts(self) -> set[str]:
        hosts = {h.lower() for h in self.config.allowed_hosts}
        bound = self.config.host.lower().strip("[]")
        hosts.add(bound)
        if is_loopback(bound):
            hosts.update({"127.0.0.1", "localhost", "::1"})
        return hosts

    def _check_host(self, req: Request, api: bool = False) -> None:
        host_hdr = req.header("host")
        if not host_hdr:
            raise HTTPError(400, "missing Host header")
        host, port = split_hostport(host_hdr)
        remote_any = self.config.allow_remote and self.config.host in ("0.0.0.0", "::", "")
        if not remote_any and host not in self._allowed_hosts():
            raise HTTPError(403, "Host header does not name this server")
        if port is not None and port != self.port:
            raise HTTPError(403, "Host header names another port")
        origin = req.header("origin")
        if origin:
            o = urlsplit(origin)
            if o.scheme not in ("http", "https") or not o.netloc:
                raise HTTPError(403, "cross-origin request refused")
            oh, op = split_hostport(o.netloc)
            if (oh, op if op is not None else 80) != (host, port if port is not None else 80):
                raise HTTPError(403, "cross-origin request refused")
        fetch_site = req.header("sec-fetch-site")
        if api and fetch_site and fetch_site not in ("same-origin", "none"):
            raise HTTPError(403, "cross-site request refused")

    def _authorized(self, req: Request) -> bool:
        if not self.token:
            return False
        auth = req.header("authorization")
        if auth.lower().startswith("bearer "):
            if hmac.compare_digest(auth[7:].strip().encode(), self.token.encode()):
                return True
        cookie = req.header("cookie")
        for part in cookie.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "polis_token" and hmac.compare_digest(v.encode(), self.token.encode()):
                return True
        return False

    def _check(self, req: Request) -> None:
        self._check_host(req, api=True)
        if not self._authorized(req):
            raise HTTPError(401, "missing or wrong token; open the URL with ?token= printed at start")

    def _error(self, status: int, message: str) -> Response:
        r = json_response({"error": message, "status": status}, status)
        if status == 401:
            r.headers["WWW-Authenticate"] = 'Bearer realm="polis"'
        return r

    async def _dispatch(self, req: Request) -> Response:
        path, method = req.path, req.method
        if not path.startswith("/api/"):
            self._check_host(req)
            if method not in ("GET", "HEAD"):
                raise HTTPError(405)
            if path == "/" and "token" in req.query:
                if not self.token or not hmac.compare_digest(req.query["token"].encode(),
                                                             self.token.encode()):
                    raise HTTPError(401, "wrong token")
                return Response(302, b"", {
                    "Location": "/",
                    "Set-Cookie": f"polis_token={self.token}; HttpOnly; SameSite=Strict; Path=/"})
            return self._static(path)
        self._check(req)
        if method == "POST":
            ctype = req.header("content-type").split(";")[0].strip().lower()
            if ctype != "application/json":
                raise HTTPError(415, "POST bodies must be application/json")
        return await self._route(req)

    def _static(self, path: str) -> Response:
        entry = STATIC_FILES.get(path)
        if entry is None:
            if path == "/favicon.ico":
                return Response(204)
            raise HTTPError(404)
        name, ctype = entry
        try:
            data = (STATIC_DIR / name).read_bytes()
        except OSError:
            raise HTTPError(404, f"{name} is missing from {STATIC_DIR}") from None
        return Response(200, data, {"Content-Type": ctype})

    _ROUTES: list[tuple[str, re.Pattern, str]] = [
        ("GET", re.compile(r"^/api/info$"), "r_info"),
        ("GET", re.compile(r"^/api/sessions$"), "r_sessions"),
        ("POST", re.compile(r"^/api/sessions$"), "r_create"),
        ("GET", re.compile(r"^/api/sessions/(?P<id>[^/]+)$"), "r_session"),
        ("POST", re.compile(r"^/api/sessions/(?P<id>[^/]+)/messages$"), "r_message"),
        ("GET", re.compile(r"^/api/agents$"), "r_agents"),
        ("POST", re.compile(r"^/api/agents/(?P<id>[^/]+)/cancel$"), "r_cancel"),
        ("GET", re.compile(r"^/api/board$"), "r_board"),
        ("GET", re.compile(r"^/api/approvals$"), "r_approvals"),
        ("POST", re.compile(r"^/api/approvals/(?P<id>[^/]+)$"), "r_approve"),
    ]

    async def _route(self, req: Request) -> Response:
        allowed = False
        for method, pattern, handler in self._ROUTES:
            m = pattern.match(req.path)
            if m is None:
                continue
            allowed = True
            if method == req.method or (method == "GET" and req.method == "HEAD"):
                return await getattr(self, handler)(req, **m.groupdict())
        raise HTTPError(405 if allowed else 404)

    async def r_info(self, req: Request) -> Response:
        return json_response(self.info())

    async def r_sessions(self, req: Request) -> Response:
        return json_response(self.sessions_list(req.query.get("parent") or None))

    async def r_session(self, req: Request, id: str) -> Response:
        try:
            since = int(req.query.get("since", "0") or 0)
        except ValueError:
            raise HTTPError(400, "since must be an integer") from None
        return json_response(self.session_detail(id, since))

    @staticmethod
    def _prompt(body: dict) -> str:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise HTTPError(400, "prompt must be a non-empty string")
        return prompt

    async def r_create(self, req: Request) -> Response:
        body = req.json()
        preset = body.get("agent")
        if preset is not None and not isinstance(preset, str):
            raise HTTPError(400, "agent must be a preset name")
        title = body.get("title") if isinstance(body.get("title"), str) else None
        return json_response(await self.create_session(self._prompt(body), preset or None, title), 202)

    async def r_message(self, req: Request, id: str) -> Response:
        return json_response(await self.continue_session(id, self._prompt(req.json())), 202)

    async def r_agents(self, req: Request) -> Response:
        found = dict(self._agents)
        agents = self.ctx.get("agents")
        live = getattr(agents, "live", None) if agents is not None else None
        if callable(live):
            try:
                for a in live():
                    found.setdefault(getattr(a, "id", ""), a)
            except Exception:
                log.debug("web: agents.live() failed", exc_info=True)
        return json_response({"agents": [self._agent_info(k, a) for k, a in found.items() if k]})

    async def r_cancel(self, req: Request, id: str) -> Response:
        return json_response(self.cancel_agent(id))

    async def r_board(self, req: Request) -> Response:
        return json_response(await self.board())

    async def r_approvals(self, req: Request) -> Response:
        return json_response({"approvals": [p.to_dict() for p in self._approvals.values()]})

    async def r_approve(self, req: Request, id: str) -> Response:
        verdict = req.json().get("verdict")
        return json_response(self.resolve_approval(id, str(verdict)))

    async def _write(self, writer: asyncio.StreamWriter, resp: Response, keep_alive: bool,
                     head: bool = False) -> None:
        headers = dict(SECURITY_HEADERS)
        headers.update(resp.headers)
        headers["Content-Length"] = str(len(resp.body))
        headers["Connection"] = "keep-alive" if keep_alive else "close"
        lines = [f"HTTP/1.1 {resp.status} {REASONS.get(resp.status, 'Status')}"]
        lines += [f"{k}: {v}" for k, v in headers.items()]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("iso-8859-1"))
        if not head and resp.body:
            writer.write(resp.body)
        await writer.drain()

    async def _sse(self, writer: asyncio.StreamWriter) -> None:
        headers = dict(SECURITY_HEADERS)
        headers.update({"Content-Type": "text/event-stream; charset=utf-8", "Connection": "close",
                        "X-Accel-Buffering": "no"})
        head = ["HTTP/1.1 200 OK"] + [f"{k}: {v}" for k, v in headers.items()]
        client = _Client(self.config.sse_queue)
        self._clients.add(client)
        try:
            writer.write(("\r\n".join(head) + "\r\n\r\n").encode("iso-8859-1"))
            hello = {"time": time.time(), "approvals": [p.to_dict() for p in self._approvals.values()]}
            writer.write(f"retry: 2000\nevent: hello\ndata: {dumps(hello)}\n\n".encode("utf-8"))
            await writer.drain()
            while self._server is not None:
                try:
                    frame = await asyncio.wait_for(client.queue.get(), self.config.sse_ping)
                except asyncio.TimeoutError:
                    frame = b": ping\n\n"
                if frame is None or client.overflow:
                    if client.overflow and self._server is not None:
                        writer.write(b"event: resync\ndata: {}\n\n")
                        await writer.drain()
                    return
                writer.write(frame)
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            return
        finally:
            self._clients.discard(client)


class Plugin(_Plugin):
    """Local web UI and HTTP API (service ``web``)."""

    name = "web"
    requires: tuple[str, ...] = ()
    provides = ("web",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        settings = self.ctx.get("settings")
        if settings is not None and not isinstance(self.config, Config):
            for key in ("host", "port"):
                try:
                    v = settings.get(f"web.{key}")
                except Exception:
                    v = None
                if v is not None:
                    setattr(cfg, key, v)
        self.config = cfg
        server = WebServer(self.ctx, cfg)
        self.server = server
        self.ctx.provide("web", server)
        self.ctx.on("session/event", server.on_session_event)
        self.ctx.on("board/event", server.on_board_event)
        self.ctx.on("llm/stream", server.on_stream)
        self.ctx.on("agent/start", server.on_agent_start)
        self.ctx.on("agent/finish", server.on_agent_finish)
        if cfg.register_asker:
            self._register_asker(server)
        self.ctx.effect(server.stop)  # undone after the start task is cancelled
        if cfg.autostart:
            self.ctx.task(self._autostart(server), name="web-server")

    async def _autostart(self, server: WebServer) -> None:
        try:
            await server.start()
        except Exception as e:
            log.error("web: could not start: %s", e)

    def _register_asker(self, server: WebServer) -> None:
        approval = self.ctx.get("approval")
        set_asker = getattr(approval, "set_asker", None) if approval is not None else None
        if not callable(set_asker):
            return
        previous = getattr(approval, "asker", None)
        undo = set_asker(server.ask)
        if callable(undo):
            self.ctx.effect(undo)
        else:
            def restore() -> None:
                try:
                    set_asker(previous)
                except Exception:
                    log.debug("web: could not restore the previous asker", exc_info=True)
            self.ctx.effect(restore)
