"""MCP client plugin: Model Context Protocol servers over stdio become tools.

Design
------
Each configured server is a child process. We speak JSON-RPC 2.0 to it over
its stdin/stdout, one JSON message per line (the MCP stdio transport):

* ``StdioClient`` owns one process. A reader task reads stdout line by line
  and resolves the future waiting on each response ``id``; server-to-client
  requests are answered (``ping`` -> ``{}``, anything else -> "method not
  found"); notifications are logged and dropped, except
  ``notifications/tools/list_changed`` which triggers a re-list. A second
  task drains stderr into ``logging`` so the pipe never fills up. Every
  request has a timeout (``Config.request_timeout``); on timeout the client
  sends ``notifications/cancelled``. When the process dies, every pending
  request fails with ``MCPConnectionError``.
* ``MCPServer`` is one named server: it runs the handshake (``initialize``
  with protocol version 2025-06-18, then ``notifications/initialized``),
  lists tools (following ``nextCursor``) and registers each as a Polis
  ``Tool`` named ``mcp__<server>__<tool>`` whose parameters are the server's
  ``inputSchema``. A call that dies with the process returns an error result;
  the *next* call restarts the process once (handshake and tool re-sync
  included) and goes on. If that restart fails, calls keep returning errors
  until ``connect`` is called again, so a broken server cannot spin.
* ``MCPService`` (service ``mcp``) holds the servers by name: ``connect``,
  ``close``, ``close_all``, ``call``, ``refresh``, ``servers``.

The plugin connects the servers from ``Config.servers`` and the settings key
``mcp.servers`` at setup, concurrently; a server that fails is logged and
skipped, never crashing the harness. One effect closes every server (and so
unregisters its tools and kills its process) when the plugin is disposed.

Server table (``Config.servers`` or settings ``[mcp.servers.<name>]``)::

    {"command": ["npx", "-y", "some-server"],   # list, or a string (shlex)
     "args": [...],                             # optional, appended (Claude-style)
     "env": {"TOKEN": "${MY_TOKEN}"},           # ${X} -> credentials / os.environ
     "cwd": "...",                              # default: the workspace
     "permission": "exec",                      # default Config.permission
     "timeout": 60,                             # per-request timeout override
     "enabled": true}

The child gets only a small passthrough environment (PATH, HOME, ...) plus
its own ``env``, unless ``Config.inherit_env`` is true, so API keys in the
harness environment do not leak into third-party servers.

Events emitted (own prefix): ``mcp/connected`` (name, tool names),
``mcp/closed`` (name), ``mcp/restarted`` (name), ``mcp/error`` (name, message).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from polis.kernel import Context, Plugin as _BasePlugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import ToolResult
from polis.plugins._proc import exited

log = logging.getLogger("polis.mcp")

PROTOCOL_VERSION = "2025-06-18"
PERMISSIONS = {"read", "write", "exec", "network", "spawn", "memory", "board", "none"}
SAFE_ENV = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "TMPDIR",
            "TEMP", "TMP", "SYSTEMROOT", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "PATHEXT",
            "COMSPEC")
_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_LINE_LIMIT = 64 * 1024 * 1024  # bytes per JSON line


class MCPError(Exception):
    """A JSON-RPC error response from the server."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"MCP error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class MCPConnectionError(ConnectionError):
    """The server process is not running or died while we waited."""


def _version() -> str:
    try:
        import polis
        return str(getattr(polis, "__version__", "0"))
    except Exception:  # pragma: no cover
        return "0"


def tool_name(server: str, tool: str) -> str:
    """The Polis tool name for an MCP tool; characters that model APIs reject
    (anything but letters, digits, ``_`` and ``-``) become ``_``."""
    return f"mcp__{_NAME_RE.sub('_', server)}__{_NAME_RE.sub('_', tool)}"


def convert_result(res: Any) -> ToolResult:
    """Turn a ``tools/call`` result into a ``ToolResult``.

    Text blocks are joined with newlines; images, audio and binary resources
    are summarised (the model cannot read base64); embedded text resources are
    included with their URI. ``isError`` maps to ``is_error``. The raw result
    is kept in ``data``."""
    if not isinstance(res, dict):
        return ToolResult(json.dumps(res, default=str), data=res)
    parts: list[str] = []
    for block in res.get("content") or []:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind in ("image", "audio"):
            data = block.get("data") or ""
            size = len(data) * 3 // 4
            parts.append(f"[{kind}: {block.get('mimeType', 'unknown type')}, ~{size} bytes]")
        elif kind == "resource":
            r = block.get("resource") or {}
            uri = r.get("uri", "?")
            if "text" in r:
                parts.append(f"[resource {uri}]\n{r['text']}")
            else:
                size = len(r.get("blob") or "") * 3 // 4
                parts.append(f"[resource {uri}: {r.get('mimeType', 'binary')}, ~{size} bytes]")
        elif kind == "resource_link":
            label = block.get("name") or block.get("title") or ""
            parts.append(f"[resource link: {label} {block.get('uri', '?')}]".replace("  ", " "))
        else:
            parts.append(f"[{kind or 'unknown'} content]")
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], default=str, ensure_ascii=False))
    return ToolResult("\n".join(parts), is_error=bool(res.get("isError")), data=res)


def _expand(value: str, lookup: Callable[[str], Optional[str]]) -> str:
    return _VAR_RE.sub(lambda m: lookup(m.group(1)) or "", value)


# ---------------------------------------------------------------------------
# transport

class StdioClient:
    """JSON-RPC 2.0 over a child process's stdin/stdout (newline-delimited)."""

    def __init__(self, label: str, command: list[str], env: Optional[dict] = None,
                 cwd: Optional[str] = None, request_timeout: float = 60.0,
                 on_notification: Optional[Callable[[str, dict], Any]] = None):
        self.label = label
        self.command = list(command)
        self.env = env
        self.cwd = cwd
        self.request_timeout = request_timeout
        self.on_notification = on_notification
        self.process: Optional[asyncio.subprocess.Process] = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._tasks: list[asyncio.Task] = []
        self._closing = False
        self.dead_reason: Optional[str] = None

    @property
    def alive(self) -> bool:
        return (self.process is not None and self.process.returncode is None
                and self.dead_reason is None)

    async def start(self) -> None:
        if not self.command:
            raise ValueError(f"MCP server {self.label!r} has no command")
        self.process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, env=self.env, cwd=self.cwd, limit=_LINE_LIMIT)
        self.dead_reason = None
        self._tasks = [asyncio.ensure_future(self._read_stdout()),
                       asyncio.ensure_future(self._drain_stderr())]

    # -- reading ------------------------------------------------------------
    async def _read_stdout(self) -> None:
        assert self.process and self.process.stdout
        reason = "server closed its output"
        try:
            while True:
                try:
                    line = await self.process.stdout.readline()
                except (ValueError, asyncio.LimitOverrunError) as e:
                    reason = f"bad output from server: {e}"
                    break
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("mcp %s: non-JSON output ignored: %.200r", self.label, line)
                    continue
                if isinstance(msg, list):  # a batch (older protocol versions)
                    for m in msg:
                        await self._dispatch(m)
                else:
                    await self._dispatch(msg)
        except asyncio.CancelledError:
            reason = "client closed"
            raise
        except Exception as e:  # pragma: no cover - defensive
            reason = f"reader failed: {e}"
            log.exception("mcp %s: reader failed", self.label)
        finally:
            self._mark_dead(reason)

    async def _dispatch(self, msg: Any) -> None:
        if not isinstance(msg, dict):
            return
        method = msg.get("method")
        mid = msg.get("id")
        if method is None:  # a response
            fut = self._pending.pop(mid, None) if isinstance(mid, int) else None
            if fut is None or fut.done():
                log.debug("mcp %s: response to unknown id %r", self.label, mid)
                return
            if "error" in msg and msg["error"] is not None:
                err = msg["error"] if isinstance(msg["error"], dict) else {"message": str(msg["error"])}
                fut.set_exception(MCPError(int(err.get("code", -32603)), str(err.get("message", "")),
                                           err.get("data")))
            else:
                fut.set_result(msg.get("result"))
        elif mid is not None:  # a request from the server
            if method == "ping":
                await self._send({"jsonrpc": "2.0", "id": mid, "result": {}})
            else:
                await self._send({"jsonrpc": "2.0", "id": mid,
                                  "error": {"code": -32601, "message": f"Method not found: {method}"}})
        else:  # a notification
            log.debug("mcp %s: notification %s", self.label, method)
            if self.on_notification is not None:
                try:
                    r = self.on_notification(method, msg.get("params") or {})
                    if asyncio.iscoroutine(r):
                        await r
                except Exception:
                    log.exception("mcp %s: notification handler failed", self.label)

    async def _drain_stderr(self) -> None:
        assert self.process and self.process.stderr
        try:
            while True:
                line = await self.process.stderr.readline()
                if not line:
                    return
                log.info("mcp %s stderr: %s", self.label, line.decode("utf-8", "replace").rstrip())
        except (asyncio.CancelledError, Exception):
            return

    def _mark_dead(self, reason: str) -> None:
        if self.dead_reason is None:
            self.dead_reason = reason
        pending, self._pending = self._pending, {}
        for fut in pending.values():
            if not fut.done():
                fut.set_exception(MCPConnectionError(f"MCP server {self.label!r}: {self.dead_reason}"))

    # -- writing ------------------------------------------------------------
    async def _send(self, msg: dict) -> None:
        if self.process is None or self.process.stdin is None or self.dead_reason is not None:
            raise MCPConnectionError(f"MCP server {self.label!r} is not running")
        data = (json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        async with self._write_lock:
            try:
                self.process.stdin.write(data)
                await self.process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, RuntimeError) as e:
                self._mark_dead(f"write failed: {e}")
                raise MCPConnectionError(f"MCP server {self.label!r}: {self.dead_reason}") from e

    async def notify(self, method: str, params: Optional[dict] = None) -> None:
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._send(msg)

    async def request(self, method: str, params: Optional[dict] = None,
                      timeout: Optional[float] = None) -> Any:
        if not self.alive:
            raise MCPConnectionError(f"MCP server {self.label!r} is not running"
                                     + (f" ({self.dead_reason})" if self.dead_reason else ""))
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        msg: dict = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._send(msg)
            return await asyncio.wait_for(fut, timeout or self.request_timeout)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            try:
                await self.notify("notifications/cancelled",
                                  {"requestId": rid, "reason": "request timed out"})
            except Exception:
                pass
            raise TimeoutError(f"MCP server {self.label!r}: {method} timed out after "
                               f"{timeout or self.request_timeout}s") from None
        finally:
            self._pending.pop(rid, None)

    # -- shutdown -----------------------------------------------------------
    async def close(self, grace: float = 2.0) -> None:
        """Close stdin, wait for exit, then SIGTERM, then SIGKILL."""
        if self._closing:
            return
        self._closing = True
        p = self.process
        if p is not None and p.returncode is None:
            try:
                if p.stdin is not None:
                    p.stdin.close()
            except Exception:
                pass
            for step in ("wait", "terminate", "kill"):
                try:
                    if step == "terminate":
                        p.terminate()
                    elif step == "kill":
                        p.kill()
                    await asyncio.wait_for(exited(p), grace)
                    break
                except ProcessLookupError:
                    break
                except asyncio.TimeoutError:
                    continue
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        self._mark_dead("client closed")
        if p is not None and p.returncode is None:  # pragma: no cover - last resort
            try:
                p.kill()
                await p.wait()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# one server

@dataclass
class ServerConfig:
    command: list[str]
    env: dict = field(default_factory=dict)
    cwd: Optional[str] = None
    permission: str = "exec"
    timeout: Optional[float] = None


class MCPServer:
    """One named MCP server: process, handshake, tools, restart."""

    def __init__(self, name: str, cfg: ServerConfig, registry: Any, *, request_timeout: float,
                 startup_timeout: float, env: Optional[dict],
                 emit: Callable[..., None] = lambda *a: None):
        self.name = name
        self.cfg = cfg
        self.registry = registry
        self.request_timeout = cfg.timeout or request_timeout
        self.startup_timeout = startup_timeout
        self.env = env
        self.emit = emit
        self.client: Optional[StdioClient] = None
        self.server_info: dict = {}
        self.capabilities: dict = {}
        self.protocol_version: str = ""
        self.mcp_tools: dict[str, dict] = {}        # polis name -> MCP tool dict
        self._unregister: dict[str, Callable[[], Any]] = {}
        self._lock = asyncio.Lock()
        self._restart_failed = False
        self._refresh_task: Optional[asyncio.Task] = None
        self.restarts = 0
        self.closed = False

    @property
    def tool_names(self) -> list[str]:
        return list(self._unregister)

    async def start(self) -> list[str]:
        client = StdioClient(self.name, self.cfg.command, self.env, self.cfg.cwd,
                             self.request_timeout, self._on_notification)
        self.client = client
        await client.start()
        try:
            init = await client.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "polis-harness", "version": _version()},
            }, timeout=self.startup_timeout)
            init = init or {}
            self.protocol_version = str(init.get("protocolVersion", ""))
            if self.protocol_version and self.protocol_version != PROTOCOL_VERSION:
                log.info("mcp %s: server speaks protocol %s (asked %s)", self.name,
                         self.protocol_version, PROTOCOL_VERSION)
            self.server_info = init.get("serverInfo") or {}
            self.capabilities = init.get("capabilities") or {}
            await client.notify("notifications/initialized")
            await self._sync_tools(await self._list_tools())
        except BaseException:
            await client.close()
            raise
        self._restart_failed = False
        return self.tool_names

    async def _list_tools(self) -> list[dict]:
        assert self.client is not None
        tools: list[dict] = []
        cursor: Optional[str] = None
        seen: set = set()
        while True:
            params = {"cursor": cursor} if cursor is not None else {}
            page = await self.client.request("tools/list", params) or {}
            tools.extend(t for t in page.get("tools") or [] if isinstance(t, dict) and t.get("name"))
            cursor = page.get("nextCursor")
            if not cursor or cursor in seen:  # stop on a cursor loop
                return tools
            seen.add(cursor)

    async def _sync_tools(self, tools: list[dict]) -> None:
        wanted: dict[str, dict] = {}
        for t in tools:
            pname = tool_name(self.name, str(t["name"]))
            if pname in wanted:
                log.warning("mcp %s: tool name %s collides after sanitising; skipped", self.name, pname)
                continue
            wanted[pname] = t
        for pname in list(self._unregister):
            if pname not in wanted or wanted[pname] != self.mcp_tools.get(pname):
                self._drop(pname)
        for pname, t in wanted.items():
            if pname in self._unregister:
                continue
            schema = t.get("inputSchema")
            if not isinstance(schema, dict) or not schema:
                schema = {"type": "object", "properties": {}}
            desc = str(t.get("description") or t.get("title") or f"{t['name']} (MCP server {self.name})")
            tool = Tool(pname, desc, schema, self._handler(str(t["name"])), self.cfg.permission,
                        timeout=self.request_timeout + 5,
                        meta={"mcp_server": self.name, "mcp_tool": t["name"],
                              "annotations": t.get("annotations") or {}})
            self._unregister[pname] = self.registry.register(tool)
            self.mcp_tools[pname] = t

    def _drop(self, pname: str) -> None:
        undo = self._unregister.pop(pname, None)
        self.mcp_tools.pop(pname, None)
        if undo is not None:
            try:
                undo()
            except Exception:
                log.exception("mcp %s: unregistering %s failed", self.name, pname)

    def _handler(self, mcp_tool: str) -> Callable[[dict, Any], Awaitable[ToolResult]]:
        async def handler(args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
            return await self.call(mcp_tool, args)
        handler.__name__ = f"mcp_{mcp_tool}"
        return handler

    def _on_notification(self, method: str, params: dict) -> None:
        if method == "notifications/tools/list_changed" and not self.closed:
            if self._refresh_task is None or self._refresh_task.done():
                self._refresh_task = asyncio.ensure_future(self._safe_refresh())

    async def _safe_refresh(self) -> None:
        try:
            await self.refresh()
        except Exception as e:
            log.warning("mcp %s: refreshing tools failed: %s", self.name, e)

    async def refresh(self) -> list[str]:
        if self.client is None or not self.client.alive:
            raise MCPConnectionError(f"MCP server {self.name!r} is not running")
        await self._sync_tools(await self._list_tools())
        return self.tool_names

    async def _ensure_running(self) -> Optional[str]:
        """Restart a dead server once. Returns an error message or None."""
        if self.closed:
            return f"MCP server {self.name!r} is closed"
        if self.client is not None and self.client.alive:
            return None
        async with self._lock:
            if self.client is not None and self.client.alive:
                return None
            if self._restart_failed:
                return (f"MCP server {self.name!r} is down and its restart failed; "
                        f"reconnect it with mcp.connect")
            reason = self.client.dead_reason if self.client else "not started"
            log.warning("mcp %s: server is down (%s); restarting", self.name, reason)
            if self.client is not None:
                await self.client.close()
            try:
                await self.start()
            except Exception as e:
                self._restart_failed = True
                self.emit("mcp/error", self.name, f"restart failed: {e}")
                return f"MCP server {self.name!r} is down and could not be restarted: {e}"
            self.restarts += 1
            self.emit("mcp/restarted", self.name)
            return None

    async def call(self, mcp_tool: str, arguments: Optional[dict]) -> ToolResult:
        meta = {"mcp_server": self.name, "mcp_tool": mcp_tool}
        err = await self._ensure_running()
        if err is not None:
            return ToolResult(err, is_error=True, meta=meta)
        assert self.client is not None
        try:
            res = await self.client.request("tools/call", {"name": mcp_tool, "arguments": arguments or {}})
        except MCPError as e:
            return ToolResult(f"MCP error from {self.name}/{mcp_tool}: {e.message} (code {e.code})",
                              is_error=True, data={"code": e.code, "data": e.data}, meta=meta)
        except MCPConnectionError as e:
            return ToolResult(f"{e}; it will be restarted on the next call", is_error=True, meta=meta)
        except TimeoutError as e:
            return ToolResult(str(e), is_error=True, meta=meta)
        out = convert_result(res)
        out.meta.update(meta)
        return out

    async def close(self) -> None:
        self.closed = True
        for pname in list(self._unregister):
            self._drop(pname)
        if self._refresh_task is not None:
            self._refresh_task.cancel()
        if self.client is not None:
            await self.client.close()

    def info(self) -> dict:
        return {"name": self.name, "command": list(self.cfg.command),
                "alive": bool(self.client and self.client.alive), "tools": self.tool_names,
                "server_info": self.server_info, "protocol_version": self.protocol_version,
                "permission": self.cfg.permission, "restarts": self.restarts}


# ---------------------------------------------------------------------------
# the service

class MCPService:
    """Service ``mcp``: named stdio MCP servers whose tools are Polis tools."""

    def __init__(self, registry: Any, *, permission: str = "exec", request_timeout: float = 60.0,
                 startup_timeout: float = 30.0, inherit_env: bool = False,
                 env_passthrough: tuple[str, ...] | list[str] = SAFE_ENV,
                 cwd: Optional[str] = None,
                 lookup: Optional[Callable[[str], Optional[str]]] = None,
                 emit: Callable[..., None] = lambda *a: None):
        self.registry = registry
        self.permission = permission if permission in PERMISSIONS else "exec"
        self.request_timeout = request_timeout
        self.startup_timeout = startup_timeout
        self.inherit_env = inherit_env
        self.env_passthrough = tuple(env_passthrough)
        self.cwd = cwd
        self.lookup = lookup or os.environ.get
        self.emit = emit
        self._servers: dict[str, MCPServer] = {}

    def _env(self, extra: Optional[dict]) -> dict:
        base = dict(os.environ) if self.inherit_env else {
            k: os.environ[k] for k in self.env_passthrough if k in os.environ}
        for k, v in (extra or {}).items():
            base[str(k)] = _expand(str(v), self.lookup)
        return base

    async def connect(self, name: str, command: list[str] | str, env: Optional[dict] = None, *,
                      permission: Optional[str] = None, cwd: Optional[str] = None,
                      timeout: Optional[float] = None) -> list[str]:
        """Start a server, handshake, register its tools; returns their Polis names.
        Connecting a name that exists closes the old server first."""
        argv = shlex.split(command) if isinstance(command, str) else [str(c) for c in command]
        perm = permission or self.permission
        if perm not in PERMISSIONS:
            log.warning("mcp %s: unknown permission %r; using 'exec'", name, perm)
            perm = "exec"
        if name in self._servers:
            await self.close(name)
        server = MCPServer(name, ServerConfig(argv, dict(env or {}), cwd or self.cwd, perm, timeout),
                           self.registry, request_timeout=self.request_timeout,
                           startup_timeout=self.startup_timeout, env=self._env(env), emit=self.emit)
        self._servers[name] = server
        try:
            names = await server.start()
        except BaseException:
            self._servers.pop(name, None)
            await server.close()
            raise
        log.info("mcp %s: connected (%d tools)", name, len(names))
        self.emit("mcp/connected", name, list(names))
        return names

    async def close(self, name: str) -> None:
        server = self._servers.pop(name, None)
        if server is None:
            return
        await server.close()
        self.emit("mcp/closed", name)

    async def close_all(self) -> None:
        await asyncio.gather(*(self.close(n) for n in list(self._servers)), return_exceptions=True)

    async def call(self, name: str, tool: str, arguments: Optional[dict] = None) -> ToolResult:
        server = self._servers.get(name)
        if server is None:
            return ToolResult(f"no MCP server named {name!r}", is_error=True)
        return await server.call(tool, arguments)

    async def refresh(self, name: str) -> list[str]:
        return await self._servers[name].refresh()

    def server(self, name: str) -> Optional[MCPServer]:
        return self._servers.get(name)

    def servers(self) -> dict[str, dict]:
        return {n: s.info() for n, s in self._servers.items()}


def parse_server(name: str, raw: Any) -> Optional[dict]:
    """Normalise one server table to connect() kwargs, or None if disabled."""
    if isinstance(raw, (list, str)):
        raw = {"command": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"MCP server {name!r}: expected a table, got {type(raw).__name__}")
    if raw.get("enabled", True) is False:
        return None
    cmd = raw.get("command")
    argv = shlex.split(cmd) if isinstance(cmd, str) else [str(c) for c in (cmd or [])]
    argv += [str(a) for a in raw.get("args") or []]
    if not argv:
        raise ValueError(f"MCP server {name!r} has no command")
    return {"command": argv, "env": dict(raw.get("env") or {}), "permission": raw.get("permission"),
            "cwd": raw.get("cwd"), "timeout": raw.get("timeout")}


# ---------------------------------------------------------------------------
# the plugin

class Plugin(_BasePlugin):
    name = "mcp"
    requires = ("tools",)
    provides = ("mcp",)

    @dataclass
    class Config:
        servers: dict = field(default_factory=dict)  # {name: {command, args, env, permission, enabled}}
        permission: str = "exec"
        request_timeout: float = 60.0
        startup_timeout: float = 30.0
        inherit_env: bool = False
        env_passthrough: list = field(default_factory=lambda: list(SAFE_ENV))

    async def setup(self) -> None:
        ctx: Context = self.ctx
        cfg = self.config if isinstance(self.config, Plugin.Config) else Plugin.Config(**(self.config or {}))
        settings = ctx.get("settings")
        creds = ctx.get("credentials")

        def lookup(var: str) -> Optional[str]:
            if creds is not None:
                try:
                    v = creds.get(var)
                    if v:
                        return v
                except Exception:
                    pass
            return os.environ.get(var)

        workspace = getattr(ctx.root(), "workspace", None)
        service = MCPService(ctx.require("tools"), permission=cfg.permission,
                             request_timeout=cfg.request_timeout, startup_timeout=cfg.startup_timeout,
                             inherit_env=cfg.inherit_env, env_passthrough=cfg.env_passthrough,
                             cwd=workspace, lookup=lookup, emit=ctx.emit)
        self.service = service
        ctx.provide("mcp", service)
        ctx.effect(service.close_all)

        servers: dict = {}
        if settings is not None:
            try:
                servers.update(settings.get("mcp.servers", {}) or {})
            except Exception:
                log.exception("mcp: reading settings mcp.servers failed")
        servers.update(cfg.servers or {})

        async def one(name: str, raw: Any) -> None:
            try:
                kw = parse_server(name, raw)
                if kw is None:
                    return
                await service.connect(name, **kw)
            except Exception as e:
                log.error("mcp %s: could not connect: %s", name, e)
                ctx.emit("mcp/error", name, str(e))

        if servers:
            await asyncio.gather(*(one(n, r) for n, r in servers.items()))
