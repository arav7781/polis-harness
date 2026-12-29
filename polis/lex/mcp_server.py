"""Lex over MCP: the Lex tools for agents outside Polis.

``python -m polis.lex.mcp_server --db PATH [--packs gst[,other]]`` speaks the
Model Context Protocol over stdio: newline-delimited JSON-RPC 2.0 on
stdin/stdout, logs on stderr. It implements

* ``initialize``                -> ``{protocolVersion (the client's, echoed),
                                   capabilities: {tools: {}}, serverInfo:
                                   {name: "polis-lex", version}, instructions}``
* ``notifications/initialized`` (and any other notification): no answer
* ``ping``                      -> ``{}``
* ``tools/list``                -> the six Lex tools with JSON schemas
* ``tools/call``                -> ``{content: [{type: "text", text}],
                                   isError, structuredContent?}``

The tools are the same handlers the ``lex`` plugin gives Polis agents
(``polis.plugins.lex.LexTools``) over the same database, so an outside agent
and a Polis agent read, evaluate and propose the very same definitions. An
outside agent is identified as ``mcp:<clientInfo.name>``; it may pass an
optional ``task_id`` to ``lex_get`` / ``lex_eval`` so that the versions it
used are pinned to (and scored with) that task. It can propose, never
approve.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from types import SimpleNamespace
from typing import Any, Callable, Optional

log = logging.getLogger("polis.lex.mcp_server")

DEFAULT_PROTOCOL = "2025-06-18"
SERVER_NAME = "polis-lex"
INSTRUCTIONS = (
    "Polis Lex: shared, versioned business definitions. Use lex_search to find a definition, "
    "lex_get to read it, lex_eval to apply it exactly as the verifier does, and lex_propose when one "
    "is missing or wrong (a human steward approves proposals). Pass task_id to pin the versions you "
    "used to your task."
)

# JSON-RPC error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700, -32600, -32601, -32602, -32603)


def _version() -> str:
    try:
        import polis
        return str(getattr(polis, "__version__", "0"))
    except Exception:  # pragma: no cover
        return "0"


class LexMCPServer:
    """The protocol logic, independent of the transport: ``handle(msg)``
    returns the response dict, or None for a notification."""

    def __init__(self, service: Any, get_polis: Callable[[], Any] = lambda: None):
        from polis.plugins.lex import Config, LexTools
        self.service = service
        self.handlers = LexTools(lambda: self.service, get_polis, Config())
        self.tools = {t.name: t for t in self.handlers.tools()}
        self.client_name = "client"
        self.client_info: dict = {}
        self.protocol_version = DEFAULT_PROTOCOL
        self.initialized = False
        self.agent = SimpleNamespace(id="mcp:client", identity=None, meta={}, session=None, workspace=None)

    # -- schemas ------------------------------------------------------------
    def tool_list(self) -> list[dict]:
        out = []
        for t in self.tools.values():
            schema = json.loads(json.dumps(t.parameters))
            if t.name in ("lex_get", "lex_eval", "lex_propose", "lex_feedback"):
                schema.setdefault("properties", {})["task_id"] = {
                    "type": "string",
                    "description": "your task or job id; the versions you use are pinned to it"}
            out.append({"name": t.name, "description": t.description, "inputSchema": schema})
        return out

    # -- dispatch -----------------------------------------------------------
    async def handle(self, msg: Any) -> Optional[dict]:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            if isinstance(msg, dict) and "method" not in msg and ("result" in msg or "error" in msg):
                return None  # a response to a request we never send: ignore
            rid = msg.get("id") if isinstance(msg, dict) else None
            return _error(rid, INVALID_REQUEST, "invalid JSON-RPC 2.0 request")
        method = msg["method"]
        params = msg.get("params") or {}
        if "id" not in msg:  # a notification
            if method == "notifications/initialized":
                self.initialized = True
            return None
        rid = msg["id"]
        if not isinstance(params, dict):
            return _error(rid, INVALID_PARAMS, "params must be an object")
        try:
            if method == "initialize":
                return _result(rid, self.initialize(params))
            if method == "ping":
                return _result(rid, {})
            if method == "tools/list":
                return _result(rid, {"tools": self.tool_list()})
            if method == "tools/call":
                return await self.call(rid, params)
            return _error(rid, METHOD_NOT_FOUND, f"method not found: {method}")
        except Exception as e:  # noqa: BLE001
            log.exception("lex mcp: %s failed", method)
            return _error(rid, INTERNAL_ERROR, f"{type(e).__name__}: {e}")

    def initialize(self, params: dict) -> dict:
        pv = params.get("protocolVersion")
        self.protocol_version = pv if isinstance(pv, str) and pv else DEFAULT_PROTOCOL
        info = params.get("clientInfo") or {}
        self.client_info = info if isinstance(info, dict) else {}
        name = str(self.client_info.get("name") or "client").strip() or "client"
        self.client_name = name
        self.agent.id = f"mcp:{name}"
        return {"protocolVersion": self.protocol_version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": _version()},
                "instructions": INSTRUCTIONS}

    async def call(self, rid: Any, params: dict) -> dict:
        name = params.get("name")
        tool = self.tools.get(name) if isinstance(name, str) else None
        if tool is None:
            return _error(rid, INVALID_PARAMS, f"unknown tool: {name}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return _error(rid, INVALID_PARAMS, "arguments must be an object")
        args = dict(args)
        task = args.pop("task_id", None)
        meta = self.agent.meta
        if task:
            meta["lex.task"] = str(task)
        else:
            meta.pop("lex.task", None)
        inv = SimpleNamespace(agent=self.agent, call=SimpleNamespace(name=tool.name, arguments=args),
                              tool=tool, session_id="", workspace=None, meta={})
        try:
            res = await tool.handler(args, inv)
        except Exception as e:  # noqa: BLE001 - a tool failure is a result, not a protocol error
            log.exception("lex mcp: tool %s failed", tool.name)
            return _result(rid, {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                                 "isError": True})
        out: dict = {"content": [{"type": "text", "text": res.content}], "isError": bool(res.is_error)}
        if isinstance(res.data, dict) and not res.is_error:
            out["structuredContent"] = res.data
        return _result(rid, out)


def _result(rid: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _error(rid: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def build_service(db_path: str, packs: Optional[list[str]] = None) -> Any:
    """Open the database (a Polis store file) and the Lex service on it,
    seeding the given packs once."""
    from polis.plugins.lex import LexService, open_db, seed_packs
    db = open_db(db_path)
    svc = LexService(db)
    if packs:
        seed_packs(svc.store, db, packs)
    return svc


async def serve(server: LexMCPServer, read_line: Callable[[], bytes],
                write: Callable[[bytes], None]) -> None:
    """Read requests until EOF, answering each in order."""
    while True:
        line = await asyncio.to_thread(read_line)
        if not line:
            return
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            write(_encode(_error(None, PARSE_ERROR, "parse error")))
            continue
        if isinstance(msg, list):  # a batch (older protocol versions)
            outs = [r for r in [await server.handle(m) for m in msg] if r is not None]
            if outs:
                write(_encode(outs))
            continue
        resp = await server.handle(msg)
        if resp is not None:
            write(_encode(resp))


def _encode(msg: Any) -> bytes:
    return (json.dumps(msg, default=str, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m polis.lex.mcp_server",
                                 description="Serve Polis Lex tools over MCP (stdio).")
    ap.add_argument("--db", required=True, help="the Polis/Lex SQLite file")
    ap.add_argument("--packs", default="", help="packs to seed once, comma separated (e.g. gst)")
    ap.add_argument("--log-level", default="WARNING")
    ns = ap.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=getattr(logging, str(ns.log_level).upper(), logging.WARNING))
    packs = [p.strip() for p in str(ns.packs).split(",") if p.strip()]
    service = build_service(ns.db, packs)
    server = LexMCPServer(service)
    out = sys.stdout.buffer

    def write(data: bytes) -> None:
        out.write(data)
        out.flush()
    try:
        asyncio.run(serve(server, sys.stdin.buffer.readline, write))
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        try:
            service.db.close()
        except Exception:  # pragma: no cover
            pass
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
