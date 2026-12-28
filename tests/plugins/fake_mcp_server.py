"""A tiny MCP server over stdio, used by tests/plugins/test_mcp.py.

Newline-delimited JSON-RPC 2.0 on stdin/stdout, standard library only. It
implements ``initialize``, ``tools/list`` (paginated: two pages joined by a
cursor) and ``tools/call`` for these tools:

* ``echo(text)``   returns the text; first sends a log notification, a
                   server-to-client ``ping`` request and a stderr line, so the
                   client has to skip/answer those before the response
* ``add(a, b)``    returns the sum as text
* ``fail()``       returns a result with ``isError: true``
* ``mixed()``      returns text, image, embedded resource and resource_link blocks
* ``sleep(seconds)`` sleeps, for timeout tests
* ``crash()``      exits the process without answering

Environment: ``FAKE_MCP_LOG`` names a file to which each started process
appends one line (``start <pid>``), so tests can count restarts.
"""

from __future__ import annotations

import json
import os
import sys
import time

PAGE1 = [
    {"name": "echo", "description": "Echo the text back.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "add", "description": "Add two numbers.",
     "inputSchema": {"type": "object",
                     "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                     "required": ["a", "b"]}},
]
PAGE2 = [
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mixed", "description": "Returns several content block kinds."},  # no inputSchema
    {"name": "sleep", "description": "Sleep for a while.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}}},
    {"name": "crash", "description": "Kill the server.", "inputSchema": {"type": "object", "properties": {}}},
]

_next_id = 1000


def send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def result(rid, res: dict) -> None:
    send({"jsonrpc": "2.0", "id": rid, "result": res})


def error(rid, code: int, message: str) -> None:
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})


def text(s: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": s}], "isError": is_error}


def wait_for_response(want_id: int) -> None:
    """Read lines until the client answers our request ``want_id``."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("id") == want_id and "method" not in msg:
            return
        handle(msg)  # anything else is handled as usual


def call_tool(rid, name: str, args: dict) -> None:
    global _next_id
    if name == "echo":
        send({"jsonrpc": "2.0", "method": "notifications/message",
              "params": {"level": "info", "data": "echoing"}})
        _next_id += 1
        send({"jsonrpc": "2.0", "id": _next_id, "method": "ping"})
        wait_for_response(_next_id)
        print("fake server: echo called", file=sys.stderr, flush=True)
        result(rid, text(str(args.get("text", ""))))
    elif name == "add":
        result(rid, text(str(args["a"] + args["b"])))
    elif name == "fail":
        result(rid, text("this tool always fails", is_error=True))
    elif name == "mixed":
        result(rid, {"content": [
            {"type": "text", "text": "first"},
            {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
            {"type": "resource", "resource": {"uri": "file:///a.txt", "mimeType": "text/plain",
                                              "text": "resource body"}},
            {"type": "resource", "resource": {"uri": "file:///b.bin", "blob": "AAAA"}},
            {"type": "resource_link", "uri": "file:///c.txt", "name": "c.txt"},
            {"type": "text", "text": "last"},
        ]})
    elif name == "sleep":
        time.sleep(float(args.get("seconds", 1)))
        result(rid, text("slept"))
    elif name == "crash":
        sys.stdout.flush()
        os._exit(3)
    else:
        error(rid, -32602, f"Unknown tool: {name}")


def handle(msg: dict) -> None:
    method = msg.get("method")
    rid = msg.get("id")
    if method is None:
        return  # a response we did not wait for
    if rid is None:
        return  # notifications (initialized, cancelled) need no answer
    params = msg.get("params") or {}
    if method == "initialize":
        result(rid, {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                     "capabilities": {"tools": {"listChanged": False}},
                     "serverInfo": {"name": "fake-mcp", "version": "0.0.1"}})
    elif method == "tools/list":
        cursor = params.get("cursor")
        if cursor is None:
            result(rid, {"tools": PAGE1, "nextCursor": "page2"})
        elif cursor == "page2":
            result(rid, {"tools": PAGE2})
        else:
            error(rid, -32602, "bad cursor")
    elif method == "tools/call":
        call_tool(rid, params.get("name", ""), params.get("arguments") or {})
    elif method == "ping":
        result(rid, {})
    else:
        error(rid, -32601, f"Method not found: {method}")


def main() -> None:
    log = os.environ.get("FAKE_MCP_LOG")
    if log:
        with open(log, "a") as f:
            f.write(f"start {os.getpid()}\n")
    for line in sys.stdin:
        line = line.strip()
        if line:
            handle(json.loads(line))


if __name__ == "__main__":
    main()
