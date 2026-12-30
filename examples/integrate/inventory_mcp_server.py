"""Stand-in for an MCP server you already run (inventory lookups), standard library only.

MCP over stdio is newline-delimited JSON-RPC 2.0: ``initialize``,
``tools/list``, ``tools/call``. Any MCP server works the same way with Polis
(one built with the official Python or TypeScript SDK, a vendor's server, an
``npx`` package); this one only exists so the examples run with no installs.
"""

from __future__ import annotations

import json
import sys
import zlib

STOCK = {"SKU-1": 42, "SKU-2": 0, "SKU-3": 7}
TOOLS = [
    {"name": "stock_level", "description": "Units in stock for a SKU.",
     "inputSchema": {"type": "object", "properties": {"sku": {"type": "string"}}, "required": ["sku"]}},
    {"name": "reorder", "description": "Place a reorder request for a SKU (returns a request id).",
     "inputSchema": {"type": "object", "properties": {"sku": {"type": "string"}, "units": {"type": "integer"}},
                     "required": ["sku", "units"]}},
]


def reply(rid, result=None, error=None) -> None:
    msg = {"jsonrpc": "2.0", "id": rid}
    msg.update({"error": error} if error else {"result": result})
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def call(name: str, args: dict) -> dict:
    if name == "stock_level":
        n = STOCK.get(args.get("sku", ""))
        text = f"{args.get('sku')}: {n} units" if n is not None else f"unknown SKU {args.get('sku')}"
        return {"content": [{"type": "text", "text": text}], "isError": n is None}
    if name == "reorder":
        return {"content": [{"type": "text", "text": f"reorder RQ-{zlib.crc32(args['sku'].encode()) % 10000:04d} "
                                                     f"for {args['units']} x {args['sku']} queued"}]}
    return {"content": [{"type": "text", "text": f"no tool {name}"}], "isError": True}


for line in sys.stdin:
    if not line.strip():
        continue
    msg = json.loads(line)
    method, rid = msg.get("method"), msg.get("id")
    if rid is None:                       # notifications need no answer
        continue
    if method == "initialize":
        reply(rid, {"protocolVersion": msg["params"].get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {}}, "serverInfo": {"name": "inventory", "version": "1.0"}})
    elif method == "tools/list":
        reply(rid, {"tools": TOOLS})
    elif method == "tools/call":
        reply(rid, call(msg["params"]["name"], msg["params"].get("arguments") or {}))
    elif method == "ping":
        reply(rid, {})
    else:
        reply(rid, error={"code": -32601, "message": f"method not found: {method}"})
