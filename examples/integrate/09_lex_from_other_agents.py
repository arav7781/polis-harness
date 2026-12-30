"""(e) Give agents built on other frameworks the same business rules (Lex over MCP).

``python -m polis.lex.mcp_server --db <polis.db> --packs gst`` serves Lex's
tools (``lex_search``, ``lex_get``, ``lex_eval``, ``lex_propose``,
``lex_feedback``, ``lex_lineage``) over MCP stdio. Any MCP client can use
them: LangGraph / LangChain (``langchain-mcp-adapters``), CrewAI
(``MCPServerAdapter``), the OpenAI Agents SDK (``MCPServerStdio``), AutoGen
(``McpWorkbench``), Claude Desktop or Claude Code, your own code. Outside
agents read and evaluate exactly the definitions Polis agents and the
verifier use, and can propose changes (a human steward approves).

This example is the client side in a few lines of standard-library Python,
which is what those adapters do for you.

    python examples/integrate/09_lex_from_other_agents.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


class MCPStdio:
    """Minimal MCP client over stdio (newline-delimited JSON-RPC 2.0)."""

    def __init__(self, command: list[str]):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
        self.next_id = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "langgraph-billing-bot", "version": "1"}})
        self.notify("notifications/initialized")

    def notify(self, method: str, params: dict | None = None) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict) -> dict:
        self.next_id += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method,
                                          "params": params}) + "\n")
        self.proc.stdin.flush()
        while True:
            msg = json.loads(self.proc.stdout.readline())
            if msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    def call(self, tool: str, **args) -> str:
        res = self.request("tools/call", {"name": tool, "arguments": args})
        return "\n".join(b.get("text", "") for b in res["content"] if b.get("type") == "text")

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def main() -> int:
    db = os.path.join(tempfile.mkdtemp(prefix="lex-"), "polis.db")    # in production: the Polis database
    lex = MCPStdio([sys.executable, "-m", "polis.lex.mcp_server", "--db", db, "--packs", "gst"])
    try:
        tools = [t["name"] for t in lex.request("tools/list", {})["tools"]]
        print("Lex tools over MCP:", tools)
        assert {"lex_search", "lex_get", "lex_eval", "lex_propose"} <= set(tools)
        print("search:", lex.call("lex_search", query="invoice number normalise", k=3).splitlines()[0])
        out = json.loads(lex.call("lex_eval", key="gst/normalise_invoice", input={"s": "inv/0042"}))
        print(f"eval {out['ref']} ({out['tier']}) on 'inv/0042' ->", out["value"])
        assert out["value"] == "INV42" and out["tier"] == "governed"
    finally:
        lex.close()
    print("OK 09_lex_from_other_agents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
