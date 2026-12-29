"""Tests for polis.lex.mcp_server: MCP over stdio, spawned as a real process."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("polis.lex.store")
pytest.importorskip("polis.lex.governance")
pytest.importorskip("polis.lex.runtime")

from polis.lex import mcp_server  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[2])


def spawn(db: str, *extra: str) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.Popen([sys.executable, "-m", "polis.lex.mcp_server", "--db", db, *extra],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=ROOT, env=env)


class Rpc:
    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        self.n = 0

    def send(self, msg: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        assert line, self.proc.stderr.read().decode() if self.proc.stderr else "no output"
        resp = json.loads(line)
        assert resp["id"] == self.n
        return resp

    def tool(self, name: str, **args) -> dict:
        resp = self.request("tools/call", {"name": name, "arguments": args})
        return resp["result"]

    def close(self) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        return self.proc.wait(timeout=20)


def test_stdio_round_trip(tmp_path):
    db = str(tmp_path / "lex.db")
    rpc = Rpc(spawn(db, "--packs", "gst"))
    try:
        init = rpc.request("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                          "clientInfo": {"name": "outside-bot", "version": "1"}})["result"]
        assert init["protocolVersion"] == "2025-03-26"
        assert init["capabilities"] == {"tools": {}}
        assert init["serverInfo"]["name"] == "polis-lex"
        rpc.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert rpc.request("ping")["result"] == {}

        tools = {t["name"]: t for t in rpc.request("tools/list")["result"]["tools"]}
        assert set(tools) == {"lex_search", "lex_get", "lex_eval", "lex_propose", "lex_feedback", "lex_lineage"}
        assert tools["lex_eval"]["inputSchema"]["required"] == ["key", "input"]
        assert "task_id" in tools["lex_get"]["inputSchema"]["properties"]

        res = rpc.tool("lex_search", query="normalise invoice number")
        assert not res["isError"] and res["content"][0]["type"] == "text"
        assert "gst/normalise_invoice@1 [governed]" in res["content"][0]["text"]

        res = rpc.tool("lex_eval", key="gst/normalise_invoice", input={"s": "inv/007"}, task_id="job-1")
        assert not res["isError"] and res["structuredContent"]["value"] == "INV7"
        res = rpc.tool("lex_get", key="gst/normalise_invoice")
        body = json.loads(res["content"][0]["text"])
        assert body["key"] == "gst/normalise_invoice" and body["examples"]

        res = rpc.tool("lex_propose", definition={
            "key": "acme/fee", "kind": "function", "title": "Fee",
            "spec": {"params": ["n"], "expr": "n * 2"},
            "examples": [{"name": "two", "input": {"n": 2}, "expect": 4}]}, rationale="needed")
        assert not res["isError"], res
        assert res["structuredContent"]["ok"] and res["structuredContent"]["status"] == "proposed"

        res = rpc.tool("lex_feedback", key="gst/normalise_invoice", useful=True, note="worked")
        assert not res["isError"]
        res = rpc.tool("lex_lineage", key="gst/normalise_invoice")
        assert "job-1" in res["structuredContent"]["tasks"]
        res = rpc.tool("lex_get", key="gst/missing")
        assert res["isError"] and "not found" in res["content"][0]["text"]

        err = rpc.request("tools/call", {"name": "lex_approve", "arguments": {}})
        assert err["error"]["code"] == -32602
        err = rpc.request("resources/list")
        assert err["error"]["code"] == -32601
        rpc.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}})
        assert rpc.request("ping")["result"] == {}
    finally:
        assert rpc.close() == 0

    # the same file, read back in process: author and pins are the outside agent's
    from polis.lex.store import LexStore
    from polis.store import Store
    s = Store(db)
    lex = LexStore(s)
    assert lex.latest("acme/fee").author == "mcp:outside-bot"
    uses = lex.uses(task_id="job-1")
    assert [(u["key"], u["agent_id"]) for u in uses] == [("gst/normalise_invoice", "mcp:outside-bot")]
    assert lex.scores("gst/normalise_invoice", 1)["useful"] == 1
    s.close()


def test_parse_error_and_reseed_is_idempotent(tmp_path):
    db = str(tmp_path / "lex.db")
    rpc = Rpc(spawn(db, "--packs", "gst"))
    try:
        rpc.proc.stdin.write(b"{not json\n")
        rpc.proc.stdin.flush()
        resp = json.loads(rpc.proc.stdout.readline())
        assert resp["error"]["code"] == -32700 and resp["id"] is None
    finally:
        rpc.close()
    rpc = Rpc(spawn(db, "--packs", "gst"))
    try:
        rpc.request("initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "b"}})
        hist = rpc.tool("lex_lineage", key="gst/itc_now")
        assert hist["structuredContent"]["definition"] == "gst/itc_now@1"
    finally:
        rpc.close()


def test_polis_mcp_client_connects(tmp_path):
    """The Polis MCP plugin's client registers the Lex tools as mcp__lex__*."""
    mcp = pytest.importorskip("polis.plugins.mcp")
    from polis.testing import SimpleTools

    async def main():
        tools = SimpleTools()
        svc = mcp.MCPService(tools, inherit_env=True, request_timeout=30, startup_timeout=30, cwd=ROOT)
        names = await svc.connect("lex", [sys.executable, "-m", "polis.lex.mcp_server", "--db",
                                          str(tmp_path / "lex.db"), "--packs", "gst"],
                                  env={"PYTHONPATH": ROOT})
        try:
            assert "mcp__lex__lex_eval" in names
            r = await svc.call("lex", "lex_eval", {"key": "gst/tax", "input": {
                "r": {"igst": 1.0, "cgst": 2.0, "sgst": 3.0}}})
            assert not r.is_error and json.loads(r.content)["value"] == 6.0
        finally:
            await svc.close_all()
    asyncio.run(main())


def test_handle_without_transport(tmp_path):
    """The protocol object can be driven directly (no process)."""
    async def main():
        svc = mcp_server.build_service(str(tmp_path / "x.db"), [])
        server = mcp_server.LexMCPServer(svc)
        assert await server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert server.initialized
        r = await server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r["result"]["protocolVersion"] == mcp_server.DEFAULT_PROTOCOL
        assert server.agent.id == "mcp:client"
        r = await server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                 "params": {"name": "lex_search", "arguments": {}}})
        assert r["result"]["isError"] and "query" in r["result"]["content"][0]["text"]
        r = await server.handle({"id": 3, "method": "ping"})
        assert r["error"]["code"] == -32600
        svc.db.close()
    asyncio.run(main())
