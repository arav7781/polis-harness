"""Tests for polis.plugins.mcp against tests/plugins/fake_mcp_server.py."""

from __future__ import annotations

import asyncio
import os
import sys

from polis.kernel.services import ToolInvocation
from polis.kernel.types import ToolCall
from polis.plugins import mcp as mcp_mod
from polis.plugins.mcp import MCPService, Plugin, convert_result, parse_server, tool_name
from polis.testing import SimpleTools, make_ctx

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_mcp_server.py")
CMD = [sys.executable, SERVER]
ALL = {"mcp__fake__echo", "mcp__fake__add", "mcp__fake__fail", "mcp__fake__mixed",
       "mcp__fake__sleep", "mcp__fake__crash"}


async def call(tools: SimpleTools, name: str, **args):
    return await tools.execute(ToolInvocation(ToolCall("c1", name, args), tools.get(name)))


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


def test_connect_registers_tools_with_schemas_and_pagination():
    async def main():
        tools = SimpleTools()
        svc = MCPService(tools)
        try:
            names = await svc.connect("fake", CMD)
            assert set(names) == ALL  # page 1 + page 2 (nextCursor followed)
            assert set(tools.tools) == ALL
            echo = tools.get("mcp__fake__echo")
            assert echo.description == "Echo the text back."
            assert echo.parameters["properties"]["text"] == {"type": "string"}
            assert echo.permission == "exec"
            assert echo.meta["mcp_tool"] == "echo"
            # a tool without inputSchema still gets an object schema
            assert tools.get("mcp__fake__mixed").parameters == {"type": "object", "properties": {}}
            info = svc.servers()["fake"]
            assert info["alive"] and info["server_info"]["name"] == "fake-mcp"
            assert info["protocol_version"] == "2025-06-18"
        finally:
            await svc.close_all()
    run(main())


def test_calls_results_and_errors():
    async def main():
        tools = SimpleTools()
        svc = MCPService(tools, permission="read")
        try:
            await svc.connect("fake", CMD)
            assert tools.get("mcp__fake__add").permission == "read"
            # echo first sends a notification, a ping request and stderr output
            r = await call(tools, "mcp__fake__echo", text="hello")
            assert (r.content, r.is_error) == ("hello", False)
            r = await call(tools, "mcp__fake__add", a=2, b=3)
            assert r.content == "5" and not r.is_error
            assert r.meta["mcp_server"] == "fake"
            r = await call(tools, "mcp__fake__fail")
            assert r.is_error and "always fails" in r.content
            r = await call(tools, "mcp__fake__mixed")
            lines = r.content.splitlines()
            assert lines[0] == "first" and lines[-1] == "last"
            assert "[image: image/png, ~6 bytes]" in r.content
            assert "[resource file:///a.txt]\nresource body" in r.content
            assert "[resource file:///b.bin: binary, ~3 bytes]" in r.content
            assert "[resource link: c.txt file:///c.txt]" in r.content
            # JSON-RPC error (unknown tool) becomes an error result
            r = await svc.call("fake", "nope", {})
            assert r.is_error and "Unknown tool" in r.content
            r = await svc.call("missing", "echo", {})
            assert r.is_error
            # concurrent calls are matched by id
            rs = await asyncio.gather(*(svc.call("fake", "add", {"a": i, "b": 1}) for i in range(10)))
            assert [x.content for x in rs] == [str(i + 1) for i in range(10)]
        finally:
            await svc.close_all()
    run(main())


def test_timeout_returns_error():
    async def main():
        tools = SimpleTools()
        svc = MCPService(tools, request_timeout=0.3)
        try:
            await svc.connect("fake", CMD)
            r = await call(tools, "mcp__fake__sleep", seconds=0.6)
            assert r.is_error and "timed out" in r.content
            # the late response (unknown id) is dropped; the server is still usable
            await asyncio.sleep(0.5)
            r = await svc.call("fake", "add", {"a": 1, "b": 1})
            assert r.content == "2"
        finally:
            await svc.close_all()
    run(main())


def test_close_unregisters_and_kills():
    async def main():
        tools = SimpleTools()
        svc = MCPService(tools)
        await svc.connect("fake", CMD)
        proc = svc.server("fake").client.process
        await svc.close("fake")
        assert tools.tools == {}
        assert proc.returncode is not None
        assert "fake" not in svc.servers()
        await svc.close("fake")  # idempotent
    run(main())


def test_crash_gives_error_then_restarts(tmp_path):
    async def main():
        logf = tmp_path / "starts.log"
        tools = SimpleTools()
        svc = MCPService(tools)
        try:
            await svc.connect("fake", CMD, env={"FAKE_MCP_LOG": str(logf)})
            r = await call(tools, "mcp__fake__crash")
            assert r.is_error and "restarted" in r.content
            r = await call(tools, "mcp__fake__echo", text="back")
            assert (r.content, r.is_error) == ("back", False)
            assert svc.server("fake").restarts == 1
            # killed from outside between calls: the next call restarts it
            proc = svc.server("fake").client.process
            proc.kill()
            await proc.wait()
            await asyncio.sleep(0.05)
            r = await call(tools, "mcp__fake__add", a=1, b=2)
            assert r.content == "3"
            assert svc.server("fake").restarts == 2
            assert set(tools.tools) == ALL
            assert len(logf.read_text().splitlines()) == 3
        finally:
            await svc.close_all()
    run(main())


def test_failed_restart_does_not_spin(tmp_path):
    async def main():
        tools = SimpleTools()
        svc = MCPService(tools)
        try:
            await svc.connect("fake", CMD)
            server = svc.server("fake")
            r = await call(tools, "mcp__fake__crash")
            assert r.is_error
            server.cfg.command = [sys.executable, "-c", "import sys; sys.exit(1)"]
            r = await call(tools, "mcp__fake__echo", text="x")
            assert r.is_error and "could not be restarted" in r.content
            r = await call(tools, "mcp__fake__echo", text="x")
            assert r.is_error and "restart failed" in r.content
            # reconnecting works again
            await svc.connect("fake", CMD)
            r = await call(tools, "mcp__fake__add", a=1, b=1)
            assert r.content == "2"
        finally:
            await svc.close_all()
    run(main())


def test_connect_failure_raises_and_leaves_nothing():
    async def main():
        tools = SimpleTools()
        svc = MCPService(tools, startup_timeout=2)
        try:
            await svc.connect("bad", [sys.executable, "-c", "import sys; sys.exit(0)"])
        except ConnectionError:
            pass
        else:
            raise AssertionError("expected a connection error")
        assert svc.servers() == {} and tools.tools == {}
    run(main())


class FakeSettings:
    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def section(self, name: str) -> dict:
        return {}


def test_plugin_setup_from_config_and_settings_and_dispose():
    async def main():
        tools = SimpleTools()
        settings = FakeSettings({"mcp.servers": {
            "fromsettings": {"command": [sys.executable], "args": [SERVER], "permission": "read"},
            "off": {"command": CMD, "enabled": False},
            "broken": {"command": [sys.executable, "-c", "pass"]},
        }})
        root = await make_ctx(tools=tools, settings=settings)
        cfg = Plugin.Config(servers={"fake": {"command": CMD}}, startup_timeout=5)
        child = await root.plugin(Plugin, cfg)
        svc = root.mcp
        assert set(svc.servers()) == {"fake", "fromsettings"}  # broken logged, off skipped
        assert tools.get("mcp__fromsettings__echo").permission == "read"
        assert tools.get("mcp__fake__echo").permission == "exec"
        procs = [svc.server(n).client.process for n in ("fake", "fromsettings")]
        r = await call(tools, "mcp__fromsettings__add", a=4, b=4)
        assert r.content == "8"
        await child.dispose()
        assert tools.tools == {}
        assert all(p.returncode is not None for p in procs)
        assert root.get("mcp") is None
    run(main())


def test_helpers():
    assert tool_name("my.server", "do thing/x") == "mcp__my_server__do_thing_x"
    assert parse_server("x", {"command": "npx -y srv", "args": ["--a"]})["command"] == ["npx", "-y", "srv", "--a"]
    assert parse_server("x", {"command": ["a"], "enabled": False}) is None
    r = convert_result({"content": [], "structuredContent": {"v": 1}, "isError": True})
    assert r.content == '{"v": 1}' and r.is_error
    assert mcp_mod._expand("a${X}b", {"X": "1"}.get) == "a1b"


def test_env_is_scrubbed_and_expanded(monkeypatch):
    monkeypatch.setenv("POLIS_TEST_SECRET", "s3cret")
    svc = MCPService(SimpleTools(), lookup={"TOKEN": "tok"}.get)
    env = svc._env({"A": "${TOKEN}"})
    assert env["A"] == "tok" and "POLIS_TEST_SECRET" not in env
    assert MCPService(SimpleTools(), inherit_env=True)._env({})["POLIS_TEST_SECRET"] == "s3cret"
