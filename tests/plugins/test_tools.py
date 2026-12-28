"""Tests for polis.plugins.tools: registry, schema building, guarded pipeline."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Literal, Optional

import pytest

from polis.kernel import Context, Plugin
from polis.kernel.services import Tool, ToolDenied, ToolInvocation
from polis.kernel.types import AgentSpec, ApprovalRequest, Decision, ToolCall, ToolResult
from polis.plugins import tools as tools_mod
from polis.plugins.tools import (Config, DuplicateTool, ToolRegistry, parse_docstring, tool,
                                 tool_from_function, validate_args)
from polis.testing import fake_plugin


def run(coro):
    return asyncio.run(coro)


async def harness(config: Optional[dict] = None, **services) -> Context:
    root = Context()
    root.workspace = None  # type: ignore[attr-defined]
    if services:
        await root.plugin(fake_plugin(**services))
    await root.plugin(tools_mod.Plugin, Config(**(config or {})))
    return root


def echo_tool(name: str = "echo", **kw) -> Tool:
    return Tool(name, "Echo text.", {"type": "object", "properties": {"text": {"type": "string"}},
                                     "required": ["text"]},
                lambda args, inv: args["text"], **kw)


def inv_for(_name: str, agent=None, **args) -> ToolInvocation:
    return ToolInvocation(ToolCall("c1", _name, args), None, agent, "ses_1")


class RecordingApproval:
    def __init__(self, verdict="allow", reason=""):
        self.verdict, self.reason = verdict, reason
        self.requests: list[ApprovalRequest] = []

    async def check(self, req: ApprovalRequest) -> Decision:
        self.requests.append(req)
        return Decision(self.verdict, self.reason, "fake")


# -- pipeline ----------------------------------------------------------------

def test_pipeline_order_and_events():
    async def main():
        order: list[str] = []
        approval = RecordingApproval()
        orig_check = approval.check

        async def check(req):
            order.append("approval")
            return await orig_check(req)
        approval.check = check  # type: ignore[method-assign]
        root = await harness(approval=approval)
        tools = root.tools

        def handler(args, inv):
            order.append("handler")
            return "out"
        tools.register(Tool("t", "d", {"type": "object", "properties": {}}, handler, "read"))

        async def pre(inv, nxt):
            order.append("pre")
            return await nxt(inv)

        async def ex(inv, nxt):
            order.append("execute>")
            r = await nxt(inv)
            order.append("<execute")
            return r

        async def post(pair, nxt):
            order.append("post")
            inv, res = pair
            return ToolResult(res.content + "!", meta={"post": True})

        called = []
        root.on("tools/pre-execute", pre)
        root.on("tools/execute", ex)
        root.on("tools/post-execute", post)
        root.on("tools/called", lambda inv, res, el: called.append((inv.call.name, res.content, el)))
        agent = SimpleNamespace(id="agent_1", spec=AgentSpec(), workspace="/tmp/ws",
                                session=SimpleNamespace(id="ses_9"))
        res = await tools.execute(ToolInvocation(ToolCall("c", "t", {}), None, agent))
        assert res.content == "out!" and not res.is_error
        assert order == ["pre", "approval", "execute>", "handler", "<execute", "post"]
        assert approval.requests[0].tool == "t"
        assert approval.requests[0].permission == "read"
        assert approval.requests[0].agent_id == "agent_1"
        assert approval.requests[0].session_id == "ses_9"
        assert called[0][0] == "t" and called[0][1] == "out!" and called[0][2] >= 0
    run(main())


def test_pre_execute_rewrites_arguments_and_name():
    async def main():
        root = await harness()
        root.tools.register(echo_tool())

        async def rewrite(inv, nxt):
            if inv.call.name == "say":  # an alias
                inv.call = ToolCall(inv.call.id, "echo", dict(inv.call.arguments))
            inv.call.arguments["text"] = inv.call.arguments["text"].upper()
            return await nxt(inv)
        root.on("tools/pre-execute", rewrite)
        r = await root.tools.execute(inv_for("say", text="hi"))
        assert r.content == "HI" and not r.is_error
    run(main())


def test_pre_execute_can_deny_or_short_circuit():
    async def main():
        root = await harness()
        root.tools.register(echo_tool())
        ran = []
        root.tools.register(Tool("boom", "d", {}, lambda a, i: ran.append(1)))

        def guard(inv, nxt):
            if inv.call.name == "boom":
                raise ToolDenied("hook says no")
            if inv.call.arguments.get("text") == "cached":
                return ToolResult("from cache")
            return nxt(inv)
        root.on("tools/pre-execute", guard)
        r = await root.tools.execute(inv_for("boom"))
        assert r.is_error and r.content == "denied: hook says no" and not ran
        r = await root.tools.execute(inv_for("echo", text="cached"))
        assert r.content == "from cache"
    run(main())


def test_approval_denies_and_absent_allows():
    async def main():
        approval = RecordingApproval("deny", "exec needs a human")
        root = await harness(approval=approval)
        ran = []
        root.tools.register(Tool("sh", "d", {}, lambda a, i: ran.append(1) or "ran", "exec"))
        r = await root.tools.execute(inv_for("sh"))
        assert r.is_error and r.content == "denied: exec needs a human" and not ran
        assert approval.requests[0].permission == "exec"
        approval.verdict = "ask"  # unresolved ask is a deny
        approval.reason = ""
        r = await root.tools.execute(inv_for("sh"))
        assert r.is_error and r.content.startswith("denied:")

        bare = await harness()  # no approval service: allowed
        bare.tools.register(Tool("sh", "d", {}, lambda a, i: "ran", "exec"))
        assert (await bare.tools.execute(inv_for("sh"))).content == "ran"
    run(main())


def test_timeouts_async_and_sync():
    async def main():
        root = await harness({"default_timeout": 0.2})

        async def slow(args, inv):
            await asyncio.sleep(5)

        def slow_sync(args, inv):
            time.sleep(0.5)
            return "late"
        root.tools.register(Tool("slow", "d", {}, slow))
        root.tools.register(Tool("slow_sync", "d", {}, slow_sync, timeout=0.05))
        root.tools.register(Tool("quick", "d", {}, slow, timeout=0.1))
        t0 = time.monotonic()
        r = await root.tools.execute(inv_for("slow"))
        assert r.is_error and r.content == "timed out after 0.2s" and r.meta["timed_out"]
        r = await root.tools.execute(inv_for("slow_sync"))
        assert r.is_error and r.content == "timed out after 0.05s"
        r = await root.tools.execute(inv_for("quick"))
        assert r.content == "timed out after 0.1s"
        assert time.monotonic() - t0 < 2
    run(main())


def test_exceptions_become_error_results():
    async def main():
        root = await harness()

        def bad(args, inv):
            raise ValueError("nope")

        async def bad_async(args, inv):
            raise KeyError("k")

        async def denies(args, inv):
            raise ToolDenied("outside workspace")
        root.tools.register(Tool("bad", "d", {}, bad))
        root.tools.register(Tool("bad_async", "d", {}, bad_async))
        root.tools.register(Tool("denies", "d", {}, denies))
        r = await root.tools.execute(inv_for("bad"))
        assert r.is_error and r.content == "ToolError: ValueError: nope"
        r = await root.tools.execute(inv_for("bad_async"))
        assert r.is_error and r.content == "ToolError: KeyError: 'k'"
        r = await root.tools.execute(inv_for("denies"))
        assert r.is_error and r.content == "denied: outside workspace"

        def broken_post(pair, nxt):
            raise RuntimeError("spill failed")
        root.tools.register(echo_tool())
        root.on("tools/post-execute", broken_post)
        r = await root.tools.execute(inv_for("echo", text="ok"))
        assert r.content == "ok" and "spill failed" in r.meta["post_execute_error"]
    run(main())


def test_return_conversion_and_cap():
    async def main():
        root = await harness({"max_result_chars": 100})
        root.tools.register(Tool("obj", "d", {}, lambda a, i: {"n": 1, "xs": [1, 2]}))
        root.tools.register(Tool("res", "d", {}, lambda a, i: ToolResult("r", data=5)))
        root.tools.register(Tool("big", "d", {}, lambda a, i: "a" * 50 + "b" * 1000 + "z" * 50))
        r = await root.tools.execute(inv_for("obj"))
        assert r.content == '{"n": 1, "xs": [1, 2]}' and r.data == {"n": 1, "xs": [1, 2]}
        r = await root.tools.execute(inv_for("res"))
        assert r.content == "r" and r.data == 5
        r = await root.tools.execute(inv_for("big"))
        assert len(r.content) <= 100
        assert r.meta["truncated"] and r.meta["original_chars"] == 1100
        assert r.content.startswith("a") and r.content.endswith("z") and "truncated" in r.content
    run(main())


def test_unknown_tool_suggests_close_names():
    async def main():
        root = await harness()
        root.tools.register(echo_tool("read_file"))
        root.tools.register(echo_tool("write_file"))
        r = await root.tools.execute(inv_for("read_fil", text="x"))
        assert r.is_error and "unknown tool 'read_fil'" in r.content and "read_file" in r.content
        r = await root.tools.execute(inv_for("zzzzzz"))
        assert "Available tools: read_file, write_file" in r.content
    run(main())


def test_agent_allowlist_is_enforced():
    async def main():
        root = await harness()
        root.tools.register(echo_tool("fs_read"))
        root.tools.register(echo_tool("fs_write"))
        agent = SimpleNamespace(id="a", spec=AgentSpec(tools=["fs_r*"]), workspace=None, session=None)
        r = await root.tools.execute(inv_for("fs_write", agent, text="x"))
        assert r.is_error and "not available to this agent" in r.content and "fs_read" in r.content
        r = await root.tools.execute(inv_for("fs_read", agent, text="x"))
        assert r.content == "x"
    run(main())


def test_validation_errors():
    async def main():
        root = await harness()
        ran = []
        schema = {"type": "object", "properties": {
            "path": {"type": "string"}, "n": {"type": "integer"},
            "mode": {"enum": ["a", "b"]}, "tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["path"], "additionalProperties": False}
        root.tools.register(Tool("t", "d", schema, lambda a, i: ran.append(a) or "ok"))
        r = await root.tools.execute(inv_for("t", n="3", mode="c", tags=["x", 1], extra=1))
        assert r.is_error and not ran
        for frag in ("path: missing required", "n: expected integer, got string",
                     "mode: must be one of", "tags[1]: expected string", "extra: unexpected argument",
                     "Expected parameters"):
            assert frag in r.content, frag
        r = await root.tools.execute(inv_for("t", path="p", n=2.0, mode=None))  # null optional dropped
        assert r.content == "ok" and ran[-1] == {"path": "p", "n": 2}
        assert validate_args({"x": True}, {"properties": {"x": {"type": "integer"}}}) \
            == ["x: expected integer, got boolean"]
        # arguments sent as a JSON string are parsed
        inv = ToolInvocation(ToolCall("c", "t", '{"path": "q"}'), None)  # type: ignore[arg-type]
        assert (await root.tools.execute(inv)).content == "ok"
    run(main())


# -- registry ------------------------------------------------------------------

def test_specs_wildcards_and_ordering():
    reg = ToolRegistry()
    for n in ("zeta", "fs_write", "alpha", "fs_read", "memory_get"):
        reg.register(echo_tool(n))
    assert [s.name for s in reg.specs()] == ["alpha", "fs_read", "fs_write", "memory_get", "zeta"]
    assert [s.name for s in reg.specs(["fs_*", "zeta", "nope"])] == ["fs_read", "fs_write", "zeta"]
    assert [s.name for s in reg.specs([])] == []
    assert len(reg.specs(["*"])) == 5
    assert reg.specs(["alpha"])[0].parameters["required"] == ["text"]


def test_register_duplicates_replace_and_unregister():
    reg = ToolRegistry()
    a, b = echo_tool("x"), echo_tool("x")
    un_a = reg.register(a)
    with pytest.raises(DuplicateTool):
        reg.register(b)
    un_b = reg.register(b, replace=True)
    assert reg.get("x") is b
    un_b()
    assert reg.get("x") is a  # the shadowed tool comes back
    un_b()  # idempotent
    un_a()
    assert reg.get("x") is None and len(reg) == 0


def test_unregister_on_dispose():
    async def main():
        root = await harness()

        class MyTools(Plugin):
            name = "my_tools"

            def setup(self):
                self.ctx.effect(self.ctx.tools.register(echo_tool("mine")))

                @tool
                def other(text: str) -> str:
                    """Other."""
                    return text
                self.ctx.tools.register(other, ctx=self.ctx)
        child = await root.plugin(MyTools)
        assert root.tools.names() == ["mine", "other"]
        await child.dispose()
        assert root.tools.names() == []
        await root.dispose()
        assert root.get("tools") is None
    run(main())


# -- schema from functions ---------------------------------------------------------

def test_schema_generation_from_function():
    def search(query: str, limit: int = 10, ratio: float = 0.5, exact: bool = False,
               tags: list[str] = [], opts: dict = {}, mode: Literal["fast", "deep"] = "fast",
               since: Optional[str] = None, inv=None) -> str:
        """Search the corpus for a query.

        Longer explanation that is not part of the description.

        Args:
            query: The text to look for.
            limit (int): Maximum number of hits,
                counted after filtering.
            mode: Search strategy.

        Returns:
            The hits.
        """
        return query

    t = tool_from_function(search, permission="read", timeout=3)
    assert t.name == "search" and t.permission == "read" and t.timeout == 3
    assert t.description == "Search the corpus for a query."
    p = t.parameters
    assert p["required"] == ["query"] and p["additionalProperties"] is False
    props = p["properties"]
    assert "inv" not in props
    assert props["query"] == {"type": "string", "description": "The text to look for."}
    assert props["limit"]["type"] == "integer" and props["limit"]["default"] == 10
    assert props["limit"]["description"] == "Maximum number of hits, counted after filtering."
    assert props["ratio"]["type"] == "number" and props["exact"]["type"] == "boolean"
    assert props["tags"] == {"type": "array", "items": {"type": "string"}, "default": []}
    assert props["opts"]["type"] == "object"
    assert props["mode"]["enum"] == ["fast", "deep"] and props["mode"]["type"] == "string"
    assert props["since"] == {"type": "string"}

    def needs_opt(x: Optional[int]) -> str:
        return str(x)
    assert "required" not in tool_from_function(needs_opt).parameters


def test_decorator_sync_async_and_inv_injection():
    async def main():
        root = await harness()
        seen = {}

        @tool(name="add", permission="none")
        def add(a: int, b: int = 1, inv=None) -> int:
            """Add numbers."""
            seen["inv"] = inv
            seen["thread"] = threading.current_thread().name
            return a + b

        @tool
        async def greet(name: str) -> dict:
            """Greet someone."""
            await asyncio.sleep(0)
            return {"hello": name}

        assert add(2, 3) == 5  # the function stays callable
        root.tools.register(add)
        root.tools.register(greet.tool)
        r = await root.tools.execute(inv_for("add", a=2))
        assert r.content == "3" and r.data == 3
        assert isinstance(seen["inv"], ToolInvocation) and seen["inv"].call.name == "add"
        assert seen["thread"] != threading.main_thread().name  # sync ran in a worker thread
        r = await root.tools.execute(inv_for("greet", name="Ada"))
        assert r.content == '{"hello": "Ada"}'
        r = await root.tools.call("greet", {"name": "Bo"})
        assert r.data == {"hello": "Bo"}
    run(main())


def test_parse_docstring_variants():
    desc, params = parse_docstring("""Do a thing
    across two lines.

    Arguments:
        a: first
        b (str): second
            continued
    Raises:
        ValueError: never
    """)
    assert desc == "Do a thing across two lines."
    assert params == {"a": "first", "b": "second continued"}


def test_settings_override_config():
    class Settings:
        def get(self, key, default=None):
            return {"tools.default_timeout": 0.05}.get(key, default)

        def section(self, name):
            return {}

    async def main():
        root = await harness(settings=Settings())

        async def slow(args, inv):
            await asyncio.sleep(2)
        root.tools.register(Tool("slow", "d", {}, slow))
        r = await root.tools.execute(inv_for("slow"))
        assert r.content == "timed out after 0.05s"
    run(main())


def test_many_concurrent_calls():
    async def main():
        root = await harness(approval=RecordingApproval())
        active = {"now": 0, "max": 0}

        async def work(args, inv):
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            await asyncio.sleep(0.01)
            active["now"] -= 1
            return args["i"] * 2

        def sync_work(args, inv):
            return f"s{args['i']}"
        schema = {"type": "object", "properties": {"i": {"type": "integer"}}, "required": ["i"]}
        root.tools.register(Tool("work", "d", schema, work))
        root.tools.register(Tool("sync_work", "d", schema, sync_work))
        calls = [inv_for("work" if i % 2 else "sync_work", i=i) for i in range(600)]
        t0 = time.monotonic()
        results = await asyncio.gather(*(root.tools.execute(c) for c in calls))
        assert time.monotonic() - t0 < 5
        for i, r in enumerate(results):
            assert not r.is_error
            assert r.content == (str(i * 2) if i % 2 else f"s{i}")
        assert active["max"] > 50  # async calls really overlapped
    run(main())


def test_caller_cancellation_propagates():
    async def main():
        root = await harness()
        started = asyncio.Event()

        async def hang(args, inv):
            started.set()
            await asyncio.sleep(10)
        root.tools.register(Tool("hang", "d", {}, hang))
        t = asyncio.ensure_future(root.tools.execute(inv_for("hang")))
        await started.wait()
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    run(main())
