"""Tests for polis.plugins.tool_todo."""

from __future__ import annotations

import asyncio

from polis.kernel.services import ToolInvocation
from polis.kernel.types import ToolCall
from polis.plugins.tool_todo import EV_TODO, Plugin, render, validate
from polis.testing import MemorySession, SimpleTools, fake_plugin, make_ctx


class FakeAgent:
    def __init__(self, session=None):
        self.id = "agent_1"
        self.session = session if session is not None else MemorySession()
        self.meta: dict = {}


class FakeSystemPrompt:
    def __init__(self):
        self.sections: dict = {}

    def add(self, key, text, order=50):
        self.sections[key] = (text, order)
        return lambda: self.sections.pop(key, None)

    async def assemble(self, agent):
        parts = []
        for _k, (t, _o) in sorted(self.sections.items(), key=lambda kv: kv[1][1]):
            s = t(agent) if callable(t) else t
            if s:
                parts.append(s)
        return "\n\n".join(parts)


def inv(name, agent=None, **args):
    return ToolInvocation(ToolCall("c1", name, args), None, agent=agent,
                          session_id=agent.session.id if agent else "s0")


ITEMS = [{"content": "read the spec", "status": "completed"},
         {"content": "write the plugin", "status": "in_progress"},
         {"content": "write tests", "status": "pending"}]


async def _setup(**services):
    tools = SimpleTools()
    ctx = await make_ctx(tools=tools, **services)
    pctx = await ctx.plugin(Plugin, Plugin.Config())
    return ctx, pctx, tools


def test_write_and_read():
    async def go():
        _, _, tools = await _setup()
        agent = FakeAgent()
        r = await tools.execute(inv("todo_write", agent, items=ITEMS))
        assert not r.is_error, r.content
        assert r.content.splitlines()[0] == "Todo (1/3 completed):"
        assert "[x] 1. read the spec" in r.content
        assert "[~] 2. write the plugin  <- in progress" in r.content
        assert "[ ] 3. write tests" in r.content
        assert agent.meta["todo"] == ITEMS
        r2 = await tools.execute(inv("todo_read", agent))
        assert r2.content == r.content and r2.data == ITEMS
        # replace, not append
        await tools.execute(inv("todo_write", agent, items=[{"content": "only", "status": "pending"}]))
        assert agent.meta["todo"] == [{"content": "only", "status": "pending"}]
        r3 = await tools.execute(inv("todo_write", agent, items=[]))
        assert r3.content == "Todo list is empty."
    run(go())


def test_one_in_progress_rule_and_validation():
    async def go():
        _, _, tools = await _setup()
        agent = FakeAgent()
        await tools.execute(inv("todo_write", agent, items=ITEMS))
        bad = [{"content": "a", "status": "in_progress"}, {"content": "b", "status": "in_progress"}]
        r = await tools.execute(inv("todo_write", agent, items=bad))
        assert r.is_error and "at most one item may be in_progress" in r.content
        assert agent.meta["todo"] == ITEMS  # unchanged on error
        r = await tools.execute(inv("todo_write", agent, items=[{"content": "a", "status": "done"}]))
        assert r.is_error and "status" in r.content
        r = await tools.execute(inv("todo_write", agent, items=[{"content": "", "status": "pending"}]))
        assert r.is_error and "no content" in r.content
        r = await tools.execute(inv("todo_write", agent, items="nope"))
        assert r.is_error
    run(go())


def test_session_event_and_restore():
    async def go():
        _, _, tools = await _setup()
        agent = FakeAgent()
        await tools.execute(inv("todo_write", agent, items=ITEMS))
        evs = [e for e in agent.session.events() if e.type == EV_TODO]
        assert len(evs) == 1 and evs[0].data == {"items": ITEMS}
        # a fresh agent over the same session (resume) sees the list from the log
        resumed = FakeAgent(agent.session)
        r = await tools.execute(inv("todo_read", resumed))
        assert r.data == ITEMS and resumed.meta["todo"] == ITEMS
    run(go())


def test_no_agent_fallback():
    async def go():
        _, _, tools = await _setup()
        await tools.execute(inv("todo_write", None, items=[{"content": "x", "status": "pending"}]))
        r = await tools.execute(inv("todo_read", None))
        assert r.data == [{"content": "x", "status": "pending"}]
    run(go())


def test_system_prompt_section():
    async def go():
        sp = FakeSystemPrompt()
        _, pctx, tools = await _setup(system_prompt=sp)
        assert "todo" in sp.sections and sp.sections["todo"][1] == 70
        agent = FakeAgent()
        assert await sp.assemble(agent) == ""  # empty list -> no section text
        await tools.execute(inv("todo_write", agent, items=ITEMS))
        text = await sp.assemble(agent)
        assert "## Current todo list" in text and "[~] 2. write the plugin" in text
        await pctx.dispose()
        assert "todo" not in sp.sections
        assert tools.get("todo_write") is None and tools.get("todo_read") is None
    run(go())


def test_system_prompt_loaded_later():
    async def go2():
        tools = SimpleTools()
        root = await make_ctx(tools=tools)
        await root.plugin(Plugin, None)  # config None -> defaults
        sp = FakeSystemPrompt()
        await root.plugin(fake_plugin(system_prompt=sp))
        assert "todo" in sp.sections
    run(go2())


def test_permissions_and_helpers():
    async def go():
        _, _, tools = await _setup()
        assert tools.get("todo_write").permission == "none"
        assert tools.get("todo_read").permission == "none"
    run(go())
    assert validate(["plain string"]) == [{"content": "plain string", "status": "pending"}]
    assert render([]) == "Todo list is empty."


def run(coro):
    return asyncio.run(coro)
