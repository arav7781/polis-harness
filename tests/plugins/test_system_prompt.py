"""Tests for polis.plugins.system_prompt."""

from __future__ import annotations

import asyncio
import datetime as dt
import os
from types import SimpleNamespace
from typing import Any

from polis.kernel import Context
from polis.kernel.types import AgentSpec
from polis.plugins import system_prompt as sp
from polis.testing import make_ctx


def agent(name: str = "alice", instructions: str = "Do the thing.", workspace: Any = None,
          depth: int = 0, parent: Any = None, identity: Any = None, meta: Any = None) -> Any:
    return SimpleNamespace(id=f"agent_{name}", spec=AgentSpec(name=name, instructions=instructions,
                                                             meta=meta or {}),
                           workspace=workspace, depth=depth, parent=parent, identity=identity)


async def load(config: Any = None, **services: Any) -> tuple[Context, Context, sp.SystemPromptService]:
    root = await make_ctx(**services)
    pctx = await root.plugin(sp.Plugin, config or sp.Config())
    svc = root.require("system_prompt")
    svc.today = lambda: dt.date(2026, 12, 28)
    return root, pctx, svc


def test_builtin_ordering_and_text(tmp_path):
    async def main():
        _, _, svc = await load()
        a = agent(workspace=str(tmp_path), meta={"role": "Researcher."})
        secs = await svc.sections(a)
        keys = [s["key"] for s in secs]
        assert keys == ["identity", "instructions", "environment", "tools"]
        text = await svc.assemble(a)
        assert text.startswith("You are alice, an agent in the Polis harness. Your role: Researcher.")
        assert "\n\nDo the thing.\n\n" in text
        assert "2026-12-28" in text and str(tmp_path) in text
        assert text.index("Environment:") < text.index("Tool use:")
        assert "subagent at depth" not in text
    asyncio.run(main())


def test_add_order_override_and_remove(tmp_path):
    async def main():
        _, _, svc = await load()
        a = agent(workspace=str(tmp_path), instructions="")
        rm = svc.add("late", "LATE", order=99)
        svc.add("early", lambda ag: f"EARLY {ag.spec.name}", order=5)

        async def asynctext(ag: Any) -> str:
            return "ASYNC"
        svc.add("async", asynctext, order=41)
        keys = [s["key"] for s in await svc.sections(a)]
        assert keys == ["identity", "early", "environment", "tools", "async", "late"]  # empty instructions dropped
        # override a built-in by key, then remove the override: built-in returns
        undo = svc.add("tools", "MY TOOLS", order=40)
        text = await svc.assemble(a)
        assert "MY TOOLS" in text and "Tool use:" not in text
        undo()
        assert "Tool use:" in await svc.assemble(a)
        rm()
        rm()  # idempotent
        assert "LATE" not in await svc.assemble(a)
        assert svc.remove("identity")
        assert not (await svc.assemble(a)).startswith("You are")
        assert not svc.remove("identity")
    asyncio.run(main())


def test_failing_section_is_skipped(tmp_path):
    async def main():
        _, _, svc = await load()

        def boom(ag: Any) -> str:
            raise RuntimeError("nope")
        svc.add("boom", boom, order=1)
        text = await svc.assemble(agent(workspace=str(tmp_path)))
        assert "You are alice" in text
    asyncio.run(main())


def test_waterfall_listener_modifies(tmp_path):
    async def main():
        root, _, svc = await load()
        lctx = Context(root, "listener")

        async def listener(sections, next):
            sections = [s for s in sections if s["key"] != "environment"]
            sections.append({"key": "injected", "order": 1, "text": "INJECTED"})
            return await next(sections)
        lctx.on("system-prompt/assemble", listener)
        text = await svc.assemble(agent(workspace=str(tmp_path)))
        assert "Environment:" not in text
        parts = text.split("\n\n")
        assert parts[0].startswith("You are alice") and parts[1] == "INJECTED"
        await lctx.dispose()
        assert "Environment:" in await svc.assemble(agent(workspace=str(tmp_path)))
    asyncio.run(main())


def test_project_file_priority_cap_and_mtime_cache(tmp_path):
    async def main():
        _, _, svc = await load(sp.Config(max_project_chars=50))
        a = agent(workspace=str(tmp_path))
        assert "Project instructions" not in await svc.assemble(a)
        (tmp_path / "CLAUDE.md").write_text("claude rules")
        assert "Project instructions (from CLAUDE.md):\nclaude rules" in await svc.assemble(a)
        (tmp_path / "AGENTS.md").write_text("agents rules")
        assert "(from AGENTS.md)" in await svc.assemble(a)
        p = tmp_path / "POLIS.md"
        p.write_text("polis rules v1")
        text = await svc.assemble(a)
        assert "polis rules v1" in text and "agents rules" not in text
        reads = svc.project_reads
        await svc.assemble(a)
        await svc.assemble(a)
        assert svc.project_reads == reads  # cached
        p.write_text("polis rules v2 " + "x" * 200)
        st = os.stat(p)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        text = await svc.assemble(a)
        assert svc.project_reads == reads + 1
        assert "polis rules v2" in text and "truncated at 50 characters" in text
        assert "x" * 100 not in text
    asyncio.run(main())


def test_project_uses_root_workspace_when_agent_has_none(tmp_path):
    async def main():
        root, _, svc = await load()
        root.workspace = str(tmp_path)
        (tmp_path / "POLIS.md").write_text("root rules")
        text = await svc.assemble(agent(workspace=None))
        assert "root rules" in text and str(tmp_path) in text
    asyncio.run(main())


def test_subagent_environment(tmp_path):
    async def main():
        _, _, svc = await load()
        parent = agent("boss", workspace=str(tmp_path))
        child = agent("helper", workspace=str(tmp_path), depth=2, parent=parent)
        text = await svc.assemble(child)
        assert "You are helper" in text
        assert "subagent at depth 2, started by boss (agent_boss)" in text
    asyncio.run(main())


def test_conditional_sections_follow_services(tmp_path):
    async def main():
        root, _, svc = await load(subagents=object(), polis=object())
        a = agent(workspace=str(tmp_path))
        keys = [s["key"] for s in await svc.sections(a)]
        assert "subagents" in keys and "memory" in keys and "board" not in keys
        text = await svc.assemble(a)
        assert "`fan_out`" in text and "expected_version" in text
        on_board = agent(workspace=str(tmp_path), identity=object())
        keys = [s["key"] for s in await svc.sections(on_board)]
        assert keys[-3:] == ["subagents", "board", "memory"]
        assert "lease" in await svc.assemble(on_board)

        # without those services the sections disappear
        _, _, bare = await load()
        keys = [s["key"] for s in await bare.sections(on_board)]
        assert "subagents" not in keys and "memory" not in keys and "board" in keys
    asyncio.run(main())


class FakeSettings:
    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def section(self, name: str) -> dict:
        return {}


def test_config_extra_sections_disable_and_settings(tmp_path):
    async def main():
        settings = FakeSettings({"system_prompt.extra_sections": [{"key": "s", "order": 70, "text": "FROM SETTINGS"}]})
        cfg = sp.Config(extra_sections=[{"key": "policy", "order": 15, "text": "Be terse."}],
                        disable=["tools", "environment"])
        _, _, svc = await load(cfg, settings=settings)
        keys = [s["key"] for s in await svc.sections(agent(workspace=str(tmp_path)))]
        assert keys == ["identity", "instructions", "policy", "s"]
    asyncio.run(main())


def test_add_with_ctx_and_dispose(tmp_path):
    async def main():
        root, pctx, svc = await load()
        other = Context(root, "skills")
        svc.add("skills", "SKILLS INDEX", order=50, ctx=other)
        a = agent(workspace=str(tmp_path))
        assert "SKILLS INDEX" in await svc.assemble(a)
        await other.dispose()
        assert "SKILLS INDEX" not in await svc.assemble(a)
        # explicit remover also removes the pending effect
        third = Context(root, "third")
        rm = svc.add("x", "X", ctx=third)
        rm()
        assert third._effects == []
        await pctx.dispose()
        assert root.get("system_prompt") is None
    asyncio.run(main())


def test_dict_config_and_agent_none():
    async def main():
        root = await make_ctx()
        await root.plugin(sp.Plugin, {"max_project_chars": 10})
        svc = root.require("system_prompt")
        assert svc.config.max_project_chars == 10
        text = await svc.assemble(None)
        assert text.startswith("You are agent, an agent in the Polis harness.")
    asyncio.run(main())
