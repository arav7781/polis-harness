"""Tests for polis.plugins.hooks: Claude-Code-compatible shell hooks."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from typing import Any

import pytest

from polis.kernel import AgentStop, Context, ToolDenied, ToolInvocation
from polis.kernel.types import AgentSpec, LLMResponse, Message, ToolCall, ToolResult
from polis.plugins import hooks as hooks_mod
from polis.testing import MemorySession, make_ctx

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="shell hooks use POSIX sh")


class FakeAgent:
    def __init__(self, workspace: str, depth: int = 0, name: str = "general"):
        self.id = f"agent_{name}_{depth}"
        self.spec = AgentSpec(name=name)
        self.session = MemorySession()
        self.parent = None
        self.depth = depth
        self.workspace = workspace
        self.identity = None
        self.steps = 0
        self.status = "running"
        self.meta: dict = {}


class FakeSettings:
    def __init__(self, data: dict):
        self.data = data

    def get(self, key: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def section(self, name: str) -> dict:
        return dict(self.data.get(name) or {})


def script(tmp_path, name: str, body: str) -> str:
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


async def load(tmp_path, hooks: dict, settings: Any = None, **cfg: Any) -> Context:
    services = {"settings": settings} if settings is not None else {}
    root = await make_ctx(**services)
    root.workspace = str(tmp_path)  # type: ignore[attr-defined]
    await root.plugin(hooks_mod.Plugin, hooks_mod.Plugin.Config(hooks=hooks, **cfg))
    return root


def inv_for(agent: FakeAgent, name: str = "shell", **args: Any) -> ToolInvocation:
    return ToolInvocation(ToolCall("call_1", name, args), None, agent, agent.session.id, agent.workspace)


async def pre(root: Context, inv: ToolInvocation) -> ToolInvocation:
    return await root.waterfall("tools/pre-execute", inv)


async def post(root: Context, inv: ToolInvocation, result: ToolResult) -> ToolResult:
    out = await root.waterfall("tools/post-execute", (inv, result))
    return out[1] if isinstance(out, tuple) else out


def test_allow_passes_invocation_through(tmp_path):
    ok = script(tmp_path, "ok.sh", "cat >/dev/null; exit 0\n")

    async def main():
        root = await load(tmp_path, {"PreToolUse": [{"matcher": "", "command": ok}]})
        agent = FakeAgent(str(tmp_path))
        inv = inv_for(agent, cmd="ls")
        assert await pre(root, inv) is inv
        await root.dispose()
    asyncio.run(main())


def test_block_via_exit_2_uses_stderr(tmp_path):
    deny = script(tmp_path, "deny.sh", "cat >/dev/null; echo 'no rm please' >&2; exit 2\n")

    async def main():
        root = await load(tmp_path, {"PreToolUse": [{"matcher": "shell", "command": deny}]})
        agent = FakeAgent(str(tmp_path))
        with pytest.raises(ToolDenied, match="no rm please"):
            await pre(root, inv_for(agent, cmd="rm -rf /"))
        assert any(e.type == "hooks/outcome" for e in agent.session.events())
        await root.dispose()
    asyncio.run(main())


def test_block_via_json_and_permission_decision(tmp_path):
    j1 = script(tmp_path, "j1.sh", """cat >/dev/null; echo '{"decision": "block", "reason": "json says no"}'\n""")
    j2 = script(tmp_path, "j2.sh", "cat >/dev/null; echo '{\"hookSpecificOutput\": "
                "{\"permissionDecision\": \"deny\", \"permissionDecisionReason\": \"policy\"}}'\n")

    async def main():
        root = await load(tmp_path, {"PreToolUse": [{"matcher": "a", "command": j1},
                                                    {"matcher": "b", "command": j2}]})
        agent = FakeAgent(str(tmp_path))
        with pytest.raises(ToolDenied, match="json says no"):
            await pre(root, inv_for(agent, "a"))
        with pytest.raises(ToolDenied, match="policy"):
            await pre(root, inv_for(agent, "b"))
        await root.dispose()
    asyncio.run(main())


def test_matcher_filtering_and_nested_format(tmp_path):
    marker = tmp_path / "ran.txt"
    rec = script(tmp_path, "rec.sh", f"cat >/dev/null; echo hit >> {marker}\n")

    async def main():
        # Claude Code nested form: matcher + hooks list
        root = await load(tmp_path, {"PreToolUse": [
            {"matcher": "write_file|edit", "hooks": [{"type": "command", "command": rec}]}]})
        agent = FakeAgent(str(tmp_path))
        await pre(root, inv_for(agent, "shell"))
        await pre(root, inv_for(agent, "write_file_extra"))  # fullmatch: no hit
        assert not marker.exists()
        await pre(root, inv_for(agent, "write_file"))
        await pre(root, inv_for(agent, "edit"))
        assert marker.read_text().count("hit") == 2
        await root.dispose()
    asyncio.run(main())


def test_updated_input_rewrites_arguments(tmp_path):
    upd = script(tmp_path, "upd.sh", "cat >/dev/null; echo '{\"hookSpecificOutput\": "
                 "{\"updatedInput\": {\"cmd\": \"ls -la\"}}}'\n")

    async def main():
        root = await load(tmp_path, {"PreToolUse": [{"command": upd}]})
        agent = FakeAgent(str(tmp_path))
        inv = await pre(root, inv_for(agent, cmd="ls"))
        assert inv.call.arguments == {"cmd": "ls -la"}
        await root.dispose()
    asyncio.run(main())


def test_post_additional_context_and_block(tmp_path):
    ctxh = script(tmp_path, "ctx.sh", "cat >/dev/null; echo '{\"additionalContext\": \"lint: 2 warnings\"}'\n")
    blk = script(tmp_path, "blk.sh", "cat >/dev/null; echo 'output looked wrong' >&2; exit 2\n")

    async def main():
        root = await load(tmp_path, {"PostToolUse": [{"matcher": "read", "command": ctxh},
                                                     {"matcher": "write", "command": blk}]})
        agent = FakeAgent(str(tmp_path))
        r = await post(root, inv_for(agent, "read"), ToolResult("file body"))
        assert r.content == "file body\n[hook] lint: 2 warnings"
        r = await post(root, inv_for(agent, "write"), ToolResult("wrote 3 bytes"))
        assert r.content.startswith("wrote 3 bytes\n[hook] output looked wrong")
        r = await post(root, inv_for(agent, "other"), ToolResult("untouched"))
        assert r.content == "untouched"
        await root.dispose()
    asyncio.run(main())


def test_stop_continuation_and_cap(tmp_path):
    keep = script(tmp_path, "keep.sh", "cat >/dev/null; echo 'tests still fail' >&2; exit 2\n")

    async def main():
        root = await load(tmp_path, {"Stop": [{"command": keep}]}, max_stop_continuations=3)
        agent = FakeAgent(str(tmp_path))
        await root.serial("agent/start", agent, "do it")
        resp = LLMResponse(Message("assistant", "I am done"))
        got = [await root.bail("agent/turn-stopping", agent, resp) for _ in range(5)]
        conts = [g for g in got if g is not None]
        assert len(conts) == 3
        assert all(isinstance(m, Message) and m.role == "user" and "tests still fail" in m.content
                   for m in conts)
        assert got[3] is None and got[4] is None
        # a new run resets the counter
        await root.serial("agent/start", agent, "again")
        assert await root.bail("agent/turn-stopping", agent, resp) is not None
        await root.dispose()
    asyncio.run(main())


def test_subagent_stop_used_for_children(tmp_path):
    out = tmp_path / "which.txt"
    stop = script(tmp_path, "stop.sh", f"cat >/dev/null; echo stop >> {out}\n")
    sub = script(tmp_path, "sub.sh", f"cat >/dev/null; echo subagent >> {out}\n")

    async def main():
        root = await load(tmp_path, {"Stop": [{"command": stop}], "SubagentStop": [{"command": sub}]})
        child = FakeAgent(str(tmp_path), depth=1, name="worker")
        top = FakeAgent(str(tmp_path))
        resp = LLMResponse(Message("assistant", "ok"))
        assert await root.bail("agent/turn-stopping", child, resp) is None
        assert await root.bail("agent/turn-stopping", top, resp) is None
        assert out.read_text().split() == ["subagent", "stop"]
        await root.dispose()
    asyncio.run(main())


def test_user_prompt_submit_block_and_session_start(tmp_path):
    starts = tmp_path / "starts.txt"
    ss = script(tmp_path, "ss.sh", f"cat >/dev/null; echo s >> {starts}; echo 'repo uses uv'\n")
    ups = script(tmp_path, "ups.sh", "p=$(cat); case \"$p\" in *secret*) "
                 "echo 'prompt contains a secret' >&2; exit 2;; esac; exit 0\n")

    async def main():
        root = await load(tmp_path, {"SessionStart": [{"command": ss}],
                                     "UserPromptSubmit": [{"command": ups}]})
        agent = FakeAgent(str(tmp_path))
        await root.serial("agent/start", agent, "hello")
        await root.serial("agent/start", agent, Message("user", "fine"))
        with pytest.raises(AgentStop) as ei:
            await root.serial("agent/start", agent, "here is my secret")
        assert ei.value.status == "cancelled" and "secret" in ei.value.reason
        assert starts.read_text().count("s") == 1  # once per session
        plugin = root._plugins["hooks"].instance
        assert "repo uses uv" in plugin._prompt_section(agent)
        # subagents get neither hook
        child = FakeAgent(str(tmp_path), depth=1)
        await root.serial("agent/start", child, "my secret task")
        await root.dispose()
    asyncio.run(main())


def test_timeout_and_nonzero_are_non_blocking_errors(tmp_path):
    slow = script(tmp_path, "slow.sh", "cat >/dev/null; sleep 30\n")
    bad = script(tmp_path, "bad.sh", "cat >/dev/null; echo oops >&2; exit 1\n")

    async def main():
        root = await load(tmp_path, {"PreToolUse": [{"matcher": "slow", "command": slow, "timeout": 0.5},
                                                    {"matcher": "bad", "command": bad}]})
        errors: list = []
        root.on("hooks/error", lambda ev, o: errors.append((ev, o)))
        agent = FakeAgent(str(tmp_path))
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        inv = inv_for(agent, "slow")
        assert await pre(root, inv) is inv
        assert loop.time() - t0 < 5
        assert await pre(root, inv_for(agent, "bad")) is not None
        assert [e[0] for e in errors] == ["PreToolUse", "PreToolUse"]
        assert errors[0][1]["timed_out"] is True
        assert "oops" in errors[1][1]["error"]
        await root.dispose()
    asyncio.run(main())


def test_payload_contents_and_env(tmp_path):
    dump = tmp_path / "payload.json"
    envf = tmp_path / "env.txt"
    rec = script(tmp_path, "rec.sh", f'cat > {dump}; echo "$POLIS_SESSION_ID $POLIS_AGENT $(pwd)" > {envf}\n')
    post_dump = tmp_path / "post.json"
    rec2 = script(tmp_path, "rec2.sh", f"cat > {post_dump}\n")
    stop_dump = tmp_path / "stop.json"
    rec3 = script(tmp_path, "rec3.sh", f"cat > {stop_dump}\n")

    async def main():
        root = await load(tmp_path, {"PreToolUse": [{"command": rec}],
                                     "PostToolUse": [{"command": rec2}],
                                     "Stop": [{"command": rec3}]})
        agent = FakeAgent(str(tmp_path), name="coder")
        inv = inv_for(agent, "shell", cmd="pytest -q")
        await pre(root, inv)
        await post(root, inv, ToolResult("3 passed"))
        await root.bail("agent/turn-stopping", agent, LLMResponse(Message("assistant", "all green")))
        p = json.loads(dump.read_text())
        assert p["hook_event_name"] == "PreToolUse"
        assert p["session_id"] == agent.session.id and p["agent"] == "coder"
        assert p["tool_name"] == "shell" and p["tool_input"] == {"cmd": "pytest -q"}
        assert os.path.realpath(p["cwd"]) == os.path.realpath(str(tmp_path))
        sid, name, cwd = envf.read_text().split()
        assert sid == agent.session.id and name == "coder"
        assert os.path.realpath(cwd) == os.path.realpath(str(tmp_path))
        q = json.loads(post_dump.read_text())
        assert q["hook_event_name"] == "PostToolUse" and q["tool_response"]["content"] == "3 passed"
        s = json.loads(stop_dump.read_text())
        assert s["hook_event_name"] == "Stop" and s["last_message"] == "all green"
        assert s["stop_hook_active"] is False
        await root.dispose()
    asyncio.run(main())


def test_settings_hooks_continue_false_and_dispose(tmp_path):
    halt = script(tmp_path, "halt.sh", "cat >/dev/null; echo '{\"continue\": false, \"stopReason\": \"budget hit\"}'\n")

    async def main():
        settings = FakeSettings({"hooks": {"PostToolUse": [{"command": halt}]}})
        root = await load(tmp_path, {}, settings=settings)
        assert root.get("hooks") is not None
        agent = FakeAgent(str(tmp_path))
        r = await post(root, inv_for(agent, "read"), ToolResult("x"))
        assert "[hook] budget hit" in r.content
        with pytest.raises(AgentStop, match="budget hit"):
            await root.serial("agent/pre-step", agent, 2)
        await root._plugins["hooks"].dispose()
        assert root.get("hooks") is None
        assert root.bus.listeners("tools/post-execute") == []
        await root.dispose()
    asyncio.run(main())


def test_no_hooks_is_a_noop_and_missing_settings_ok(tmp_path):
    async def main():
        root = await load(tmp_path, {})
        agent = FakeAgent(str(tmp_path))
        inv = inv_for(agent)
        assert await pre(root, inv) is inv
        assert await root.bail("agent/turn-stopping", agent, LLMResponse(Message("assistant", "x"))) is None
        await root.serial("agent/start", agent, "hi")
        await root.dispose()
    asyncio.run(main())
