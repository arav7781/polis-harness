"""Tests for the telemetry plugin: JSONL traces, truncation, redaction, summary."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

from polis.kernel import ToolInvocation
from polis.kernel.types import (AgentSpec, ApprovalRequest, Decision, LLMResponse, Message, SessionEvent,
                                ToolCall, ToolResult, Usage, EV_ERROR, EV_META, EV_USER)
from polis.plugins.telemetry import Plugin, Telemetry, compact, percentile, truncate
from polis.testing import make_ctx


async def _load(tmp_path, **cfg):
    root = await make_ctx()
    root.workspace = str(tmp_path)
    await root.plugin(Plugin, Plugin.Config(**cfg))
    return root


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _inv(name, agent_id="agent_a", session_id="ses_1", args=None):
    agent = SimpleNamespace(id=agent_id, spec=AgentSpec(name="w"))
    return ToolInvocation(ToolCall("c1", name, args or {}), None, agent, session_id)


def test_default_path_and_lines_on_flush(tmp_path):
    async def main():
        root = await _load(tmp_path, run_id="r1")
        t = root.telemetry
        assert t.path == os.path.join(str(tmp_path), ".polis", "traces", "r1.jsonl")
        root.emit("session/event", SessionEvent(EV_USER, Message("user", "hi").to_dict(), "ses_1", 1))
        root.emit("board/event", {"op": "claim", "task": "t1", "agent_id": "agent_a"})
        root.emit("agent/status", SimpleNamespace(id="agent_a", spec=AgentSpec(name="w"), status="running",
                                                  session=SimpleNamespace(id="ses_1"), depth=0, steps=0,
                                                  parent=None), "running")
        root.emit("tools/called", _inv("read_file"), ToolResult("ok"), 0.01)
        root.emit("cost/recorded", "agent_a", "deepseek-chat", Usage(100, 20, 0, 0.002))
        root.emit("approval/decision", ApprovalRequest("shell", {"cmd": "ls"}, "exec"),
                  Decision("deny", "unattended", "approval"))
        assert not os.path.exists(t.path) and t.pending == 6  # buffered
        await root.parallel("session/flush", "ses_1")
        lines = _lines(t.path)
        assert [l["kind"] for l in lines] == ["session/event", "board/event", "agent/status",
                                              "tools/called", "cost/recorded", "approval/decision"]
        assert all(isinstance(l["ts"], float) and l["run"] == "r1" for l in lines)
        assert lines[0]["data"]["type"] == EV_USER and lines[0]["data"]["data"]["content"] == "hi"
        assert lines[2]["data"]["status"] == "running" and lines[2]["data"]["agent"] == "w"
        assert lines[3]["data"]["tool"] == "read_file" and lines[3]["data"]["elapsed"] == 0.01
        assert lines[4]["data"]["usage"]["input_tokens"] == 100
        assert lines[5]["data"]["verdict"] == "deny"
        await root.dispose()
    asyncio.run(main())


def test_truncation_and_redaction(tmp_path):
    async def main():
        root = await _load(tmp_path, path=str(tmp_path / "t.jsonl"))
        big = "x" * 5000
        root.emit("session/event", SessionEvent("message/tool", {"content": big, "api_key": "abc",
                                                                 "input_tokens": 7,
                                                                 "note": "key sk-abcdefghijklmnopqrstuv"},
                                                "ses_1", 2))
        root.emit("tools/called", _inv("fetch", args={"Authorization": "Bearer xyz"}),
                  ToolResult(big), 0.5)
        await root.parallel("session/flush", "ses_1")
        a, b = _lines(str(tmp_path / "t.jsonl"))
        content = a["data"]["data"]["content"]
        assert content.startswith("x" * 2000) and "truncated 3000 chars" in content
        assert len(content) < 2100
        assert a["data"]["data"]["api_key"] == "***"
        assert a["data"]["data"]["input_tokens"] == 7  # not mistaken for a secret
        assert "abcdefghijklmnop" not in a["data"]["data"]["note"]
        assert b["data"]["arguments"]["Authorization"] == "***"
        assert "truncated" in b["data"]["result"]
        await root.dispose()
    asyncio.run(main())


def test_summary_numbers_and_table(tmp_path):
    async def main():
        root = await _load(tmp_path, run_id="sum")
        for i, el in enumerate([0.1, 0.2, 0.3, 0.4, 1.0]):
            root.emit("tools/called", _inv("read_file", agent_id=f"agent_{i % 2}"),
                      ToolResult("boom", is_error=(i == 4)), el)
        root.emit("tools/called", _inv("shell", agent_id="agent_0"), ToolResult("ok"), 2.0)
        root.emit("cost/recorded", "agent_0", "deepseek-chat", Usage(100, 10, 0, 0.01))
        root.emit("cost/recorded", "agent_1", "deepseek-chat", Usage(50, 5, 0, 0.005))
        root.emit("cost/recorded", "agent_2", "deepseek-reasoner", Usage(10, 1, 0, 0.1))
        root.emit("board/event", {"op": "claim"})
        root.emit("board/event", {"op": "claim"})
        root.emit("board/event", {"op": "commit"})
        root.emit("session/event", SessionEvent(EV_META, {"agent": "w"}, "ses_1", 1))
        root.emit("session/event", SessionEvent(EV_META, {"parent_session": "ses_1"}, "ses_2", 1))
        root.emit("session/event", SessionEvent(EV_ERROR, {"error": "bad"}, "ses_2", 2))
        root.emit("agent/status", {"agent_id": "agent_3", "status": "error", "error": "x"})
        s = root.telemetry.summary()
        assert s["agents"] == 4
        assert s["sessions"] == 2 and s["subagent_sessions"] == 1
        rf = s["tool_calls"]["read_file"]
        assert rf == {"calls": 5, "errors": 1, "p50": 0.3, "p95": 1.0}
        assert s["tool_calls"]["shell"]["calls"] == 1 and s["tool_calls"]["shell"]["errors"] == 0
        chat = s["models"]["deepseek-chat"]
        assert chat["calls"] == 2 and chat["input_tokens"] == 150 and chat["output_tokens"] == 15
        assert abs(chat["cost"] - 0.015) < 1e-9
        assert abs(s["usage_total"]["cost"] - 0.115) < 1e-9
        assert s["board"] == {"claim": 2, "commit": 1}
        assert s["errors"] == 3  # tool error, session error, agent error
        assert s["statuses"] == {"error": 1}
        table = root.telemetry.print_summary()
        for word in ("read_file", "deepseek-reasoner", "claim", "agents: 4", "Tools", "Models"):
            assert word in table
        await root.dispose()
    asyncio.run(main())


def test_model_usage_falls_back_to_agent_response(tmp_path):
    async def main():
        root = await _load(tmp_path)
        agent = SimpleNamespace(id="agent_x", spec=AgentSpec(name="g"))
        await root.serial("agent/response", agent,
                          LLMResponse(Message("assistant", "hi"), Usage(9, 3), "end_turn", "fake-model"))
        s = root.telemetry.summary()
        assert s["models"]["fake-model"]["input_tokens"] == 9
        assert s["agents"] == 1
        await root.dispose()
    asyncio.run(main())


def test_flush_on_dispose_and_auto_flush(tmp_path):
    async def main():
        root = await _load(tmp_path, path=str(tmp_path / "d.jsonl"), buffer_size=3)
        t = root.telemetry
        for i in range(4):
            root.emit("board/event", {"op": "post", "i": i})
        assert t.lines_written == 3 and t.pending == 1  # buffer filled once
        await root.dispose()
        assert len(_lines(str(tmp_path / "d.jsonl"))) == 4
        assert root.get("telemetry") is None
        root.emit("board/event", {"op": "late"})  # no listener left; nothing breaks
    asyncio.run(main())


def test_kinds_filter_and_bad_payloads(tmp_path):
    async def main():
        root = await _load(tmp_path, path=str(tmp_path / "k.jsonl"), kinds=["board/event"])
        root.emit("session/event", SessionEvent(EV_USER, {"content": "x"}, "s", 1))
        root.emit("board/event", "weird")
        root.emit("tools/called", object(), None, "not-a-number")  # ignored kind
        await root.dispose()
        lines = _lines(str(tmp_path / "k.jsonl"))
        assert [l["kind"] for l in lines] == ["board/event"]
        assert lines[0]["data"] == {"kind": "weird"}
    asyncio.run(main())


def test_helpers():
    assert truncate("abc", 5) == "abc"
    assert truncate("abcdef", 3).startswith("abc...[truncated 3")
    assert percentile([], 50) is None
    assert percentile([5, 1, 3], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95
    out = compact({"password": "p", "nested": [{"token": "t", "tokens": 5}], "f": float("nan")})
    assert out == {"password": "***", "nested": [{"token": "***", "tokens": 5}], "f": "nan"}
    t = Telemetry(os.devnull, "x", enabled=False)
    t.record("k", {})
    assert t.pending == 0
