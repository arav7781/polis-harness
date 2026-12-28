"""Tests for polis.plugins.compaction: token meter, compaction, spill."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import Any

from polis.kernel.services import ToolInvocation
from polis.kernel.types import (EV_ASSISTANT, EV_COMPACTION, EV_TOOL_RESULT, EV_USER, AgentSpec, Message,
                                ToolCall, ToolResult, Usage)
from polis.plugins import compaction as comp
from polis.testing import FakeLLM, MemorySession, make_ctx


class FakeSettings:
    def __init__(self, values: dict):
        self.values = values

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def section(self, name: str) -> dict:
        return {}


def make_agent(model: str | None = None) -> Any:
    return SimpleNamespace(id="agent_t", spec=AgentSpec(model=model), session=MemorySession(),
                           usage=Usage(), workspace=None, meta={})


async def setup(config: comp.Config | None = None, **services: Any):
    root = await make_ctx(**services)
    pctx = await root.plugin(comp.Plugin, config or comp.Config())
    return root, pctx, root.require("compaction")


def fill(session: MemorySession, n_pairs: int = 3, big: int = 400) -> None:
    """user, then n_pairs of (assistant with 2 tool calls, 2 tool results), then a final assistant."""
    session.append(EV_USER, Message("user", "Fix the bug in src/app.py (task T-42)").to_dict())
    for i in range(n_pairs):
        calls = [ToolCall(f"call_{i}a", "read_file", {"path": f"src/mod{i}.py"}),
                 ToolCall(f"call_{i}b", "grep", {"pattern": "bug"})]
        session.append(EV_ASSISTANT, Message("assistant", f"step {i}", calls).to_dict())
        for c in calls:
            session.append(EV_TOOL_RESULT, Message("tool", f"result {c.id}\n" + "x" * big,
                                                   tool_call_id=c.id, name=c.name).to_dict())
    session.append(EV_ASSISTANT, Message("assistant", "almost done").to_dict())


def tiny_budget(**kw: Any) -> comp.Config:
    return comp.Config(max_context_tokens=200, threshold=0.5, **kw)


def test_count_tokens_heuristic_includes_tool_calls_and_tokenizer_hook():
    async def main():
        _, _, svc = await setup()
        plain = svc.count_tokens([Message("user", "a" * 40)])
        assert plain == 10 + comp.PER_MESSAGE_OVERHEAD
        with_call = svc.count_tokens([Message("assistant", "a" * 40, [ToolCall("c1", "read_file", {"path": "x" * 80})])])
        assert with_call > plain + 20
        assert svc.count_tokens([], system="s" * 8) == 2
        _, _, svc2 = await setup(comp.Config(tokenizer="builtins:len"))
        assert svc2.count_tokens([Message("user", "abcd")]) == 4 + comp.PER_MESSAGE_OVERHEAD
        _, _, svc3 = await setup(comp.Config(tokenizer="no.such.module:fn"))
        assert svc3.count_tokens([Message("user", "abcd")]) == 1 + comp.PER_MESSAGE_OVERHEAD
    asyncio.run(main())


def test_limits_from_settings_and_per_model_map():
    async def main():
        settings = FakeSettings({"compaction.max_context_tokens": 1000,
                                 "compaction.model_context": {"deepseek-*": 64000}})
        _, _, svc = await setup(comp.Config(model_context={"deepseek-chat": 32000}), settings=settings)
        assert svc.context_limit("deepseek-chat") == 32000      # exact, from config
        assert svc.context_limit("deepseek-reasoner") == 64000  # prefix, from settings
        assert svc.context_limit("other") == 1000               # settings over the default
        assert svc.budget(make_agent("other")) == 800
        _, _, svc2 = await setup(comp.Config(max_context_tokens=500), settings=settings)
        assert svc2.context_limit("other") == 500               # explicit row config wins
    asyncio.run(main())


def test_no_compaction_below_threshold():
    async def main():
        llm = FakeLLM(["SUMMARY"])
        _, _, svc = await setup(llm=llm)
        agent = make_agent()
        fill(agent.session, 2, big=10)
        msgs = agent.session.messages()
        out = await svc.maybe_compact(agent, msgs, "sys")
        assert out is msgs
        assert llm.requests == []
        assert not any(e.type == EV_COMPACTION for e in agent.session.events())
    asyncio.run(main())


def test_compaction_keeps_tool_pairs_together_and_emits():
    async def main():
        llm = FakeLLM(["## Goal\n- fix src/app.py (T-42)"])
        root, _, svc = await setup(tiny_budget(keep_recent=3), llm=llm)
        seen: list = []
        root.on("context/compacted", lambda agent, info: seen.append(info))
        agent = make_agent("m1")
        fill(agent.session, 3)
        events = agent.session.events()
        msgs = agent.session.messages()
        before = svc.count_tokens(msgs, "sys")
        out = await svc.maybe_compact(agent, msgs, "sys")
        # naive cut (last 3) would start at a tool result; it must move back to its assistant call
        assert out[0].meta.get("compaction") and "fix src/app.py" in out[0].content
        assert out[1].role == "assistant" and [c.id for c in out[1].tool_calls] == ["call_2a", "call_2b"]
        assert [m.tool_call_id for m in out[2:4]] == ["call_2a", "call_2b"]
        assert out[-1].content == "almost done"
        ev = [e for e in agent.session.events() if e.type == EV_COMPACTION][-1]
        last_summarised = [e for e in events if e.type == EV_TOOL_RESULT and e.data["tool_call_id"] == "call_1b"][0]
        assert ev.data["through_seq"] == last_summarised.seq
        assert ev.data["tokens_before"] == before and ev.data["tokens_after"] < before
        assert set(ev.data) >= {"summary", "through_seq", "tokens_before", "tokens_after"}
        assert seen and seen[0]["through_seq"] == ev.data["through_seq"] and seen[0]["fallback"] is False
        req = llm.requests[0]
        assert req.model == "m1" and req.meta["purpose"] == "compaction"
        prompt = req.messages[0].content
        assert "This summary replaces the earlier conversation" in prompt
        assert "src/mod0.py" in prompt and "call_0a" in prompt and "T-42" in prompt
        assert "src/mod2.py" not in prompt  # kept messages are not summarised
        assert agent.usage.input_tokens == 10  # summary call accounted to the agent
    asyncio.run(main())


def test_projection_after_compaction_and_second_compaction_merges():
    async def main():
        llm = FakeLLM(["FIRST SUMMARY", "SECOND SUMMARY"])
        _, _, svc = await setup(tiny_budget(keep_recent=2, summary_model="cheap"), llm=llm)
        agent = make_agent("main-model")
        fill(agent.session, 2)
        out = await svc.maybe_compact(agent, agent.session.messages(), "")
        proj = agent.session.messages()
        assert [m.to_dict() for m in out] == [m.to_dict() for m in proj]
        assert proj[0].content.endswith("FIRST SUMMARY")
        assert llm.requests[0].model == "cheap"
        # the log is intact: nothing was deleted
        assert sum(1 for e in agent.session.events() if e.type in comp.MESSAGE_EVENTS) == 8
        # grow again and compact again: the earlier summary is folded into the new one
        fill(agent.session, 2)
        out2 = await svc.maybe_compact(agent, agent.session.messages(), "")
        assert out2[0].content.endswith("SECOND SUMMARY")
        assert "FIRST SUMMARY" in llm.requests[1].messages[0].content
        assert sum(1 for m in out2 if m.meta.get("compaction")) == 1
    asyncio.run(main())


def test_llm_failure_falls_back_to_mechanical_summary():
    async def main():
        def boom(req):
            raise RuntimeError("provider down")
        root, _, svc = await setup(tiny_budget(keep_recent=2), llm=FakeLLM(fn=boom))
        seen: list = []
        root.on("context/compacted", lambda agent, info: seen.append(info))
        agent = make_agent()
        fill(agent.session, 2)
        out = await svc.maybe_compact(agent, agent.session.messages(), "")
        s = out[0].content
        assert "mechanical summary" in s
        assert "Fix the bug in src/app.py (task T-42)" in s and "src/mod0.py" in s
        assert seen[0]["fallback"] is True
        # no llm service at all: still compacts, never crashes
        _, _, svc2 = await setup(tiny_budget(keep_recent=2))
        agent2 = make_agent()
        fill(agent2.session, 2)
        out2 = await svc2.maybe_compact(agent2, agent2.session.messages(), "")
        assert out2[0].meta.get("compaction") and len(out2) < 8
    asyncio.run(main())


def test_compaction_without_session_log_is_in_memory():
    async def main():
        _, _, svc = await setup(tiny_budget(keep_recent=2), llm=FakeLLM(["S"]))
        agent = SimpleNamespace(id="a", spec=AgentSpec(), session=None, usage=Usage())
        msgs = [Message("user", "u" * 400), Message("assistant", "a" * 400), Message("user", "next")]
        out = await svc.maybe_compact(agent, msgs, "")
        assert out[0].meta.get("compaction") and out[-1].content == "next"
    asyncio.run(main())


def _inv(tmp_path, call_id: str = "call_1", args: dict | None = None) -> ToolInvocation:
    return ToolInvocation(ToolCall(call_id, "shell", args or {"cmd": "make test"}), None,
                          session_id="ses_1", workspace=str(tmp_path))


def test_spill_writes_file_and_shortens(tmp_path):
    async def main():
        root, _, _ = await setup(comp.Config(spill_chars=1000, spill_head=100, spill_tail=50))
        content = "H" * 100 + "M" * 5000 + "T" * 50
        result = ToolResult(content, is_error=True, data={"exit_code": 1}, meta={"k": 1})
        out = await root.waterfall("tools/post-execute", (_inv(tmp_path), result), final=lambda pair: pair[1])
        assert isinstance(out, ToolResult)
        path = os.path.join(str(tmp_path), ".polis", "spill", "ses_1", "call_1.txt")
        assert open(path, encoding="utf-8").read() == content
        assert out.content.startswith("H" * 100) and out.content.endswith("T" * 50)
        assert "M" not in out.content.replace("omitted", "")
        assert "[5000 chars omitted; full output saved to .polis/spill/ses_1/call_1.txt; " \
               "read it with read_file using offset/limit]" in out.content
        assert out.is_error is True and out.data == {"exit_code": 1}
        assert out.meta == {"k": 1, "spilled_to": path, "original_chars": len(content)}
        # paging a spill file is clipped, not spilled again
        again = await root.waterfall("tools/post-execute",
                                     (_inv(tmp_path, "call_2", {"path": ".polis/spill/ses_1/call_1.txt"}), result),
                                     final=lambda pair: pair[1])
        assert "spilled_to" not in again.meta and again.meta["truncated"] is True
        assert not os.path.exists(os.path.join(str(tmp_path), ".polis", "spill", "ses_1", "call_2.txt"))
    asyncio.run(main())


def test_small_results_untouched(tmp_path):
    async def main():
        root, _, _ = await setup()
        result = ToolResult("small output")
        out = await root.waterfall("tools/post-execute", (_inv(tmp_path), result), final=lambda pair: pair[1])
        assert out is result
        assert not os.path.exists(os.path.join(str(tmp_path), ".polis"))
    asyncio.run(main())


def test_dispose_removes_listener_and_service(tmp_path):
    async def main():
        root, pctx, _ = await setup(comp.Config(spill_chars=10, spill_head=2, spill_tail=2))
        big = ToolResult("z" * 100)
        out = await root.waterfall("tools/post-execute", (_inv(tmp_path), big), final=lambda pair: pair[1])
        assert out is not big
        await pctx.dispose()
        assert root.get("compaction") is None
        out2 = await root.waterfall("tools/post-execute", (_inv(tmp_path, "c2"), big), final=lambda pair: pair[1])
        assert out2 is big
    asyncio.run(main())
