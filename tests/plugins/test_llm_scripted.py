import asyncio
import json
import time

import pytest

from polis.kernel import Context
from polis.kernel.types import LLMRequest, LLMResponse, Message, ToolCall, Usage
from polis.plugins import llm_scripted as ls
from polis.plugins.llm_scripted import (ScriptedLLM, called, last_tool_results, step,
                                        tool_results_by_name, user_text)


def req(*messages, **meta):
    return LLMRequest(list(messages), meta=meta)


def convo():
    return [
        Message("user", "file the return"),
        Message("assistant", "", [ToolCall("c1", "read", {"p": "a"}), ToolCall("c2", "calc", {})]),
        Message("tool", "A-contents", tool_call_id="c1", name="read"),
        Message("tool", "42", tool_call_id="c2"),  # no name: matched by id
        Message("assistant", "", [ToolCall("c3", "read", {"p": "b"})]),
        Message("tool", "B-contents", tool_call_id="c3", name="read"),
    ]


def test_policy_selection_order():
    async def main():
        llm = ScriptedLLM()
        assert (await llm.complete(req(Message("user", "hi")))).message.content == "OK"
        rm_star = llm.register("*", lambda r: "star")
        llm.register("planner", lambda r: "planner")
        llm.register("pol", lambda r: "pol")
        assert (await llm.complete(req(Message("user", "x"), agent="planner"))).message.content == "planner"
        # unknown agent falls to meta policy, then "*"
        assert (await llm.complete(req(Message("user", "x"), agent="nobody", policy="pol"))).message.content == "pol"
        assert (await llm.complete(req(Message("user", "x"), agent="nobody"))).message.content == "star"
        rm_star()
        assert (await llm.complete(req(Message("user", "x")))).message.content == "OK"
    asyncio.run(main())


def test_register_stacks_and_none_falls_through():
    async def main():
        llm = ScriptedLLM()
        rm1 = llm.register("w", lambda r: "first")
        rm2 = llm.register("w", lambda r: "second")
        assert (await llm.complete(req(Message("user", "x"), agent="w"))).message.content == "second"
        rm2()
        assert (await llm.complete(req(Message("user", "x"), agent="w"))).message.content == "first"
        rm1()
        assert "w" not in llm.policies()
        llm.register("w", lambda r: None)
        assert (await llm.complete(req(Message("user", "x"), agent="w"))).message.content == "OK"
    asyncio.run(main())


def test_async_policy_and_shapes():
    async def main():
        llm = ScriptedLLM()

        async def pol(r):
            await asyncio.sleep(0)
            return {"tool": "read", "args": {"p": "x"}, "text": "reading"}
        llm.register("*", pol)
        r = await llm.complete(req(Message("user", "go")))
        assert r.stop_reason == "tool_use"
        assert r.message.content == "reading"
        assert r.message.tool_calls[0].name == "read" and r.message.tool_calls[0].arguments == {"p": "x"}
        assert r.model == "scripted"

        llm.push(Message("assistant", "msg"), LLMResponse(Message("assistant", "resp"), Usage(1, 2)),
                 {"text": "dict-text"})
        assert (await llm.complete(req(Message("user", "a")))).message.content == "msg"
        r2 = await llm.complete(req(Message("user", "a")))
        assert r2.message.content == "resp" and r2.usage.output_tokens == 2  # given usage kept
        assert (await llm.complete(req(Message("user", "a")))).message.content == "dict-text"
        with pytest.raises(TypeError):
            llm.push(42)
            await llm.complete(req(Message("user", "a")))
    asyncio.run(main())


def test_parallel_tool_calls_and_deterministic_ids():
    async def main():
        llm = ScriptedLLM()
        llm.register("*", lambda r: [{"tool": "a", "args": {"i": 1}}, {"tool": "b", "args": {}},
                                     {"tool": "a", "args": {"i": 2}}])
        r1 = await llm.complete(req(Message("user", "go")))
        r2 = await llm.complete(req(Message("user", "go")))
        names = [c.name for c in r1.message.tool_calls]
        assert names == ["a", "b", "a"]
        ids = [c.id for c in r1.message.tool_calls]
        assert len(set(ids)) == 3
        assert ids == [c.id for c in r2.message.tool_calls]  # reproducible
        assert r1.stop_reason == "tool_use"
    asyncio.run(main())


def test_helpers():
    r = req(*convo())
    assert [m.content for m in last_tool_results(r)] == ["B-contents"]
    assert tool_results_by_name(r) == {"read": ["A-contents", "B-contents"], "calc": ["42"]}
    assert step(r) == 2
    assert step(req(Message("user", "x"))) == 0
    assert user_text(r) == "file the return"
    assert called(r, "calc") and not called(r, "write")
    msgs = convo()[:4]
    assert [m.content for m in last_tool_results(req(*msgs))] == ["A-contents", "42"]
    comp = [Message("user", "summary", meta={"compaction": True}), Message("user", "real")]
    assert user_text(req(*comp)) == "real"
    assert user_text(req()) == ""


def test_default_summarises_tool_results():
    async def main():
        llm = ScriptedLLM()
        r = await llm.complete(req(*convo()))
        assert r.message.content.startswith("OK.")
        assert "read: B-contents" in r.message.content
    asyncio.run(main())


def test_usage_estimate():
    async def main():
        llm = ScriptedLLM()
        llm.register("*", lambda r: "abcde")  # 5 chars -> 2 tokens
        r = await llm.complete(LLMRequest([Message("user", "x" * 9)], system="yyy"))  # 12 chars -> 3
        assert r.usage.input_tokens == 3 and r.usage.output_tokens == 2
    asyncio.run(main())


def test_script_file_plugin_and_queue_before_policy(tmp_path):
    script = tmp_path / "demo.json"
    script.write_text(json.dumps(["hello", {"tool": "ls", "args": {"path": "."}},
                                  [{"tool": "a", "args": {}}, {"tool": "b", "args": {}}]]))

    async def main():
        root = Context()
        root.workspace = str(tmp_path)  # type: ignore[attr-defined]
        child = await root.plugin(ls.Plugin, ls.Config(script="demo.json"))
        llm = root.llm
        assert isinstance(llm, ScriptedLLM)
        llm.register("*", lambda r: "policy")
        outs = [await llm.complete(req(Message("user", "x"))) for _ in range(4)]
        assert outs[0].message.content == "hello"
        assert outs[1].message.tool_calls[0].name == "ls"
        assert [c.name for c in outs[2].message.tool_calls] == ["a", "b"]
        assert outs[3].message.content == "policy"
        await child.dispose()
        assert not root.has("llm")
    asyncio.run(main())


def test_latency_overlaps():
    async def main():
        llm = ScriptedLLM(latency_seconds=0.2)
        t = time.monotonic()
        outs = await asyncio.gather(*(llm.complete(req(Message("user", str(i)))) for i in range(10)))
        assert time.monotonic() - t < 0.5
        assert len(outs) == 10 and llm.calls == 10
    asyncio.run(main())


def test_stream_chunks_and_event():
    async def main():
        root = Context()
        await root.plugin(ls.Plugin, None)
        seen = []
        root.on("llm/stream", lambda chunk, meta: seen.append(chunk))
        root.llm.register("*", lambda r: "one two  three")
        chunks = [c async for c in root.llm.stream(req(Message("user", "x")))]
        assert "".join(c.text for c in chunks) == "one two  three"
        assert [c.text for c in chunks[:-1]] == ["one", " two", "  three"]
        assert chunks[-1].done and chunks[-1].response.message.content == "one two  three"
        assert len(seen) == len(chunks)
        root.llm.register("*", lambda r: {"tool": "t", "args": {}})
        chunks = [c async for c in root.llm.stream(req(Message("user", "x")))]
        assert chunks[0].tool_call.name == "t" and chunks[-1].done
    asyncio.run(main())
