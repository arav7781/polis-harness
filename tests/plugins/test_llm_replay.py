import asyncio
import json
import threading

import pytest

from polis.kernel import Context
from polis.kernel.types import LLMRequest, Message, ToolSpec
from polis.plugins import llm_replay as lr
from polis.plugins import llm_scripted as ls
from polis.plugins.llm_replay import ReplayLLM, ReplayMiss, request_key
from polis.plugins.llm_scripted import ScriptedLLM

TOOLS = [ToolSpec("read", "read a file", {"type": "object", "properties": {"p": {"type": "string"}}})]


def req(text, model=None, **meta):
    return LLMRequest([Message("user", text, meta={"x": meta.get("agent")})], list(TOOLS), model,
                      "be brief", meta=meta)


def make_inner():
    inner = ScriptedLLM()
    n = {"i": 0}

    def pol(r):
        n["i"] += 1
        if "tool" in r.messages[-1].content:
            return {"tool": "read", "args": {"p": "a"}}
        return f"answer {n['i']} to {r.messages[-1].content}"
    inner.register("*", pol)
    return inner


def test_key_ignores_meta_and_descriptions():
    a = req("hi", agent="a1", session_id="s1")
    b = req("hi", agent="a2", session_id="s2")
    assert request_key(a) == request_key(b)
    c = req("hi")
    c.tools = [ToolSpec("read", "other words", TOOLS[0].parameters)]
    assert request_key(c) == request_key(a)
    assert request_key(req("hi", model="m")) != request_key(a)
    d = req("hi")
    d.system = "other"
    assert request_key(d) != request_key(a)


def test_record_then_replay_equal(tmp_path):
    path = str(tmp_path / "rec.jsonl")

    async def main():
        rec = ReplayLLM(make_inner(), path, "record")
        r1 = await rec.complete(req("hello"))
        r2 = await rec.complete(req("call a tool"))
        assert rec.recorded == 2
        lines = [json.loads(l) for l in open(path)]
        assert {"key", "request", "response"} <= set(lines[0])
        assert {"message", "usage", "stop_reason"} <= set(lines[0]["response"])

        class Boom:
            default_model = "boom"

            async def complete(self, r):
                raise AssertionError("inner must not be called in replay")
        rep = ReplayLLM(Boom(), path, "replay")
        p1 = await rep.complete(req("hello", agent="other"))
        p2 = await rep.complete(req("call a tool"))
        for a, b in ((r1, p1), (r2, p2)):
            assert a.message.to_dict() == b.message.to_dict()
            assert a.usage == b.usage and a.stop_reason == b.stop_reason and a.model == b.model
        assert p2.message.tool_calls[0].name == "read"
        chunks = [c async for c in rep.stream(req("hello"))]
        assert "".join(c.text for c in chunks) == r1.message.content and chunks[-1].done
        assert rep.hits == 3
    asyncio.run(main())


def test_repeated_key_replays_in_order(tmp_path):
    path = str(tmp_path / "rec.jsonl")

    async def main():
        rec = ReplayLLM(make_inner(), path, "record")
        a = await rec.complete(req("same"))
        b = await rec.complete(req("same"))
        assert a.message.content != b.message.content
        rep = ReplayLLM(None, path, "replay")
        got = [(await rep.complete(req("same"))).message.content for _ in range(3)]
        assert got == [a.message.content, b.message.content, b.message.content]
    asyncio.run(main())


def test_auto_mode(tmp_path):
    path = str(tmp_path / "auto.jsonl")

    async def main():
        inner = make_inner()
        auto = ReplayLLM(inner, path, "auto")
        x = await auto.complete(req("q1"))
        y = await auto.complete(req("q1"))  # now recorded
        assert x.message.content == y.message.content
        assert inner.calls == 1 and auto.hits == 1 and auto.misses == 1
        # a fresh instance over the same file replays without calling inner
        inner2 = make_inner()
        auto2 = ReplayLLM(inner2, path, "auto")
        z = await auto2.complete(req("q1"))
        assert z.message.content == x.message.content and inner2.calls == 0
        chunks = [c async for c in auto2.stream(req("q2 new"))]  # stream miss records
        assert chunks[-1].done and inner2.calls == 1
        assert len(open(path).read().splitlines()) == 2
    asyncio.run(main())


def test_miss_lists_closest(tmp_path):
    path = str(tmp_path / "rec.jsonl")

    async def main():
        rec = ReplayLLM(make_inner(), path, "record")
        for t in ("alpha report", "beta report", "gamma summary", "delta list"):
            await rec.complete(req(t))
        rep = ReplayLLM(None, path, "replay")
        with pytest.raises(ReplayMiss) as ei:
            await rep.complete(req("alpha reports"))
        e = ei.value
        assert len(e.closest) == 3
        assert e.closest[0][1]["last"] == "alpha report"
        assert "closest recorded requests" in str(e) and "alpha report" in str(e)
        with pytest.raises(ReplayMiss):
            [c async for c in rep.stream(req("nothing like it"))]
        empty = ReplayLLM(None, str(tmp_path / "none.jsonl"), "replay")
        with pytest.raises(ReplayMiss, match="empty"):
            await empty.complete(req("x"))
    asyncio.run(main())


def test_concurrent_writes_do_not_interleave(tmp_path):
    path = str(tmp_path / "conc.jsonl")

    async def main():
        rec = ReplayLLM(make_inner(), path, "record")
        await asyncio.gather(*(rec.complete(req(f"q{i} " + "x" * 500)) for i in range(50)))

    asyncio.run(main())
    rec = ReplayLLM(make_inner(), path, "record")

    def worker(i):
        asyncio.run(rec.complete(req(f"t{i} " + "y" * 500)))
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    lines = open(path).read().splitlines()
    assert len(lines) == 58
    assert all(json.loads(l)["key"] for l in lines)
    assert len(ReplayLLM(None, path, "replay")._entries) == 58


def test_plugin_wraps_and_dispose_restores(tmp_path):
    async def main():
        root = Context()
        root.workspace = str(tmp_path)  # type: ignore[attr-defined]
        await root.plugin(ls.Plugin, None)
        inner = root.llm
        child = await root.plugin(lr.Plugin, lr.Config(mode="auto", path="rec/llm.jsonl"))
        assert isinstance(root.llm, ReplayLLM) and root.llm.inner is inner
        assert root.llm.default_model == "scripted"
        await root.llm.complete(req("hi"))
        assert (tmp_path / "rec" / "llm.jsonl").exists()
        await child.dispose()
        assert root.llm is inner
        with pytest.raises(ValueError):
            ReplayLLM(inner, "x", "bogus")
    asyncio.run(main())


def test_requires_llm():
    async def main():
        from polis.kernel import MissingService
        with pytest.raises(MissingService):
            await Context().plugin(lr.Plugin, None)
    asyncio.run(main())
