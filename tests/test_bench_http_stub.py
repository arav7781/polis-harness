"""The scripted HTTP model + MCP stub used for harnesses that reach their model
over HTTP (OpenCode, Polis (HTTP)): same answers as the in-process policy, plain
and streamed, MCP tool calls, the goal policy's kill as an HTTP 400."""

import asyncio
import json

import httpx

from bench.harnesses.common import expected_output, prompt_for
from bench.harnesses.http_stub import Stub, harness_policy, harness_tools, resolve_tool


def _run(coro):
    return asyncio.run(coro)


async def _with_stub(fn, policy=None, tools=None):
    stub = Stub(policy or harness_policy(0.0), harness_tools() if tools is None else tools)
    port = await stub.start()
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as c:
            return await fn(c, stub)
    finally:
        await stub.stop()


def _body(messages, tools=("bench_work",), stream=False):
    return {"model": "scripted", "stream": stream, "messages": messages,
            "tools": [{"type": "function", "function": {"name": n, "parameters": {}}} for n in tools]}


def test_resolve_tool_maps_mcp_names():
    assert resolve_tool("work", ["bench_work", "task"]) == "bench_work"
    assert resolve_tool("work", ["work"]) == "work"
    assert resolve_tool("work", []) == "work"


def test_agent_turns_plain_json():
    async def fn(c, stub):
        user = {"role": "user", "content": prompt_for("T1")}
        r = (await c.post("/v1/chat/completions", json=_body([{"role": "system", "content": "x"}, user]))).json()
        call = r["choices"][0]["message"]["tool_calls"][0]
        assert call["function"]["name"] == "bench_work"
        args = json.loads(call["function"]["arguments"])
        tool = {"role": "tool", "tool_call_id": call["id"], "content": "T1:0:ok"}
        asst = {"role": "assistant", "content": None, "tool_calls": [call]}
        r = (await c.post("/v1/chat/completions", json=_body([user, asst, tool]))).json()
        assert r["choices"][0]["message"]["content"] == expected_output("T1")
        assert args == {"task": "T1", "i": 0}
        assert stub.stats["model_agent"] == 2
    _run(_with_stub(fn))


def test_streamed_tool_call():
    async def fn(c, stub):
        r = await c.post("/v1/chat/completions",
                         json=_body([{"role": "user", "content": prompt_for("T2")}], stream=True))
        events = [json.loads(line[6:]) for line in r.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        calls = [tc for e in events for tc in (e["choices"][0]["delta"].get("tool_calls") or [])]
        assert calls and calls[0]["function"]["name"] == "bench_work"
        assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
        assert r.text.rstrip().endswith("data: [DONE]")
    _run(_with_stub(fn))


def test_mcp_tools():
    async def fn(c, stub):
        init = (await c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                           "params": {"protocolVersion": "2025-06-18"}})).json()
        assert init["result"]["capabilities"]["tools"] is not None
        assert (await c.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})).status_code == 202
        names = [t["name"] for t in (await c.post("/mcp", json={"jsonrpc": "2.0", "id": 2,
                                                               "method": "tools/list"})).json()["result"]["tools"]]
        assert "work" in names and "add_shared" in names
        r = (await c.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                        "params": {"name": "work", "arguments": {"task": "T3", "i": 0}}})).json()
        assert r["result"]["content"][0]["text"] == "T3:0:ok"
    _run(_with_stub(fn))


def test_goal_kill_is_http_400():
    from bench.goal.fw_plain import Adapter
    from bench.goal.http import goal_policy
    from bench.goal.world import make_world

    async def main():
        a = Adapter()
        w = make_world(50, 7, crash_frac=0.1)
        await a.start(w, 0.0, "/tmp")
        task = w.task(sorted(w.doomed)[0])
        report = a.observe(task.id)

        async def fn(c, stub):
            msgs = [{"role": "user", "content": w.worker_prompt(task)},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c0", "type": "function", "function": {"name": "bench_observe", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c0", "content": report}]
            r = await c.post("/v1/chat/completions", json=_body(msgs, tools=("bench_observe", "bench_share")))
            assert r.status_code == 400 and "kill" in r.text
            assert task.id in a.killed
            r = await c.post("/v1/chat/completions", json=_body(msgs, tools=("bench_observe", "bench_share")))
            call = r.json()["choices"][0]["message"]["tool_calls"][0]
            assert call["function"]["name"] == "bench_share"
        await _with_stub(fn, policy=goal_policy(a), tools={})
    _run(main())
