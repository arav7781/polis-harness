"""Tests for polis.plugins.llm_openai against a fake OpenAI-compatible server on 127.0.0.1."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from polis.kernel import Context
from polis.kernel.types import LLMRequest, Message, StreamChunk, ToolCall, ToolSpec
from polis.plugins import llm_openai
from polis.plugins.llm_openai import LLMError, OpenAIChat, endpoint_url
from polis.testing import fake_plugin


class FakeServer:
    """Serves queued replies: ("json", status, body, headers) or ("sse", [lines])."""

    def __init__(self) -> None:
        self.replies: list[tuple] = []
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                reply = outer.replies.pop(0) if outer.replies else ("json", 200, _completion("ok"), {})
                if reply[0] == "sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for line in reply[1]:
                        self.wfile.write((line + "\n").encode())
                        self.wfile.flush()
                    return
                _, status, payload, headers = reply
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _completion(content: str = "", tool_calls: Any = None, finish: str = "stop", usage: Any = None,
                **msg_extra: Any) -> dict:
    msg: dict = {"role": "assistant", "content": content, **msg_extra}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "cmpl-1", "model": "deepseek-chat", "object": "chat.completion",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


class Creds:
    def __init__(self, values: dict):
        self.values = values

    def get(self, name: str):
        return self.values.get(name)


class Sett:
    def __init__(self, sec: dict):
        self.sec = sec

    def section(self, name: str) -> dict:
        return dict(self.sec) if name == "llm" else {}

    def get(self, key: str, default: Any = None) -> Any:
        return default


async def load(config: dict, settings: dict | None = None, creds: dict | None = None) -> tuple[Context, OpenAIChat]:
    root = Context()
    services: dict = {}
    if settings is not None:
        services["settings"] = Sett(settings)
    if creds is not None:
        services["credentials"] = Creds(creds)
    if services:
        await root.plugin(fake_plugin(**services))
    cfg = llm_openai.Config(**config)
    await root.plugin(llm_openai.Plugin, cfg, name="llm")
    client = root.require("llm")
    client.sleep = _no_sleep(client)
    return root, client


def _no_sleep(client: OpenAIChat):
    client.delays = []  # type: ignore[attr-defined]

    async def sleep(d: float) -> None:
        client.delays.append(d)  # type: ignore[attr-defined]
    return sleep


def req(*msgs: Message, **kw: Any) -> LLMRequest:
    return LLMRequest(list(msgs) or [Message("user", "hi")], **kw)


def test_endpoint_url_forms():
    assert endpoint_url("https://api.deepseek.com") == "https://api.deepseek.com/chat/completions"
    assert endpoint_url("https://api.deepseek.com/v1/") == "https://api.deepseek.com/v1/chat/completions"
    assert endpoint_url("https://api.openai.com") == "https://api.openai.com/v1/chat/completions"
    assert endpoint_url("http://localhost:11434/v1") == "http://localhost:11434/v1/chat/completions"
    assert endpoint_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1/chat/completions"
    assert endpoint_url("http://x/v1/chat/completions") == "http://x/v1/chat/completions"


def test_plain_completion_and_settings_override(server):
    async def main():
        root, llm = await load({"base_url": server.url}, settings={"model": "from-settings", "timeout": 5},
                               creds={"DEEPSEEK_API_KEY": "sk-test-secret-123"})
        assert llm.default_model == "from-settings"
        assert llm.options.timeout == 5
        server.replies.append(("json", 200, _completion("Hello there"), {}))
        r = await llm.complete(req(system="be brief", temperature=0.2, max_tokens=50, stop=["END"]))
        await root.dispose()
        assert root.get("llm") is None
        return r
    r = asyncio.run(main())
    assert r.message.content == "Hello there" and r.stop_reason == "end_turn"
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.cached_tokens) == (12, 3, 0)
    sent = server.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer sk-test-secret-123"
    b = sent["body"]
    assert b["model"] == "from-settings"
    assert b["messages"][0] == {"role": "system", "content": "be brief"}
    assert b["messages"][1] == {"role": "user", "content": "hi"}
    assert (b["temperature"], b["max_tokens"], b["stop"]) == (0.2, 50, ["END"])
    assert "stream" not in b


def test_plugin_config_wins_over_settings_and_extra_body(server):
    async def main():
        _, llm = await load({"base_url": server.url + "/v1", "model": "cfg-model",
                             "extra_body": {"top_p": 0.5}, "extra_headers": {"X-Test": "1"}},
                            settings={"model": "settings-model"})
        await llm.complete(req(model=None, meta={"extra_body": {"seed": 7}}))
    asyncio.run(main())
    sent = server.requests[0]
    assert sent["body"]["model"] == "cfg-model"
    assert sent["body"]["top_p"] == 0.5 and sent["body"]["seed"] == 7
    assert sent["headers"]["X-Test"] == "1"
    assert "Authorization" not in sent["headers"]  # loopback needs no key


def test_tool_call_round_trip(server):
    async def main():
        _, llm = await load({"base_url": server.url})
        server.replies.append(("json", 200, _completion("", tool_calls=[
            {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}],
            finish="tool_calls", reasoning_content="I should read it"), {}))
        tools = [ToolSpec("read_file", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}}),
                 ToolSpec("noop", "", {})]
        r1 = await llm.complete(req(Message("user", "read a.txt"), tools=tools))
        assert r1.stop_reason == "tool_use"
        assert r1.message.tool_calls == [ToolCall("call_1", "read_file", {"path": "a.txt"})]
        assert r1.message.meta["reasoning"] == "I should read it"
        history = [Message("user", "read a.txt"), r1.message,
                   Message("tool", "contents", tool_call_id="call_1", name="read_file")]
        await llm.complete(req(*history, tools=tools))
    asyncio.run(main())
    b1 = server.requests[0]["body"]
    assert b1["tools"][0] == {"type": "function", "function": {
        "name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
    assert b1["tools"][1]["function"]["parameters"] == {"type": "object", "properties": {}}
    msgs = server.requests[1]["body"]["messages"]
    assert msgs[1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]}
    assert "reasoning_content" not in json.dumps(msgs) and "I should read it" not in json.dumps(msgs)
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_1", "content": "contents"}


def test_invalid_tool_json_kept_raw(server):
    async def main():
        _, llm = await load({"base_url": server.url})
        server.replies.append(("json", 200, _completion("", tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{bad json"}},
            {"id": "c2", "type": "function", "function": {"name": "g", "arguments": ""}},
            {"type": "function", "function": {"name": "h", "arguments": "[1,2]"}}], finish="stop"), {}))
        return await llm.complete(req())
    r = asyncio.run(main())
    calls = r.message.tool_calls
    assert calls[0].arguments == {"_raw": "{bad json"}
    assert calls[1].arguments == {}
    assert calls[2].arguments == {"_raw": "[1,2]"} and calls[2].id  # generated id
    assert r.stop_reason == "tool_use"  # "stop" with tool calls still means tool use


def test_deepseek_cache_usage_and_length(server):
    async def main():
        _, llm = await load({"base_url": server.url})
        server.replies.append(("json", 200, _completion("x", finish="length", usage={
            "prompt_tokens": 100, "completion_tokens": 7, "prompt_cache_hit_tokens": 64,
            "prompt_cache_miss_tokens": 36}), {}))
        server.replies.append(("json", 200, _completion("y", usage={
            "prompt_tokens": 50, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 32}}), {}))
        return await llm.complete(req()), await llm.complete(req())
    a, b = asyncio.run(main())
    assert (a.usage.input_tokens, a.usage.output_tokens, a.usage.cached_tokens) == (100, 7, 64)
    assert a.stop_reason == "max_tokens"
    assert b.usage.cached_tokens == 32


SSE = [
    ": keep-alive",
    'data: {"model":"deepseek-reasoner","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think "}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"reasoning_content":"more"}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"content":"lo"}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"search","arguments":""}}]}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"read","arguments":"{\\"p\\":"}}]}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"q\\": \\"po"}}]}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"lis\\"}"}}]}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"1}"}}]}}]}',
    "",
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
    "",
    'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":9,"prompt_cache_hit_tokens":8}}',
    "",
    "data: [DONE]",
    "",
]


def test_streaming_text_and_tool_deltas(server):
    async def main():
        root, llm = await load({"base_url": server.url, "stream_usage": True})
        seen: list[tuple] = []
        root.on("llm/stream", lambda chunk, meta: seen.append((chunk, meta)))
        server.replies.append(("sse", SSE))
        chunks = [c async for c in llm.stream(req(meta={"agent_id": "a1"}))]
        return chunks, seen
    chunks, seen = asyncio.run(main())
    assert [c.text for c in chunks if c.text] == ["Hel", "lo"]
    calls = [c.tool_call for c in chunks if c.tool_call]
    assert calls == [ToolCall("call_a", "search", {"q": "polis"}), ToolCall("call_b", "read", {"p": 1})]
    assert chunks[-1].done and sum(1 for c in chunks if c.done) == 1
    resp = chunks[-1].response
    assert resp.message.content == "Hello" and resp.stop_reason == "tool_use"
    assert resp.message.meta["reasoning"] == "think more"
    assert (resp.usage.input_tokens, resp.usage.output_tokens, resp.usage.cached_tokens) == (20, 9, 8)
    assert resp.model == "deepseek-reasoner"
    body = server.requests[0]["body"]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert server.requests[0]["headers"]["Accept"] == "text/event-stream"
    assert len(seen) == len(chunks) and seen[0][1] == {"agent_id": "a1"}


def test_complete_can_stream(server):
    async def main():
        _, llm = await load({"base_url": server.url, "stream": True})
        server.replies.append(("sse", ['data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}',
                                       "data: [DONE]"]))  # no blank separators
        return await llm.complete(req())
    r = asyncio.run(main())
    assert r.message.content == "hi" and r.stop_reason == "end_turn"
    assert "stream_options" not in server.requests[0]["body"]


def test_429_then_success_honours_retry_after(server):
    async def main():
        _, llm = await load({"base_url": server.url, "max_retries": 3})
        server.replies.append(("json", 429, {"error": {"message": "rate limited"}}, {"Retry-After": "2"}))
        server.replies.append(("json", 503, {"error": {"message": "busy"}}, {}))
        server.replies.append(("json", 200, _completion("finally"), {}))
        r = await llm.complete(req())
        return r, llm.delays
    r, delays = asyncio.run(main())
    assert r.message.content == "finally"
    assert len(server.requests) == 3
    assert delays[0] == 2.0  # Retry-After honoured
    assert 0.25 <= delays[1] <= 1.0  # second backoff: base 0.5 * 2, jittered into [0.5, 1.0]


def test_retries_exhausted_is_not_retryable(server):
    async def main():
        _, llm = await load({"base_url": server.url, "max_retries": 2})
        for _ in range(3):
            server.replies.append(("json", 500, {"error": {"message": "boom"}}, {}))
        with pytest.raises(LLMError) as ei:
            await llm.complete(req())
        return ei.value
    e = asyncio.run(main())
    assert e.status == 500 and e.retryable is False and len(server.requests) == 3


def test_401_not_retried_and_key_redacted(server):
    secret = "sk-very-secret-key-987654"

    async def main():
        _, llm = await load({"base_url": server.url, "api_key_env": "MY_KEY"}, creds={"MY_KEY": secret})
        server.replies.append(("json", 401, {"error": {"message": f"bad key {secret} Authorization: Bearer {secret}"}}, {}))
        with pytest.raises(LLMError) as ei:
            await llm.complete(req())
        return ei.value, llm.delays
    e, delays = asyncio.run(main())
    assert e.status == 401 and not e.retryable
    assert len(server.requests) == 1 and delays == []
    assert secret not in str(e) and secret not in e.body
    assert "bad key" in str(e)


def test_missing_key_only_at_call_time(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def main():
        _, llm = await load({}, creds={})  # loads fine offline, default DeepSeek endpoint
        assert llm.default_model == "deepseek-chat"
        with pytest.raises(LLMError) as ei:
            await llm.complete(req())
        with pytest.raises(LLMError):
            async for _ in llm.stream(req()):
                pass
        return ei.value
    e = asyncio.run(main())
    assert "DEEPSEEK_API_KEY" in str(e) and not e.retryable


def test_openai_key_fallback_and_env(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    llm = OpenAIChat(llm_openai.resolve_options({"base_url": "https://api.openai.com/v1"}))
    assert llm.api_key() == "sk-openai-env"
    # not an OpenAI host: no fallback to OPENAI_API_KEY
    other = OpenAIChat(llm_openai.resolve_options({"base_url": "https://api.deepseek.com"}))
    with pytest.raises(LLMError):
        other.api_key()


def test_connection_error_retried_then_raised():
    async def main():
        # a port with nothing listening
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        _, llm = await load({"base_url": f"http://127.0.0.1:{port}", "max_retries": 2, "timeout": 2})
        with pytest.raises(LLMError) as ei:
            await llm.complete(req())
        return ei.value, llm.delays
    e, delays = asyncio.run(main())
    assert e.status is None and not e.retryable and len(delays) == 2


def test_stream_error_event(server):
    async def main():
        _, llm = await load({"base_url": server.url})
        server.replies.append(("sse", ['data: {"choices":[{"index":0,"delta":{"content":"a"}}]}', "",
                                       'data: {"error":{"message":"overloaded","code":503}}', ""]))
        got: list[StreamChunk] = []
        with pytest.raises(LLMError) as ei:
            async for c in llm.stream(req()):
                got.append(c)
        return got, ei.value
    got, e = asyncio.run(main())
    assert [c.text for c in got] == ["a"] and "overloaded" in str(e)


def test_stream_abandoned_early_releases_slot(server):
    async def main():
        _, llm = await load({"base_url": server.url, "max_concurrency": 1})
        server.replies.append(("sse", SSE))
        gen = llm.stream(req())
        first = await gen.__anext__()
        await gen.aclose()
        server.replies.append(("json", 200, _completion("next"), {}))
        r = await asyncio.wait_for(llm.complete(req()), 5)  # the only slot was released
        return first, r
    first, r = asyncio.run(main())
    assert first.text == "Hel" and r.message.content == "next"
