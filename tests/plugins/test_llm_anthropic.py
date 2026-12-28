"""Tests for polis.plugins.llm_anthropic against a local fake Messages API."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from polis.kernel.types import LLMRequest, Message, StreamChunk, ToolCall, ToolSpec
from polis.plugins import llm_anthropic as la
from polis.testing import make_ctx

KEY = "sk-test-secret-key"


class FakeAPI:
    """Serves queued (status, headers, body) replies; records requests."""

    def __init__(self) -> None:
        self.replies: list[tuple[int, dict, Any]] = []
        self.requests: list[dict] = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                api.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                     "body": body})
                status, headers, payload = api.replies.pop(0) if api.replies else (500, {}, {"type": "error"})
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def api():
    a = FakeAPI()
    yield a
    a.close()


class Creds:
    def __init__(self, values: dict):
        self.values = values

    def get(self, name: str):
        return self.values.get(name)


def make_llm(api: FakeAPI, **cfg: Any) -> la.AnthropicLLM:
    sleeps: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    llm = la.AnthropicLLM(la.Config(base_url=api.url, api_key_env="POLIS_TEST_ANTHROPIC_KEY", **cfg),
                          credentials=Creds({"POLIS_TEST_ANTHROPIC_KEY": KEY}), sleep=fake_sleep)
    llm.sleeps = sleeps  # type: ignore[attr-defined]
    return llm


def ok_message(content: list[dict], stop: str = "end_turn", usage: dict | None = None) -> dict:
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
            "content": content, "stop_reason": stop,
            "usage": usage or {"input_tokens": 10, "output_tokens": 3}}


def conversation() -> LLMRequest:
    msgs = [
        Message("user", "read two files"),
        Message("assistant", "", [ToolCall("tu_1", "read", {"path": "a"}), ToolCall("tu_2", "read", {"path": "b"})]),
        Message("tool", "A", tool_call_id="tu_1", name="read"),
        Message("tool", "boom", tool_call_id="tu_2", name="read", meta={"is_error": True}),
        Message("assistant", "done reading"),
        Message("user", "thanks"),
    ]
    tools = [ToolSpec("read", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}}),
             ToolSpec("noop", "Nothing", {})]
    return LLMRequest(msgs, tools, system="You are a worker.", meta={"agent_id": "a1"})


def test_request_mapping(api: FakeAPI) -> None:
    api.replies.append((200, {}, ok_message([{"type": "text", "text": "hi"}])))
    llm = make_llm(api)
    asyncio.run(llm.complete(conversation()))
    req = api.requests[0]
    assert req["path"] == "/v1/messages"
    h = req["headers"]
    assert h["x-api-key"] == KEY and h["anthropic-version"] == "2023-06-01"
    body = req["body"]
    assert body["model"] == "claude-sonnet-4-5" and body["max_tokens"] == 8192
    assert body["system"] == [{"type": "text", "text": "You are a worker.", "cache_control": {"type": "ephemeral"}}]
    m = body["messages"]
    assert [x["role"] for x in m] == ["user", "assistant", "user", "assistant", "user"]
    # empty assistant text omitted, tool calls as tool_use
    assert m[1]["content"] == [{"type": "tool_use", "id": "tu_1", "name": "read", "input": {"path": "a"}},
                               {"type": "tool_use", "id": "tu_2", "name": "read", "input": {"path": "b"}}]
    # two tool messages merged into ONE user message
    assert m[2]["content"] == [{"type": "tool_result", "tool_use_id": "tu_1", "content": "A"},
                               {"type": "tool_result", "tool_use_id": "tu_2", "content": "boom", "is_error": True}]
    assert m[3]["content"] == [{"type": "text", "text": "done reading"}]
    tools = body["tools"]
    assert tools[0] == {"name": "read", "description": "Read a file",
                        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}
    assert "cache_control" not in tools[0]
    assert tools[1]["input_schema"] == {"type": "object", "properties": {}}
    assert tools[1]["cache_control"] == {"type": "ephemeral"}


def test_no_caching_and_overrides() -> None:
    req = LLMRequest([Message("user", "x")], [ToolSpec("t", "d", {"type": "object"})], model="claude-x",
                     system="S", temperature=0.2, max_tokens=99, stop=["END"])
    p = la.build_payload(req, la.Config(prompt_caching=False))
    assert p["model"] == "claude-x" and p["max_tokens"] == 99 and p["temperature"] == 0.2
    assert p["stop_sequences"] == ["END"]
    assert "cache_control" not in p["system"][-1] and "cache_control" not in p["tools"][-1]


def test_log_repair() -> None:
    # a tool_use with no result (crash) and a result whose tool_use was compacted away
    msgs = [Message("user", "[Summary]"),
            Message("tool", "old", tool_call_id="gone", name="x"),
            Message("assistant", "", [ToolCall("tu_9", "x", {})]),
            Message("user", "resume")]
    _, m = la.map_messages(msgs)
    assert m[0]["role"] == "user"
    assert all(b["type"] == "text" for b in m[0]["content"])
    assert any("old" in b["text"] for b in m[0]["content"])
    assert m[2]["content"][0] == {"type": "tool_result", "tool_use_id": "tu_9", "is_error": True,
                                  "content": "no result was recorded for this tool call"}
    assert m[2]["content"][1] == {"type": "text", "text": "resume"}


def test_response_parsing(api: FakeAPI) -> None:
    api.replies.append((200, {}, ok_message(
        [{"type": "thinking", "thinking": "hmm", "signature": "sig"},
         {"type": "text", "text": "Let me "}, {"type": "text", "text": "check."},
         {"type": "tool_use", "id": "tu_1", "name": "read", "input": {"path": "x"}}],
        stop="tool_use",
        usage={"input_tokens": 5, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20,
               "output_tokens": 7})))
    resp = asyncio.run(make_llm(api).complete(conversation()))
    assert resp.message.role == "assistant" and resp.message.content == "Let me check."
    assert resp.message.tool_calls == [ToolCall("tu_1", "read", {"path": "x"})]
    assert resp.message.meta["thinking"] == [{"type": "thinking", "thinking": "hmm", "signature": "sig"}]
    assert resp.stop_reason == "tool_use" and resp.model == "claude-test"
    assert (resp.usage.input_tokens, resp.usage.cached_tokens, resp.usage.output_tokens) == (125, 100, 7)
    # thinking is not resent
    _, m = la.map_messages([Message("user", "q"), resp.message])
    assert all(b["type"] != "thinking" for b in m[1]["content"])
    assert la.map_stop_reason("stop_sequence", False) == "stop"
    assert la.map_stop_reason("max_tokens", False) == "max_tokens"


def sse(events: list[dict]) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


STREAM = [
    {"type": "message_start", "message": {"id": "msg_s", "model": "claude-test", "content": [],
                                          "usage": {"input_tokens": 12, "cache_read_input_tokens": 8,
                                                    "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "ping"},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1,
     "content_block": {"type": "tool_use", "id": "tu_s", "name": "read", "input": {}}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"pa'}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": 'th": "f.txt"}'}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 30}},
    {"type": "message_stop"},
]


def test_streaming(api: FakeAPI) -> None:
    api.replies.append((200, {"content-type": "text/event-stream"}, sse(STREAM)))

    async def go():
        ctx = await make_ctx()
        seen: list[StreamChunk] = []
        ctx.on("llm/stream", lambda chunk, meta: seen.append(chunk))
        llm = make_llm(api)
        llm.ctx = ctx
        chunks = [c async for c in llm.stream(conversation())]
        return chunks, seen

    chunks, seen = asyncio.run(go())
    assert api.requests[0]["body"]["stream"] is True
    assert [c.text for c in chunks if c.text] == ["Hel", "lo"]
    calls = [c.tool_call for c in chunks if c.tool_call]
    assert calls == [ToolCall("tu_s", "read", {"path": "f.txt"})]
    assert chunks[-1].done and sum(c.done for c in chunks) == 1
    r = chunks[-1].response
    assert r.message.content == "Hello" and r.message.tool_calls == calls
    assert r.stop_reason == "tool_use" and r.model == "claude-test"
    assert (r.usage.input_tokens, r.usage.cached_tokens, r.usage.output_tokens) == (20, 8, 30)
    assert len(seen) == len(chunks)


def test_stream_error_before_output_is_retried(api: FakeAPI) -> None:
    err = [{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}]
    api.replies.append((200, {}, sse(err)))
    api.replies.append((200, {}, sse(STREAM)))

    async def go():
        llm = make_llm(api)
        return [c async for c in llm.stream(conversation())], llm

    chunks, llm = asyncio.run(go())
    assert len(api.requests) == 2 and chunks[-1].response.message.content == "Hello"


def test_retry_on_529_honours_retry_after(api: FakeAPI) -> None:
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    api.replies.append((529, {"retry-after": "2"}, overloaded))
    api.replies.append((529, {}, overloaded))
    api.replies.append((200, {}, ok_message([{"type": "text", "text": "ok"}])))
    llm = make_llm(api, backoff_base=0.01)
    resp = asyncio.run(llm.complete(conversation()))
    assert resp.message.content == "ok" and len(api.requests) == 3
    assert llm.sleeps[0] == 2.0 and llm.sleeps[1] < 0.1


def test_retries_exhausted(api: FakeAPI) -> None:
    for _ in range(3):
        api.replies.append((503, {}, {"type": "error", "error": {"type": "api_error", "message": "x"}}))
    llm = make_llm(api, max_retries=2, backoff_base=0)
    with pytest.raises(la.LLMError) as ei:
        asyncio.run(llm.complete(conversation()))
    assert ei.value.status == 503 and ei.value.retryable and len(api.requests) == 3


def test_no_retry_on_400(api: FakeAPI) -> None:
    api.replies.append((400, {}, {"type": "error",
                                  "error": {"type": "invalid_request_error", "message": "bad tool"}}))
    llm = make_llm(api)
    with pytest.raises(la.LLMError) as ei:
        asyncio.run(llm.complete(conversation()))
    e = ei.value
    assert e.status == 400 and not e.retryable and "bad tool" in str(e)
    assert KEY not in str(e) and KEY not in e.body
    assert len(api.requests) == 1 and llm.sleeps == []


def test_connection_error_is_retryable() -> None:
    llm = la.AnthropicLLM(la.Config(base_url="http://127.0.0.1:9", max_retries=1, timeout=2,
                                    api_key_env="POLIS_TEST_ANTHROPIC_KEY"),
                          credentials=Creds({"POLIS_TEST_ANTHROPIC_KEY": KEY}),
                          sleep=lambda d: asyncio.sleep(0))
    with pytest.raises(la.LLMError) as ei:
        asyncio.run(llm.complete(conversation()))
    assert ei.value.status == 0 and ei.value.retryable


def test_missing_key_at_call_time(api: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLIS_TEST_ANTHROPIC_KEY", raising=False)

    async def go():
        ctx = await make_ctx()
        child = await ctx.plugin(la.Plugin, la.Config(base_url=api.url, api_key_env="POLIS_TEST_ANTHROPIC_KEY"))
        llm = ctx.get("llm")
        assert isinstance(llm, la.AnthropicLLM) and llm.default_model == "claude-sonnet-4-5"
        with pytest.raises(la.MissingAPIKey) as ei:
            await llm.complete(conversation())
        assert "POLIS_TEST_ANTHROPIC_KEY" in str(ei.value)
        await child.dispose()
        assert ctx.get("llm") is None

    asyncio.run(go())
    assert api.requests == []


def test_plugin_uses_credentials_and_env(api: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    api.replies.append((200, {}, ok_message([{"type": "text", "text": "a"}])))
    api.replies.append((200, {}, ok_message([{"type": "text", "text": "b"}])))

    class Settings:
        def get(self, key, default=None):
            return default

        def section(self, name):
            return {"model": "claude-from-settings", "extra_headers": {"x-trace": "1"},
                    "anthropic": {"max_tokens": 1234}} if name == "llm" else {}

    async def go():
        ctx = await make_ctx(credentials=Creds({"POLIS_TEST_ANTHROPIC_KEY": "from-creds"}), settings=Settings())
        await ctx.plugin(la.Plugin, {"base_url": api.url, "api_key_env": "POLIS_TEST_ANTHROPIC_KEY"})
        await ctx.llm.complete(LLMRequest([Message("user", "x")]))
        ctx2 = await make_ctx()
        monkeypatch.setenv("POLIS_TEST_ANTHROPIC_KEY", "from-env")
        await ctx2.plugin(la.Plugin, la.Config(base_url=api.url + "/v1", api_key_env="POLIS_TEST_ANTHROPIC_KEY"))
        await ctx2.llm.complete(LLMRequest([Message("user", "x")]))

    asyncio.run(go())
    r1, r2 = api.requests
    assert r1["headers"]["x-api-key"] == "from-creds" and r1["headers"]["x-trace"] == "1"
    assert r1["body"]["model"] == "claude-from-settings" and r1["body"]["max_tokens"] == 1234
    assert r2["headers"]["x-api-key"] == "from-env" and r2["path"] == "/v1/messages"
