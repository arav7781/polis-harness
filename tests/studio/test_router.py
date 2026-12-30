"""RouterLLM: round trips per provider style against the fake server,
tool calls both ways, streaming, retries, errors, and the harness plugin."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import urllib.parse

import pytest

from polis.kernel import Harness
from polis.kernel.types import LLMRequest, Message, ToolCall, ToolSpec
from polis.studio.connections import Connections, sigv4_headers
from polis.studio.router import RouterError, RouterLLM, iter_sse, parse_ref
from polis.studio.vault import KEY_ENV, LocalVault, generate_key

from .test_connections import FakeServer, Reply

KEY = "sk-test-SECRETKEY-0123456789abcdef"
WEATHER = ToolSpec("get_weather", "Weather for a city",
                   {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


@pytest.fixture
def conns(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    return Connections(tmp_path / "state", LocalVault(tmp_path / "vault.json", key=generate_key()),
                       env_vault=False, timeout=5.0)


def make_router(conns, **kw):
    r = RouterLLM(conns, conns.vault, timeout=5.0, **kw)
    r.delays = []

    async def no_sleep(d):
        r.delays.append(d)
    r.sleep = no_sleep
    return r


def run(coro):
    return asyncio.run(coro)


def tool_conversation(call_id: str = "call_1") -> list[Message]:
    """A user turn, the assistant's tool call, and the tool's result."""
    return [Message("user", "Weather in Pune?"),
            Message("assistant", "", [ToolCall(call_id, "get_weather", {"city": "Pune"})]),
            Message("tool", "31C and sunny", tool_call_id=call_id, name="get_weather")]


def openai_answer(content=None, tool_calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"id": "x", "model": "m", "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5,
                      "prompt_tokens_details": {"cached_tokens": 2}}}


# ---------------------------------------------------------------------------
# refs
# ---------------------------------------------------------------------------

def test_parse_ref():
    assert parse_ref("conn_1a2b3c4d/gpt-4.1") == ("conn_1a2b3c4d", "gpt-4.1")
    assert parse_ref("conn_1a2b3c4d/openai/gpt-4o") == ("conn_1a2b3c4d", "openai/gpt-4o")
    assert parse_ref("openai/gpt-4o") == (None, "openai/gpt-4o")
    assert parse_ref("gpt-4.1") == (None, "gpt-4.1")


def test_bare_model_and_missing_connection(conns, server):
    server.route("POST", "/v1/chat/completions", Reply(200, openai_answer("hi")))
    c = conns.create_connection("custom", "gw", {}, base_url=server.url + "/v1")
    r = make_router(conns)
    resp = run(r.complete(LLMRequest([Message("user", "hello")], model="my-model")))
    assert resp.message.content == "hi" and server.requests[-1].body["model"] == "my-model"
    assert resp.message.meta["model_ref"] == f"{c.id}/my-model"
    conns.create_connection("custom", "gw2", {}, base_url=server.url + "/v1")
    with pytest.raises(RouterError, match="doesn't say which connection"):
        run(r.complete(LLMRequest([Message("user", "hello")], model="my-model")))
    r2 = make_router(conns, default_model=f"{c.id}/default-model")
    run(r2.complete(LLMRequest([Message("user", "hello")])))
    assert server.requests[-1].body["model"] == "default-model"
    run(r2.complete(LLMRequest([Message("user", "hello")], model="other")))
    assert server.requests[-1].body["model"] == "other"
    with pytest.raises(RouterError, match="no longer exists"):
        run(r.complete(LLMRequest([Message("user", "x")], model="conn_00000000/m")))


# ---------------------------------------------------------------------------
# round trips per style
# ---------------------------------------------------------------------------

def test_openai_tool_round_trip(conns, server):
    server.route("POST", "/v1/chat/completions", [
        Reply(200, openai_answer(None, [{"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": json.dumps({"city": "Pune"})}}], "tool_calls")),
        Reply(200, openai_answer("It is 31C and sunny in Pune."))])
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    r = make_router(conns)
    first = run(r.complete(LLMRequest([Message("user", "Weather in Pune?")], tools=[WEATHER],
                                      model=f"{c.id}/gpt-4.1-mini", system="Be brief.", max_tokens=100)))
    assert first.stop_reason == "tool_use"
    assert first.message.tool_calls == [ToolCall("call_1", "get_weather", {"city": "Pune"})]
    assert first.usage.input_tokens == 12 and first.usage.cached_tokens == 2 and first.model == "m"
    sent = server.requests[-1]
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert sent.body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert sent.body["tools"][0]["function"]["name"] == "get_weather"
    assert sent.body["max_completion_tokens"] == 100 and "max_tokens" not in sent.body
    second = run(r.complete(LLMRequest(tool_conversation(), tools=[WEATHER], model=f"{c.id}/gpt-4.1-mini")))
    assert second.message.content.startswith("It is 31C") and second.stop_reason == "end_turn"
    msgs = server.requests[-1].body["messages"]
    assert msgs[1]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city": "Pune"}'}
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_1", "content": "31C and sunny"}


def test_gemini_uses_openai_compatible_endpoint(conns, server):
    server.route("POST", "/v1beta/openai/chat/completions", Reply(200, openai_answer("from gemini")))
    c = conns.create_connection("gemini", "g", {"api_key": KEY}, base_url=server.url + "/v1beta/openai")
    resp = run(make_router(conns).complete(LLMRequest([Message("user", "hi")], model=f"{c.id}/gemini-2.5-flash",
                                                      max_tokens=50)))
    assert resp.message.content == "from gemini"
    sent = server.requests[-1]
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert sent.body["model"] == "gemini-2.5-flash" and sent.body["max_tokens"] == 50


def test_azure_deployment_url_and_header(conns, server):
    server.route("POST", "/openai/deployments/prod-gpt41/chat/completions", [
        Reply(200, openai_answer(None, [{"id": "call_9", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Oslo"}'}}], "tool_calls"))])
    c = conns.create_connection("azure", "az", {"api_key": KEY}, base_url=server.url,
                                extra={"deployment": "prod-gpt41", "api_version": "2025-01-01-preview"})
    resp = run(make_router(conns).complete(LLMRequest([Message("user", "Oslo?")], tools=[WEATHER],
                                                      model=f"{c.id}/prod-gpt41")))
    assert resp.message.tool_calls[0].arguments == {"city": "Oslo"}
    sent = server.requests[-1]
    assert sent.query == {"api-version": "2025-01-01-preview"}
    assert sent.headers["api-key"] == KEY and "authorization" not in sent.headers
    assert "model" not in sent.body


def test_anthropic_tool_round_trip(conns, server):
    server.route("POST", "/v1/messages", [
        Reply(200, {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
                    "content": [{"type": "text", "text": "Let me check."},
                                {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                 "input": {"city": "Pune"}}],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 5}}),
        Reply(200, {"id": "msg_2", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
                    "content": [{"type": "text", "text": "31C and sunny."}], "stop_reason": "end_turn",
                    "usage": {"input_tokens": 40, "output_tokens": 6}})])
    c = conns.create_connection("anthropic", "a", {"api_key": KEY}, base_url=server.url)
    r = make_router(conns)
    first = run(r.complete(LLMRequest([Message("user", "Weather in Pune?")], tools=[WEATHER],
                                      model=f"{c.id}/claude-sonnet-5-6", system="Be brief.")))
    assert first.stop_reason == "tool_use" and first.message.content == "Let me check."
    assert first.message.tool_calls == [ToolCall("toolu_1", "get_weather", {"city": "Pune"})]
    assert first.usage.input_tokens == 25 and first.usage.cached_tokens == 5
    sent = server.requests[-1]
    assert sent.headers["x-api-key"] == KEY and sent.headers["anthropic-version"] == "2023-06-01"
    assert sent.body["system"][0]["text"] == "Be brief."
    assert sent.body["tools"][0]["input_schema"]["required"] == ["city"]
    assert sent.body["model"] == "claude-sonnet-5-6"           # bare model id, not "<conn>/<model>"
    second = run(r.complete(LLMRequest(tool_conversation("toolu_1"), tools=[WEATHER],
                                       model=f"{c.id}/claude-sonnet-5-6")))
    assert second.message.content == "31C and sunny."
    turns = server.requests[-1].body["messages"]
    assert turns[1]["content"][0] == {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                      "input": {"city": "Pune"}}
    assert turns[2]["content"][0]["type"] == "tool_result" and turns[2]["content"][0]["tool_use_id"] == "toolu_1"


def test_bedrock_converse_round_trip(conns, server):
    model = "meta.llama3-3-70b-instruct-v1:0"
    path = f"/model/{urllib.parse.quote(model, safe='')}/converse"
    server.route("POST", path, [
        Reply(200, {"output": {"message": {"role": "assistant", "content": [
            {"text": "Checking."}, {"toolUse": {"toolUseId": "tu_1", "name": "get_weather",
                                                "input": {"city": "Pune"}}}]}},
            "stopReason": "tool_use", "usage": {"inputTokens": 30, "outputTokens": 9, "totalTokens": 39}}),
        Reply(200, {"output": {"message": {"role": "assistant", "content": [{"text": "31C."}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 50, "outputTokens": 3}})])
    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    c = conns.create_connection("bedrock", "aws", {"access_key_id": "AKIAIOSFODNN7EXAMPLE",
                                                   "secret_access_key": secret, "session_token": "tok-123"},
                                base_url=server.url, extra={"region": "us-west-2"})
    r = make_router(conns)
    first = run(r.complete(LLMRequest([Message("user", "Weather?")], tools=[WEATHER], model=f"{c.id}/{model}",
                                      system="Be brief.", max_tokens=200, temperature=0.1)))
    assert first.stop_reason == "tool_use" and first.message.content == "Checking."
    assert first.message.tool_calls == [ToolCall("tu_1", "get_weather", {"city": "Pune"})]
    assert first.usage.input_tokens == 30 and first.usage.output_tokens == 9
    sent = server.requests[-1]
    assert sent.path == "/model/meta.llama3-3-70b-instruct-v1%3A0/converse"
    assert sent.body["system"] == [{"text": "Be brief."}]
    assert sent.body["inferenceConfig"] == {"maxTokens": 200, "temperature": 0.1}
    assert sent.body["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]["required"] == ["city"]
    assert sent.headers["x-amz-security-token"] == "tok-123"
    when = dt.datetime.strptime(sent.headers["x-amz-date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
    expect = sigv4_headers("POST", server.url + path, region="us-west-2", service="bedrock",
                           access_key="AKIAIOSFODNN7EXAMPLE", secret_key=secret, body=sent.raw,
                           session_token="tok-123", now=when,
                           headers={"Content-Type": "application/json", "Accept": "application/json"})
    assert sent.headers["authorization"] == expect["Authorization"]
    second = run(r.complete(LLMRequest(tool_conversation("tu_1"), tools=[WEATHER], model=f"{c.id}/{model}")))
    assert second.message.content == "31C."
    turns = server.requests[-1].body["messages"]
    assert turns[1]["content"] == [{"toolUse": {"toolUseId": "tu_1", "name": "get_weather",
                                                "input": {"city": "Pune"}}}]
    assert turns[2]["content"] == [{"toolResult": {"toolUseId": "tu_1", "content": [{"text": "31C and sunny"}],
                                                   "status": "success"}}]
    # stream() falls back to one complete answer
    server.route("POST", path, Reply(200, {"output": {"message": {"role": "assistant",
                                                                  "content": [{"text": "streamed"}]}},
                                           "stopReason": "end_turn", "usage": {}}))

    async def collect():
        return [c async for c in r.stream(LLMRequest([Message("user", "hi")], model=f"{c.id}/{model}"))]
    chunks = run(collect())
    assert chunks[0].text == "streamed" and chunks[-1].done and chunks[-1].response.message.content == "streamed"


# ---------------------------------------------------------------------------
# streaming
# ---------------------------------------------------------------------------

def sse(*objs, done=True):
    out = [": keep-alive\n\n"]
    out += [f"data: {json.dumps(o)}\n\n" for o in objs]
    if done:
        out.append("data: [DONE]\n\n")
    return out


def test_openai_stream_text_and_tool_call(conns, server):
    def delta(d, finish=None):
        return {"model": "gpt-4.1-mini", "choices": [{"index": 0, "delta": d, "finish_reason": finish}]}
    server.route("POST", "/v1/chat/completions", Reply(200, chunks=sse(
        delta({"role": "assistant", "content": "Hel"}), delta({"content": "lo"}),
        delta({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                               "function": {"name": "get_weather", "arguments": '{"ci'}}]}),
        delta({"tool_calls": [{"index": 0, "function": {"arguments": 'ty": "Pune"}'}}]}, "tool_calls"),
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})))
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    seen = []
    r = make_router(conns, emit=lambda name, chunk, meta: seen.append((name, chunk)))

    async def collect():
        return [x async for x in r.stream(LLMRequest([Message("user", "hi")], tools=[WEATHER],
                                                     model=f"{c.id}/gpt-4.1-mini", meta={"agent_id": "a1"}))]
    chunks = run(collect())
    assert [x.text for x in chunks if x.text] == ["Hel", "lo"]
    calls = [x.tool_call for x in chunks if x.tool_call]
    assert calls == [ToolCall("call_1", "get_weather", {"city": "Pune"})]
    final = chunks[-1]
    assert final.done and final.response.message.content == "Hello"
    assert final.response.stop_reason == "tool_use" and final.response.usage.input_tokens == 7
    body = server.requests[-1].body
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert len(seen) == len(chunks) and seen[0][0] == "llm/stream"


def test_anthropic_stream(conns, server):
    def ev(name, data):
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"
    server.route("POST", "/v1/messages", Reply(200, chunks=[
        ev("message_start", {"type": "message_start", "message": {"id": "msg_1", "model": "claude-sonnet-5-6",
                                                                 "usage": {"input_tokens": 11}}}),
        ev("content_block_start", {"type": "content_block_start", "index": 0,
                                   "content_block": {"type": "text", "text": ""}}),
        ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                   "delta": {"type": "text_delta", "text": "Sun"}}),
        ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                   "delta": {"type": "text_delta", "text": "ny"}}),
        ev("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ev("content_block_start", {"type": "content_block_start", "index": 1,
                                   "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                                     "input": {}}}),
        ev("content_block_delta", {"type": "content_block_delta", "index": 1,
                                   "delta": {"type": "input_json_delta", "partial_json": '{"city":'}}),
        ev("content_block_delta", {"type": "content_block_delta", "index": 1,
                                   "delta": {"type": "input_json_delta", "partial_json": ' "Pune"}'}}),
        ev("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                             "usage": {"output_tokens": 9}}),
        ev("message_stop", {"type": "message_stop"})]))
    c = conns.create_connection("anthropic", "a", {"api_key": KEY}, base_url=server.url)
    r = make_router(conns)

    async def collect():
        return [x async for x in r.stream(LLMRequest([Message("user", "hi")], tools=[WEATHER],
                                                     model=f"{c.id}/claude-sonnet-5-6"))]
    chunks = run(collect())
    assert [x.text for x in chunks if x.text] == ["Sun", "ny"]
    assert [x.tool_call for x in chunks if x.tool_call] == [ToolCall("toolu_1", "get_weather", {"city": "Pune"})]
    final = chunks[-1].response
    assert final.message.content == "Sunny" and final.stop_reason == "tool_use"
    assert final.usage.input_tokens == 11 and final.usage.output_tokens == 9
    assert server.requests[-1].body["stream"] is True


def test_iter_sse_parses_multiline_and_comments():
    async def lines():
        for x in [": hi", "event: a", "data: 1", "data: 2", "", "data: x", ""]:
            yield x

    async def collect():
        return [e async for e in iter_sse(lines())]
    assert run(collect()) == [("a", "1\n2"), ("message", "x")]


# ---------------------------------------------------------------------------
# retries and errors
# ---------------------------------------------------------------------------

def test_429_is_retried_honouring_retry_after(conns, server):
    server.route("POST", "/v1/chat/completions", [
        Reply(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "2"}),
        Reply(503, {"error": {"message": "busy"}}),
        Reply(200, openai_answer("finally"))])
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    r = make_router(conns)
    resp = run(r.complete(LLMRequest([Message("user", "hi")], model=f"{c.id}/gpt-4.1")))
    assert resp.message.content == "finally"
    assert len(server.requests) == 3
    assert r.delays[0] == 2.0 and 0 < r.delays[1] <= 1.0


def test_stream_retries_before_first_byte(conns, server):
    server.route("POST", "/v1/chat/completions", [
        Reply(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "0"}),
        Reply(200, chunks=sse({"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}))])
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    r = make_router(conns)

    async def collect():
        return [x async for x in r.stream(LLMRequest([Message("user", "hi")], model=f"{c.id}/gpt-4.1"))]
    chunks = run(collect())
    assert chunks[-1].response.message.content == "ok" and r.delays == [0.0]


def test_retries_give_up_after_three(conns, server):
    server.route("POST", "/v1/chat/completions", Reply(500, {"error": {"message": "boom"}}))
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    r = make_router(conns)
    with pytest.raises(RouterError) as e:
        run(r.complete(LLMRequest([Message("user", "hi")], model=f"{c.id}/gpt-4.1")))
    assert len(server.requests) == 4 and len(r.delays) == 3
    assert e.value.status == 500 and e.value.retryable is False
    assert "had a problem on its side (500)" in str(e.value) and "tried 4 times" in str(e.value)


def test_401_is_not_retried_and_key_never_shown(conns, server):
    server.route("POST", "/v1/messages", Reply(401, {"type": "error", "error": {
        "type": "authentication_error", "message": f"invalid x-api-key {KEY}"}}))
    c = conns.create_connection("anthropic", "Work Claude", {"api_key": KEY}, base_url=server.url)
    r = make_router(conns)
    with pytest.raises(RouterError) as e:
        run(r.complete(LLMRequest([Message("user", "hi")], model=f"{c.id}/claude-sonnet-5-6")))
    msg = str(e.value)
    assert len(server.requests) == 1 and r.delays == []
    assert msg.startswith("Anthropic (Work Claude): The key was rejected (401).")
    assert KEY not in msg and e.value.connection_id == c.id and e.value.status == 401

    async def collect():
        return [x async for x in r.stream(LLMRequest([Message("user", "hi")], model=f"{c.id}/claude-sonnet-5-6"))]
    with pytest.raises(RouterError, match=r"\(401\)") as e2:
        run(collect())
    assert KEY not in str(e2.value)


def test_unreachable_is_retried_then_explained(conns):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    c = conns.create_connection("ollama", "local", {}, base_url=f"http://127.0.0.1:{port}/v1")
    r = make_router(conns)
    with pytest.raises(RouterError, match="Couldn't reach 127.0.0.1") as e:
        run(r.complete(LLMRequest([Message("user", "hi")], model=f"{c.id}/llama3.2")))
    assert len(r.delays) == 3 and e.value.status is None


# ---------------------------------------------------------------------------
# the harness plugin
# ---------------------------------------------------------------------------

def test_llm_router_plugin_provides_llm(tmp_path, server, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    server.route("POST", "/v1/chat/completions", Reply(200, openai_answer("through the harness")))
    state = tmp_path / "studio"
    studio = Connections.open(state, env_vault=False)           # what the Studio API writes
    c = studio.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")

    async def main():
        rows = [{"id": "llm", "use": "polis.plugins.llm_router",
                 "config": {"state_dir": str(state), "default_model": f"{c.id}/gpt-4.1-mini"}}]
        async with Harness(rows, workspace=str(tmp_path)) as h:
            llm = h.ctx.get("llm")
            assert llm.default_model == f"{c.id}/gpt-4.1-mini"
            resp = await llm.complete(LLMRequest([Message("user", "hi")]))
            return resp
    resp = run(main())
    assert resp.message.content == "through the harness"
    assert server.requests[-1].body["model"] == "gpt-4.1-mini"
    assert server.requests[-1].headers["authorization"] == f"Bearer {KEY}"


def test_many_agents_share_the_router(conns, server):
    """A swarm: 300 concurrent calls over two connections of different styles."""
    server.route("POST", "/v1/chat/completions", Reply(200, openai_answer("o")))
    server.route("POST", "/v1/messages", Reply(200, {"type": "message", "content": [{"type": "text", "text": "a"}],
                                                     "stop_reason": "end_turn", "usage": {}}))
    o = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    a = conns.create_connection("anthropic", "a", {"api_key": KEY}, base_url=server.url)
    r = make_router(conns)

    async def main():
        reqs = [LLMRequest([Message("user", f"task {i}")],
                           model=f"{o.id}/gpt-4.1-mini" if i % 2 else f"{a.id}/claude-sonnet-5-6")
                for i in range(300)]
        return await asyncio.gather(*(r.complete(q) for q in reqs))
    out = run(main())
    assert [x.message.content for x in out] == ["a" if i % 2 == 0 else "o" for i in range(300)]
    assert len(server.requests) == 300 and r.delays == []


def test_anthropic_new_models_get_no_temperature_and_can_set_effort():
    from polis.plugins import llm_anthropic as A
    req = LLMRequest([Message("user", "hi")], model="claude-haiku-5-5", temperature=0.0)
    assert "temperature" not in A.build_payload(req, A.Config())
    old = LLMRequest([Message("user", "hi")], model="claude-3-haiku", temperature=0.0)
    assert A.build_payload(old, A.Config())["temperature"] == 0.0
    assert A.build_payload(req, A.Config(effort="low"))["output_config"] == {"effort": "low"}
