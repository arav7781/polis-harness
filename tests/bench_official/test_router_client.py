"""The real-call path (RouterClient over polis.studio.router) against a fake transport: no network, no key.

The 'key' below is a placeholder string put in a fake environment mapping, never a real credential."""

import asyncio
import json

import pytest

from bench.official.llm import Meter, ModelError, Price, RouterClient
from polis.studio.connections import HTTPResponse

PLACEHOLDER = "placeholder-not-a-key-0000"


class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def request(self, method, url, headers=None, body=None, timeout=None):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}),
                           "body": json.loads(body.decode())})
        status, payload = self.replies.pop(0)
        return HTTPResponse(status, {}, json.dumps(payload).encode())

    def stream(self, *a, **kw):  # pragma: no cover - not used
        raise NotImplementedError


OPENAI_REPLY = {"id": "x", "model": "gpt-test", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
    "role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "get_order_details", "arguments": "{\"order_id\": \"#W1\"}"}}]}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 200}}}

ANTHROPIC_REPLY = {"id": "m", "type": "message", "role": "assistant", "model": "claude-test",
                   "content": [{"type": "text", "text": "7 May 2023"}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 300, "output_tokens": 5}}


def test_openai_request_shape_usage_and_cost():
    t = FakeTransport([(200, OPENAI_REPLY)])
    meter = Meter(1.0, {"openai/gpt-test": Price(2.0, 8.0, 0.5)})
    c = RouterClient("openai/gpt-test", meter, transport=t, environ={"OPENAI_API_KEY": PLACEHOLDER},
                     temperature=0.0, max_tokens=64)
    tools = [{"type": "function", "function": {"name": "get_order_details", "description": "d",
                                               "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}]
    r = asyncio.run(c.complete([{"role": "system", "content": "policy"}, {"role": "user", "content": "hi"}], tools))
    call = t.calls[0]
    assert call["url"] == "https://api.openai.com/v1/chat/completions"
    body = call["body"]
    assert body["model"] == "gpt-test" and body["temperature"] == 0.0
    assert body["max_completion_tokens"] == 64
    assert body["messages"][0] == {"role": "system", "content": "policy"}
    assert body["tools"][0]["function"]["name"] == "get_order_details"
    assert r.tool_calls[0]["function"]["name"] == "get_order_details"
    assert json.loads(r.tool_calls[0]["function"]["arguments"]) == {"order_id": "#W1"}
    assert (r.input_tokens, r.output_tokens, r.cached_tokens) == (1000, 50, 200)
    assert r.cost == pytest.approx((800 * 2.0 + 200 * 0.5 + 50 * 8.0) / 1e6)
    assert meter.spent == pytest.approx(r.cost)


def test_anthropic_request_shape():
    t = FakeTransport([(200, ANTHROPIC_REPLY)])
    meter = Meter(1.0, {"anthropic/claude-test": Price(3.0, 15.0)})
    c = RouterClient("anthropic/claude-test", meter, transport=t, environ={"ANTHROPIC_API_KEY": PLACEHOLDER},
                     temperature=0.0, max_tokens=32)
    r = asyncio.run(c.complete([{"role": "system", "content": "s"}, {"role": "user", "content": "When?"}]))
    body = t.calls[0]["body"]
    assert t.calls[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert body["max_tokens"] == 32 and body["temperature"] == 0.0
    assert "cache_control" not in json.dumps(body)            # prompt caching off: plain cost accounting
    assert r.content == "7 May 2023" and r.input_tokens == 300


def test_errors_never_contain_the_key_and_are_not_retried_forever():
    t = FakeTransport([(401, {"error": {"message": f"bad key {PLACEHOLDER}"}})])
    meter = Meter(1.0, {"openai/gpt-test": Price(1.0, 1.0)})
    c = RouterClient("openai/gpt-test", meter, transport=t, environ={"OPENAI_API_KEY": PLACEHOLDER})
    with pytest.raises(ModelError) as e:
        asyncio.run(c.complete([{"role": "user", "content": "hi"}]))
    assert PLACEHOLDER not in str(e.value)
    assert meter.spent == 0 and meter.reserved == pytest.approx(0.0)


def test_missing_key_is_a_clear_setup_error():
    with pytest.raises(SystemExit) as e:
        RouterClient("openai/gpt-test", Meter(1.0, {}), transport=FakeTransport([]), environ={})
    assert "OPENAI_API_KEY" in str(e.value) or "key" in str(e.value).lower()


def test_model_must_name_a_provider():
    with pytest.raises(SystemExit):
        RouterClient("gpt-test", Meter(1.0, {}), transport=FakeTransport([]), environ={})


class PolicyTransport(FakeTransport):
    """An OpenAI-compatible 'server' that answers with the scripted tau policies, from the wire request."""

    def __init__(self):
        super().__init__([])

    async def request(self, method, url, headers=None, body=None, timeout=None):
        from bench.official import tau as T
        req = json.loads(body.decode())
        self.calls.append({"url": url, "body": req})
        msgs = req["messages"]
        is_user = bool(msgs) and "You are a user interacting with an agent" in str(msgs[0].get("content"))
        out = T.dry_policy(msgs, req.get("tools") or [], "user" if is_user else "agent")
        message = {"role": "assistant", "content": out.get("content")}
        if out.get("tool_calls"):
            message["content"] = None
            message["tool_calls"] = [{"id": f"call_{len(self.calls)}_{j}", "type": "function",
                                      "function": {"name": n, "arguments": json.dumps(a)}}
                                     for j, (n, a) in enumerate(out["tool_calls"])]
        payload = {"model": req["model"], "choices": [{"index": 0, "message": message,
                                                       "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],
                   "usage": {"prompt_tokens": len(body) // 4, "completion_tokens": 20}}
        return HTTPResponse(200, {}, json.dumps(payload).encode())


@pytest.mark.parametrize("harness,module", [("polis", None), ("langgraph", "langgraph"),
                                            ("autogen", "autogen_agentchat"), ("openai-agents", "agents"),
                                            ("crewai", "crewai")])
def test_every_harness_over_the_real_wire_path(harness, module, tmp_path):
    """The full real-call path (bridge -> metered client -> router -> provider JSON -> back), with a fake
    OpenAI-compatible server instead of the network: tool calls, arguments and tool results round-trip."""
    import importlib.util
    if module and importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} not installed")
    from bench.official import tau as T
    from bench.official.harnesses import quiet_frameworks
    from bench.official.store import ResultFile, read_rows
    quiet_frameworks()
    t = PolicyTransport()
    meter = Meter(1.0, {"openai/gpt-test": Price(1.0, 1.0)})
    env = {"OPENAI_API_KEY": PLACEHOLDER}
    client = RouterClient("openai/gpt-test", meter, transport=t, environ=env, max_tokens=256)
    user = RouterClient("openai/gpt-test", meter, transport=t, environ=env, max_tokens=128)
    out = ResultFile(str(tmp_path / "r.jsonl"), {})
    st = asyncio.run(T.run_harness(harness, T.TauModules(fake=True), client, user, "retail", "test", [0, 2], 1, 30,
                                   out, concurrency=1, log=lambda *a: None))
    rows = read_rows(str(tmp_path / "r.jsonl"))
    assert st["done"] == 2 and all(r["reward"] == 1.0 for r in rows), [(r["actions"], r["error"]) for r in rows]
    assert 0 < meter.spent < 1.0 and all(r["usage"]["usd"] > 0 for r in rows)
    agent_bodies = [c["body"] for c in t.calls if c["body"].get("tools")]
    assert agent_bodies and all(b["temperature"] == 0.0 and b["max_completion_tokens"] == 256 for b in agent_bodies)
    # a tool result went back to the provider paired with its call id
    later = [b for b in agent_bodies if any(m.get("role") == "tool" for m in b["messages"])]
    assert later
    for b in later:
        ids = {tc["id"] for m in b["messages"] if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
        assert all(m["tool_call_id"] in ids for m in b["messages"] if m.get("role") == "tool")
