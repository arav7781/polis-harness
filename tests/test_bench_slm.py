"""The small-model path of the goal benchmark (bench/goal/llm_policy.py) and the local-model client
(bench/official/llm.py), with a fake model: no server, no weights."""

import asyncio
import json

import pytest

from bench.goal.llm_policy import ModelPolicy, _jsonish_call, parse_answer
from bench.goal.world import make_world
from bench.official.llm import ChatResult, is_local_model, local_base_url, price_for


class FakeClient:
    """Answers from a list of canned ChatResults, records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    async def complete(self, messages, tools=None, *, purpose="agent", max_tokens=None, temperature="default"):
        self.requests.append({"messages": messages, "tools": tools, "purpose": purpose})
        r = self.replies.pop(0)
        return r if isinstance(r, ChatResult) else ChatResult(**r)


def call(name, args):
    return {"tool_calls": [{"id": "x", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


class FakeAdapter:
    share_tool = "share"

    def __init__(self, world):
        self.world, self.model_calls, self.seen = world, 0, {}
        self._questions = {q.id: q for q in world.questions}

    def llm_share_args(self, args, task):
        return {"key": args["key"], "text": args["text"], "task": task}


def test_local_models_are_free_and_loopback_only():
    assert is_local_model("ollama/qwen2.5:1.5b") and not is_local_model("openai/gpt-4.1-mini")
    p = price_for("ollama/qwen2.5:1.5b", table={})
    assert p.input == 0 and p.output == 0
    assert local_base_url("ollama/x") == "http://127.0.0.1:11434/v1"
    with pytest.raises(SystemExit):
        local_base_url("ollama/x", "http://10.0.0.5:11434/v1")


def test_parse_answer_and_text_tool_calls():
    w = make_world(50)
    q = w.questions[0]
    f0, f1 = w.facts[q.facts[0]], w.facts[q.facts[1]]
    ans = parse_answer(f"{f0.sid}: {f0.fresh}\n{f1.sid}: unknown", w, q.facts)
    assert ans[f0.key] == f0.fresh and ans[f1.key] is None
    assert _jsonish_call('<tool_call>{"name": "observe", "arguments": {"task": "a"}}</tool_call>') == \
        ("observe", {"task": "a"})
    assert _jsonish_call("no call here") is None


def test_writer_turns_with_repair():
    w = make_world(50)
    t = w.tasks[0]
    rep = w.report(t)
    client = FakeClient([{"content": "Sure, I will look."},                  # text instead of a tool call: repaired
                         call("observe", {"task": t.id}),
                         call("share", {"key": rep["key"], "text": rep["line"]}),
                         {"content": f"filed {t.id}"}])
    pol, ad = ModelPolicy(client, w), FakeAdapter(w)
    users = [w.worker_prompt(t)]
    assert asyncio.run(pol.turn(ad, users, [], "")) == ("tool", "observe", {"task": t.id})
    obs = json.dumps(rep)
    assert asyncio.run(pol.turn(ad, users, [obs], "")) == \
        ("tool", "share", {"key": rep["key"], "text": rep["line"], "task": t.id})
    kind, text = asyncio.run(pol.turn(ad, users, [obs, "ok: stored"], ""))
    assert kind == "final" and t.id in text
    st = pol.stats()
    assert st["repairs"] == 1 and st["text_instead_of_tool"] == 1 and st["writer_calls"] == 4
    # the model saw its own earlier calls and the tool results, the same way in every framework
    last = client.requests[-1]["messages"]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "assistant", "tool"]


def test_writer_gives_up_after_repeated_format_errors():
    w = make_world(50)
    t = w.tasks[0]
    client = FakeClient([{"content": "hmm"}] * 3)
    pol = ModelPolicy(client, w)
    kind, text = asyncio.run(pol.turn(FakeAdapter(w), [w.worker_prompt(t)], [], ""))
    assert kind == "final" and "could not file" in text and pol.stats()["writer_gave_up_format"] == 1


def test_question_agent_answer_is_scored_from_the_model():
    w = make_world(50)
    q = w.questions[0]
    lines = "\n".join(f"{w.facts[i].sid}: {w.facts[i].fresh}" for i in q.facts)
    pol, ad = ModelPolicy(FakeClient([{"content": lines}]), w), FakeAdapter(w)
    kind, out = asyncio.run(pol.turn(ad, [w.question_prompt(q)], [], "context"))
    assert kind == "final" and all(v is not None for v in json.loads(out).values())
    assert ad.seen[q.id]["input"] == "context"
