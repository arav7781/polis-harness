"""Offline checks of the Claude runner: no network, no key, no paid call.

    python -m bench.claude.selftest          # with the benchmark environment (bench/harnesses/requirements.txt)

A fake Anthropic transport stands in for the API, so the real request path is
exercised end to end (router -> llm_anthropic payload -> claude_compat patch ->
meter): request bodies for each model, the spending cap, the key handling,
LoCoMo QA through the official runner, and the goal benchmark's real-model path
with 1,000+ requests from writer and question agents.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile

from . import claude_compat as cc

PLACEHOLDER = "sk-ant-test-placeholder-not-a-key"


class FakeAnthropic:
    """Answers POST /v1/messages like the API: tool calls for goal writers, short text otherwise."""

    def __init__(self, thinking_block: bool = True):
        self.calls: list = []
        self.thinking_block = thinking_block

    async def request(self, method, url, headers=None, body=None, timeout=None):
        from polis.studio.connections import HTTPResponse
        req = json.loads(body.decode())
        self.calls.append({"url": url, "headers": dict(headers or {}), "body": req})
        content = self.answer(req)
        if self.thinking_block and not req.get("thinking"):
            content = [{"type": "thinking", "thinking": "", "signature": "sig"}] + content
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        out = {"id": f"msg_{len(self.calls)}", "type": "message", "role": "assistant", "model": req["model"],
               "content": content, "stop_reason": stop,
               "usage": {"input_tokens": 400, "output_tokens": 30, "cache_read_input_tokens": 0,
                         "cache_creation_input_tokens": 0}}
        return HTTPResponse(200, {}, json.dumps(out).encode())

    def stream(self, *a, **kw):  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def answer(req: dict) -> list:
        msgs = req.get("messages", [])
        texts, results = [], []
        for m in msgs:
            c = m.get("content")
            for b in (c if isinstance(c, list) else [{"type": "text", "text": c}]):
                if b.get("type") == "text":
                    texts.append(b.get("text") or "")
                elif b.get("type") == "tool_result":
                    rc = b.get("content")
                    results.append(rc if isinstance(rc, str) else " ".join(x.get("text", "") for x in rc or []))
        if not req.get("tools"):                                  # LoCoMo answer / goal question agent
            ids = re.findall(r"\b([a-z]{3}\d{5})\b", " ".join(texts).rsplit("you need:", 1)[-1])
            vals = {i: (re.findall(re.escape(i) + r"[^:\n]*: ([A-Za-z]+-[0-9a-f]{6})", " ".join(texts)) or ["x"])[-1]
                    for i in dict.fromkeys(ids)}
            return [{"type": "text", "text": "\n".join(f"{i}: {v}" for i, v in vals.items()) or "7 May 2023"}]
        task = (re.search(r"TASK:(\S+)", " ".join(texts)) or [None, "t"])[1]
        if not results:
            return [{"type": "tool_use", "id": "toolu_1", "name": "observe", "input": {"task": task}}]
        last = results[-1]
        m = re.search(r"current version is (\d+)", last)
        def report(r: str) -> dict | None:
            try:
                d = json.loads(r)
            except ValueError:
                return None
            return d if isinstance(d, dict) and "line" in d else None
        rep = next((report(r) for r in results if report(r)), None)
        if report(last):
            return [{"type": "tool_use", "id": f"toolu_{len(results) + 1}", "name": "share",
                     "input": {"key": rep["key"], "text": rep["line"]}}]
        if m and rep:
            return [{"type": "tool_use", "id": f"toolu_{len(results) + 1}", "name": "share",
                     "input": {"key": rep["key"], "text": rep["line"], "expected_version": int(m.group(1))}}]
        return [{"type": "text", "text": f"filed {task}"}]


def check(cond: bool, what: str) -> None:
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        raise SystemExit(1)


def payloads() -> None:
    from bench.official.llm import Meter
    cc.install(effort="medium", cache=False)
    t = FakeAnthropic()
    meter = Meter(1.0, cc.price_table())
    c = cc.claude_client("anthropic/claude-opus-5-6", meter, key=PLACEHOLDER, max_tokens=32, transport=t)
    r = asyncio.run(c.complete([{"role": "user", "content": "When did Caroline go to the LGBTQ support group?"}],
                               None, max_tokens=32))
    b, h = t.calls[-1]["body"], t.calls[-1]["headers"]
    check(b["model"] == "claude-opus-5-6", "the body names the bare model id (not '<connection>/<model>')")
    check("temperature" not in b and b["output_config"] == {"effort": "medium"} and "thinking" not in b,
          "Opus 5.6: no temperature, effort medium, thinking left adaptive")
    check(b["max_tokens"] == 1024, "Opus 5.6: a 32-token call is raised to 1,024 (thinking needs room) before the meter")
    check(h.get("x-api-key") == PLACEHOLDER and "anthropic-version" in h, "key sent only as x-api-key header")
    check(r.content == "7 May 2023", "thinking blocks are not mixed into the answer text")
    check(abs(r.cost - (400 * 4.0 + 30 * 20.0) / 1e6) < 1e-12, "cost from models.json prices (Opus $4 / $20)")
    t2 = FakeAnthropic()
    c2 = cc.claude_client("anthropic/claude-haiku-5-5", meter, key=PLACEHOLDER, max_tokens=32, transport=t2)
    asyncio.run(c2.complete([{"role": "user", "content": "q"}], None, max_tokens=32))
    b2 = t2.calls[-1]["body"]
    check(b2["thinking"] == {"type": "disabled"} and b2["max_tokens"] == 32 and "temperature" not in b2,
          "Haiku 5.5: thinking disabled, official 32-token limit kept")
    cc.install(effort="low", cache=True)
    asyncio.run(c2.complete([{"role": "user", "content": "q"}], None, max_tokens=32))
    b3 = t2.calls[-1]["body"]
    check(b3["cache_control"] == {"type": "ephemeral"} and b3["output_config"]["effort"] == "low",
          "--cache adds top-level automatic caching; --effort low is sent")
    check(cc.price_table(cache=True)["anthropic/claude-sonnet-5-6"].input == 2.5,
          "with caching the meter prices uncached input at the cache-write rate (conservative)")
    from bench.official.llm import RouterClient
    t4 = FakeAnthropic(thinking_block=False)
    c4 = RouterClient("anthropic/claude-test", Meter(1.0, {"anthropic/claude-test": cc.price_table()[
        "anthropic/claude-haiku-5-5"]}), transport=t4, environ={"ANTHROPIC_API_KEY": PLACEHOLDER},
        temperature=0.0, max_tokens=16)
    asyncio.run(c4.complete([{"role": "user", "content": "q"}], None))
    check(t4.calls[-1]["body"].get("temperature") == 0.0 and "output_config" not in t4.calls[-1]["body"],
          "other models' requests are unchanged")
    cc.install(effort="medium", cache=False)


def cap() -> None:
    from bench.official.llm import BudgetExceeded, Meter
    t = FakeAnthropic()
    c = cc.claude_client("anthropic/claude-opus-5-6", Meter(0.001, cc.price_table()), key=PLACEHOLDER,
                         max_tokens=32, transport=t)
    try:
        asyncio.run(c.complete([{"role": "user", "content": "q"}], None))
        refused = False
    except BudgetExceeded:
        refused = True
    check(refused and not t.calls, "the cap refuses a call whose worst case (1,024 output tokens on Opus) "
                                   "could pass it, before anything is sent")


def locomo_real_path(tmp: str) -> None:
    from . import run as RUN
    t = FakeAnthropic()
    orig = cc.claude_client
    cc.claude_client = lambda *a, **kw: orig(*a, **dict(kw, transport=t))
    RUN.RESULTS = os.path.join(tmp, "claude")
    try:
        os.environ["ANTHROPIC_API_KEY"] = PLACEHOLDER
        key = RUN.take_key()
        check("ANTHROPIC_API_KEY" not in os.environ and key == PLACEHOLDER,
              "the key is taken out of the environment before any framework runs")
        a = RUN.main.__globals__["argparse"].Namespace(
            effort="medium", cache=False, concurrency=2, seed=0, judge=False, judge_model="sonnet",
            user_model="sonnet", locomo_tasks="3", tau_tasks="1", trials=1)
        budget = RUN.Budget(1.0)
        spent = RUN.run_official("locomo-qa", "anthropic/claude-haiku-5-5", ["no-memory", "polis"], budget, key, a,
                                 results_dir=os.path.join(tmp, "official"))
        rows = [json.loads(x) for x in open(os.path.join(tmp, "official", "locomo-qa",
                                                         "anthropic_claude-haiku-5-5", "polis.jsonl"))]
        check(len(rows) == 3 and all(r["usage"]["calls"] == 1 for r in rows), "LoCoMo QA through the official "
              "runner on Haiku 5.5: 3 questions, one call each")
        check(0 < spent <= 1.0 and len(t.calls) == 6, f"spent ${spent:.6f} for 6 calls, under the $1 cap")
        ledger = [json.loads(x) for x in open(os.path.join(tmp, "claude", "ledger.jsonl"))]
        check(ledger[-1]["bench"] == "locomo-qa" and ledger[-1]["usd"] > 0, "spending appended to the ledger")
        check(all("temperature" not in c["body"] for c in t.calls), "no temperature in any LoCoMo request")
    finally:
        cc.claude_client = orig


def goal_real_path() -> None:
    from . import goal_worker as GW
    t = FakeAnthropic()
    orig = cc.claude_client
    cc.claude_client = lambda *a, **kw: orig(*a, **dict(kw, transport=t))
    os.environ["ANTHROPIC_API_KEY"] = PLACEHOLDER
    out = []
    real_print = __builtins__["print"] if isinstance(__builtins__, dict) else __builtins__.print
    import builtins
    builtins.print = lambda *a, **k: out.append(" ".join(str(x) for x in a))
    try:
        code = GW.main(["polis", "--n", "400", "--model", "haiku", "--question-model", "sonnet", "--max-usd", "1",
                        "--model-concurrency", "16"])
    finally:
        builtins.print = real_print
        cc.claude_client = orig
    res = json.loads(next(x for x in out if x.startswith("RESULT "))[7:])
    models = {c["body"]["model"] for c in t.calls}
    check(code == 0 and res["ok"], "goal benchmark real-model path runs on the Claude client (400 writers, 40 "
                                    "question agents)")
    check(models == {"claude-haiku-5-5", "claude-sonnet-5-6"} and res["question_model"].endswith("sonnet-5-6"),
          f"Haiku writers, Sonnet question agents ({len(t.calls)} requests)")
    check(res["tasks_unshared"] == 0 and res["coverage"] >= 0.99,
          f"every finding reached Engram through the model's tool calls; coverage {res['coverage']}")
    check(0 < res["meter"]["spent_usd"] <= 1.0, f"spent ${res['meter']['spent_usd']:.4f} under the $1 cap")
    check("ANTHROPIC_API_KEY" not in os.environ, "key removed from the worker's environment")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        payloads()
        cap()
        locomo_real_path(tmp)
        goal_real_path()
    print("selftest passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
