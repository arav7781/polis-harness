"""One goal-benchmark measurement with a Claude model, in a fresh process (one JSON line out).

    python -m bench.claude.goal_worker <framework> --n 1000 --model sonnet --max-usd 30
    python -m bench.claude.goal_worker polis --n 1000 --model haiku --question-model opus --max-usd 30
    python -m bench.claude.goal_worker polis --n 200 --dry-run          # no network: measures request sizes

Uses the goal benchmark's real-model path (``bench.goal.worker.run(..., model=...)``
and ``bench.goal.llm_policy.ModelPolicy``: the same writer prompt, tool schema and
answer format in every framework). That path is written for models on a local
server; this wrapper gives it a capped Anthropic client instead:

* the spending cap: one ``bench.official.llm.Meter`` with ``--max-usd``; before
  each call it reserves the call's worst case and refuses a call that could pass
  the cap (the run then ends with the calls it could afford, counted as errors);
* the key: read from ``ANTHROPIC_API_KEY`` once, handed to the client only, and
  removed from the environment before any framework starts, so no framework's
  own code can make a paid call with it; never printed or written;
* current-model fixes (``claude_compat``): no temperature, effort, Haiku without
  thinking, optional prompt caching, output limits raised where thinking is on;
* ``--question-model``: a different model for the question agents (e.g. Haiku
  writers, Opus analysts).

Depends on the goal benchmark's real-model path as of 2026-12-30 (``run(fw, n,
crash, seed, latency, questions, model, base_url, model_concurrency, agents)``
and the module constants ``WRITER_MAX_TOKENS`` / ``QUESTION_MAX_TOKENS`` in
``bench/goal/llm_policy.py``); if those change, adjust :func:`main`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
import traceback
import warnings
from typing import Any, Optional

from . import claude_compat as cc

DRY = "dry/scripted"


class SplitClient:
    """Routes ``purpose="writer"`` and ``purpose="question"`` calls to two clients."""

    def __init__(self, writer: Any, question: Any):
        self.writer, self.question = writer, question

    async def complete(self, messages, tools=None, *, purpose: str = "agent", **kw):
        return await (self.question if purpose == "question" else self.writer).complete(
            messages, tools, purpose=purpose, **kw)

    async def aclose(self) -> None:
        for c in {id(self.writer): self.writer, id(self.question): self.question}.values():
            await c.aclose()


def dry_policy(messages: list, tools: list, purpose: str) -> dict:
    """What a well-behaved model would do, so a dry run sends the same requests a real run would."""
    if purpose == "question":
        text = " ".join(str(m.get("content", "")) for m in messages)
        ids = re.findall(r"\b([a-z]{3}\d{5})\b", text.rsplit("you need:", 1)[-1])
        return {"content": "\n".join(f"{i}: VALUE-000000" for i in list(dict.fromkeys(ids))[:8])}
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    prompt = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
    task = (re.search(r"TASK:(\S+)", prompt) or [None, "t"])[1]
    if not tool_msgs:
        return {"tool_calls": [("observe", {"task": task})]}
    last = str(tool_msgs[-1].get("content", ""))
    if last.startswith("NO REPORT"):
        return {"content": "nothing to file"}
    m = re.search(r"current version is (\d+)", last)
    if last.lower().startswith(("conflict", "error")) and m:          # compare-and-set: retry with the version
        report = next((json.loads(str(t.get("content"))) for t in tool_msgs
                       if str(t.get("content", "")).startswith("{")), None)
        if report:
            return {"tool_calls": [("share", {"key": report["key"], "text": report["line"],
                                              "expected_version": int(m.group(1))})]}
    try:
        rep = json.loads(last)
        if isinstance(rep, dict) and "key" in rep and "line" in rep:
            return {"tool_calls": [("share", {"key": rep["key"], "text": rep["line"]})]}
    except ValueError:
        pass
    return {"content": f"filed {task}"}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.claude.goal_worker")
    ap.add_argument("framework")
    ap.add_argument("--n", type=int, default=1000, help="writer agents (question agents: n/10, at least 20)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="sonnet", help="opus | sonnet | haiku (or the model id)")
    ap.add_argument("--question-model", default=None, help="model for the question agents (default --model)")
    ap.add_argument("--max-usd", type=float, default=None, help="hard cap for this process (required unless --dry-run)")
    ap.add_argument("--effort", default=None, choices=("low", "medium", "high", "xhigh", "max"))
    ap.add_argument("--cache", action="store_true", help="automatic prompt caching")
    ap.add_argument("--model-concurrency", type=int, default=32, help="model requests in flight")
    ap.add_argument("--agents", type=int, default=64, help="agents running at once")
    ap.add_argument("--dry-run", action="store_true", help="scripted client, no network")
    a = ap.parse_args(argv)

    from bench.goal import worker as W
    import bench.goal.llm_policy as P
    import bench.official.llm as L
    from bench.harnesses.common import NET_ATTEMPTS, install_net_guard

    models = cc.load_models()["models"]
    wref = DRY if a.dry_run else cc.model_ref(a.model, models)
    qref = DRY if a.dry_run else cc.model_ref(a.question_model or a.model, models)
    key: Optional[str] = None
    if a.dry_run:
        install_net_guard()
        prices = {DRY: None}
    else:
        if a.max_usd is None:
            ap.error("--max-usd is required for a real run")
        key = os.environ.pop("ANTHROPIC_API_KEY", None)        # only our client gets it
        if not key:
            ap.error("set ANTHROPIC_API_KEY in this shell (it is read here and nowhere else)")
        cc.install(effort=a.effort, cache=a.cache, models=models)
        prices = cc.price_table(a.cache, models)
    meter = L.Meter(None if a.dry_run else a.max_usd, prices)

    def limits(ref: str) -> tuple[int, int]:
        mt = (models.get(ref) or {}).get("max_tokens") or {}
        return int(mt.get("goal_writer", P.WRITER_MAX_TOKENS)), int(mt.get("goal_question", P.QUESTION_MAX_TOKENS))

    P.WRITER_MAX_TOKENS = limits(wref)[0]
    P.QUESTION_MAX_TOKENS = limits(qref)[1]

    def client_for(ref: str) -> Any:
        if a.dry_run:
            return L.ScriptedClient(ref, meter, dry_policy, temperature=None, max_tokens=256,
                                    concurrency=a.model_concurrency)
        return cc.claude_client(ref, meter, key=key, models=models, max_tokens=256,
                                concurrency=a.model_concurrency)

    def local_client(model: str, meter_: Any = None, base_url: str = "", **kw: Any) -> Any:
        w = client_for(wref)
        return w if qref == wref else SplitClient(w, client_for(qref))

    L.local_client = local_client                   # worker.run imports it at call time

    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    sys.setrecursionlimit(10_000)
    t0 = time.time()
    try:
        res = asyncio.run(W.run(a.framework, a.n, 0.0, a.seed, 0.0, None, wref, "", a.model_concurrency, a.agents))
        ok = True
    except Exception as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
        ok = False
    res.update({"fw": a.framework, "n": a.n, "seed": a.seed, "ok": ok, "dry_run": a.dry_run,
                "writer_model": wref, "question_model": qref, "effort": a.effort, "cache": a.cache,
                "max_tokens": {"writer": P.WRITER_MAX_TOKENS, "question": P.QUESTION_MAX_TOKENS},
                "meter": meter.snapshot(), "cap_usd": a.max_usd, "elapsed_s": round(time.time() - t0, 2),
                "net_attempts": list(NET_ATTEMPTS)})
    print("RESULT " + json.dumps(res, default=str), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
