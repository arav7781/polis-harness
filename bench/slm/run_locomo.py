"""LoCoMo QA (official prompts and F1) with a small language model on this machine.

    python -m bench.slm.run_locomo --model ollama/<served name> --base-url http://127.0.0.1:11435/v1

Uses the official-benchmark code unchanged (``bench.official.locomo_qa``: protocol, prompts, one adapter per
harness, official F1), with the local model behind the same metered client (price 0, loopback only, every
non-loopback connection refused by an audit hook). Differences from the paid-model protocol, all forced by a
small model on 4 CPU cores and recorded in the result files:

* a subset: ``--tasks`` seeded questions (default 100) over two conversations, the two shortest of the seven
  that Engram's retrieval settings were not tuned on, so no system has seen them;
* the server needs a 32k context window per request (Qwen2.5's own limit): full context, the OpenAI Agents
  SDK's session and AutoGen's ListMemory send the whole conversation, about 20,000 tokens;
* AutoGen is not in the default list: it puts the conversation after the question, so the server can reuse
  nothing between questions and 100 of them take hours on this CPU. ``--systems autogen`` runs it;
* no LLM judge (it would be the same small model judging itself).

Rows: bench/results/slm/locomo/<model>/<system>.jsonl (resumable: answered questions are skipped);
summary: bench/results/slm/locomo_summary.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from bench.harnesses.common import install_net_guard, machine_info
from bench.memory.longmemeval import interval

from .common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    PLUMBING_NOTE,
    is_plumbing,
    require_server,
    results_dir,
    slug,
)

SYSTEMS = ["polis", "langgraph", "crewai", "openai-agents", "full-context", "no-memory"]      # + "autogen", see above
#: the two shortest conversations that Engram's settings were NOT tuned on (bench/memory/locomo.py, TUNE_CONVS)
CONVERSATIONS = "conv-49,conv-42"


def summarize(rows: list) -> dict:
    from bench.official.scoring import CATEGORIES
    if not rows:
        return {"questions": 0}
    out = {"questions": len(rows), "f1": round(statistics.mean(r["f1"] for r in rows), 4),
           "f1_ci95": round(interval([r["f1"] for r in rows]), 4),
           "errors": sum(1 for r in rows if r.get("error")),
           "input_tokens_avg": round(statistics.mean(r["usage"]["input_tokens"] for r in rows), 1),
           "output_tokens_avg": round(statistics.mean(r["usage"]["output_tokens"] for r in rows), 1),
           "model_calls": sum(r["usage"]["calls"] for r in rows),
           "latency_s_avg": round(statistics.mean(r["latency_s"] for r in rows), 2), "by_category": {}}
    for c in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == c]
        out["by_category"][CATEGORIES[c]] = {"n": len(rs), "f1": round(statistics.mean(r["f1"] for r in rs), 4)}
    return out


async def main_async(a) -> dict:
    from bench.official import locomo_qa as L
    from bench.official.llm import local_client
    from bench.official.store import ResultFile
    info = require_server(a.model, a.base_url)
    raw_all = json.loads(Path(L.data_path(a.locomo_file)).read_text(encoding="utf-8"))
    want = [c for c in a.conversations.split(",") if c]
    by_id = {s["sample_id"]: s for s in raw_all}
    raw = [by_id[c] for c in want]
    cats = {int(x) for x in a.categories.split(",") if x.strip()}
    items = L.select(L.questions(raw, cats), None if a.tasks == "all" else int(a.tasks), a.seed)
    print(f"locomo-qa (small model): {len(items)} questions from {len(raw)} conversations", flush=True)
    base = results_dir(a.model, a.results_dir) / "locomo" / slug(a.model)
    args = SimpleNamespace(concurrency=a.concurrency, max_steps=6, memory_k=a.memory_k,
                           memory_budget=a.memory_budget, context_tokens=a.context_tokens, embed="hash",
                           keep_text=False)
    summary: dict = {"kind": "locomo-slm", "model": a.model, "server": info, "machine": machine_info(),
                     "conversations": [s["sample_id"] for s in raw], "questions": len(items),
                     "settings": {"temperature": 0.0, "max_tokens": 32, "memory_k": a.memory_k,
                                  "memory_budget": a.memory_budget, "context_tokens": a.context_tokens,
                                  "categories": sorted(cats), "judge": None},
                     "note": PLUMBING_NOTE if is_plumbing(a.model) else "", "systems": {}}
    for name in [s for s in a.systems.split(",") if s]:
        client = local_client(a.model, base_url=a.base_url, temperature=0.0, max_tokens=32,
                              concurrency=a.concurrency)
        meta = {"bench": "locomo-qa", "harness": name, "model": a.model, "temperature": 0.0, "max_tokens": 32,
                "settings": summary["settings"], "small_model_subset": summary["conversations"]}
        out = ResultFile(str(base / f"{name}.jsonl"), meta)
        t0 = time.time()
        st = await L.run_system(name, client, None, items, raw, out, args, print)
        await client.aclose()
        keys = {it["key"] for it in items}
        rows = [r for r in out.rows if r["key"] in keys]
        summary["systems"][name] = dict(summarize(rows), run=st, seconds=round(time.time() - t0, 1))
        print(json.dumps({name: summary["systems"][name]}, default=str), flush=True)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--conversations", default=CONVERSATIONS, help="comma list of LoCoMo sample ids")
    ap.add_argument("--tasks", default="100", help="questions sampled over them (seeded), or 'all'")
    ap.add_argument("--categories", default="1,2,3,4,5")
    ap.add_argument("--context-tokens", type=int, default=30000)
    ap.add_argument("--memory-k", type=int, default=20)
    ap.add_argument("--memory-budget", type=int, default=1200)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--locomo-file", default=None)
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    install_net_guard()
    from bench.official.harnesses import quiet_frameworks
    quiet_frameworks()
    summary = asyncio.run(main_async(a))
    out = results_dir(a.model, a.results_dir) / "locomo_summary.json"
    out.write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
