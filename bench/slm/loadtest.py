"""Throughput of the local model server under the goal benchmark's own requests, before any run.

    python -m bench.slm.loadtest --model ollama/qwen2.5:1.5b [--levels 1,2,4,8,16] [--requests 24]

Two request kinds, built from the benchmark's real prompts: a *writer* turn (system prompt, task,
tools; the model should call ``observe``) and a *question* turn (about 1,400 tokens of shared notes
plus a question about 8 facts). For each concurrency level: requests/s, input and output tokens/s
(as the server reports them), latency p50/p95, and the share of writer turns that came back as a
valid tool call. Writes bench/results/slm/loadtest.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from bench.goal.llm_policy import ANSWER_FORMAT, QA_SYSTEM, TOOLS, WRITER_SYSTEM
from bench.goal.world import fit_tail, make_world
from bench.harnesses.common import install_net_guard, machine_info

from .common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    PLUMBING_NOTE,
    is_plumbing,
    require_server,
    results_dir,
)


def requests(n: int) -> dict:
    w = make_world(200, seed=7)
    lines = [w.facts[t.fact].line(t.value) for t in w.tasks if t.role != "sloppy"]
    notes = "Shared notes (newest last):\n" + "\n".join(fit_tail(lines))
    writer = [[{"role": "system", "content": WRITER_SYSTEM},
               {"role": "user", "content": w.worker_prompt(t)}] for t in w.tasks[:n]]
    question = [[{"role": "system", "content": QA_SYSTEM},
                 {"role": "user", "content": "You are an analyst.\n" + notes + "\n" + w.question_prompt(q) + ANSWER_FORMAT}]
                for q in (w.questions * (n // len(w.questions) + 1))[:n]]
    return {"writer": writer, "question": question}


async def level(client, kind: str, msgs: list, conc: int) -> dict:
    sem = asyncio.Semaphore(conc)
    lat, inp, out, ok, errors = [], 0, 0, 0, 0

    async def one(m):
        nonlocal inp, out, ok, errors
        async with sem:
            t = time.perf_counter()
            try:
                r = await client.complete(m, TOOLS if kind == "writer" else None, purpose=kind,
                                          max_tokens=160 if kind == "writer" else 224)
            except Exception:  # noqa: BLE001
                errors += 1
                return
            lat.append(time.perf_counter() - t)
            inp += r.input_tokens
            out += r.output_tokens
            if kind == "writer":
                ok += any((c.get("function") or {}).get("name") == "observe" for c in r.tool_calls)

    t0 = time.perf_counter()
    await asyncio.gather(*(one(m) for m in msgs))
    wall = time.perf_counter() - t0
    lat.sort()
    done = len(lat)
    return {"kind": kind, "concurrency": conc, "requests": len(msgs), "done": done, "errors": errors,
            "wall_s": round(wall, 2), "requests_per_s": round(done / wall, 3) if wall else None,
            "input_tokens_per_s": round(inp / wall, 1) if wall else None,
            "output_tokens_per_s": round(out / wall, 1) if wall else None,
            "input_tokens_avg": round(inp / done, 1) if done else None,
            "output_tokens_avg": round(out / done, 1) if done else None,
            "latency_p50_s": round(lat[done // 2], 2) if done else None,
            "latency_p95_s": round(lat[min(done - 1, int(done * 0.95))], 2) if done else None,
            "valid_tool_call_rate": round(ok / done, 3) if kind == "writer" and done else None}


async def main_async(a) -> dict:
    from bench.official.llm import local_client
    info = require_server(a.model, a.base_url)
    levels = [int(x) for x in a.levels.split(",")]
    client = local_client(a.model, base_url=a.base_url, temperature=0.0, max_tokens=256, concurrency=max(levels))
    reqs = requests(a.requests)
    # warm-up: load the model and fill the prompt cache once
    await client.complete(reqs["writer"][0], TOOLS, purpose="warmup", max_tokens=8)
    rows = []
    for kind in ("writer", "question"):
        for c in levels:
            r = await level(client, kind, reqs[kind][: max(a.requests, c)], c)
            rows.append(r)
            print(json.dumps(r), flush=True)
    await client.aclose()
    return {"model": a.model, "server": info, "machine": machine_info(), "levels": levels, "rows": rows,
            "note": PLUMBING_NOTE if is_plumbing(a.model) else "",
            "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--requests", type=int, default=24, help="requests per (kind, level)")
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    install_net_guard()
    doc = asyncio.run(main_async(a))
    out = results_dir(a.model, a.results_dir) / "loadtest.json"
    out.write_text(json.dumps(doc, indent=1, default=str))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
