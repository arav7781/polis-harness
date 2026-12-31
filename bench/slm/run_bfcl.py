"""Berkeley Function Calling Leaderboard v3 (single turn) through every harness, with a local small model.

    python -m bench.slm.run_bfcl --model ollama/<served name> --base-url http://127.0.0.1:11435/v1

What it asks: does a harness leave a small model as good at calling the right function, with the right
arguments, as the model is on its own? Each harness gets the question and the question's own functions as
tools; its first model call is the answer that counts (BFCL's single-turn categories are one call), scored by
the leaderboard's own AST checker (``bench/official/bfcl_checker.py``). "No harness" sends the same question,
tools and one-line instruction straight to the model.

A seeded sample per category, the same questions for every system. Categories: ``simple``, ``multiple`` (pick
one of several functions), ``parallel`` (several calls in one turn) and ``irrelevance`` (no function fits, so
no call is right). Function names have "." replaced by "_" and BFCL's types are mapped to JSON Schema's, both
as the leaderboard does for models behind a tools API. These are small-sample, small-model numbers: not
leaderboard scores.

Data: https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard (Apache 2.0),
downloaded once to ``$POLIS_BENCHDATA/bfcl`` and checked against SHA-256.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time

from bench.harnesses.common import install_net_guard, machine_info
from bench.memory.common import data_root, fetch
from bench.memory.longmemeval import interval

from .common import DEFAULT_MODEL, DEFAULT_URL, is_plumbing, PLUMBING_NOTE, require_server, results_dir

BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
FILES = {
    "BFCL_v3_simple.json": "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
    "BFCL_v3_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "BFCL_v3_parallel.json": "fad375d68295776efb63e5aa331dd884f8635e7bb50e05908113c74f14281c3c",
    "BFCL_v3_irrelevance.json": "975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690",
    "possible_answer/BFCL_v3_simple.json": "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee",
    "possible_answer/BFCL_v3_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    "possible_answer/BFCL_v3_parallel.json": "3af54bf04e5b7640b03a9b6a82440f52474feb24b398f94435fd2b155c7727de",
}
#: bfcl_eval.constants.type_mappings.GORILLA_TO_OPENAPI, the Python categories' part
TYPES = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean",
         "bool": "boolean", "array": "array", "list": "array", "dict": "object", "object": "object", "tuple": "array",
         "any": "string"}
SAMPLE = {"simple": 40, "multiple": 20, "parallel": 20, "irrelevance": 20}
SYSTEMS = ("no-harness", "polis", "langgraph", "autogen", "openai-agents", "crewai")
INSTRUCTIONS = ("Answer the user's request by calling the functions you are given, as many as it needs. "
                "If none of them fits the request, say so and call none.")


def _lines(name: str) -> list[dict]:
    path = fetch(BASE + name, os.path.join(data_root(), "bfcl", name), FILES[name])
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def schema_of(x):
    """BFCL's parameter description as JSON Schema: only type names change, at any depth."""
    if isinstance(x, dict):
        return {k: TYPES.get(v, "string") if k == "type" and isinstance(v, str) else schema_of(v)
                for k, v in x.items()}
    return [schema_of(v) for v in x] if isinstance(x, list) else x


def items(sample: dict[str, int], seed: int) -> list[dict]:
    out = []
    for cat, n in sample.items():
        rows = _lines(f"BFCL_v3_{cat}.json")
        gold = {} if cat == "irrelevance" else {r["id"]: r["ground_truth"]
                                                for r in _lines(f"possible_answer/BFCL_v3_{cat}.json")}
        random.Random(f"{seed}/{cat}").shuffle(rows)
        for r in rows[:n]:
            turn = r["question"][0]
            out.append({"id": r["id"], "category": cat, "functions": r["function"], "gold": gold.get(r["id"]),
                        "user": "\n\n".join(m["content"] for m in turn if m["role"] == "user"),
                        "system": "\n\n".join(m["content"] for m in turn if m["role"] == "system")})
    return out


def score(item: dict, calls: list[dict]) -> tuple[bool, str]:
    """(right, why not) for the tool calls of one answer."""
    from bench.official.bfcl_checker import ast_checker
    if item["category"] == "irrelevance":
        return (not calls), ("" if not calls else "called a function although none fits")
    out = []
    for c in calls:
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
        except ValueError:
            return False, "arguments are not JSON"
        out.append({c["function"]["name"]: args})
    if not out:
        return False, "no call"
    try:
        r = ast_checker(item["functions"], out, item["gold"], item["category"])
    except Exception as e:  # noqa: BLE001 - upstream counts an answer its checker cannot read as wrong
        return False, f"checker: {type(e).__name__}"
    return bool(r["valid"]), r.get("error_type", "") if not r["valid"] else ""


class First:
    """The shared model client, which hands a harness one answer per item and remembers it."""

    def __init__(self, client):
        self.client, self.model = client, client.model
        self.answer = None
        self.tools: list = []

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def complete(self, messages, tools=None, *, purpose="agent", **kw):
        res = await self.client.complete(messages, tools, purpose=purpose, **kw)
        if self.answer is None and purpose == "agent":
            self.answer, self.tools = res, tools or []
        return res


async def ask(system: str, client, item: dict) -> dict:
    from bench.official.harnesses import ToolDef, open_conversation
    from bench.official.llm import LEDGER, Ledger

    async def done(args: dict) -> str:
        return "ok"

    tools = [ToolDef(re.sub(r"\.", "_", f["name"]), f["description"], schema_of(f["parameters"]), done)
             for f in item["functions"]]
    first = First(client)
    led = Ledger(max_calls=1, limited=("agent",))
    tok = LEDGER.set(led)
    text = "\n\n".join(x for x in (INSTRUCTIONS, item["system"]) if x)
    t = time.perf_counter()
    error = None
    try:
        if system == "no-harness":
            await first.complete([{"role": "system", "content": text}, {"role": "user", "content": item["user"]}],
                                 [{"type": "function", "function": {"name": x.name, "description": x.description,
                                                                    "parameters": x.parameters}} for x in tools])
        else:
            conv = await open_conversation(system, first, text, tools, 1)
            try:
                await conv.turn(item["user"])
            finally:
                await conv.close()
    except Exception as e:  # noqa: BLE001 - the item ends after its one model call, which some loops report as an error
        error = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        LEDGER.reset(tok)
    a = first.answer
    calls = a.tool_calls if a is not None else []
    right, why = score(item, calls) if a is not None else (False, f"no model call: {error}")
    return {"id": item["id"], "category": item["category"], "right": right, "why": why, "calls":
            [[c["function"]["name"], c["function"]["arguments"]] for c in calls], "text": "" if a is None else
            (a.content or "")[:300], "input_tokens": 0 if a is None else a.input_tokens, "tools_sent": len(first.tools),
            "seconds": round(time.perf_counter() - t, 2), "error": error if a is None else None}


async def main_async(a) -> dict:
    from bench.official.llm import local_client
    info = require_server(a.model, a.base_url)
    todo = items({k: max(1, round(v * a.scale)) for k, v in SAMPLE.items()}, a.seed)
    out = {"kind": "bfcl-slm", "model": a.model, "server": info, "machine": machine_info(), "seed": a.seed,
           "sample": {c: sum(x["category"] == c for x in todo) for c in SAMPLE}, "population":
           {c: len(_lines(f"BFCL_v3_{c}.json")) for c in SAMPLE}, "instructions": INSTRUCTIONS,
           "files": FILES, "note": PLUMBING_NOTE if is_plumbing(a.model) else "", "systems": {}, "rows": {}}
    path = results_dir(a.model, a.results_dir) / "bfcl.json"
    for name in a.systems.split(","):
        client = local_client(a.model, base_url=a.base_url, temperature=0.0, max_tokens=a.max_tokens,
                              concurrency=a.concurrency)
        sem = asyncio.Semaphore(a.concurrency)

        async def one(it):
            async with sem:
                return await ask(name, client, it)

        t0 = time.time()
        rows = list(await asyncio.gather(*(one(it) for it in todo)))
        await client.aclose()
        s = {"n": len(rows), "accuracy": round(sum(r["right"] for r in rows) / len(rows), 4),
             "ci95": round(interval([float(r["right"]) for r in rows]), 4),
             "input_tokens_avg": round(sum(r["input_tokens"] for r in rows) / len(rows), 1),
             "errors": sum(1 for r in rows if r["error"]), "seconds": round(time.time() - t0, 1),
             "by_category": {c: round(sum(r["right"] for r in rows if r["category"] == c) /
                                      out["sample"][c], 4) for c in SAMPLE}}
        out["systems"][name], out["rows"][name] = s, rows
        print(json.dumps({name: s}), flush=True)
        path.write_text(json.dumps(out, indent=1, default=str))
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    path.write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote {path}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the sample sizes")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    # the dataset is fetched before the guard: from then on only loopback is reachable
    for f in FILES:
        _lines(f)
    install_net_guard()
    from bench.official.harnesses import quiet_frameworks
    quiet_frameworks()
    asyncio.run(main_async(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
