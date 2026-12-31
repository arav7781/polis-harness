"""MemoryAgentBench, conflict resolution (FactConsolidation, single hop), with a local small model.

    python -m bench.slm.run_mab --model ollama/<served name> --base-url http://127.0.0.1:11435/v1

A pool of numbered facts holds contradictions; a fact with a larger number is newer and wins. The agent
answers questions from its memory of the pool. Pools of 6k, 32k and 262k tokens ask the same kind of question
of ever more memory, which is where a memory layer has to earn its keep.

Prompts (``utils/templates.py``) and the metric (``substring_exact_match`` in ``utils/eval_other_utils.py``) are
the official ones of https://github.com/HUST-AI-HYZ/MemoryAgentBench (Hu et al., ICLR 2026). What is ours, and
the same for every system: each numbered fact is stored as one memory (the paper chunks the pool into larger
pieces), the retrieval budget is about 1,200 tokens (LangGraph: the 60 best facts; CrewAI recalls 5, fixed in
its code), a seeded sample of the 100 questions per pool, and a small model. So these are not leaderboard
numbers. Systems that send the whole pool (full context, the OpenAI Agents SDK's session) run only on the 6k
pool: the others do not fit the model's 32k window.

``--retrieval-only`` calls no model: it checks whether the right (newest) answer is in what each memory hands
over, over all questions.

Data: https://huggingface.co/datasets/ai-hyz/MemoryAgentBench (MIT), checked against its SHA-256.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import string
import time

from bench.harnesses.common import install_net_guard, machine_info
from bench.memory.common import data_root, fetch
from bench.memory.longmemeval import interval

from .common import DEFAULT_MODEL, DEFAULT_URL, PLUMBING_NOTE, is_plumbing, require_server, results_dir

URL = ("https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/"
       "Conflict_Resolution-00000-of-00001.parquet")
SHA256 = "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45"
POOLS = ("6k", "32k", "262k")
SYSTEMS = ("polis", "langgraph", "crewai", "openai-agents", "full-context", "no-memory")
WHOLE_POOL = ("openai-agents", "full-context")
SYSTEM_MESSAGE = "You are a helpful assistant that can read the context and memorize it for future retrieval."
QUERY = ("Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial "
         "number at the beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of "
         "facts in the knowledge pool by finding the newest fact with larger serial number. You need to answer a "
         "question based on this rule. You should give a very concise answer without saying other words for the "
         "question **only** from the knowledge pool you have memorized rather than the real facts in real world. \n\n"
         "For example:\n\n [Knowledge Pool] \n\n Question: Based on the provided Knowledge Pool, what is the name of "
         "the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the Question: Based on the provided "
         "Knowledge Pool, {question} \nAnswer:")
MEMORIZE = "The following context is the facts I have learned: \n{context}\n"


def normalize(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def right(pred: str, golds: list[str]) -> bool:
    return any(normalize(g) in normalize(pred) for g in golds)


def pools(names: list[str]) -> dict[str, dict]:
    import pyarrow.parquet as pq
    path = fetch(URL, os.path.join(data_root(), "mab", "conflict.parquet"), SHA256)
    out = {}
    for r in pq.read_table(path).to_pylist():
        name = r["metadata"]["source"].rsplit("_", 1)[-1]
        if "_sh_" in r["metadata"]["source"] and name in names:
            facts = [x for x in r["context"].split("\n") if re.match(r"\d+\. ", x)]
            out[name] = {"facts": facts, "context": r["context"], "qa": list(zip(r["questions"], r["answers"]))}
    return out


class _Pool:
    """The LoCoMo systems (bench/official/locomo_qa.py), loaded with facts instead of dialogue turns."""

    def __init__(self, name: str, client, a):
        from bench.official import locomo_qa as L
        L.INSTRUCTIONS = SYSTEM_MESSAGE
        self.L, self.name, self.client, self.a = L, name, client, a
        self.sys = None if name in WHOLE_POOL + ("no-memory",) else L.make_system(name, client, a)

    async def load(self, pool: dict) -> None:
        self.pool = pool
        lines = [{"line": x, "dia_id": x.split(".", 1)[0], "session": 1, "speaker": "", "ts": None, "date": ""}
                 for x in pool["facts"]]
        if self.name == "polis":
            from bench.official.harnesses import polis_harness
            from polis.engram import Actor
            self.sys.p = await polis_harness(self.client, engram={"budget_tokens": self.a.memory_budget, "wide": False})
            self.sys.run_id = "mab"
            eng = self.sys.p.ctx.get("engram").engine
            actor = Actor(agent_id="loader")
            for ln in lines:
                eng.remember(actor, "run:mab", "semantic", ln["line"], source={"n": ln["dia_id"]})
        elif self.sys is not None:
            await self.sys.load({"sample_id": "mab"}, lines)

    async def answer(self, q: str) -> str:
        prompt = QUERY.format(question=q)
        item = {"question": q, "prompt": prompt, "key": q}
        if self.name == "no-memory":
            r = await self.client.complete([{"role": "user", "content": prompt}])
            return r.content
        if self.name == "full-context":
            r = await self.client.complete([{"role": "system", "content": SYSTEM_MESSAGE}, {
                "role": "user", "content": MEMORIZE.format(context=self.pool["context"]) + "\n\n" + prompt}])
            return r.content
        if self.name == "openai-agents":
            from agents import SQLiteSession
            from bench.official.harnesses import AgentsSDKConversation
            s = SQLiteSession(f"mab-{random.getrandbits(40)}")
            await s.add_items([{"role": "user", "content": MEMORIZE.format(context=self.pool["context"])}])
            conv = await AgentsSDKConversation.open(self.client, SYSTEM_MESSAGE, [], max_steps=2, session=s)
            try:
                return await conv.turn(prompt)
            finally:
                await conv.close()
        return await self.sys.answer(item)

    async def close(self) -> None:
        if self.sys is not None:
            await self.sys.close()


class _Echo:
    """Stands in for the model with --retrieval-only: keeps what the harness sent."""
    model = "none"

    def __init__(self):
        self.seen = ""

    async def complete(self, messages, tools=None, *, purpose="agent", **kw):
        from bench.official.llm import ChatResult
        if purpose == "agent":
            self.seen = "\n".join(str(m.get("content")) for m in messages)
        return ChatResult(content="{}" if purpose != "agent" else "ok")


async def retrieval(a, data: dict) -> dict:
    out: dict = {}
    for name in a.systems.split(","):
        if name in WHOLE_POOL + ("no-memory",):
            continue
        for pool, d in data.items():
            echo = _Echo()
            s = _Pool(name, echo, a)
            t = time.perf_counter()
            await s.load(d)
            t1 = time.perf_counter()
            got, tokens = [], []
            for q, golds in d["qa"]:
                echo.seen = ""
                await s.answer(q)
                body = echo.seen.replace(QUERY.format(question=q), "")
                got.append(float(right(body, golds)))
                tokens.append(len(body) // 4)
            await s.close()
            row = {"n": len(got), "answer_in_context": round(sum(got) / len(got), 4), "ci95": round(interval(got), 4),
                   "context_tokens_avg": round(sum(tokens) / len(tokens)), "load_s": round(t1 - t, 1),
                   "ms_per_question": round((time.perf_counter() - t1) / len(got) * 1000, 1), "facts": len(d["facts"])}
            out.setdefault(name, {})[pool] = row
            print(name, pool, json.dumps(row), flush=True)
    return out


async def main_async(a) -> dict:
    data = pools(a.pools.split(","))
    if a.retrieval_only:
        res = {"kind": "mab-retrieval", "machine": machine_info(), "url": URL, "sha256": SHA256,
               "settings": {"memory_k": a.memory_k, "memory_budget": a.memory_budget}, "systems": await retrieval(a, data),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        path = results_dir(a.model, a.results_dir) / "mab_retrieval.json"
        path.write_text(json.dumps(res, indent=1))
        print(f"wrote {path}")
        return res
    from bench.official.llm import LEDGER, Ledger, local_client
    info = require_server(a.model, a.base_url)
    out = {"kind": "mab-slm", "model": a.model, "server": info, "machine": machine_info(), "seed": a.seed, "url": URL,
           "sha256": SHA256, "questions": a.questions, "of": 100, "settings": {
               "memory_k": a.memory_k, "memory_budget": a.memory_budget, "max_tokens": a.max_tokens, "temperature": 0.0},
           "note": PLUMBING_NOTE if is_plumbing(a.model) else "", "systems": {}, "rows": {}}
    path = results_dir(a.model, a.results_dir) / "mab.json"
    for pool, d in data.items():
        pick = sorted(random.Random(f"{a.seed}/{pool}").sample(range(len(d["qa"])), min(a.questions, len(d["qa"]))))
        for name in a.systems.split(","):
            if name in WHOLE_POOL and pool != "6k":
                continue
            client = local_client(a.model, base_url=a.base_url, temperature=0.0, max_tokens=a.max_tokens,
                                  concurrency=a.concurrency)
            s = _Pool(name, client, a)
            t0 = time.time()
            await s.load(d)
            sem = asyncio.Semaphore(a.concurrency)

            async def one(i: int) -> dict:
                q, golds = d["qa"][i]
                async with sem:
                    led = Ledger(max_calls=4, limited=("agent",))
                    tok = LEDGER.set(led)
                    err = None
                    try:
                        pred = await s.answer(q)
                    except Exception as e:  # noqa: BLE001 - a harness failure is a wrong answer, with its reason
                        pred, err = "", f"{type(e).__name__}: {str(e)[:200]}"
                    finally:
                        LEDGER.reset(tok)
                return {"q": i, "prediction": pred, "right": right(pred, golds), "input_tokens": led.input_tokens,
                        "calls": led.calls, "error": err}

            rows = list(await asyncio.gather(*(one(i) for i in pick)))
            await s.close()
            await client.aclose()
            r = {"n": len(rows), "accuracy": round(sum(x["right"] for x in rows) / len(rows), 4),
                 "ci95": round(interval([float(x["right"]) for x in rows]), 4), "facts": len(d["facts"]),
                 "input_tokens_avg": round(sum(x["input_tokens"] for x in rows) / len(rows)),
                 "errors": sum(1 for x in rows if x["error"]), "seconds": round(time.time() - t0, 1)}
            out["systems"].setdefault(name, {})[pool] = r
            out["rows"].setdefault(name, {})[pool] = rows
            print(name, pool, json.dumps(r), flush=True)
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
    ap.add_argument("--pools", default=",".join(POOLS))
    ap.add_argument("--questions", type=int, default=50)
    ap.add_argument("--memory-k", type=int, default=60)
    ap.add_argument("--memory-budget", type=int, default=1200)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)
    a.embed, a.context_tokens = "hash", 30000
    pools(["6k"])                 # the dataset is fetched before the guard: from then on only loopback is reachable
    install_net_guard()
    from bench.official.harnesses import quiet_frameworks
    quiet_frameworks()
    asyncio.run(main_async(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
