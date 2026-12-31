"""LoCoMo question answering, the official protocol, across harnesses and their memory.

Benchmark: Maharana et al. 2024, "Evaluating Very Long-Term Conversational
Memory of LLM Agents" (ACL 2024), https://github.com/snap-research/locomo,
``data/locomo10.json`` (10 conversations, 1,986 questions, CC BY-NC 4.0;
downloaded once to ``$POLIS_BENCHDATA/locomo/``, checked by SHA-256, parsed
as JSON only, never redistributed).

Protocol (from ``task_eval/gpt_utils.py`` and ``evaluate_qa.py``, read as text):

* one question per model call (batch size 1), temperature 0, at most 32
  answer tokens (``num_tokens_request=32``);
* the question is ``QA_PROMPT`` (or ``QA_PROMPT_CAT_5``) below; category 2
  gets ``" Use DATE of CONVERSATION to answer with an approximate date."``,
  category 5 is asked as two options, ``(a)``/``(b)``, one of them ``Not
  mentioned in the conversation`` (the official code shuffles with an
  unseeded ``random``; we seed it per question so every harness gets the
  same order);
* retrieved context is the official RAG line, ``"<session date>: <speaker>
  said, \\"<text>\\""`` (plus ``" and shared <caption>"``), one per line,
  followed by the question prompt;
* scoring: :mod:`bench.official.scoring` (official F1 by category; BLEU-1 and
  the optional LLM judge are labelled secondary).

Systems
-------
``full-context``  the official non-RAG prompt: ``CONV_START_PROMPT`` + every
                  session (``get_input_context``; truncated only past
                  ``--context-tokens``), one call, no harness.
``no-memory``     the question prompt alone, no harness (the floor).
``polis``         a Polis agent; the conversation is loaded into Engram
                  (scope ``run:<conversation>``, kind episodic, speaker as
                  entity, session date as ``valid_from``); Engram's automatic
                  context section (``budget_tokens = --memory-budget``) puts
                  the memories for the question into the system prompt.
``langgraph``     ``create_react_agent`` with a ``prompt`` function that runs
                  ``store.search(namespace, query=question)``
                  on an ``InMemoryStore`` with a vector index (LangGraph's
                  documented long-term memory pattern).
``autogen``       autogen-ext's ``ChromaDBVectorMemory`` holding every turn; what
                  its ``query(question)`` finds goes to the agent as a
                  ``ListMemory``, which adds it to the model context.
``openai-agents`` ``Runner.run(..., session=SQLiteSession)`` with the
                  conversation in the session (one item per LoCoMo session);
                  the SDK replays the whole session as history.
``crewai``        an ``Agent`` with CrewAI's unified ``Memory`` (LanceDB) holding
                  every turn; ``memory.recall(question)`` as documented for direct
                  use, put before the task (an agent's own recall is fixed at 5).
``search``        no harness: BM25 over the turns, about 20 lines of code.

Every memory that ranks hands over its best hits that fit ``--memory-budget``.

Every harness and its memory get the same model, temperature, output limit
and embedding function (``--embed``: the local ``HashingEmbedder(384)`` by
default, the same one Engram uses, so nothing is paid for embeddings).
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import os
import random
import re
import tempfile
import time
from typing import Any, Optional

from .harnesses import (AgentsSDKConversation, AutoGenConversation, CrewAIConversation, LangGraphConversation,
                        PolisConversation, polis_harness)
from .llm import LEDGER, BudgetExceeded, Ledger, ModelClient, estimate_tokens
from .scoring import CATEGORIES, bleu1, cat5_answer, judge_prompt, official_score, parse_judge

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
SYSTEMS = ("polis", "langgraph", "autogen", "openai-agents", "crewai", "search", "full-context", "no-memory")

# ---- official prompts (task_eval/gpt_utils.py) --------------------------------------------------
QA_PROMPT = """
Based on the above context, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

Question: {} Short answer:
"""
QA_PROMPT_CAT_5 = """
Based on the above context, answer the following question.

Question: {} Short answer:
"""
CONV_START_PROMPT = ("Below is a conversation between two people: {} and {}. The conversation takes place over "
                     "multiple days and the date of each conversation is wriiten at the beginning of the "
                     "conversation.\n\n")
ANSWER_TOKENS = 32
PER_QA_TOKEN_BUDGET = 50
INSTRUCTIONS = "Answer the user's question from the memories of past conversations you are given."


# ---- data ---------------------------------------------------------------------------------------

def data_path(path: Optional[str] = None) -> str:
    if path:
        return path
    from bench.memory.common import data_root, fetch
    return fetch(URL, os.path.join(data_root(), "locomo", "locomo10.json"), SHA256)


def _sessions(conv: dict) -> list[int]:
    return sorted(int(k.split("_")[1]) for k, v in conv.items() if re.fullmatch(r"session_\d+", k)
                  and isinstance(v, list))


def _ts(s: str) -> Optional[float]:
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return _dt.datetime.strptime(s.strip(), fmt).replace(tzinfo=_dt.timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def rag_lines(sample: dict) -> list[dict]:
    """The official ``dialog`` RAG database rows (prepare_for_rag): one per turn."""
    c = sample["conversation"]
    out = []
    for s in _sessions(c):
        date = c.get(f"session_{s}_date_time", "")
        for d in c[f"session_{s}"]:
            text = d["speaker"] + ' said, "' + d["text"] + '"'
            if "blip_caption" in d:
                text += " and shared " + d["blip_caption"]
            out.append({"dia_id": d["dia_id"], "session": s, "date": date, "ts": _ts(date),
                        "speaker": d["speaker"], "line": f"{date}: {text}"})
    return out


def full_context(sample: dict, question_tokens: int, context_tokens: int) -> str:
    """``get_input_context`` (batch size 1) with a chars/4 token estimate instead of tiktoken."""
    data = sample["conversation"]
    query_conv = ""
    stop = False
    limit = context_tokens - PER_QA_TOKEN_BUDGET
    for i in _sessions(data):
        query_conv += "\n\n"
        for dialog in data[f"session_{i}"][::-1]:
            turn = dialog["speaker"] + ' said, "' + dialog["text"] + '"' + "\n"
            if "blip_caption" in dialog:
                turn += " and shared %s." % dialog["blip_caption"]
            turn += "\n"
            head = "DATE: " + data[f"session_{i}_date_time"] + "\n" + "CONVERSATION:\n" + turn
            if estimate_tokens(head) + estimate_tokens(query_conv) + question_tokens < limit:
                query_conv = turn + query_conv
            else:
                stop = True
                break
        query_conv = "DATE: " + data[f"session_{i}_date_time"] + "\n" + "CONVERSATION:\n" + query_conv
        if stop:
            break
    return query_conv


def questions(raw: list[dict], categories: set[int]) -> list[dict]:
    """Every QA item, with its official question text (category suffixes, seeded option order)."""
    out = []
    for sample in raw:
        for qi, qa in enumerate(sample["qa"]):
            cat = int(qa["category"])
            if cat not in categories:
                continue
            q = qa["question"]
            options = None
            gold = qa.get("answer", qa.get("adversarial_answer", ""))
            if cat == 2:
                q = q + " Use DATE of CONVERSATION to answer with an approximate date."
            elif cat == 5:
                wrong = qa.get("answer", qa.get("adversarial_answer", ""))
                tmpl = q + " Select the correct answer: (a) {} (b) {}. "
                if random.Random(f"{sample['sample_id']}/{qi}").random() < 0.5:
                    q = tmpl.format("Not mentioned in the conversation", wrong)
                    options = {"a": "Not mentioned in the conversation", "b": wrong}
                else:
                    q = tmpl.format(wrong, "Not mentioned in the conversation")
                    options = {"a": wrong, "b": "Not mentioned in the conversation"}
                gold = "Not mentioned in the conversation"
            out.append({"key": f"{sample['sample_id']}#{qi}", "conv": sample["sample_id"], "qi": qi, "category": cat,
                        "question": qa["question"], "asked": q, "answer": gold, "options": options,
                        "evidence": qa.get("evidence") or [],
                        "prompt": (QA_PROMPT_CAT_5 if cat == 5 else QA_PROMPT).format(q)})
    return out


def select(items: list[dict], n: Optional[int], seed: int = 0) -> list[dict]:
    """A deterministic sample of ``n`` items (all when None), kept in dataset order."""
    if n is None or n >= len(items):
        return list(items)
    idx = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in idx]


# ---- embeddings ---------------------------------------------------------------------------------

class Embedder:
    """``embed(texts) -> list[list[float]]``. Default: polis.engram.embed.HashingEmbedder(384), local, free."""

    def __init__(self, spec: str = "hash", meter: Any = None):
        self.spec = spec or "hash"
        if self.spec == "hash":
            from polis.engram.embed import HashingEmbedder
            self._h = HashingEmbedder(384)
            self.dims = 384
        else:
            raise SystemExit("--embed supports only 'hash' in this version (a paid embedding API would need its "
                             "own price and cap; see docs/bench/OFFICIAL.md)")

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._h.embed(list(texts))]

    embed = __call__


# ---- memory systems -------------------------------------------------------------------------------

class System:
    name = ""

    async def load(self, sample: dict, lines: list[dict]) -> None:
        pass

    async def answer(self, item: dict) -> str:  # pragma: no cover
        raise NotImplementedError

    async def close(self) -> None:
        pass


class FullContext(System):
    name = "full-context"

    def __init__(self, client: ModelClient, context_tokens: int):
        self.client, self.context_tokens = client, context_tokens

    async def load(self, sample: dict, lines: list[dict]) -> None:
        self.sample = sample
        c = sample["conversation"]
        self.start = CONV_START_PROMPT.format(c.get("speaker_a"), c.get("speaker_b"))

    async def answer(self, item: dict) -> str:
        qtok = estimate_tokens(item["prompt"]) + estimate_tokens(self.start)
        query = self.start + full_context(self.sample, qtok, self.context_tokens) + "\n\n" + item["prompt"]
        res = await self.client.complete([{"role": "user", "content": query}], purpose="agent",
                                         max_tokens=ANSWER_TOKENS)
        return res.content


class NoMemory(System):
    name = "no-memory"

    def __init__(self, client: ModelClient):
        self.client = client

    async def answer(self, item: dict) -> str:
        res = await self.client.complete([{"role": "user", "content": item["prompt"]}], purpose="agent",
                                         max_tokens=ANSWER_TOKENS)
        return res.content


class PolisSystem(System):
    name = "polis"

    def __init__(self, client: ModelClient, budget: int):
        self.client, self.budget = client, budget

    async def load(self, sample: dict, lines: list[dict]) -> None:
        from polis.engram import Actor
        self.p = await polis_harness(self.client, engram={"budget_tokens": self.budget, "wide": False})
        svc = self.p.ctx.get("engram")
        self.run_id = "locomo-" + re.sub(r"[^A-Za-z0-9_.-]", "-", sample["sample_id"])
        actor = Actor(agent_id="locomo-loader")
        for ln in lines:
            svc.engine.remember(actor, f"run:{self.run_id}", "episodic", ln["line"],
                                entities=(f"person:{ln['speaker']}",), valid_from=ln["ts"],
                                source={"dataset": "locomo", "dia_id": ln["dia_id"]})
        consolidate = getattr(svc, "consolidate_all", None)
        if callable(consolidate):
            consolidate()

    async def answer(self, item: dict) -> str:
        conv = await PolisConversation.open(self.client, INSTRUCTIONS, [], max_steps=2, p=self.p,
                                            meta={"engram.run": self.run_id, "engram.query": item["question"]})
        return await conv.turn(item["prompt"])

    async def close(self) -> None:
        await self.p.close()


HITS = 300          # hits asked of a memory; only the best that fit --memory-budget are handed over


def fit(lines: Any, budget: int) -> list[str]:
    """The best hits that fit the memory budget: the same rule, and the same budget, for every memory."""
    out, used = [], 0
    for ln in lines:
        used += estimate_tokens(ln) + 1
        if used > budget:
            break
        out.append(ln)
    return out


class LangGraphSystem(System):
    name = "langgraph"

    def __init__(self, client: ModelClient, budget: int, embedder: Embedder):
        self.client, self.budget, self.embedder = client, budget, embedder

    async def load(self, sample: dict, lines: list[dict]) -> None:
        from langgraph.store.memory import InMemoryStore
        self.store = InMemoryStore(index={"embed": self.embedder, "dims": self.embedder.dims, "fields": ["text"]})
        self.ns = ("locomo", sample["sample_id"])
        for ln in lines:
            self.store.put(self.ns, ln["dia_id"], {"text": ln["line"], "dia_id": ln["dia_id"]})

    async def answer(self, item: dict) -> str:
        ns, budget = self.ns, self.budget

        def prompt(state: dict) -> list:
            from langgraph.config import get_config, get_store
            query = (get_config().get("configurable") or {}).get("memory_query", "")
            found = get_store().search(ns, query=query, limit=HITS)
            memories = "\n".join(fit((it.value["text"] for it in found), budget))
            return [{"role": "system", "content": INSTRUCTIONS + "\n\nMemories:\n" + memories}] + state["messages"]

        conv = await LangGraphConversation.open(self.client, INSTRUCTIONS, [], max_steps=2, prompt=prompt,
                                                store=self.store)
        return await conv.turn(item["prompt"], configurable={"memory_query": item["question"]})


class AutoGenSystem(System):
    name = "autogen"

    def __init__(self, client: ModelClient, budget: int):
        self.client, self.budget = client, budget

    async def load(self, sample: dict, lines: list[dict]) -> None:
        from bench.goal.fw_autogen import vector_memory
        self.dir = tempfile.mkdtemp(prefix="autogen-memory-")
        self.memory = vector_memory(self.dir, k=HITS)
        from autogen_core.memory import MemoryContent, MemoryMimeType
        for ln in lines:
            await self.memory.add(MemoryContent(content=ln["line"], mime_type=MemoryMimeType.TEXT))

    async def answer(self, item: dict) -> str:
        from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
        found = await self.memory.query(item["question"])
        best = fit((str(m.content) for m in found.results), self.budget)
        mine = ListMemory(name="found", memory_contents=[MemoryContent(content=x, mime_type=MemoryMimeType.TEXT)
                                                         for x in best])
        conv = await AutoGenConversation.open(self.client, INSTRUCTIONS, [], max_steps=1, memory=[mine])
        return await conv.turn(item["prompt"])


class SearchSystem(System):
    """No harness: BM25 over the lines, the best that fit in front of the question. Something every memory has to beat."""
    name = "search"

    def __init__(self, client: ModelClient, budget: int):
        self.client, self.budget = client, budget

    async def load(self, sample: dict, lines: list[dict]) -> None:
        from rank_bm25 import BM25Okapi
        self.lines = [ln["line"] for ln in lines]
        self.index = BM25Okapi([_WORDS.findall(x.lower()) for x in self.lines])

    async def answer(self, item: dict) -> str:
        s = self.index.get_scores(_WORDS.findall(item["question"].lower()))
        best = fit((self.lines[i] for i in sorted(range(len(s)), key=lambda i: (-s[i], i))), self.budget)
        res = await self.client.complete([
            {"role": "system", "content": INSTRUCTIONS + "\n\nMemories:\n" + "\n".join(best)},
            {"role": "user", "content": item["prompt"]}], purpose="agent", max_tokens=ANSWER_TOKENS)
        return res.content


class AgentsSDKSystem(System):
    name = "openai-agents"

    def __init__(self, client: ModelClient):
        self.client = client

    async def load(self, sample: dict, lines: list[dict]) -> None:
        c = sample["conversation"]
        self.items = []
        for s in _sessions(c):
            body = "\n".join(ln["line"] for ln in lines if ln["session"] == s)
            self.items.append({"role": "user", "content": f"DATE: {c.get(f'session_{s}_date_time', '')}\n"
                                                          f"CONVERSATION:\n{body}"})

    async def answer(self, item: dict) -> str:
        from agents import SQLiteSession
        session = SQLiteSession(f"locomo-{item['key']}")
        await session.add_items(list(self.items))
        conv = await AgentsSDKConversation.open(self.client, INSTRUCTIONS, [], max_steps=2, session=session)
        try:
            return await conv.turn(item["prompt"])
        finally:
            await conv.close()


class CrewAISystem(System):
    name = "crewai"

    def __init__(self, client: ModelClient, budget: int, embedder: Embedder):
        self.client, self.budget, self.embedder = client, budget, embedder

    async def load(self, sample: dict, lines: list[dict]) -> None:
        from crewai.memory.unified_memory import Memory
        from .bridges import make_crewai_llm
        self.memory = Memory(llm=make_crewai_llm(self.client, purpose="memory"),
                             storage=tempfile.mkdtemp(prefix="crewai-locomo-"), embedder=self.embedder)
        self.memory.remember_many([ln["line"] for ln in lines], scope="/locomo", categories=["dialog"],
                                  importance=0.5)
        self.memory.drain_writes()
        # questions must not write into the memory the next question reads (CrewAI saves task results by default)
        self.memory.read_only = True

    async def answer(self, item: dict) -> str:
        # Memory.recall as CrewAI documents it for direct use: its agents' own recall is fixed at 5 memories
        hits = self.memory.recall(item["question"], limit=HITS)
        best = fit((h.record.content for h in hits), self.budget)
        conv = await CrewAIConversation.open(self.client, INSTRUCTIONS, [], max_steps=2,
                                             goal="Answer the question from your memories.")
        return await conv.turn("Relevant memories:\n" + "\n".join(best) + "\n\n" + item["prompt"])

    async def close(self) -> None:
        try:
            self.memory.close()
        except Exception:
            pass


def make_system(name: str, client: ModelClient, args: Any) -> System:
    emb = Embedder(getattr(args, "embed", "hash"))
    if name == "full-context":
        return FullContext(client, args.context_tokens)
    if name == "no-memory":
        return NoMemory(client)
    if name == "polis":
        return PolisSystem(client, args.memory_budget)
    if name == "langgraph":
        return LangGraphSystem(client, args.memory_budget, emb)
    if name == "autogen":
        return AutoGenSystem(client, args.memory_budget)
    if name == "openai-agents":
        return AgentsSDKSystem(client)
    if name == "crewai":
        return CrewAISystem(client, args.memory_budget, emb)
    if name == "search":
        return SearchSystem(client, args.memory_budget)
    raise SystemExit(f"unknown LoCoMo system {name!r}; have {', '.join(SYSTEMS)}")


# ---- the scripted model for --dry-run --------------------------------------------------------------

_WORDS = re.compile(r"[a-z0-9]+")


def dry_policy(messages: list[dict], tools: list[dict], purpose: str) -> dict:
    """A deterministic stand-in: find the context line that overlaps the question most, answer with the
    end of that quote; 'No information available' without context. Proves the pipeline, scores nothing."""
    from .llm import _text
    if purpose == "judge":
        text = _text(messages[-1].get("content"))
        gold = re.search(r"Gold answer: (.*)", text)
        gen = re.search(r"Generated answer: (.*)", text)
        g = set(_WORDS.findall((gold.group(1) if gold else "").lower()))
        p = set(_WORDS.findall((gen.group(1) if gen else "").lower()))
        return {"content": json.dumps({"label": "CORRECT" if g & p else "WRONG"})}
    if purpose == "memory":
        return {"content": "{}"}
    full = "\n".join(_text(m.get("content")) for m in messages)
    m = re.search(r"Question: (.*?) Short answer:", full, re.S)
    q = m.group(1) if m else ""
    qw = set(_WORDS.findall(q.lower())) - {"what", "when", "did", "the", "a", "an", "is", "of", "to", "in", "do",
                                           "does", "how", "who", "use", "date", "conversation", "answer", "with",
                                           "approximate", "select", "correct"}
    best, score = "", 0
    for line in full.split("\n"):
        if "said" not in line:
            continue
        s = len(qw & set(_WORDS.findall(line.lower())))
        if s > score:
            best, score = line, s
    if "(a)" in q and "(b)" in q:
        return {"content": "(a)" if score < 2 else "(b)"}
    if not best:
        return {"content": "No information available"}
    quote = re.search(r'said, "(.*?)"', best)
    words = (quote.group(1) if quote else best).split()
    return {"content": " ".join(words[-6:])}


# ---- runner ---------------------------------------------------------------------------------------

async def run_system(name: str, client: ModelClient, judge: Optional[ModelClient], items: list[dict],
                     raw: list[dict], out: Any, args: Any, log: Any = print) -> dict:
    """Answer and score ``items`` with system ``name``; append one row per item to ``out`` (a ResultFile).
    Items already in ``out`` are skipped. Stops (without writing the item) when the spending cap is hit."""
    by_conv: dict[str, list[dict]] = {}
    for it in items:
        if not out.has(it["key"]):
            by_conv.setdefault(it["conv"], []).append(it)
    samples = {s["sample_id"]: s for s in raw}
    stats = {"done": 0, "skipped": len(items) - sum(len(v) for v in by_conv.values()), "budget_stop": False,
             "errors": 0}
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    for conv_id, todo in by_conv.items():
        if stats["budget_stop"]:
            break
        sample = samples[conv_id]
        system = make_system(name, client, args)
        t0 = time.perf_counter()
        led = Ledger(max_calls=None, limited=())
        token = LEDGER.set(led)
        try:
            await system.load(sample, rag_lines(sample))
        except BudgetExceeded:
            stats["budget_stop"] = True
            await system.close()
            break
        finally:
            LEDGER.reset(token)
        load_s = time.perf_counter() - t0

        async def one(it: dict) -> None:
            if stats["budget_stop"]:
                return
            async with sem:
                if stats["budget_stop"]:
                    return
                led = Ledger(max_calls=args.max_steps, limited=("agent",))
                tok = LEDGER.set(led)
                t = time.perf_counter()
                error = None
                try:
                    pred = await system.answer(it)
                except BudgetExceeded:
                    stats["budget_stop"] = True
                    return
                except Exception as e:  # a harness failure is a wrong answer, recorded with its reason
                    if led.budget_hit:
                        stats["budget_stop"] = True
                        return
                    pred, error = "", f"{type(e).__name__}: {str(e)[:300]}"
                    stats["errors"] += 1
                finally:
                    LEDGER.reset(tok)
                if led.budget_hit:
                    stats["budget_stop"] = True
                    return
                pred = (pred or "").strip()
                if it["category"] == 5 and it["options"]:
                    pred_scored = cat5_answer(pred, it["options"])
                else:
                    pred_scored = pred
                row = {"key": it["key"], "conv": it["conv"], "qi": it["qi"], "category": it["category"],
                       "category_name": CATEGORIES[it["category"]], "prediction": pred, "prediction_scored": pred_scored,
                       "f1": round(official_score(pred_scored, it["answer"], it["category"]), 4),
                       "bleu1": round(bleu1(pred_scored, it["answer"]), 4) if it["category"] != 5 else None,
                       "latency_s": round(time.perf_counter() - t, 3), "usage": led.summary(), "error": error,
                       "harness_errors": led.errors[:3], "step_limit_hit": led.step_limit_hit,
                       "load_seconds": round(load_s, 2)}
                if getattr(args, "keep_text", False):
                    # the dataset's own text (CC BY-NC 4.0) only on request, so result files can be shared
                    row["question"], row["answer"] = it["question"], it["answer"]
                if judge is not None and it["category"] != 5:
                    jl = Ledger()
                    jt = LEDGER.set(jl)
                    try:
                        r = await judge.complete([{"role": "user", "content":
                                                   judge_prompt(it["question"], it["answer"], pred_scored)}],
                                                 purpose="judge", max_tokens=256, temperature=0.0)
                        row["judge"] = parse_judge(r.content)
                        row["judge_raw"] = r.content[:400]
                    except BudgetExceeded:
                        stats["budget_stop"] = True
                        return
                    finally:
                        LEDGER.reset(jt)
                    row["judge_usage"] = jl.summary()
                out.append(row)
                stats["done"] += 1

        await asyncio.gather(*(one(it) for it in todo))
        await system.close()
        log(f"locomo-qa {name}: {conv_id} done ({len(todo)} questions, {stats['done']} written so far)")
    return stats
