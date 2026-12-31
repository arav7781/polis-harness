"""LongMemEval_S (Wu et al., ICLR 2025): does memory find the evidence among ~50 chat sessions?

This is the benchmark's *retrieval* evaluation: no language model and no judge. It follows
``src/retrieval/run_retrieval.py`` and ``eval_utils.py`` of https://github.com/xiaowu0162/LongMemEval
(read as text; the metric functions below are line-for-line ports without numpy):

* corpus: the user's side only, one document per turn (``turn``) or per session (``session``);
* a document is evidence if its session is an answer session and it (or a turn in it) is marked
  ``has_answer``;
* metrics: ``recall_any@k``, ``recall_all@k`` and ``ndcg_any@k`` for k = 5 and 10 (the paper's), plus
  1, 3, 30 and 50; the 30 abstention questions and questions with no marked user turn are left out.

    python -m bench.memory.longmemeval            # all 500 questions, a few minutes
    python -m bench.memory.longmemeval --quick    # the first 40

The dataset (MIT, 277 MB, the authors' cleaned release) is downloaded once to ``$POLIS_BENCHDATA`` and
checked against its SHA-256. Engram runs with its default settings; nothing was tuned on this data.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict

from .common import data_root, fetch, log, mean, percentile, stamp, write_json

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
KS = (1, 3, 5, 10, 30, 50)
SYSTEMS = {"engram": "Polis (Engram)", "bm25_official": "BM25, the benchmark's own baseline",
           "bm25": "BM25, Engram's tokenizer", "langgraph": "LangGraph store, same embedder",
           "recency": "Newest first", "random": "Random"}


# -- the official metrics ------------------------------------------------------------------

def dcg(rel: list[int], k: int) -> float:
    rel = rel[:k]
    return (rel[0] + sum(r / math.log2(i) for i, r in enumerate(rel[1:], 2))) if rel else 0.0


def evaluate(ranking: list[int], correct: set[str], ids: list[str], k: int) -> tuple[float, float, float]:
    got = {ids[i] for i in ranking[:k]}
    rel = [1 if d in correct else 0 for d in ids]
    ideal = dcg(sorted(rel, reverse=True), k)
    return (float(any(d in got for d in correct)), float(all(d in got for d in correct)),
            dcg([rel[i] for i in ranking[:k]], k) / ideal if ideal else 0.0)


def evaluate_turn2session(ranking: list[int], correct: set[str], ids: list[str], k: int):
    """Session-level numbers of a turn ranking: look deeper until k different sessions turned up."""
    def strip(d: str) -> str:
        return "_".join(d.split("_")[:-1])
    correct = {strip(d) for d in correct}
    ids = [strip(d) for d in ids]
    eff = k
    uniq = {ids[i] for i in ranking[:eff]}
    while eff <= len(ids) and len(uniq) < k:
        eff += 1
        uniq = {ids[i] for i in ranking[:eff]}
    return evaluate(ranking, correct, ids, eff)


def corpus_of(item: dict, level: str) -> tuple[list[str], list[str], list[int]]:
    """(texts, ids, session numbers), ids as the official code makes them: evidence keeps "answer"."""
    texts, ids, sess = [], [], []
    for s, (sid, turns) in enumerate(zip(item["haystack_session_ids"], item["haystack_sessions"])):
        user = [(i, t) for i, t in enumerate(turns) if t["role"] == "user"]
        if level == "session":
            texts.append(" ".join(t["content"] for _, t in user))
            ids.append(sid if "answer" not in sid or any(t["has_answer"] for _, t in user)
                       else sid.replace("answer", "noans"))
            sess.append(s)
        else:
            for i, t in user:
                d = f"{sid}_{i + 1}"
                texts.append(t["content"])
                ids.append(d if "answer" not in sid or t["has_answer"] else d.replace("answer", "noans"))
                sess.append(s)
    return texts, ids, sess


# -- systems -------------------------------------------------------------------------------

def complete(ranking: list[int], n: int) -> list[int]:
    """A retriever that returns fewer than all documents gets the rest in corpus order."""
    seen = set(ranking)
    return ranking + [i for i in range(n) if i not in seen]


def rank_engram(texts: list[str], sess: list[int], dates: list[str], q: str) -> tuple[list[int], float]:
    from polis.engram import Actor, Engram, Query
    eng = Engram.open("mem://", shards=1, durability="none")
    actor = Actor(agent_id="loader")
    at = {}
    for i, t in enumerate(texts):
        r = eng.remember(actor, "run:q", "episodic", t or "(empty)", source={"i": i})
        at[r.id] = i
    t0 = time.perf_counter()
    hits = eng.search(actor, Query(text=q, scopes=["run:q"], kinds=["episodic"], k=100))
    took = time.perf_counter() - t0
    eng.close()
    return complete([at[h.record.id] for h in hits], len(texts)), took


def rank_bm25(texts: list[str], q: str, official: bool) -> tuple[list[int], float]:
    from rank_bm25 import BM25Okapi

    from polis.engram.index import tokenize
    split = (lambda s: s.split(" ")) if official else (lambda s: tokenize(s) or ["_"])
    bm = BM25Okapi([split(t) for t in texts])
    t0 = time.perf_counter()
    scores = bm.get_scores(split(q))
    order = sorted(range(len(texts)), key=lambda i: (-scores[i], i))
    return order, time.perf_counter() - t0


def rank_langgraph(texts: list[str], q: str) -> tuple[list[int], float]:
    from langgraph.store.memory import InMemoryStore

    from polis.engram.embed import HashingEmbedder
    emb = HashingEmbedder(384)
    store = InMemoryStore(index={"embed": lambda xs: emb.embed(list(xs)), "dims": 384, "fields": ["text"]})
    for i, t in enumerate(texts):
        store.put(("q",), str(i), {"text": t or "(empty)"})
    t0 = time.perf_counter()
    got = store.search(("q",), query=q, limit=100)
    return complete([int(x.key) for x in got], len(texts)), time.perf_counter() - t0


def one(item: dict) -> dict:
    out = {"id": item["question_id"], "type": item["question_type"], "metrics": {}, "seconds": {}, "docs": {}}
    q = item["question"]
    for level in ("turn", "session"):
        texts, ids, sess = corpus_of(item, level)
        correct = {d for d in ids if "answer" in d}
        n = len(texts)
        out["docs"][level] = n
        perm = list(range(n))
        random.Random(item["question_id"]).shuffle(perm)
        ranked = {"engram": rank_engram(texts, sess, item["haystack_dates"], q),
                  "bm25_official": rank_bm25(texts, q, True), "bm25": rank_bm25(texts, q, False),
                  "langgraph": rank_langgraph(texts, q),
                  "recency": (list(range(n - 1, -1, -1)), 0.0), "random": (perm, 0.0)}
        for name, (ranking, took) in ranked.items():
            out["seconds"][f"{name}/{level}"] = took
            m = out["metrics"].setdefault(name, {})
            for k in KS:
                for what, v in zip(("recall_any", "recall_all", "ndcg_any"), evaluate(ranking, correct, ids, k)):
                    m[f"{level}/{what}@{k}"] = v
                if level == "turn":
                    for what, v in zip(("recall_any", "recall_all", "ndcg_any"),
                                       evaluate_turn2session(ranking, correct, ids, k)):
                        m[f"turn2session/{what}@{k}"] = v
    return out


def scored(item: dict) -> bool:
    return "_abs" not in item["question_id"] and any(
        t["role"] == "user" and t.get("has_answer") for s in item["haystack_sessions"] for t in s)


def interval(xs: list[float]) -> float:
    """Half-width of a 95% interval of a mean (normal approximation over questions)."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return 1.96 * math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def run(quick: bool = False, jobs: int = 2, out_name: str = "longmemeval.json") -> dict:
    path = fetch(URL, os.path.join(data_root(), "longmemeval", "s.json"), SHA256)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = [x for x in data if scored(x)]
    total, left_out = len(items), {"abstention": sum("_abs" in x["question_id"] for x in data)}
    left_out["no marked user turn"] = len(data) - total - left_out["abstention"]
    if quick:
        items = items[:40]
    log(f"longmemeval: {len(items)} of {len(data)} questions scored")
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(jobs) as pool:
        rows = []
        for r in pool.imap(one, items, chunksize=4):
            rows.append(r)
            if len(rows) % 100 == 0:
                log(f"longmemeval: {len(rows)} done")
    keys = rows[0]["metrics"]["engram"].keys()

    def table(rs: list[dict]) -> dict:
        return {s: {k: round(mean(r["metrics"][s][k] for r in rs), 4) for k in keys} for s in SYSTEMS}

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    from polis.engram.core import default_index
    lat = {s: [r["seconds"][s] * 1000 for r in rows] for s in rows[0]["seconds"] if s.split("/")[0] not in
           ("recency", "random")}
    report = {
        "dataset": {"name": "LongMemEval_S, cleaned release", "url": URL, "sha256": SHA256, "license": "MIT",
                    "citation": "Wu, Wang, Yu, Zhang, Chang, Yu. LongMemEval: Benchmarking Chat Assistants on "
                                "Long-Term Interactive Memory. ICLR 2025.",
                    "questions": len(data), "scored": len(items), "left_out": left_out,
                    "turns_per_question": round(mean(r["docs"]["turn"] for r in rows), 1),
                    "sessions_per_question": round(mean(r["docs"]["session"] for r in rows), 1)},
        "systems": SYSTEMS, "ks": KS, "overall": table(rows),
        "ci95": {s: {k: round(interval([r["metrics"][s][k] for r in rows]), 4) for k in keys} for s in SYSTEMS},
        "by_type": {t: {"n": len(rs), **table(rs)} for t, rs in sorted(by_type.items())},
        "search_ms": {k: {"p50": round(percentile(v, 50), 2), "p95": round(percentile(v, 95), 2)}
                      for k, v in lat.items()},
        "engram_index": default_index().backend, "seconds": round(time.perf_counter() - t0, 1), "quick": quick,
        **stamp()}
    write_json(out_name, report)
    write_json(out_name.replace(".json", "_per_question.json"),
               [{"id": r["id"], "type": r["type"], "metrics": {s: {k: round(v, 4) for k, v in m.items()
                                                                  if k.endswith(("@5", "@10"))}
                                                               for s, m in r["metrics"].items()}} for r in rows],
               compact=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m bench.memory.longmemeval")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    r = run(a.quick, a.jobs, "longmemeval_quick.json" if a.quick else "longmemeval.json")
    for lv in ("turn", "turn2session", "session"):
        for s in SYSTEMS:
            print(f"{lv:13s}{s:15s}", " ".join(f"{m}@{k}={r['overall'][s][f'{lv}/{m}@{k}']:.3f}"
                                               for k in (5, 10) for m in ("recall_any", "recall_all", "ndcg_any")))
    print(r["search_ms"], r["seconds"])
