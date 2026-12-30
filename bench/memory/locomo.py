"""LoCoMo retrieval benchmark for Engram and baselines (no model calls).

Dataset: Maharana et al. 2024, "Evaluating Very Long-Term Conversational
Memory of LLM Agents" (ACL 2024), https://github.com/snap-research/locomo,
file data/locomo10.json (10 conversations, 1,986 QA items, CC BY-NC 4.0).
The file is downloaded to ``$POLIS_BENCHDATA/locomo/`` and checked against
the SHA-256 below; it is parsed with ``json`` only and never redistributed.

What is measured is *retrieval*, the part a memory layer is responsible for:
for each question, the conversation's memory is searched with the question
text and we score where the annotated evidence turns (``evidence``: dialog
ids such as ``D1:3``) land:

* ranking metrics at the dialog-turn level and the session level: evidence
  recall@k (k = 1, 5, 10, 20), MRR (first evidence within the top 100) and
  nDCG@10 (binary relevance);
* evidence inside a fixed context budget (1,000 / 2,000 / 4,000 tokens):
  the share of evidence turns that end up inside the packed context an agent
  would actually receive.

Category numbers follow the dataset's own evaluation code
(task_eval/evaluation.py in the repo: category 1 is scored as multi-hop,
5 as adversarial): 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop,
5 adversarial.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from typing import Any, Callable, Optional

from .common import data_root, fetch, log, mean, percentile, stamp, write_json

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"

CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
ANSWERABLE = (1, 2, 3, 4)
KS = (1, 5, 10, 20)
BUDGETS = (1000, 2000, 4000)
DEPTH = 100                    # ranking depth for MRR
RANDOM_SEEDS = (1, 2, 3, 4, 5)
#: The conversations used to choose the retrieval settings introduced after
#: the first benchmark run (entity multiplier 4.0, hashing vector weight 0.1,
#: temporal weight 0.3; see docs/bench/MEMORY.md, "What we changed and why").
#: Results are reported on the other seven (held out) as well as on all ten.
TUNE_CONVS = ("conv-26", "conv-30", "conv-41")
#: MemoryIndex settings before that change (Polis 0.4.0), for the "previous fusion" ablation
LEGACY_INDEX = {"scoped_idf": False, "entity_ic": False, "vector_idf": False, "entity_mode": "add",
                "weights": {"entity": 0.6, "vector": 0.35, "time": 0.0}}

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """The same tokenizer as Engram's index (lowercase, split on non-alphanumerics)."""
    return _TOKEN.findall((text or "").lower())


# -- data --------------------------------------------------------------------------------

def _parse_date(s: str) -> tuple[Optional[float], str]:
    s = (s or "").strip()
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y", "%H:%M on %d %B, %Y"):
        try:
            d = _dt.datetime.strptime(s, fmt).replace(tzinfo=_dt.timezone.utc)
            return d.timestamp(), f"{d.day} {d.strftime('%B %Y')}"
        except ValueError:
            continue
    return None, s


def _norm_dia(x: str) -> list[str]:
    """Evidence ids as annotated, normalised: 'D8:6; D9:17' -> two ids, 'D:11:26' -> 'D11:26',
    'D30:05' -> 'D30:5'. Ids that still do not exist are dropped by the caller."""
    out = []
    for part in re.split(r"[;,\s]+", str(x).strip()):
        m = re.fullmatch(r"D:?(\d+):(\d+)", part)
        if m:
            out.append(f"D{int(m.group(1))}:{int(m.group(2))}")
    return out


def load(path: Optional[str] = None) -> tuple[list[dict], dict]:
    """Conversations with their turns and QA items, plus loading statistics."""
    path = path or fetch(URL, os.path.join(data_root(), "locomo", "locomo10.json"), SHA256)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    convs, stats = [], defaultdict(int)
    for sample in raw:
        c = sample["conversation"]
        sessions = sorted(int(k.split("_")[1]) for k, v in c.items()
                          if re.fullmatch(r"session_\d+", k) and isinstance(v, list))
        turns = []
        for s in sessions:
            ts, date = _parse_date(c.get(f"session_{s}_date_time", ""))
            stats["dates_unparsed"] += ts is None
            for t in c[f"session_{s}"]:
                text = str(t.get("text", ""))
                if t.get("blip_caption"):
                    text += f" [shares a photo: {t['blip_caption']}]"
                turns.append({"dia_id": t["dia_id"], "session": s, "speaker": t["speaker"], "date": date, "ts": ts,
                              "text": f"[{date}] {t['speaker']}: {text}"})
        idx = {t["dia_id"]: i for i, t in enumerate(turns)}
        qa = []
        for q in sample["qa"]:
            stats["qa_total"] += 1
            ev, bad = [], 0
            for e in q.get("evidence") or []:
                for d in _norm_dia(e):
                    if d in idx:
                        if idx[d] not in ev:
                            ev.append(idx[d])
                    else:
                        bad += 1
                if not _norm_dia(e):
                    bad += 1
            stats["evidence_ids_dropped"] += bad
            if not ev:
                stats["qa_no_evidence"] += 1
                stats[f"qa_no_evidence_cat{q['category']}"] += 1
                continue
            qa.append({"question": q["question"], "category": int(q["category"]), "evidence": ev})
        convs.append({"id": sample["sample_id"], "turns": turns, "qa": qa,
                      "speakers": [c.get("speaker_a"), c.get("speaker_b")], "sessions": len(sessions)})
    stats["conversations"] = len(convs)
    stats["turns"] = sum(len(c["turns"]) for c in convs)
    stats["qa_scored"] = sum(len(c["qa"]) for c in convs)
    return convs, dict(stats)


def plain_line(turn: dict) -> str:
    """How a baseline shows a turn in context: a dialog-id citation and the text."""
    return f"[{turn['dia_id']}] {turn['text']}"


def plain_cost(line: str) -> int:
    return math.ceil((len(line) + 1) / 4)


# -- systems -----------------------------------------------------------------------------

class Engine:
    """One Engram engine holding every conversation, each in scope run:<conv>."""

    def __init__(self, convs: list[dict], speaker_entities: bool = True, legacy: bool = False):
        from polis.engram import Actor, Engram
        self.eng = Engram.open("mem://", shards=16, durability="none")
        if legacy:                       # the fusion as it was before the retrieval changes
            for k, v in LEGACY_INDEX.items():
                if k == "weights":
                    self.eng.index.weights.update(v)
                else:
                    setattr(self.eng.index, k, v)
        self.actor = Actor(agent_id="locomo-loader")
        self.rid: dict[str, tuple[str, int]] = {}
        t0 = time.perf_counter()
        for c in convs:
            scope = self.scope(c)
            for i, t in enumerate(c["turns"]):
                ents = (f"person:{t['speaker']}",) if speaker_entities else ()
                rec = self.eng.remember(self.actor, scope, "episodic", t["text"], entities=ents,
                                        valid_from=t["ts"], source={"dataset": "locomo", "dia_id": t["dia_id"]})
                self.rid[rec.id] = (c["id"], i)
        self.ingest_s = time.perf_counter() - t0
        self.n = len(self.rid)
        self.digests = None

    @staticmethod
    def scope(c: dict) -> str:
        return "run:" + re.sub(r"[^A-Za-z0-9_.-]", "-", c["id"])

    def _ids(self, recs) -> list[int]:
        return [self.rid[r.id][1] for r in recs if r.id in self.rid]

    def search(self, c: dict, q: str, k: int) -> list[int]:
        from polis.engram import Query
        hits = self.eng.search(self.actor, Query(text=q, scopes=[self.scope(c)], kinds=["episodic"], k=k))
        return self._ids(h.record for h in hits)

    def lexical(self, c: dict, q: str, k: int) -> list[int]:
        from polis.engram import Query
        res = self.eng.index.lexical_search(Query(text=q, scopes=[self.scope(c)], kinds=["episodic"], k=k), n=k)
        return self._ids(r for r, _ in res)

    def vector(self, c: dict, q: str, k: int) -> list[int]:
        from polis.engram import Query
        res = self.eng.index.vector_search(Query(text=q, scopes=[self.scope(c)], kinds=["episodic"], k=k), n=k)
        return self._ids(r for r, _ in res)

    def consolidate(self, convs: list[dict], digest_tokens: int = 400) -> dict:
        from polis.engram.consolidate import Consolidator
        self.digests = Consolidator(self.eng, digest_tokens=digest_tokens, max_records=100_000)
        t0 = time.perf_counter()
        for c in convs:
            self.digests.consolidate(self.scope(c), self.actor)
        return {"digest_tokens": digest_tokens, "seconds": round(time.perf_counter() - t0, 3)}

    def recall(self, c: dict, q: str, budget: int, digests: bool = False) -> tuple[list[int], int, int]:
        """Turns inside the packed context (hits, plus turns cited by a packed digest line), tokens used,
        and how many of those turns came only through the digest."""
        from polis.engram import ScopeChain, recall
        from polis.engram.consolidate import _short
        lookup = self.digests.digest if digests and self.digests is not None else None
        p = recall(self.eng, ScopeChain((self.scope(c),)), q, budget_tokens=budget, kinds=["episodic"],
                   k=max(40, budget // 10), digest_lookup=lookup, actor=self.actor)
        ids = self._ids(h.record for h in p.hits)
        via_digest = 0
        for d in p.digests:
            cont = d.content if isinstance(d.content, dict) else {}
            for rid in cont.get("cites") or ():
                if rid in self.rid and f"[{_short(rid)}]" in p.context:
                    i = self.rid[rid][1]
                    if i not in ids:
                        ids.append(i)
                        via_digest += 1
        return ids, p.tokens, via_digest


class BM25:
    """rank_bm25's BM25Okapi over one conversation's turns (k1 = 1.5, b = 0.75), same tokenizer."""

    def __init__(self, c: dict):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([tokenize(t["text"]) or ["_"] for t in c["turns"]])

    def rank(self, q: str) -> list[int]:
        scores = self.bm.get_scores(tokenize(q))
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


# -- metrics -----------------------------------------------------------------------------

def rank_metrics(ranking: list[int], evidence: list[int], turns: list[dict]) -> dict:
    ev = set(evidence)
    out = {}
    for k in KS:
        out[f"r@{k}"] = len(ev.intersection(ranking[:k])) / len(ev)
    first = next((i for i, x in enumerate(ranking[:DEPTH]) if x in ev), None)
    out["mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(ranking[:10]) if x in ev)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(ev))))
    out["ndcg@10"] = dcg / idcg
    # session level: sessions in order of their first appearance in the turn ranking
    sess, seen = [], set()
    for x in ranking:
        s = turns[x]["session"]
        if s not in seen:
            seen.add(s)
            sess.append(s)
    evs = {turns[x]["session"] for x in ev}
    for k in KS:
        out[f"s_r@{k}"] = len(evs.intersection(sess[:k])) / len(evs)
    first = next((i for i, s in enumerate(sess[:DEPTH]) if s in evs), None)
    out["s_mrr"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1.0 / math.log2(i + 2) for i, s in enumerate(sess[:10]) if s in evs)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(evs))))
    out["s_ndcg@10"] = dcg / idcg
    return out


def pack_plain(ranking: list[int], turns: list[dict], budget: int) -> tuple[list[int], int]:
    """Greedy fill in rank order under the budget (skip what does not fit, keep going)."""
    used, ids = 0, []
    for x in ranking:
        cost = plain_cost(plain_line(turns[x]))
        if used + cost > budget:
            if budget - used < 8:
                break
            continue
        used += cost
        ids.append(x)
    return ids, used


SYSTEMS = ("engram", "engram_digests", "engram_prev", "engram_no_entities", "bm25", "engram_lexical", "engram_vector",
           "engram_rank_plain_pack", "recency", "random")
RANKED = ("engram", "engram_prev", "engram_no_entities", "bm25", "engram_lexical", "engram_vector", "recency", "random")
LABELS = {"engram": "Engram", "engram_digests": "Engram + digests", "engram_prev": "Engram, previous fusion (0.4.0)",
          "engram_no_entities":
          "Engram, no speaker entities", "bm25": "BM25", "engram_lexical":
          "Engram lexical only", "engram_vector": "Engram vector only", "engram_rank_plain_pack":
          "Engram ranking, plain packing", "recency": "Recency", "random": "Random"}


def run(quick: bool = False, out_name: str = "locomo.json") -> dict:
    convs, stats = load()
    if quick:
        convs = convs[:2]
    log(f"locomo: {len(convs)} conversations, {sum(len(c['qa']) for c in convs)} scored questions")
    eng = Engine(convs)
    log(f"locomo: engram ingest {eng.n} turns in {eng.ingest_s:.1f}s")
    eng_ne = Engine(convs, speaker_entities=False)       # ablation: no speaker entities
    eng_prev = Engine(convs, legacy=True)                # before/after: the previous fusion settings
    per_q: list[dict] = []
    lat: dict[str, list[float]] = defaultdict(list)
    budget_fill: dict[str, list[int]] = defaultdict(list)

    # ---- ranking and budget for every system except the digest variant
    for c in convs:
        turns, n = c["turns"], len(c["turns"])
        bm = BM25(c)
        for qi, q in enumerate(c["qa"]):
            text, ev = q["question"], q["evidence"]
            row = {"conv": c["id"], "q": qi, "category": q["category"], "n_evidence": len(ev), "rank": {},
                   "budget": {}}
            rankings: dict[str, list[int]] = {}
            t = time.perf_counter()
            rankings["engram"] = eng.search(c, text, DEPTH)
            lat["engram_search_k100"].append(time.perf_counter() - t)
            t = time.perf_counter()
            rankings["bm25"] = bm.rank(text)
            lat["bm25_rank"].append(time.perf_counter() - t)
            rankings["engram_no_entities"] = eng_ne.search(c, text, DEPTH)
            rankings["engram_prev"] = eng_prev.search(c, text, DEPTH)
            rankings["engram_lexical"] = eng.lexical(c, text, 400)
            rankings["engram_vector"] = eng.vector(c, text, 400)
            rankings["recency"] = list(range(n - 1, -1, -1))
            for name in ("engram", "engram_prev", "engram_no_entities", "bm25", "engram_lexical", "engram_vector",
                         "recency"):
                row["rank"][name] = rank_metrics(rankings[name], ev, turns)
            rnd = []
            for s in RANDOM_SEEDS:
                perm = list(range(n))
                random.Random(f"{c['id']}/{qi}/{s}").shuffle(perm)
                rnd.append(perm)
            ms = [rank_metrics(p, ev, turns) for p in rnd]
            row["rank"]["random"] = {k: mean(m[k] for m in ms) for k in ms[0]}
            deep = eng.search(c, text, 400)
            evs = set(ev)
            for b in BUDGETS:
                bb = row["budget"].setdefault(str(b), {})
                t = time.perf_counter()
                ids, used, _ = eng.recall(c, text, b)
                lat[f"engram_recall_{b}"].append(time.perf_counter() - t)
                bb["engram"] = len(evs.intersection(ids))
                budget_fill["engram", b].append(used)
                ids, used, _ = eng_ne.recall(c, text, b)
                bb["engram_no_entities"] = len(evs.intersection(ids))
                budget_fill["engram_no_entities", b].append(used)
                ids, used, _ = eng_prev.recall(c, text, b)
                bb["engram_prev"] = len(evs.intersection(ids))
                budget_fill["engram_prev", b].append(used)
                for name, rk in (("bm25", rankings["bm25"]), ("engram_lexical", rankings["engram_lexical"]),
                                 ("engram_vector", rankings["engram_vector"]), ("recency", rankings["recency"]),
                                 ("engram_rank_plain_pack", deep)):
                    ids, used = pack_plain(rk, turns, b)
                    bb[name] = len(evs.intersection(ids))
                    budget_fill[name, b].append(used)
                vals = [len(evs.intersection(pack_plain(p, turns, b)[0])) for p in rnd]
                bb["random"] = mean(vals)
                bb["random_all"] = mean(1.0 if v >= len(evs) else 0.0 for v in vals)
            per_q.append(row)
        log(f"locomo: {c['id']} done ({len(c['qa'])} questions)")

    # ---- Engram with its consolidation digests on
    cons = eng.consolidate(convs)
    log(f"locomo: consolidated {len(convs)} run digests in {cons['seconds']}s")
    via = defaultdict(int)
    i = 0
    for c in convs:
        for qi, q in enumerate(c["qa"]):
            row = per_q[i]
            i += 1
            evs = set(q["evidence"])
            for b in BUDGETS:
                ids, used, vd = eng.recall(c, q["question"], b, digests=True)
                row["budget"][str(b)]["engram_digests"] = len(evs.intersection(ids))
                budget_fill["engram_digests", b].append(used)
                via[b] += vd

    report = summarise(per_q)
    report.update({
        "dataset": {"name": "LoCoMo (locomo10.json)", "url": URL, "sha256": SHA256, "license": "CC BY-NC 4.0",
                    "citation": "Maharana, Lee, Tulyakov, Bansal, Barbieri, Fang. Evaluating Very Long-Term "
                                "Conversational Memory of LLM Agents. ACL 2024.", **stats,
                    "conversations_used": len(convs), "turns_used": sum(len(c["turns"]) for c in convs),
                    "conversation_tokens_avg": round(mean(sum(plain_cost(plain_line(t)) for t in c["turns"])
                                                          for c in convs))},
        "category_map": {str(k): v for k, v in CATEGORIES.items()},
        "systems": {s: LABELS[s] for s in SYSTEMS},
        "settings": {"ks": KS, "budgets": BUDGETS, "depth": DEPTH, "random_seeds": RANDOM_SEEDS,
                     "tune_conversations": list(TUNE_CONVS), "legacy_index": LEGACY_INDEX,
                     "engram": {"store": "mem://, 16 shards, durability none", "embedder": "HashingEmbedder(384)",
                                "scope": "run:<conversation>", "kind": "episodic", "entities": "person:<speaker>",
                                "valid_from": "session date", "recall_k": "max(40, budget/10)",
                                "digest_tokens": cons["digest_tokens"]},
                     "bm25": "rank_bm25 BM25Okapi(k1=1.5, b=0.75, epsilon=0.25), one index per conversation",
                     "packing": "baselines: greedy in rank order, line '[D<s>:<t>] [date] speaker: text', "
                                "cost ceil((len+1)/4); Engram: polis.engram.recall (MMR, near-duplicate drop, "
                                "citation per line, its own token accounting)"},
        "ingest_seconds": round(eng.ingest_s, 2), "ingest_records_per_s": round(eng.n / eng.ingest_s, 1), "consolidate_seconds": cons["seconds"],
        "turns_via_digest": dict(via),
        "latency_ms": {k: {"p50": round(percentile(v, 50) * 1000, 2), "p95": round(percentile(v, 95) * 1000, 2),
                           "n": len(v)} for k, v in lat.items()},
        "budget_tokens_used_avg": {f"{s}@{b}": round(mean(v), 1) for (s, b), v in budget_fill.items()},
        "quick": quick, **stamp(),
    })
    write_json(out_name, report)
    write_json(out_name.replace(".json", "_per_question.json"), _rounded(per_q), compact=True)
    return report


def _rounded(x: Any) -> Any:
    """Per-question metrics rounded to 4 decimals for the raw file (summaries use the exact values)."""
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v) for v in x]
    return x


def summarise(per_q: list[dict]) -> dict:
    """Macro averages over questions for ranking metrics; micro (pooled evidence turns) for budgets."""
    def agg(rows: list[dict]) -> dict:
        out: dict[str, Any] = {"n_questions": len(rows), "n_evidence": sum(r["n_evidence"] for r in rows),
                               "rank": {}, "budget": {}, "budget_all": {}}
        if not rows:
            return out
        for s in RANKED:
            keys = rows[0]["rank"][s].keys()
            out["rank"][s] = {k: round(mean(r["rank"][s][k] for r in rows), 4) for k in keys}
        for b in BUDGETS:
            ev = sum(r["n_evidence"] for r in rows)
            out["budget"][str(b)] = {s: round(sum(r["budget"][str(b)].get(s, 0) for r in rows) / ev, 4)
                                     for s in SYSTEMS if s in rows[0]["budget"][str(b)]}
            out["budget_all"][str(b)] = {s: round(mean(r["budget"][str(b)]["random_all"] if s == "random" else
                                                       1.0 if r["budget"][str(b)].get(s, 0) >= r["n_evidence"]
                                                       else 0.0 for r in rows), 4)
                                         for s in SYSTEMS if s in rows[0]["budget"][str(b)]}
        return out

    res = {"overall_answerable": agg([r for r in per_q if r["category"] in ANSWERABLE]),
           "by_category": {CATEGORIES[k]: agg([r for r in per_q if r["category"] == k]) for k in CATEGORIES}}
    held = [r for r in per_q if r["conv"] not in TUNE_CONVS]
    tune = [r for r in per_q if r["conv"] in TUNE_CONVS]
    res["splits"] = {
        "tune_conversations": list(TUNE_CONVS),
        "heldout_answerable": agg([r for r in held if r["category"] in ANSWERABLE]),
        "heldout_adversarial": agg([r for r in held if r["category"] == 5]),
        "tune_answerable": agg([r for r in tune if r["category"] in ANSWERABLE]),
        "tune_adversarial": agg([r for r in tune if r["category"] == 5]),
    }
    return res


if __name__ == "__main__":
    import sys
    q = "--quick" in sys.argv
    r = run(quick=q, out_name="locomo_quick.json" if q else "locomo.json")
    print(json.dumps(r["overall_answerable"], indent=1))
