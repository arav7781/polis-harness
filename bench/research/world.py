"""Research projects over a fixed set of documents, from two public multi-hop question sets.

* ``hotpot``: HotpotQA (Yang et al., EMNLP 2018, CC BY-SA 4.0), distractor dev set: 7,405 questions that need two
  Wikipedia paragraphs each.
* ``musique``: MuSiQue-Ans (Trivedi et al., TACL 2022, CC BY 4.0), dev set: 2,417 questions of two to four steps.

The document collection is every paragraph of the whole dev set, however few questions are asked. Data is
downloaded to ``$POLIS_BENCHDATA`` and checked, never redistributed. Answers are scored as the two projects do
(``hotpot_evaluate_v1.py``; ``metrics/answer.py``, which agree on normalisation): exact match and token F1.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import string
from collections import Counter
from dataclasses import dataclass, field

from bench.memory.common import data_root, fetch

FILES = {
    "hotpot": ("https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/"
               "validation-00000-of-00001.parquet", "hotpot/dev.parquet",
               "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
    "musique": ("https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl",
                "musique/dev.jsonl", "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b")}
#: questions looked at while this benchmark was built: ``pick(items, DEV, DEV_N)``. Never in another sample.
DEV, DEV_N = "dev", 24
TOP = 4                    # paragraphs per search
PASSAGE_CHARS = 700        # of each paragraph


# -- scoring, as the two official scripts ----------------------------------------------------

def normalize(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if p != g and (p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer")):
        return 0.0
    pt, gt = p.split(), g.split()
    same = sum((Counter(pt) & Counter(gt)).values())
    return 2 * same / (len(pt) + len(gt)) if same else 0.0


def score(pred: str, golds: list[str]) -> tuple[float, float]:
    return max(float(normalize(pred) == normalize(g)) for g in golds), max(f1(pred, g) for g in golds)


# -- questions and documents -------------------------------------------------------------------

@dataclass
class Item:
    id: str
    question: str
    golds: list
    support: list              # document numbers of the paragraphs that hold the answer's steps
    kind: str


def load(name: str) -> tuple[list[Item], list[tuple[str, str]]]:
    url, rel, sha = FILES[name]
    path = fetch(url, os.path.join(data_root(), rel), sha)
    if name == "hotpot":
        import pyarrow.parquet as pq
        rows = [{"id": r["id"], "q": r["question"], "golds": [r["answer"]], "kind": r["type"],
                 "docs": [(t, "".join(s).strip()) for t, s in zip(r["context"]["title"], r["context"]["sentences"])],
                 "gold": set(r["supporting_facts"]["title"])} for r in pq.read_table(path).to_pylist()]
        for r in rows:
            r["support"] = [i for i, d in enumerate(r["docs"]) if d[0] in r["gold"]]
    else:
        with open(path, encoding="utf-8") as f:
            raw = [json.loads(line) for line in f]
        rows = [{"id": r["id"], "q": r["question"], "golds": [r["answer"], *r["answer_aliases"]],
                 "kind": r["id"].split("_")[0][:4], "docs": [(p["title"], p["paragraph_text"].strip()) for p in r["paragraphs"]],
                 "support": [i for i, p in enumerate(r["paragraphs"]) if p["is_supporting"]]} for r in raw]
    number: dict = {}
    items = []
    for r in rows:
        ids = [number.setdefault(d, len(number)) for d in r["docs"]]
        items.append(Item(r["id"], r["q"], r["golds"], [ids[i] for i in r["support"]], r["kind"]))
    return items, list(number)


def pick(items: list[Item], seed, n: int) -> list[Item]:
    """``n`` questions, drawn with ``seed``; the development questions are taken out first."""
    dev = random.Random(DEV).sample(items, DEV_N)
    if seed == DEV:
        return dev[:n]
    seen = {i.id for i in dev}
    return random.Random(f"research/{seed}").sample([i for i in items if i.id not in seen], n)


class Library:
    """The one search tool: BM25 over title and text, the same for every harness."""

    def __init__(self, docs: list[tuple[str, str]]):
        from rank_bm25 import BM25Okapi
        self.docs = docs
        self.index = BM25Okapi([self.words(f"{t} {b}") for t, b in docs])
        self.cache: dict = {}

    @staticmethod
    def words(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def search(self, query: str) -> list[int]:
        q = " ".join(self.words(query))
        if q not in self.cache:
            import numpy as np
            s = self.index.get_scores(q.split())
            best = np.argsort(-s, kind="stable")[:TOP]
            self.cache[q] = [int(i) for i in best if s[i] > 0]
        return self.cache[q]

    def show(self, ids: list[int]) -> str:
        return "\n".join(f"[{i + 1}] {self.docs[d][0]}: {self.docs[d][1][:PASSAGE_CHARS]}" for i, d in enumerate(ids)) \
            or "nothing found"


# -- the world the goal benchmark's adapters see ---------------------------------------------------

TEAM = "department"          # everybody works in one team with one memory: no harness may filter by project


@dataclass
class Task:                  # one researcher's job
    id: str
    project: int
    ask: str                 # what to look up
    team: str = TEAM
    passes: bool = True


@dataclass
class Ask:                   # one lead's turn: a plan or the final answer
    id: str
    project: int
    kind: str                # plan1 | plan2 | answer
    team: str = TEAM
    facts: list = field(default_factory=list)


def opaque(*parts) -> str:
    """An id that says nothing: no harness may link a finding to a project by its number."""
    return hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:10]


class World:
    def __init__(self, items: list[Item], library: Library):
        self.items, self.library = items, library
        self.tasks: dict = {}
        self.asks: dict = {}
        self.shared: dict = {}                      # task -> the finding it shared
        self.questions: list = []
        self.found: dict = {}                       # project -> documents its researchers have read
        self.hits: dict = {}                        # task -> documents of its latest search
        self.doomed: set = set()

    def task(self, tid: str) -> Task:
        return self.tasks[tid]

    def worker_prompt(self, t: Task) -> str:
        return (f"Research task TASK:{t.id} . Look this up in the library: {t.ask}\n"
                f"It is part of the question: {self.items[t.project].question}")

    def question_prompt(self, q: Ask) -> str:
        """Only the question: what each harness searches its memory with. What to do with it comes last
        (``policy.ASK``), after everything the harness put in the context."""
        return f"QUESTION:{q.id} {self.items[q.project].question}"

    # the harness's "observe" tool carries "<task id>|<query>"
    def observe(self, arg: str) -> str:
        tid, _, query = str(arg).partition("|")
        ids = self.library.search(query)
        t = self.tasks[tid]
        self.hits[tid] = ids
        self.found.setdefault(t.project, set()).update(ids)
        return self.library.show(ids)
