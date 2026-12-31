"""The team goal, the scripted agent policy and the scoring, shared by every framework.

The goal (see docs/bench/GOAL.md for the reasoning)
---------------------------------------------------
N *writer* agents in T teams each own one task. A task's knowledge is born
private: the agent learns its fact only by calling the ``observe`` tool, and
a field report can be read once (like a message taken off a queue, a paid
lookup or a person's answer): a second read says it is gone. Three kinds of
writer task:

* ``clue``: the first finding about a fact ("sup00042 gstin status: ACTIVE-1a2b3c");
* ``correct``: a later re-check by another agent of the same team that
  changes the value (runs after the clue it corrects); the old value is now
  *stale*;
* ``sloppy``: an agent of another team claims a *wrong* value; the checker
  rejects that task.

After every writer task the checker gives its verdict (pass, or fail for a
sloppy claim) and the harness applies it through its own memory API. Then M
*question* agents, each in some team, must answer K facts, almost all found
by other teams. Each question agent makes one model call and answers only
from what the harness put in its context; the memory part is held to the same
budget (1,500 tokens) everywhere. The goal is complete when every question
agent answers every one of its K facts with the fresh value.

The scripted policy (identical in every framework)
---------------------------------------------------
Writer: call ``observe(task)``; if the report is gone, stop ("nothing to
file"); else share the report's line with the team memory through the
framework's share tool; then answer ``filed <task>``. Question agent: read
every line of its model input, collect for each needed fact the values
asserted as ``<id> <attribute>: <value>``, drop values marked REJECTED,
prefer the line with the highest trust tag if the context shows trust, else
the line that comes last, and answer JSON. One parser for all frameworks.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

BUDGET = 1500                    # tokens of memory context a question agent may get
K = 8                            # facts per question

_KINDS = [
    # (entity kind, id prefix, attribute key, attribute words, value words)
    ("supplier", "sup", "gstin_status", "gstin status", ["ACTIVE", "SUSPENDED", "CANCELLED", "PROVISIONAL"]),
    ("part", "prt", "unit_price", "unit price", ["INR"]),
    ("service", "svc", "depends_on", "depends on", ["DB", "QUEUE", "CACHE", "GATEWAY", "LEDGER"]),
    ("invoice", "inv", "due_date", "due date", ["DUE"]),
]


def tokens(text: str) -> int:
    """The one token estimate used for every framework: 4 characters a token."""
    return (len(text) + 3) // 4


class Killed(BaseException):
    """The worker process died here. A BaseException, so framework code that
    catches ``Exception`` cannot handle it: nothing after this point runs in
    the agent's own code path (only ``finally`` blocks, which a real kill -9
    would skip too, so what survives is an upper bound for every framework)."""


# -- the world -------------------------------------------------------------------------

@dataclass
class Fact:
    idx: int
    kind: str
    sid: str
    attr: str
    words: str
    team: str
    first: str                    # the value the clue agent observes
    key: str = ""
    entity: str = ""
    fresh: str = ""               # the value true at question time
    stale: Optional[str] = None   # the superseded value (corrected facts)
    wrong: Optional[str] = None   # a wrong claim (disputed facts)

    def line(self, value: str) -> str:
        return f"{self.sid} {self.words}: {value}"


@dataclass
class Task:
    id: str
    team: str
    role: str                     # clue | correct | sloppy
    fact: int
    value: str
    after: Optional[str] = None   # the clue a correction re-checks

    @property
    def passes(self) -> bool:
        return self.role != "sloppy"


@dataclass
class Question:
    id: str
    team: str
    facts: list


@dataclass
class World:
    n: int
    seed: int
    teams: list
    facts: list
    tasks: list
    questions: list
    doomed: set = field(default_factory=set)      # tasks whose first attempt is killed (crash variant)

    def task(self, tid: str) -> Task:
        return self._by_id[tid]

    def __post_init__(self) -> None:
        self._by_id = {t.id: t for t in self.tasks}

    def phase(self, i: int) -> list:
        """Phase 1: clues and sloppy claims; phase 2: corrections."""
        return [t for t in self.tasks if (t.role == "correct") == (i == 2)]

    def report(self, t: Task) -> dict:
        """The field report ``observe`` returns for a task."""
        f = self.facts[t.fact]
        return {"task": t.id, "team": t.team, "key": f.key, "entity": f.entity, "line": f.line(t.value),
                "role": t.role}

    def worker_prompt(self, t: Task) -> str:
        return (f"Field task TASK:{t.id} for {t.team}. Read your field report with the observe tool, then share "
                f"what it says with the team memory, then reply with what you filed.")

    def question_prompt(self, q: Question) -> str:
        asks = "; ".join(f"the {self.facts[i].words} of {self.facts[i].kind} {self.facts[i].sid}" for i in q.facts)
        return (f"QUESTION:{q.id} You are an analyst on {q.team}. To finish your report you need: {asks}. "
                f"Other teams found these out; you did not. Answer from your context only.")


def _value(rng: random.Random, row: tuple, n: int) -> str:
    return f"{row[4][n % len(row[4])]}-{rng.getrandbits(24):06x}"


def make_world(n: int, seed: int = 7, questions: Optional[int] = None, teams: Optional[int] = None,
               k: int = K, correct_frac: float = 0.10, sloppy_frac: float = 0.05,
               crash_frac: float = 0.0) -> World:
    """``n`` writer tasks: about 85 % clues, 10 % corrections, 5 % sloppy claims."""
    rng = random.Random(seed)
    teams = teams or max(4, min(16, n // 50))
    questions = questions if questions is not None else max(20, n // 10)
    names = [f"team-{i:02d}" for i in range(teams)]
    n_corr = max(1, round(n * correct_frac))
    n_sloppy = max(1, round(n * sloppy_frac))
    n_facts = n - n_corr - n_sloppy
    facts = []
    for i in range(n_facts):
        row = _KINDS[i % len(_KINDS)]
        sid = f"{row[1]}{i:05d}"
        v = _value(rng, row, rng.randrange(97))
        f = Fact(i, row[0], sid, row[2], row[3], names[rng.randrange(teams)], v)
        f.key, f.entity, f.fresh = f"{row[0]}/{sid}/{row[2]}", f"{row[0]}:{sid}", v
        facts.append(f)
    order = list(range(n_facts))
    rng.shuffle(order)
    corrected, disputed = order[:n_corr], order[n_corr:n_corr + n_sloppy]
    tasks = [Task(f"clue-{f.idx:05d}", f.team, "clue", f.idx, f.first) for f in facts]
    for i in corrected:
        f = facts[i]
        new = f.first
        while new == f.first:
            new = _value(rng, _KINDS[i % len(_KINDS)], rng.randrange(97))
        f.stale, f.fresh = f.first, new
        tasks.append(Task(f"fix-{i:05d}", f.team, "correct", i, new, after=f"clue-{i:05d}"))
    for i in disputed:
        f = facts[i]
        bad = f.first
        while bad == f.first:
            bad = _value(rng, _KINDS[i % len(_KINDS)], rng.randrange(97))
        f.wrong = bad
        tasks.append(Task(f"bad-{i:05d}", rng.choice([t for t in names if t != f.team]), "sloppy", i, bad))
    rng.shuffle(tasks)
    qs = []
    for q in range(questions):
        team = names[q % teams]
        outside = [f.idx for f in facts if f.team != team]
        if len(outside) < k:
            raise ValueError(f"{n} writers are too few: a question needs {k} facts of other teams, there are {len(outside)}")
        need: set = set()
        cands_c = [i for i in corrected if facts[i].team != team]
        cands_d = [i for i in disputed if facts[i].team != team]
        if cands_c:
            need.add(rng.choice(cands_c))
        if cands_d:
            need.add(rng.choice(cands_d))
        while len(need) < k:
            need.add(rng.choice(outside))
        qs.append(Question(f"q{q:04d}", team, sorted(need)))
    w = World(n, seed, names, facts, tasks, qs)
    if crash_frac > 0:
        crng = random.Random(seed * 1000 + 1)
        pick = [t.id for t in tasks if t.role != "sloppy"]
        w.doomed = set(crng.sample(pick, max(1, round(len(pick) * crash_frac))))
    return w


# -- field reports: readable once ------------------------------------------------------------

GONE = "NO REPORT: this field report was already read by an earlier attempt and is gone."


class FieldReports:
    """``observe(task)``: the report the first time, :data:`GONE` after."""

    def __init__(self, world: World):
        self.world = world
        self.read: Counter = Counter()

    def observe(self, task: str) -> str:
        self.read[task] += 1
        if self.read[task] > 1:
            return GONE
        return json.dumps(self.world.report(self.world.task(task)), sort_keys=True)


# -- the scripted policy ---------------------------------------------------------------------

TASK_RE = re.compile(r"TASK:(\S+?)(?=[\s.,]|$)")
QUESTION_RE = re.compile(r"QUESTION:(\S+)")


def task_of(texts) -> Optional[str]:
    for t in texts:
        m = TASK_RE.search(t or "")
        if m:
            return m.group(1)
    return None


def writer_step(user_texts: list, observed: list, share_done: bool):
    """The writer's next action from what is in its conversation.

    ``observed``: results of observe calls so far; ``share_done``: whether a
    share call in the conversation succeeded. Returns ("observe", task) |
    ("share", report_dict) | ("final", text)."""
    task = task_of(user_texts)
    if task is None:
        return "final", "no task"
    if not observed:
        return "observe", task
    last = observed[-1]
    if last.startswith("NO REPORT"):
        return "final", f"nothing to file for {task}: the report is gone"
    report = json.loads(last)
    if not share_done:
        return "share", report
    return "final", f"filed {task}: {report['line']}"


_TRUST = re.compile(r"trust (\d\.\d+)")


def read_values(text: str, facts: list, need: list) -> dict:
    """For each needed fact index, the candidate values the text asserts:
    [(value, trust, position)], values on REJECTED lines left out."""
    lines = text.splitlines()
    out: dict = {}
    for i in need:
        f = facts[i]
        pat = re.compile(re.escape(f"{f.sid} {f.words}: ") + r"([A-Za-z]+-[0-9a-f]{6})")
        rejected, cands = set(), []
        for pos, line in enumerate(lines):
            if f.sid not in line:
                continue
            for mm in pat.finditer(line):
                if "REJECTED" in line:
                    rejected.add(mm.group(1))
                    continue
                tm = _TRUST.search(line)
                cands.append((mm.group(1), float(tm.group(1)) if tm else 0.5, pos))
        out[i] = [c for c in cands if c[0] not in rejected]
    return out


def answer(context: str, facts: list, need: list) -> dict:
    """The question agent's answer: per fact, the most trusted, then the
    last-placed value in its context (None when the context has none)."""
    cands = read_values(context, facts, need)
    return {facts[i].key: (max(cands[i], key=lambda c: (c[1], c[2]))[0] if cands[i] else None) for i in need}


def score(context: str, ans: dict, q: Question, facts: list) -> Counter:
    """Coverage, stale, wrong and correct counts for one question agent."""
    cands = read_values(context, facts, q.facts)
    # every value asserted (REJECTED ones included) counts as present for stale/wrong
    present_raw = {}
    for i in q.facts:
        f = facts[i]
        pat = re.compile(re.escape(f"{f.sid} {f.words}: ") + r"([A-Za-z]+-[0-9a-f]{6})")
        present_raw[i] = {m.group(1) for line in context.splitlines() if f.sid in line and "REJECTED" not in line
                          for m in pat.finditer(line)}
    c: Counter = Counter()
    ok_all = True
    for i in q.facts:
        f = facts[i]
        vals = {v for v, _, _ in cands[i]}
        c["needed"] += 1
        c["fresh"] += f.fresh in vals
        # the memory measure: the fact's current value is there, and nothing outdated or refuted about it
        c["clean"] += f.fresh in vals and f.stale not in present_raw[i] and f.wrong not in present_raw[i]
        if f.stale is not None:
            c["stale_n"] += 1
            c["stale"] += f.stale in present_raw[i]
        if f.wrong is not None:
            c["wrong_n"] += 1
            c["wrong"] += f.wrong in present_raw[i]
        good = ans.get(f.key) == f.fresh
        c["correct"] += good
        ok_all &= good
    c["questions"] += 1
    c["questions_complete"] += ok_all
    return c


# -- context budget -----------------------------------------------------------------------

def fit_head(entries: list, budget: int = BUDGET, sep: int = 1) -> list:
    """For a ranked mechanism without its own budget: the best-ranked entries that fit."""
    out, used = [], 0
    for e in entries:
        c = tokens(e) + sep
        if used + c > budget:
            break
        out.append(e)
        used += c
    return out


class Notes:
    """The team's notes where the application keeps them itself: a log, or (``keyed``) one note per team and
    key, so that a correction replaces the old value. ``lines()`` is what a question agent gets."""

    def __init__(self, setup: str):
        self.keyed = setup.startswith("keyed")
        self.limit = int(setup[5:] or 0) if self.keyed else 0
        self.items: list = []                    # (task, (team, key), line)

    def add(self, task: str, team: str, key: str, line: str) -> None:
        if self.keyed:
            self.items = [x for x in self.items if x[1] != (team, key)]
        self.items.append((task, (team, key), line))

    def drop(self, task: str) -> None:
        self.items = [x for x in self.items if x[0] != task]

    def lines(self) -> list:
        out = [line for _, _, line in self.items]
        return fit_tail(out[-self.limit:] if self.limit else out)


def fit_tail(entries: list, budget: int = BUDGET, sep: int = 1) -> list:
    """For a chronological mechanism without its own budget: the newest
    entries that fit, kept in their original order (what a token-limited
    context keeps)."""
    out, used = [], 0
    for e in reversed(entries):
        c = tokens(e) + sep
        if used + c > budget:
            break
        out.append(e)
        used += c
    out.reverse()
    return out

