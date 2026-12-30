"""The context-richness experiment: thousands of harness agents, one collective memory.

    python -m polis.engram_swarm --agents 2000 [--questions 100 --k 8 --budget 1500 --seed 7]

Question (docs/ENGRAM.md, "Tests that matter"): when knowledge is spread over
thousands of agents, how much of what one agent needs is inside its context
window, at a fixed budget, fresh, and not wrong?

Set-up, from first principles. Knowledge is born private: each of N *clue
agents* holds one fact (a supplier's GSTIN status, a part's price, a
service's dependency, an invoice's due date) that only its own task text
shows. Agents are split into teams; each team works one orchestrator run on
the Polis board (leases, fences, verifier gate). Two things make memory hard
in the way real organisations are hard:

* **Knowledge changes.** Some facts are corrected later by *another* agent of
  the same team (a task that depends on the original's): the old value is
  stale.
* **Some agents are wrong.** A few agents in *other* teams claim a wrong value
  for a fact; the verifier fails their tasks.

Then Q *question agents*, each in some team, need K facts, almost all held in
other teams. Every agent is a real harness agent (``ctx.agents`` /
``ctx.orchestrator``) driven by a scripted policy that reads its task text and
its system prompt (no model API). For each question agent we measure what is
actually placed in its prompt under the same budget, in these conditions:

* ``engram``: the Engram plugin's automatic context (context pyramid +
  chain and wide recall + interests the agent registered before the facts
  existed + trust and supersession);
* ``flat``: one shared append-only notes list, the newest notes that fit the
  budget (what most multi-agent frameworks do);
* ``flat_search``: the same notes, BM25-ranked against the agent's task
  (plain RAG over a shared log), packed under the budget;
* ``none``: no shared memory;

and three Engram ablations: ``engram_no_push`` (no interests),
``engram_chain`` (only the agent's own chain: digests and chain search) and
``engram_no_trust`` (no trust filter, no dispute collapse).

Metrics per condition: **coverage** (share of needed facts whose fresh value
is in the context), **stale rate** (of needed facts that were corrected, the
share whose old value is in the context), **wrong rate** (of needed facts with
a failed wrong claim, the share whose wrong value is in the context) and
**accuracy** (the question agent's answers). Plus wall time, agents per
second, Engram records per second, peak agents in flight, recall latency
p50/p95 and a compare-and-set check: many agents increment one shared CAS
counter (read, conflict, retry); the final value must equal the number of
acknowledged increments and the key's history must be 1, 2, ..., n.

Everything is seeded; ``run_experiment`` returns the report as a dict.
Caveats: scripted policies stand in for models (the measurement is what a
model *would* see in its prompt), and the embedder is the hashing embedder,
not a semantic one.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

COUNTER_KEY = "stats/clues_filed"
CONDITIONS = ("engram", "engram_no_push", "engram_chain", "engram_no_trust", "flat", "flat_search", "none")
#: Engram ablations: spec.meta overrides read by the plugin (polis.plugins.engram.EngramService.opt)
ENGRAM_VARIANTS = {
    "engram": {},                                                      # everything
    "engram_no_push": {"engram.push": False},                          # no interests: pull only
    "engram_chain": {"engram.push": False, "engram.wide": False},      # pyramid + own chain only
    "engram_no_trust": {"engram.trust": False},                        # no trust filter / dispute collapse
}
#: conditions whose question agents register interests before the facts exist (two turns)
PUSH_CONDITIONS = ("engram", "engram_no_trust")
ANSWER_NOW = "All field reports are in. Answer now."

_KINDS = [
    # (entity kind, id prefix, attribute key, attribute words, value words)
    ("supplier", "sup", "gstin_status", "gstin status", ["ACTIVE", "SUSPENDED", "CANCELLED", "PROVISIONAL"]),
    ("part", "prt", "unit_price", "unit price", ["INR"]),
    ("service", "svc", "depends_on", "depends on", ["DB", "QUEUE", "CACHE", "GATEWAY", "LEDGER"]),
    ("invoice", "inv", "due_date", "due date", ["DUE"]),
]


# -- the synthetic world ----------------------------------------------------------------

@dataclass
class Fact:
    idx: int
    kind: str
    sid: str           # subject id, e.g. sup00042 (a rare token, as real ids are)
    attr: str
    words: str
    value: str         # the value the original holder sees
    team: str
    key: str = ""
    entity: str = ""
    fresh: str = ""    # the value that is true at question time
    stale: Optional[str] = None   # the superseded value, when corrected
    wrong: Optional[str] = None   # a wrong claim made by a sloppy agent of another team

    def text(self, value: str) -> str:
        return f"{self.sid} {self.words}: {value}"


@dataclass
class World:
    facts: list
    writers: list      # task dicts per team: {"team", "id", "role", "fact", "value", "deps"}
    questions: list    # {"id", "team", "facts": [idx...]}
    teams: list
    counter_agents: int


def _value(rng: random.Random, kind_row: tuple, n: int) -> str:
    words = kind_row[4]
    tag = "%06x" % rng.getrandbits(24)
    return f"{words[n % len(words)]}-{tag}"


def make_world(agents: int, questions: int, k: int, teams: int, seed: int, correct_frac: float,
               sloppy_frac: float, counter_agents: int) -> World:
    rng = random.Random(seed)
    team_names = [f"team-{t:02d}" for t in range(teams)]
    n_corr = max(1, int(agents * correct_frac))
    n_sloppy = max(1, int(agents * sloppy_frac))
    n_facts = agents - n_corr - n_sloppy
    if n_facts < k + 2:
        raise ValueError("too few agents for this many facts per question")
    facts: list[Fact] = []
    for i in range(n_facts):
        row = _KINDS[i % len(_KINDS)]
        sid = f"{row[1]}{i:05d}"
        f = Fact(i, row[0], sid, row[2], row[3], _value(rng, row, rng.randrange(97)), team_names[rng.randrange(teams)])
        f.key, f.entity, f.fresh = f"{row[0]}/{sid}/{row[2]}", f"{row[0]}:{sid}", f.value
        facts.append(f)
    order = list(range(n_facts))
    rng.shuffle(order)
    corrected = order[:n_corr]
    disputed = order[n_corr:n_corr + n_sloppy]
    writers: list[dict] = []
    counter_left = int(counter_agents)
    roles = []
    for f in facts:
        roles.append({"team": f.team, "id": f"clue-{f.idx:05d}", "role": "clue", "fact": f.idx, "value": f.value,
                      "deps": []})
    for i in corrected:
        f = facts[i]
        new = _value(rng, _KINDS[i % len(_KINDS)], rng.randrange(97))
        while new == f.value:
            new = _value(rng, _KINDS[i % len(_KINDS)], rng.randrange(97))
        f.stale, f.fresh = f.value, new
        roles.append({"team": f.team, "id": f"fix-{f.idx:05d}", "role": "correct", "fact": i, "value": new,
                      "deps": [f"clue-{f.idx:05d}"]})
    for i in disputed:
        f = facts[i]
        bad = _value(rng, _KINDS[i % len(_KINDS)], rng.randrange(97))
        while bad == f.value:
            bad = _value(rng, _KINDS[i % len(_KINDS)], rng.randrange(97))
        f.wrong = bad
        other = [t for t in team_names if t != f.team]
        roles.append({"team": rng.choice(other), "id": f"bad-{f.idx:05d}", "role": "sloppy", "fact": i,
                      "value": bad, "deps": []})
    rng.shuffle(roles)
    for r in roles:
        r["counter"] = counter_left > 0
        counter_left -= 1
        writers.append(r)
    qs = []
    by_team: dict[str, list[int]] = defaultdict(list)
    for f in facts:
        by_team[f.team].append(f.idx)
    for q in range(questions):
        team = team_names[q % teams]
        outside = [f.idx for f in facts if f.team != team]
        need = set()
        cands_c = [i for i in corrected if facts[i].team != team]
        cands_d = [i for i in disputed if facts[i].team != team]
        if cands_c:
            need.add(rng.choice(cands_c))
        if cands_d:
            need.add(rng.choice(cands_d))
        while len(need) < k:
            need.add(rng.choice(outside))
        qs.append({"id": f"question-{q:04d}", "team": team, "facts": sorted(need)})
    return World(facts, writers, qs, team_names, sum(1 for w in writers if w["counter"]))


def writer_instructions(w: dict, f: Fact) -> str:
    verb = {"clue": "You observed", "correct": "Correction: you re-checked and found",
            "sloppy": "You observed"}[w["role"]]
    line = {"key": f.key, "entity": f.entity, "text": f.text(w["value"]), "role": w["role"],
            "counter": bool(w["counter"])}
    return (f"Field report for {w['team']}. {verb} that {f.text(w['value'])}. Only you know this. Share it with "
            f"the collective memory as a fact (key {f.key}, entity {f.entity})"
            + (", replacing the earlier value" if w["role"] == "correct" else "")
            + (f", then add one to the shared counter {COUNTER_KEY} in the org scope" if w["counter"] else "")
            + ". Then reply with what you filed.\nFACT " + json.dumps(line, sort_keys=True))


def question_text(q: dict, facts: list) -> str:
    asks = "; ".join(f"the {facts[i].words} of {facts[i].kind} {facts[i].sid}" for i in q["facts"])
    need = [{"key": facts[i].key, "entity": facts[i].entity, "sid": facts[i].sid, "words": facts[i].words}
            for i in q["facts"]]
    return (f"You are an analyst on {q['team']}. To finish your report you need: {asks}. Other teams found "
            f"these out; you did not.\nNEED " + json.dumps(need, sort_keys=True))


# -- scripted policies ----------------------------------------------------------------------

_FACT = re.compile(r"^FACT (\{.*\})\s*$", re.M)
_NEED = re.compile(r"^NEED (\[.*\])\s*$", re.M)
_CONFLICT = re.compile(r"current version is (\d+) \(by [^)]*\): (.*?)\. If yours")


def _first_user(req: Any) -> str:
    from polis.plugins.llm_scripted import user_text
    return user_text(req)


def _calls(req: Any) -> list[tuple[Any, Any]]:
    """(call, result message) pairs of the conversation, in order."""
    res = {}
    for m in req.messages:
        if m.role == "tool":
            res[m.tool_call_id] = m
    out = []
    for m in req.messages:
        if m.role == "assistant":
            for c in m.tool_calls:
                out.append((c, res.get(c.id)))
    return out


def _is_conflict(res: Any) -> bool:
    return res is not None and bool((res.meta or {}).get("conflict"))


def make_writer_policy(stats: Counter, seed: int):
    """A clue agent: file the fact (a corrector retries on the conflict with the
    version it is shown), then, if asked, increment the shared CAS counter by
    read-modify-write, retrying on every conflict."""
    async def policy(req: Any) -> Any:
        m = _FACT.search(_first_user(req))
        if not m:
            return "no fact in my task"
        fact = json.loads(m.group(1))
        calls = _calls(req)
        fact_calls = [(c, r) for c, r in calls if c.name == "remember" and c.arguments.get("key") == fact["key"]]
        ctr_calls = [(c, r) for c, r in calls if c.name == "remember" and c.arguments.get("key") == COUNTER_KEY]
        write = {"tool": "remember", "args": {"content": fact["text"], "key": fact["key"],
                                              "entities": [fact["entity"]], "importance": 0.6,
                                              "expected_version": 0}}
        if not fact_calls:
            return write
        last = fact_calls[-1][1]
        if _is_conflict(last) and json.dumps(fact["text"]) not in last.content:
            # (a conflict showing our own value means an earlier attempt of this task filed it)
            cm = _CONFLICT.search(last.content)
            if fact["role"] != "correct" or cm is None or len(fact_calls) >= 6:
                return f"did not file {fact['key']}: someone else holds it ({last.content[:160]})"
            write["args"]["expected_version"] = int(cm.group(1))     # a correction replaces what it saw
            return write
        if fact.get("counter"):
            last = ctr_calls[-1][1] if ctr_calls else None
            if last is None or _is_conflict(last):
                version, value = 0, 0
                if last is not None:
                    cm = _CONFLICT.search(last.content)
                    if cm is not None:
                        version, value = int(cm.group(1)), int(json.loads(cm.group(2)))
                    stats["conflicts"] += 1
                    rng = random.Random(f"{seed}:{fact['key']}:{len(ctr_calls)}")
                    await asyncio.sleep(rng.random() * 0.004)       # a model's think time, jittered
                return {"tool": "remember", "args": {"content": value + 1, "key": COUNTER_KEY, "scope": "org",
                                                     "expected_version": version, "kind": "semantic"}}
        return f"filed {fact['key']}"
    return policy


_TRUST = re.compile(r"trust (\d\.\d\d)\]")


def extract_values(system: str, need: list) -> dict:
    """For each needed key, the candidate values the context asserts: [(value, trust, pos)]."""
    out: dict[str, list] = {}
    lines = system.splitlines()
    for n in need:
        pat = re.compile(re.escape(f"{n['sid']} {n['words']}: ") + r"([A-Za-z]+-[0-9a-f]{6})")
        cands = []
        for pos, line in enumerate(lines):
            if n["key"] not in line and n["sid"] not in line:
                continue
            mm = pat.search(line)
            if not mm:
                continue
            tm = _TRUST.search(line)
            cands.append((mm.group(1), float(tm.group(1)) if tm else 0.5, pos))
        out[n["key"]] = cands
    return out


def make_question_policy(seen: dict, condition: str):
    def policy(req: Any) -> Any:
        text = _first_user(req)
        m = _NEED.search(text)
        need = json.loads(m.group(1)) if m else []
        last = req.messages[-1] if req.messages else None
        is_answer_turn = condition not in PUSH_CONDITIONS or (last is not None and last.role == "user"
                                                             and ANSWER_NOW in last.content)
        if not is_answer_turn:
            if last is not None and last.role == "user":
                # first turn: tell the memory what to push here, before anyone knows it
                return [{"tool": "interest", "args": {"query": f"{n['sid']} {n['words']}", "entities": [n["entity"]],
                                                      "persist": True}} for n in need]
            return "Waiting for the field reports."
        cands = extract_values(req.system, need)
        answer = {}
        for n in need:
            cs = cands.get(n["key"]) or []
            if cs:
                best = max(cs, key=lambda c: (c[1], c[2]))     # most trusted; then the latest line
                answer[n["key"]] = best[0]
            else:
                answer[n["key"]] = None
        seen[req.meta.get("agent_id")] = {"system": req.system, "answer": answer}
        return json.dumps(answer, sort_keys=True)
    return policy


# -- baselines: flat shared notes ----------------------------------------------------------------

class FlatNotes:
    """One shared append-only list of notes: every fact an agent filed, in order."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._index: Optional[tuple] = None

    def add(self, line: str) -> None:
        self.lines.append(line)
        self._index = None

    @staticmethod
    def tokens(line: str) -> int:
        return max(1, (len(line) + 1 + 3) // 4)

    def tail(self, budget: int) -> str:
        out, used = [], 0
        for line in reversed(self.lines):
            c = self.tokens(line)
            if used + c > budget:
                break
            out.append(line)
            used += c
        return "\n".join(reversed(out))

    def search(self, query: str, budget: int) -> str:
        from polis.engram.index import tokenize
        if self._index is None:
            post: dict[str, dict[int, int]] = defaultdict(dict)
            lens = []
            for i, line in enumerate(self.lines):
                toks = tokenize(line)
                lens.append(len(toks))
                for t in toks:
                    post[t][i] = post[t].get(i, 0) + 1
            self._index = (post, lens, (sum(lens) / len(lens)) if lens else 1.0)
        post, lens, avg = self._index
        n = len(self.lines)
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            p = post.get(t)
            if not p:
                continue
            idf = math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for i, f in p.items():
                scores[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * lens[i] / avg))
        out, used = [], 0
        for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], -kv[0])):
            c = self.tokens(self.lines[i])
            if used + c > budget:
                continue
            out.append(self.lines[i])
            used += c
            if used >= budget - 5:
                break
        return "\n".join(out)


# -- measurement -------------------------------------------------------------------------------

def score_context(system: str, answer: dict, q: dict, facts: list) -> dict:
    need = [{"key": facts[i].key, "sid": facts[i].sid, "words": facts[i].words} for i in q["facts"]]
    cands = extract_values(system, need)
    out = Counter()
    for i in q["facts"]:
        f = facts[i]
        vals = {c[0] for c in cands.get(f.key) or ()}
        out["needed"] += 1
        out["fresh"] += f.fresh in vals
        if f.stale is not None:
            out["stale_n"] += 1
            out["stale"] += f.stale in vals
        if f.wrong is not None:
            out["wrong_n"] += 1
            out["wrong"] += f.wrong in vals
        out["correct"] += answer.get(f.key) == f.fresh
    return out


@dataclass
class Meter:
    running: set = field(default_factory=set)
    peak: int = 0
    started: int = 0
    finished: int = 0
    statuses: Counter = field(default_factory=Counter)

    def on_status(self, agent: Any = None, status: Any = None, *_: Any) -> None:
        key = getattr(agent, "id", None)
        if key is None:
            return
        if status == "running":
            self.running.add(key)
            self.started += 1
            self.peak = max(self.peak, len(self.running))
        elif status not in (None, "idle") and key in self.running:
            self.running.discard(key)
            self.finished += 1
            self.statuses[status] += 1


def _rate(a: int, b: int) -> Optional[float]:
    return round(a / b, 4) if b else None


async def run_experiment(agents: int = 2000, questions: Optional[int] = None, k: int = 8,
                         teams: Optional[int] = None, budget: int = 1500, concurrency: int = 256, seed: int = 7,
                         correct_frac: float = 0.05, sloppy_frac: float = 0.02, counter_agents: Optional[int] = None,
                         workspace: Optional[str] = None, conditions: tuple = CONDITIONS, shards: int = 64,
                         latency: float = 0.0, quiet: bool = True, out: Any = None) -> dict:
    """Run the experiment (see the module docstring) and return the report."""
    from polis.kernel.loader import Harness
    from polis.kernel.types import AgentSpec

    out = out or sys.stdout
    questions = questions if questions is not None else max(20, agents // 20)
    teams = teams or max(2, min(16, agents // 250))
    counter_agents = min(100, agents // 20) if counter_agents is None else counter_agents
    world = make_world(agents, questions, k, teams, seed, correct_frac, sloppy_frac, counter_agents)
    facts = world.facts
    ws = workspace or tempfile.mkdtemp(prefix="polis-engram-swarm-")
    engram_cfg = {"url": "mem://", "shards": shards, "budget_tokens": budget, "consolidate_every_s": 0,
                  "agent_caps": ["mem:read:task:*", "mem:read:run:*", "mem:read:team:*", "mem:write:org"]}
    patches = [[{"id": "engram", "config": engram_cfg},
                {"id": "lex", "disable": True}, {"id": "gst", "disable": True},
                {"id": "telemetry", "disable": True},
                # scripted turns are fast but thousands share one event loop and a small thread pool,
                # so heartbeats can queue behind claims: give leases room (a real model turn is slower)
                {"id": "polis_core", "config": {"lease_ttl": 120.0}},
                {"id": "llm", "config": {"latency_seconds": latency}},     # simulated model time per call
                {"id": "orchestrator", "config": {"max_workers": max(1024, concurrency), "poll": 0.05,
                                                  "route": False}}]]
    settings = {"guard": {"max_concurrent_requests": concurrency}}
    h = Harness.from_profile("test", patches=patches, workspace=ws, read_files=False, settings=settings)
    await h.start()
    report: dict = {"agents": agents, "questions": questions, "k": k, "teams": teams, "budget": budget,
                    "concurrency": concurrency, "seed": seed, "latency": latency, "conditions": {}}
    try:
        ctx = h.ctx
        eng = ctx.engram
        meter = Meter()
        ctx.on("agent/status", meter.on_status)
        wstats: Counter = Counter()
        ctx.llm.register("clue-writer", make_writer_policy(wstats, seed))

        def on_tool(inv: Any, res: Any, *_: Any) -> None:
            if inv.call.name == "remember" and inv.call.arguments.get("key") == COUNTER_KEY:
                wstats["increments" if not res.is_error else
                       ("conflict_results" if (res.meta or {}).get("conflict") else "counter_errors")] += 1
        ctx.on("tools/called", on_tool)
        seen: dict[str, dict] = {}
        for cond in conditions:
            ctx.llm.register(f"q-{cond}", make_question_policy(seen, cond))
        ctx.agents.register_preset(AgentSpec(name="clue-writer", tools=["remember", "recall"], max_steps=120,
                                             instructions="File what you observed in the collective memory."))
        for cond in conditions:
            meta = {"engram": cond in ENGRAM_VARIANTS, "memory": cond, **ENGRAM_VARIANTS.get(cond, {})}
            ctx.agents.register_preset(AgentSpec(name=f"q-{cond}", max_steps=6, meta=meta,
                                                 tools=["interest", "recall"] if cond in ENGRAM_VARIANTS else []))

        notes = FlatNotes()
        feed = eng.engine.subscribe()

        def drain_notes() -> None:
            while True:
                try:
                    r = feed.get_nowait()
                except Exception:
                    return
                if r.kind == "semantic" and r.key and r.key != COUNTER_KEY and not r.tombstone:
                    notes.add(f"{r.key} = {r.content}")

        sp = ctx.system_prompt

        def flat_section(agent: Any) -> str:
            mode = (getattr(agent.spec, "meta", None) or {}).get("memory")
            if mode == "flat":
                body = notes.tail(budget - 12)
            elif mode == "flat_search":
                body = notes.search(agent.meta.get("question_text", ""), budget - 12)
            else:
                return ""
            return "Shared notes (from every agent):\n" + body if body else ""
        sp.add("flat_notes", flat_section, 63)

        sem = asyncio.Semaphore(concurrency)
        q_agents: dict[str, Any] = {}

        async def ask(cond: str, q: dict, first: bool) -> None:
            async with sem:
                text = question_text(q, facts)
                if first:
                    a = ctx.agents.create(f"q-{cond}")
                    a.meta.update({"engram.team": q["team"], "engram.run": f"r-{q['team']}",
                                   "engram.task": f"{q['id']}-{cond}", "question_text": text,
                                   "question": q["id"]})
                    q_agents[(cond, q["id"])] = a
                    await a.run(text)
                else:
                    a = q_agents[(cond, q["id"])]
                    await a.run(ANSWER_NOW)

        # ---- phase 0: question agents with memory register what they will need
        t0 = time.perf_counter()
        await asyncio.gather(*(ask(cond, q, True) for cond in conditions if cond in PUSH_CONDITIONS
                               for q in world.questions))
        t_reg = time.perf_counter() - t0

        # ---- phase 1: the clue agents, one orchestrator run per team, on the board
        by_team: dict[str, list[dict]] = defaultdict(list)
        for w in world.writers:
            f = facts[w["fact"]]
            # one task type per team: a worker of one run then never holds another run's task when its
            # own run ends (the orchestrator cancels a finished run's busy workers after a short drain)
            by_team[w["team"]].append({"id": w["id"], "title": f"{w['role']} {f.key}", "type": f"clue-{w['team']}",
                                       "instructions": writer_instructions(w, f), "deps": list(w["deps"]),
                                       "payload": {"team": w["team"], "role": w["role"]}})

        def check(payload: Any, result: Any) -> tuple:
            if not isinstance(result, dict) or result.get("status") != "completed":
                return False, "agent did not complete"
            if isinstance(payload, dict) and payload.get("role") == "sloppy":
                return False, "the claimed value contradicts the source document"
            return True, "matches the source"

        per_team = max(1, concurrency // len(world.teams))
        peak_reg, meter.peak = meter.peak, len(meter.running)
        recs0 = eng.engine.stats()["records"]
        t1 = time.perf_counter()
        runs = await asyncio.gather(*(ctx.orchestrator.run(
            f"Field reports of {team}", workers=per_team, worker="clue-writer", tasks=tasks, run_id=f"r-{team}",
            checks={f"clue-{team}": check}, max_attempts=1, timeout=3600) for team, tasks in sorted(by_team.items())))
        t_write = time.perf_counter() - t1
        drain_notes()
        recs1 = eng.engine.stats()["records"]
        peak_write, meter.peak = meter.peak, len(meter.running)

        # ---- consolidation: the context pyramid, bottom up
        t2 = time.perf_counter()
        settle = eng.settle(max_ticks=200)
        t_cons = time.perf_counter() - t2
        recs2 = eng.engine.stats()["records"]

        # ---- phase 2: every question agent answers from its context
        eng.latencies.clear()
        t3 = time.perf_counter()
        jobs = []
        for cond in conditions:
            for q in world.questions:
                jobs.append(ask(cond, q, first=cond not in PUSH_CONDITIONS))
        await asyncio.gather(*jobs)
        t_ask = time.perf_counter() - t3
        peak_ask = meter.peak
        lat = eng.latency()

        # ---- scoring
        for cond in conditions:
            tot = Counter()
            ctx_tokens = []
            for q in world.questions:
                a = q_agents[(cond, q["id"])]
                got = seen.get(a.id)
                if got is None:
                    continue
                section = _memory_part(got["system"], cond)
                ctx_tokens.append((len(section) + 3) // 4)
                tot += score_context(section, got["answer"], q, facts)
            report["conditions"][cond] = {
                "coverage": _rate(tot["fresh"], tot["needed"]), "stale_rate": _rate(tot["stale"], tot["stale_n"]),
                "wrong_rate": _rate(tot["wrong"], tot["wrong_n"]), "accuracy": _rate(tot["correct"], tot["needed"]),
                "needed": tot["needed"], "stale_n": tot["stale_n"], "wrong_n": tot["wrong_n"],
                "answered": len(ctx_tokens),
                "context_tokens_avg": round(sum(ctx_tokens) / len(ctx_tokens), 1) if ctx_tokens else 0}

        # ---- the CAS counter
        head = eng.engine.head("org", COUNTER_KEY)
        hist = eng.engine.history("org", COUNTER_KEY)
        final = head.content if head is not None else 0
        seq_ok = [r.content for r in hist] == list(range(1, len(hist) + 1))
        total_agents = meter.started
        wall = t_reg + t_write + t_cons + t_ask
        run_states = Counter()
        for r in runs:
            run_states["done"] += r["done"]
            run_states["failed"] += r["failed"]
            run_states["blocked"] += r["blocked"]
            run_states["lost_leases"] += r["lost_leases"]
            run_states["stale_rejected"] += r["stale_rejected"]
            run_states["respawned"] += r["workers"]["respawned"]
        rep = eng.report()
        report.update({
            "writers": len(world.writers), "facts": len(facts),
            "corrected": sum(1 for f in facts if f.stale is not None),
            "disputed": sum(1 for f in facts if f.wrong is not None),
            "agents_run": total_agents, "peak_in_flight": max(peak_reg, peak_write, peak_ask),
            "peak_by_phase": {"register": peak_reg, "write": peak_write, "answer": peak_ask},
            "statuses": dict(meter.statuses),
            "board": dict(run_states),
            "seconds": {"register": round(t_reg, 2), "write": round(t_write, 2), "consolidate": round(t_cons, 2),
                        "answer": round(t_ask, 2), "total": round(wall, 2)},
            "agents_per_s": round(total_agents / wall, 1) if wall else None,
            "records_written": recs1 - recs0, "records_per_s": round((recs1 - recs0) / t_write, 1) if t_write else None,
            "digests_written": settle["written"], "digest_records": recs2 - recs1, "records_total": recs2,
            "recall_latency_ms": {"p50": lat["p50_ms"], "p95": lat["p95_ms"], "n": lat["n"]},
            "cas": {"increments": wstats["increments"], "final": final, "versions": len(hist),
                    "sequential": seq_ok, "conflicts": wstats["conflict_results"], "errors": wstats["counter_errors"],
                    "exact": final == wstats["increments"] == len(hist) and seq_ok},
            "engram": {"capsules": rep["service"].get("capsules", 0), "outcomes": rep["service"].get("outcomes", 0),
                       "interests": rep["interests"]},
            "machine": f"{platform.machine()} {platform.system()} py{platform.python_version()} cpus={os.cpu_count()}",
            "max_rss_mb": _max_rss_mb(),
        })
    finally:
        await h.stop()
    if not quiet:
        print_report(report, out)
    return report


def _max_rss_mb() -> Optional[float]:
    """Peak resident memory of this process in MB: ``VmHWM`` from
    ``/proc/self/status`` (the kernel's high-water mark of the resident set,
    exact and in kB), else ``ru_maxrss`` where /proc is not available
    (macOS reports it in bytes, Linux in kB)."""
    try:
        with open("/proc/self/status", "rb") as f:
            for line in f:
                if line.startswith(b"VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 1024, 1) if sys.platform != "darwin" else round(kb / 1024 / 1024, 1)
    except Exception:  # noqa: BLE001 - not on every platform
        return None


def _memory_part(system: str, cond: str) -> str:
    """The part of the system prompt that came from shared memory."""
    if cond.startswith("engram"):
        i = system.find("Engram, the collective memory")
        if i < 0:
            return ""
        j = system.find("\n\nShared memory:\n- Memory facts", i)
        return system[i:j if j > 0 else len(system)]
    if cond in ("flat", "flat_search"):
        i = system.find("Shared notes (from every agent):")
        if i < 0:
            return ""
        j = system.find("\n\nShared memory:\n- Memory facts", i)
        return system[i:j if j > 0 else len(system)]
    return ""


def print_report(r: dict, out: Any = None) -> None:
    out = out or sys.stdout
    w = lambda s="": print(s, file=out)  # noqa: E731
    w(f"Engram context-richness experiment: {r['writers']} clue agents in {r['teams']} teams, "
      f"{r['questions']} question agents x {len(r['conditions'])} conditions, K={r['k']}, budget {r['budget']} tokens, "
      f"seed {r['seed']}")
    w(f"{'condition':<16} {'coverage':>9} {'stale':>7} {'wrong':>7} {'accuracy':>9} {'ctx tok':>8}")
    for c, m in r["conditions"].items():
        f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
        w(f"{c:<16} {f(m['coverage']):>9} {f(m['stale_rate']):>7} {f(m['wrong_rate']):>7} {f(m['accuracy']):>9} "
          f"{m['context_tokens_avg']:>8}")
    s = r["seconds"]
    p = r["peak_by_phase"]
    w(f"agents run {r['agents_run']} (peak in flight: {p['write']} writing, {p['answer']} answering), wall {s['total']}s "
      f"(write {s['write']}s, consolidate {s['consolidate']}s, answer {s['answer']}s), {r['agents_per_s']} agents/s")
    w(f"engram records {r['records_written']} in the write phase ({r['records_per_s']}/s), digests "
      f"{r['digests_written']}, recall p50 {r['recall_latency_ms']['p50']} ms p95 {r['recall_latency_ms']['p95']} ms")
    c = r["cas"]
    w(f"CAS counter: {c['increments']} increments, final {c['final']}, {c['versions']} versions, sequential "
      f"{c['sequential']}, {c['conflicts']} conflicts retried -> {'EXACT' if c['exact'] else 'MISMATCH'}")
    w(f"board: {r['board']}; {r['machine']}; max RSS {r.get('max_rss_mb')} MB")


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m polis.engram_swarm", description=__doc__.split("\n\n")[0])
    ap.add_argument("--agents", type=int, default=2000)
    ap.add_argument("--questions", type=int, default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--teams", type=int, default=None)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--latency", type=float, default=0.0, help="simulated model latency per call, seconds")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    a = ap.parse_args(argv)
    r = asyncio.run(run_experiment(a.agents, a.questions, a.k, a.teams, a.budget, a.concurrency, a.seed,
                                   latency=a.latency, quiet=a.json))
    if a.json:
        print(json.dumps(r, indent=2, default=str))
    ok = r["cas"]["exact"] and (r["conditions"].get("engram", {}).get("coverage") or 0) >= 0.9
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
