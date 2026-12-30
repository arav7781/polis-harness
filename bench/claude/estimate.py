"""Cost estimate for the Claude benchmark plan (no calls, no network).

    python -m bench.claude.estimate                    # every table, markdown
    python -m bench.claude.estimate --effort low --cache --json bench/claude/measured/estimate.json

Inputs, all measured here except the marked assumptions:

* **Prices**: bench/claude/models.json (Anthropic's pricing page, date inside).
* **LoCoMo QA**: input tokens per question and calls per question for each
  system, from the dry runs (``bench/results/official/locomo-qa/dry-run/`` or
  ``bench/claude/measured/official/...`` when you ran ``run.py dry-run``):
  the real prompts each harness builds, counted as characters / 4.
* **tau-bench**: the toy environment's numbers don't transfer, so a task is
  built from tau-bench's own data (``measured/tau_tokens.json``, see
  measure_tau.py): agent calls per task, the conversation each call sends and
  the user simulator's turns, from the published Claude 3.5 Sonnet
  trajectories; the real wiki and tool schemas; plus each harness's own
  per-call overhead (system prompt, tool wrapping) measured in the toy dry runs.
* **Goal benchmark**: writer calls per writer, input per writer call and per
  question call for each framework, from ``bench.claude.goal_worker --dry-run``
  at N = 1,000 (``measured/goal-dry-n1000.jsonl``); the real-model path sends
  the same writer prompt in every framework, so only question agents differ.

Assumptions (edit ``ASSUME``): the new tokenizer counts ~30 % more tokens than
characters / 4 suggests (Anthropic's pricing page says Claude 4.7+ models
produce ~30 % more tokens for the same text); thinking tokens per call for
Opus 5.6 / Sonnet 5.6 at each effort (they cannot turn thinking off; Haiku
runs with thinking off); "high" = input x 1.25 and thinking x 3. A pilot run
(``run.py pilot``) replaces the thinking guess with measured output tokens.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from typing import Any, Optional

from . import claude_compat as cc

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
MEASURED = os.path.join(HERE, "measured")

ASSUME = {
    "tokenizer_factor": 1.30,
    "thinking_tokens_per_call": {"low": 60, "medium": 200, "high": 600, "xhigh": 1200, "max": 2500},
    "high_input_factor": 1.25,
    "high_thinking_factor": 3.0,
    "locomo_questions": 1986,
    "locomo_answer_tokens": 10,                 # visible answer (official limit 32)
    "judge_input_tokens": 446, "judge_output_tokens": 5,
    # automatic prompt caching: share of a request's input that repeats an earlier request's prefix
    "locomo_cached_share": {"autogen": 0.97, "openai-agents": 0.97, "full-context": 0.97},
    "cache_hit_rate": 0.9,                       # the rest are writes (TTL 5 min, conversations interleave)
    "tau_reference_trajectories": "sonnet-35-new",
    "tau_tool_system_tokens": 285,               # pricing page: tool-use system prompt, auto tool choice
    "tau_user_system_chars": 1330,               # tau-bench user simulator prompt + instruction
    "tau_user_output_chars": 90,
    "tau_trials": 3, "tau_tasks": {"retail": 115, "airline": 50},
    "goal_sizes": [1000, 2000, 5000],
    "goal_writer_cached_share": 0.6,
}

HARNESSES = ["polis", "langgraph", "autogen", "openai-agents", "crewai"]
LOCOMO_BASELINES = ["full-context", "no-memory"]
GOAL_FW = {"polis": "polis", "langgraph": "langgraph", "autogen": "autogen", "openai-agents": "agents",
           "crewai": "crewai"}
GOAL_BASELINE = "plain"


def _rows(path: str) -> list:
    if not os.path.exists(path):
        return []
    return [r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip()) if r.get("usage")]


def _dry_dir(bench: str) -> str:
    mine = os.path.join(MEASURED, "official", bench, "dry-run")
    return mine if glob.glob(os.path.join(mine, "*.jsonl")) else os.path.join(REPO, "bench", "results", "official",
                                                                              bench, "dry-run")


class Prices:
    def __init__(self, models: dict, ref: str):
        m = models[ref]
        self.ref, self.label, self.short = ref, m["label"], m["short"]
        self.inp, self.out, self.write, self.read = m["input"], m["output"], m["cache_write_5m"], m["cache_read"]
        self.thinks = m["short"] != "haiku"
        self.max_tokens = m.get("max_tokens", {})

    def input_cost(self, tokens: float, cached_share: float = 0.0, cache: bool = False, hit: float = 0.9) -> float:
        if not cache:
            return tokens * self.inp / 1e6
        rep = tokens * cached_share
        return ((tokens - rep) * self.write + rep * (hit * self.read + (1 - hit) * self.write)) / 1e6


PILOT: dict = {}      # {model ref: output tokens per call measured in real runs (thinking included)}


def load_pilot() -> dict:
    """Mean output tokens per model call (thinking included) from real result files, per model."""
    out: dict = {}
    for d in glob.glob(os.path.join(REPO, "bench", "results", "official", "*", "anthropic_claude-*")):
        ref = "anthropic/" + os.path.basename(d).split("_", 1)[1]
        for f in glob.glob(os.path.join(d, "*.jsonl")):
            for r in _rows(f):
                a = r["usage"]["by_purpose"].get("agent") or {}
                if a.get("calls"):
                    out.setdefault(ref, []).append(a["output_tokens"] / a["calls"])
    for f in glob.glob(os.path.join(REPO, "bench", "results", "claude", "goal", "*", "*.json")):
        r = json.load(open(f, encoding="utf-8"))
        w = ((r.get("meter") or {}).get("by_purpose") or {}).get("writer") or {}
        if r.get("ok") and w.get("calls"):
            out.setdefault(r.get("writer_model", ""), []).append(w["output_tokens"] / w["calls"])
    return {k: st.mean(v) for k, v in out.items() if v}


def thinking(p: Prices, effort: str, high: bool = False) -> float:
    """Thinking tokens per call: the pilot's measured output per call when there is one, else the guess."""
    if p.ref in PILOT:
        return PILOT[p.ref] * (ASSUME["high_thinking_factor"] if high else 1.0)
    if not p.thinks:
        return 0.0
    t = ASSUME["thinking_tokens_per_call"][effort]
    return t * (ASSUME["high_thinking_factor"] if high else 1.0)


# -- LoCoMo QA ---------------------------------------------------------------------------------

def locomo_profile() -> dict:
    out = {}
    d = _dry_dir("locomo-qa")
    for h in HARNESSES + LOCOMO_BASELINES:
        rows = _rows(os.path.join(d, f"{h}.jsonl"))
        if not rows:
            continue
        bp: dict = {}
        for r in rows:
            for purpose, v in r["usage"]["by_purpose"].items():
                b = bp.setdefault(purpose, {"input": [], "calls": []})
                b["input"].append(v["input_tokens"])
                b["calls"].append(v["calls"])
        out[h] = {"rows": len(rows),
                  "input": sum(st.mean(b["input"]) for b in bp.values()),
                  "calls": sum(st.mean(b["calls"]) for b in bp.values())}
    return out


def locomo_cost(p: Prices, prof: dict, effort: str, cache: bool, judge: bool, high: bool = False,
                questions: Optional[int] = None) -> dict:
    tk = ASSUME["tokenizer_factor"] * (ASSUME["high_input_factor"] if high else 1.0)
    q = questions or ASSUME["locomo_questions"]
    out = {}
    for h, v in prof.items():
        inp = v["input"] * tk
        outp = v["calls"] * (ASSUME["locomo_answer_tokens"] + thinking(p, effort, high))
        share = ASSUME["locomo_cached_share"].get(h, 0.0)
        usd = p.input_cost(inp, share, cache, ASSUME["cache_hit_rate"]) + outp * p.out / 1e6
        if judge:
            usd += (ASSUME["judge_input_tokens"] * tk * p.inp +
                    (ASSUME["judge_output_tokens"] + thinking(p, effort, high)) * p.out) / 1e6
        out[h] = {"usd": usd * q, "input_tokens": inp * q, "output_tokens": outp * q}
    return out


# -- tau-bench --------------------------------------------------------------------------------

def tau_overheads() -> dict:
    """Per-call input tokens of each harness above the leanest one, from the toy dry runs."""
    per = {}
    for h in HARNESSES:
        vals = []
        for bench in ("tau-retail", "tau-airline"):
            for r in _rows(os.path.join(_dry_dir(bench), f"{h}.jsonl")):
                a = r["usage"]["by_purpose"].get("agent") or {}
                if a.get("calls"):
                    vals.append(a["input_tokens"] / a["calls"])
        if vals:
            per[h] = st.mean(vals)
    base = min(per.values()) if per else 0.0
    return {h: v - base for h, v in per.items()}


def tau_task(env: str) -> dict:
    data = json.load(open(os.path.join(MEASURED, "tau_tokens.json"), encoding="utf-8"))[env]
    ref = next(t for t in data["trajectories"] if t["file"].startswith(ASSUME["tau_reference_trajectories"]))
    return {"calls": ref["agent_calls_per_task"], "hist_chars": ref["history_chars_sum_per_task"],
            "final_chars": ref["final_conversation_chars"], "out_chars": ref["agent_output_chars_per_task"],
            "user_turns": ref["user_turns_per_task"], "user_conv_chars": ref["user_visible_conversation_chars_sum"],
            "tool_chars": data["tool_schema_chars"], "ref": ref["file"]}


def tau_cost(p: Prices, user: Prices, effort: str, cache: bool, high: bool = False) -> dict:
    tk = ASSUME["tokenizer_factor"] * (ASSUME["high_input_factor"] if high else 1.0)
    over = tau_overheads()
    out: dict = {}
    for h in HARNESSES:
        total = {"usd": 0.0, "input_tokens": 0.0, "output_tokens": 0.0}
        for env, n in ASSUME["tau_tasks"].items():
            t = tau_task(env)
            c = t["calls"]
            per_call_fixed = (t["tool_chars"] / 4 + over.get(h, 0.0)) * tk + ASSUME["tau_tool_system_tokens"]
            agent_in = t["hist_chars"] / 4 * tk + c * per_call_fixed
            agent_out = t["out_chars"] / 4 + c * thinking(p, effort, high)
            if cache:
                written = t["final_chars"] / 4 * tk + per_call_fixed     # each new token written once
                a_usd = (written * p.write + max(0.0, agent_in - written) * p.read) / 1e6
            else:
                a_usd = agent_in * p.inp / 1e6
            a_usd += agent_out * p.out / 1e6
            u_in = (t["user_turns"] * ASSUME["tau_user_system_chars"] + t["user_conv_chars"]) / 4 * tk
            u_out = t["user_turns"] * (ASSUME["tau_user_output_chars"] / 4 + thinking(user, effort, high))
            u_usd = (u_in * user.inp + u_out * user.out) / 1e6
            k = n * ASSUME["tau_trials"]
            total["usd"] += (a_usd + u_usd) * k
            total["input_tokens"] += (agent_in + u_in) * k
            total["output_tokens"] += (agent_out + u_out) * k
        out[h] = total
    return out


# -- goal benchmark ---------------------------------------------------------------------------

def goal_profile(path: Optional[str] = None) -> dict:
    path = path or os.path.join(MEASURED, "goal-dry-n1000.jsonl")
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        bp = r["meter"]["by_purpose"]
        w, q = bp.get("writer", {}), bp.get("question", {})
        out[r["fw"]] = {"n": r["n"], "writers": r["writers"], "questions": r["questions"],
                        "writer_calls_per_writer": w.get("calls", 0) / max(1, r["writers"]),
                        "writer_in_per_call": w.get("input_tokens", 0) / max(1, w.get("calls", 1)),
                        "writer_out_per_call": w.get("output_tokens", 0) / max(1, w.get("calls", 1)),
                        "question_in_per_call": q.get("input_tokens", 0) / max(1, q.get("calls", 1)),
                        "question_out_per_call": q.get("output_tokens", 0) / max(1, q.get("calls", 1)),
                        "accuracy_dry": r.get("accuracy"), "coverage_dry": r.get("coverage")}
    return out


def goal_cost(wp: Prices, qp: Prices, prof: dict, n: int, effort: str, high: bool = False,
              cache: bool = False) -> dict:
    tk = ASSUME["tokenizer_factor"] * (ASSUME["high_input_factor"] if high else 1.0)
    questions = max(20, n // 10)
    out = {}
    for fw, v in prof.items():
        calls = v["writer_calls_per_writer"] * n
        w_in = calls * (v["writer_in_per_call"] * tk + ASSUME["tau_tool_system_tokens"])
        w_out = calls * (v["writer_out_per_call"] + thinking(wp, effort, high))
        q_in = questions * v["question_in_per_call"] * tk
        q_out = questions * (v["question_out_per_call"] + thinking(qp, effort, high))
        # caching: a writer's 2nd and 3rd calls resend its 1st call's prefix (~60 % of its input);
        # question prompts are unique (written at the cache-write price, never read)
        usd = (wp.input_cost(w_in, ASSUME["goal_writer_cached_share"], cache, 1.0) + w_out * wp.out / 1e6 +
               qp.input_cost(q_in, 0.0, cache) + q_out * qp.out / 1e6)
        out[fw] = {"usd": usd, "agents": n + questions, "calls": calls + questions,
                   "input_tokens": w_in + q_in, "output_tokens": w_out + q_out}
    return out


# -- report -----------------------------------------------------------------------------------

def money(x: float) -> str:
    return f"${x:,.0f}" if x >= 100 else f"${x:,.2f}"


def build(effort: str = "medium", cache: bool = False, judge: bool = False, user_model: str = "sonnet") -> dict:
    models = cc.load_models()["models"]
    refs = [cc.model_ref(s, models) for s in ("opus", "sonnet", "haiku")]
    P = {r: Prices(models, r) for r in refs}
    user = P[cc.model_ref(user_model, models)]
    lp, gp = locomo_profile(), goal_profile()
    res: dict = {"assumptions": dict(ASSUME, effort=effort, cache=cache, judge=judge, user_model=user.ref),
                 "measured": {"locomo": lp, "tau_overheads": tau_overheads(),
                              "tau_task": {e: tau_task(e) for e in ASSUME["tau_tasks"]}, "goal": gp},
                 "models": {}}
    for r, p in P.items():
        m = {"locomo": {}, "tau": {}, "goal": {}}
        for case in ("expected", "high"):
            hi = case == "high"
            m["locomo"][case] = locomo_cost(p, lp, effort, cache, judge, hi)
            m["tau"][case] = tau_cost(p, user if user.ref != r else p, effort, cache, hi)
            m["goal"][case] = {n: goal_cost(p, p, gp, n, effort, hi, cache) for n in ASSUME["goal_sizes"]}
        res["models"][r] = m
    # cheaper mixes for the goal benchmark: Haiku writers, Sonnet / Opus question agents
    res["goal_mixed"] = {}
    for q in ("sonnet", "opus"):
        qp = P[cc.model_ref(q, models)]
        res["goal_mixed"][f"haiku+{q}"] = {n: goal_cost(P[cc.model_ref("haiku", models)], qp, gp, n, effort,
                                                        cache=cache)
                                           for n in ASSUME["goal_sizes"]}
    return res


def markdown(res: dict) -> str:
    models = cc.load_models()["models"]
    refs = list(res["models"])
    lab = {r: models[r]["label"] for r in refs}
    L: list[str] = []
    a = res["assumptions"]
    L.append(f"Effort `{a['effort']}`, prompt caching {'on' if a['cache'] else 'off'}, "
             f"LoCoMo judge {'on' if a['judge'] else 'off'}, tau-bench user simulator {a['user_model']}. "
             "Expected (high in brackets).\n")

    def row(name: str, vals: list) -> str:
        return f"| {name} | " + " | ".join(vals) + " |"

    # LoCoMo
    L.append("**LoCoMo QA, full set (1,986 questions), per system**\n")
    L.append("| system | " + " | ".join(lab[r] for r in refs) + " |")
    L.append("|---|" + "---:|" * len(refs))
    systems = [h for h in HARNESSES + LOCOMO_BASELINES if h in res["measured"]["locomo"]]
    for h in systems:
        L.append(row(h, [f"{money(res['models'][r]['locomo']['expected'][h]['usd'])} "
                         f"({money(res['models'][r]['locomo']['high'][h]['usd'])})" for r in refs]))
    L.append(row("**all 5 harnesses**", [money(sum(res['models'][r]['locomo']['expected'][h]['usd']
                                                   for h in HARNESSES if h in systems)) for r in refs]))
    L.append(row("**5 harnesses + 2 baselines**", [money(sum(res['models'][r]['locomo']['expected'][h]['usd']
                                                             for h in systems)) for r in refs]))
    L.append("")
    # tau
    L.append("**tau-bench, retail (115 tasks) + airline (50 tasks), 3 trials each, per harness**\n")
    L.append("| harness | " + " | ".join(lab[r] for r in refs) + " |")
    L.append("|---|" + "---:|" * len(refs))
    for h in HARNESSES:
        L.append(row(h, [f"{money(res['models'][r]['tau']['expected'][h]['usd'])} "
                         f"({money(res['models'][r]['tau']['high'][h]['usd'])})" for r in refs]))
    L.append(row("**all 5 harnesses**", [money(sum(v["usd"] for v in res['models'][r]['tau']['expected'].values()))
                                         for r in refs]))
    L.append("")
    # goal
    L.append("**Goal benchmark (one seed), per framework; N writers + N/10 question agents**\n")
    L.append("| N (agents) | framework | " + " | ".join(lab[r] for r in refs) + " |")
    L.append("|---|---|" + "---:|" * len(refs))
    gp = res["measured"]["goal"]
    fws = [f for f in GOAL_FW.values() if f in gp] + ([GOAL_BASELINE] if GOAL_BASELINE in gp else [])
    for n in ASSUME["goal_sizes"]:
        agents = n + max(20, n // 10)
        for fw in fws:
            L.append(row(f"{n:,} ({agents:,})", [fw] + [
                f"{money(res['models'][r]['goal']['expected'][n][fw]['usd'])} "
                f"({money(res['models'][r]['goal']['high'][n][fw]['usd'])})" for r in refs]))
        five = [f for f in GOAL_FW.values() if f in gp]
        L.append(row(f"{n:,} ({agents:,})", ["**all 5 harnesses**"] + [
            money(sum(res['models'][r]['goal']['expected'][n][f]['usd'] for f in five)) for r in refs]))
    L.append("")
    L.append("**Goal benchmark, mixed models (Haiku 5.5 writers), all 5 harnesses, one seed**\n")
    L.append("| N | Haiku writers + Sonnet question agents | Haiku writers + Opus question agents |")
    L.append("|---|---:|---:|")
    five = [f for f in GOAL_FW.values() if f in gp]
    for n in ASSUME["goal_sizes"]:
        L.append(f"| {n:,} | " + " | ".join(money(sum(res['goal_mixed'][k][n][f]['usd'] for f in five))
                                           for k in ("haiku+sonnet", "haiku+opus")) + " |")
    return "\n".join(L)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.claude.estimate")
    ap.add_argument("--effort", default="medium", choices=list(ASSUME["thinking_tokens_per_call"]))
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--user-model", default="sonnet")
    ap.add_argument("--json", default=None, help="also write the numbers here")
    ap.add_argument("--from-pilot", action="store_true", help="use output tokens per call measured by "
                    "'run.py pilot' (real result files) instead of the thinking guess")
    a = ap.parse_args(argv)
    if a.from_pilot:
        PILOT.update(load_pilot())
        print(f"output tokens per call from real runs: { {k: round(v) for k, v in PILOT.items()} or 'none found'}\n")
    res = build(a.effort, a.cache, a.judge, a.user_model)
    print(markdown(res))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
