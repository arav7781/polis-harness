"""Charts and tables of the small-model runs and the public benchmarks.

    python -m bench.slm.report                                 # from bench/results/slm/ and bench/results/memory/
    python -m bench.slm.report --results-dir /tmp/x --charts-dir /tmp/x --no-doc    # a plumbing test

Small model (docs/bench/SLM.md): loadtest.json, goal.json, heldout/goal_seed*.json.
Public benchmarks (docs/bench/PUBLIC.md): longmemeval.json (no model), locomo_summary.json, mab.json,
mab_retrieval.json, bfcl.json, tau.json.
Charts go to docs/bench/slm_*.png and public_*.png; tables replace the marked blocks of the two pages.
Results from the stub server (a plumbing test) are refused for docs/bench.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .common import REPO, RESULTS

sys.path.insert(0, str(REPO / "bench"))
import plotstyle as ps

DOCS = REPO / "docs" / "bench"
DOC = DOCS / "SLM.md"
PUBLIC = DOCS / "PUBLIC.md"
MEMORY = REPO / "bench" / "results" / "memory"
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]
NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI",
         "agents": "OpenAI Agents SDK", "opencode": "OpenCode", "dsh": "DeepSeek Harness", "plain": "Plain asyncio"}
EXTRA = {"langgraph-top80": "LangGraph, 80 best memories only", "polis-round1": "Polis, before the second fix"}   # tables only
PUBLIC_NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "openai-agents": "OpenAI Agents SDK",
                "crewai": "CrewAI", "full-context": "Full context, no harness", "no-harness": "Model alone, no harness",
                "no-memory": "No memory"}
GREY = {"full-context": "#8c8c8c", "no-harness": "#8c8c8c", "no-memory": "#c4c4c4"}     # baselines, not harnesses
MODEL = "Qwen2.5-1.5B-Instruct (official GGUF, 8-bit)"


def _load(d: Path, name: str):
    p = d / name
    return json.load(open(p)) if p.exists() else None


def note(doc: dict, extra: str = "") -> str:
    m = doc.get("machine", {})
    cpu = str(m.get("cpu", "?")).replace("(R)", "")
    base = (f"Small model: {MODEL}, run locally on {m.get('cpus', '?')} CPU cores ({cpu}), temperature 0. "
            f"Not comparable with leaderboards or large models.")
    if doc.get("note"):
        base = doc["note"] + " " + base
    return "\n".join(textwrap.wrap(base + (" " + extra if extra else ""), 150))


def ok_runs(doc: dict) -> dict:
    return {(r["fw"], r["n"]): r for r in doc.get("runs", []) if r.get("ok")}


def table(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


# -- charts ---------------------------------------------------------------------------------

def _hbars(ax, keys, vals, names, errs=None, fmt="{:.2f}", logos=True, hatch=()):
    """Horizontal bars, best practice of plotstyle, with grey baselines and optional 95% intervals."""
    labels = [names[k] for k in keys]
    cols = [GREY.get(k) or ps.color(names[k].split(",")[0].split(" (")[0]) for k in keys]
    b = ax.barh(range(len(keys)), vals, color=cols, edgecolor=ps.SURFACE, linewidth=2, height=0.64)
    for r, k in zip(b, keys):
        if k in hatch:
            r.set_alpha(0.45)
    if errs:
        ax.errorbar(vals, range(len(keys)), xerr=errs, fmt="none", ecolor=ps.TEXT_2, elinewidth=1, capsize=3)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(labels if logos else [])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        ax.annotate(fmt.format(v), (v + (errs[i] if errs else 0), i), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=ps.TEXT)
    if logos:
        ps.logo_ticks(ax, labels, axis="y", size=18)
    return b


def _panels(n: int, width: float, height: float):
    fig, ax = ps.setup(width, height)
    fig.clf()
    axes = [fig.add_subplot(1, n, i + 1) for i in range(n)]
    for a in axes:
        a.set_axisbelow(True)
    return fig, axes


def chart_goal_accuracy(doc, out: Path) -> list:
    """One panel per team size, every harness that ran at all of them in each."""
    runs = ok_runs(doc)
    sizes = [n for n in sorted({n for _, n in runs}) if sum((fw, n) in runs for fw in ORDER) >= 3]
    if not sizes:
        return []
    fws = [fw for fw in ORDER if any((fw, n) in runs for n in sizes)]
    fig, axes = _panels(len(sizes), 3.4 + 3.0 * len(sizes), 4.6)
    for i, (ax, n) in enumerate(zip(axes, sizes)):
        _hbars(ax, fws, [runs[(f, n)]["accuracy"] if (f, n) in runs else 0.0 for f in fws], NAMES, logos=i == 0)
        ax.set_xlim(0, 1.12)
        ax.set_title(f"{n:,} writer agents")
        ax.set_xlabel("answers fresh and correct")
    q = next(iter(runs.values()))["questions"]
    ps.save(fig, str(out / "slm_goal_accuracy.png"), note(doc, f"Seed {doc.get('seed')}; {q} question agents x 8 facts "
                                                                "at every size; memory context up to 1,500 tokens."))
    return ["slm_goal_accuracy.png"]


def heldout_rows(rd: Path) -> dict:
    """fw -> runs over the held-out seeds; "polis-before" is Polis's memory section before it was changed."""
    out: dict = {}
    for p in sorted((rd / "heldout").glob("goal_seed*.json")):
        doc = json.load(open(p))
        for r in doc.get("runs", []):
            if r.get("ok"):
                out.setdefault("polis-before" if p.stem.endswith("_before") else r["fw"], []).append(
                    {**r, "machine": doc["machine"]})
    return out


def pooled(rs: list, key: str = "accuracy") -> float:
    return sum(r[key] for r in rs) / len(rs)


def chart_heldout(rows: dict, out: Path) -> list:
    if "polis" not in rows:
        return []
    names = {**NAMES, "polis-before": "Polis, before the fix"}
    keys = [k for k in ["polis", "polis-before"] + ORDER[1:] if k in rows]
    fig, ax = ps.setup(8.0, 4.8)
    _hbars(ax, keys, [pooled(rows[k]) for k in keys], names, hatch=("polis-before",))
    ax.set_xlim(0, 1.12)
    n, seeds = rows["polis"][0]["n"], sorted({r["seed"] for r in rows["polis"]})
    ax.set_title(f"Same test on seeds never used for tuning, {n} writer agents")
    ax.set_xlabel(f"answers fresh and correct, mean of seeds {', '.join(map(str, seeds))}")
    ps.save(fig, str(out / "slm_heldout.png"), note(rows["polis"][0], f"{rows['polis'][0]['questions']} question agents x "
                                                                     "8 facts per seed."))
    return ["slm_heldout.png"]


def chart_throughput(doc, out: Path) -> list:
    rows = doc.get("rows") or []
    if not rows:
        return []
    fig, ax = ps.setup(7.2, 4.0)
    for i, (kind, label) in enumerate((("writer", "writer turns (tool call)"),
                                       ("question", "question turns (~1.6k-token prompt)"))):
        pts = [(r["concurrency"], r["output_tokens_per_s"]) for r in rows if r["kind"] == kind and r["done"]]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=ps.SLOTS[i], marker="o", markersize=8,
                    markeredgecolor=ps.SURFACE, markeredgewidth=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(doc["levels"])
    ax.set_xticklabels([str(x) for x in doc["levels"]])
    ax.set_xlabel("requests in flight")
    ax.set_ylabel("generated tokens per second (all requests)")
    ax.set_title("Local model server throughput")
    ax.legend(loc="upper left")
    ps.save(fig, str(out / "slm_throughput.png"), note(doc))
    return ["slm_throughput.png"]


LME_NAMES = {"engram": "Polis", "bm25": "BM25", "bm25_official": "BM25 (LongMemEval's own)", "langgraph": "LangGraph",
             "recency": "Newest first", "random": "Random"}


def chart_longmemeval(doc, out: Path) -> list:
    keys = ["engram", "bm25", "bm25_official", "langgraph", "recency"]
    cols = {"engram": ps.color("Polis"), "bm25": ps.color("BM25"), "bm25_official": ps.color("BM25"),
            "langgraph": ps.color("LangGraph"), "recency": "#c4c4c4"}
    fig, axes = _panels(2, 10.4, 4.2)
    for i, (ax, (m, title)) in enumerate(zip(axes, (("recall_any@5", "At least one piece of evidence in the top 5"),
                                                    ("recall_all@5", "All the evidence in the top 5")))):
        vals = [doc["overall"][k][f"session/{m}"] for k in keys]
        errs = [doc["ci95"][k][f"session/{m}"] for k in keys]
        b = ax.barh(range(len(keys)), vals, color=[cols[k] for k in keys], edgecolor=ps.SURFACE, linewidth=2, height=0.64)
        b[2].set_alpha(0.45)
        ax.errorbar(vals, range(len(keys)), xerr=errs, fmt="none", ecolor=ps.TEXT_2, elinewidth=1, capsize=3)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([LME_NAMES[k] for k in keys] if i == 0 else [])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for j, v in enumerate(vals):
            ax.annotate(f"{v:.2f}", (v + errs[j], j), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=9, color=ps.TEXT)
        if i == 0:
            ps.logo_ticks(ax, [LME_NAMES[k] for k in keys], axis="y", size=18)
        ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("share of questions")
    d = doc["dataset"]
    ps.save(fig, str(out / "public_longmemeval.png"), "\n".join(textwrap.wrap(
        f"LongMemEval_S (cleaned release), the official retrieval metrics at session level: all {d['scored']} questions "
        f"that have evidence, about {d['sessions_per_question']:.0f} chat sessions each. No language model and no judge. "
        "LangGraph's store uses the same hashing embedder as Polis; a learned embedder would change it. Bars: 95% "
        "intervals.", 150)))
    return ["public_longmemeval.png"]


def chart_locomo(doc, out: Path) -> list:
    sysd = {k: v for k, v in (doc.get("systems") or {}).items() if v.get("questions")}
    if not sysd:
        return []
    keys = [k for k in PUBLIC_NAMES if k in sysd]
    fig, ax = ps.setup(8.0, 4.2)
    vals = [sysd[k]["f1"] for k in keys]
    errs = [sysd[k].get("f1_ci95") or 0.0 for k in keys]
    _hbars(ax, keys, vals, PUBLIC_NAMES, errs=errs)
    ax.set_xlim(0, max(0.1, max(v + e for v, e in zip(vals, errs)) * 1.18))
    ax.set_title(f"LoCoMo question answering with a small model ({doc.get('questions')} questions)")
    ax.set_xlabel("official token F1 (0 to 1)")
    ps.save(fig, str(out / "public_locomo.png"), note(doc, f"A seeded sample from conversations "
                                                           f"{' and '.join(doc.get('conversations', []))}, which no setting "
                                                           "was tuned on. Bars: 95% intervals."))
    return ["public_locomo.png"]


def chart_mab(doc, out: Path) -> list:
    sysd = doc.get("systems") or {}
    pools = [p for p in ("6k", "32k", "262k") if any(p in v for v in sysd.values())]
    if not pools:
        return []
    fig, axes = _panels(len(pools), 3.6 + 2.9 * len(pools), 4.2)
    keys = [k for k in PUBLIC_NAMES if k in sysd]
    for i, (ax, p) in enumerate(zip(axes, pools)):
        vals = [(sysd[k].get(p) or {}).get("accuracy", 0.0) for k in keys]
        errs = [(sysd[k].get(p) or {}).get("ci95", 0.0) for k in keys]
        _hbars(ax, keys, vals, PUBLIC_NAMES, errs=errs, logos=i == 0)
        for j, k in enumerate(keys):
            if p not in sysd[k]:
                for t in list(ax.texts):
                    if t.xy[1] == j:
                        t.set_text("does not fit the model")
                        t.set_color(ps.TEXT_2)
        ax.set_xlim(0, 1.25)
        facts = next(v[p]["facts"] for v in sysd.values() if p in v)
        ax.set_title(f"{facts:,} facts", fontsize=11)
        ax.set_xlabel("answers right")
    ps.save(fig, str(out / "public_memoryagentbench.png"),
            note(doc, f"MemoryAgentBench, conflict resolution, single hop: {doc['questions']} of 100 questions per pool "
                      "(seeded), official prompt and metric (substring match). Bars: 95% intervals."))
    return ["public_memoryagentbench.png"]


def chart_bfcl(doc, out: Path) -> list:
    sysd = doc.get("systems") or {}
    keys = [k for k in PUBLIC_NAMES if k in sysd]
    if not keys:
        return []
    fig, ax = ps.setup(8.0, 4.2)
    _hbars(ax, keys, [sysd[k]["accuracy"] for k in keys], PUBLIC_NAMES, errs=[sysd[k]["ci95"] for k in keys])
    ax.set_xlim(0, 1.15)
    n = sum(doc["sample"].values())
    ax.set_title(f"Calling the right function: BFCL v3, {n} questions")
    ax.set_xlabel("share right (the leaderboard's own checker)")
    ps.save(fig, str(out / "public_bfcl.png"), note(doc, "A seeded sample: " + ", ".join(
        f"{v} of {doc['population'][k]} {k}" for k, v in doc["sample"].items()) + ". Bars: 95% intervals."))
    return ["public_bfcl.png"]


# -- tables ---------------------------------------------------------------------------------

def goal_tables(doc) -> str:
    runs = doc.get("runs", [])
    sizes = sorted({r["n"] for r in runs})
    parts = []
    for n in sizes:
        rows = []
        for fw in ["polis", "polis-round1", "langgraph", "langgraph-top80"] + ORDER[2:]:
            pool = [dict(x, fw="polis-round1") for x in doc.get("superseded") or []] + runs
            r = next((x for x in pool if x["fw"] == fw and x["n"] == n), None)
            if r is None:
                continue
            if not r.get("ok"):
                rows.append([{**NAMES, **EXTRA}[fw], "skipped: " + r["skipped"] if r.get("skipped") else
                             f"did not finish: {r.get('error')}"] + [""] * 9)
                continue
            m = r.get("model") or {}
            rows.append([{**NAMES, **EXTRA}[fw], f3(r["accuracy"]), f3(r["goal_completion"]), f3(r["coverage"]),
                         f3(r["stale_rate"]), f3(r["wrong_rate"]), f"{r['tasks_unshared']:,}",
                         f"{m.get('repairs', 0):,} / {m.get('writer_gave_up_format', 0):,}",
                         f"{m.get('model_calls', 0):,}",
                         f"{r['context_tokens_avg']:,.0f}"])
        r0 = next((x for x in runs if x["n"] == n and x.get("ok")), None)
        head = (f"**N = {n:,} writer agents**" + (f" ({r0['facts']} facts, {r0['corrected']} corrected, "
                                                   f"{r0['disputed']} with a wrong claim; {r0['questions']} question "
                                                   f"agents x 8 facts; {r0['writers'] + r0['questions']:,} agents)"
                                                   if r0 else ""))
        parts.append(head + "\n\n" + table(
            ["framework", "accuracy", "goal completion", "coverage", "stale", "wrong", "writers unshared",
             "format repairs / give-ups", "model calls", "context tokens per question"], rows))
    return "\n\n".join(parts)


def loadtest_table(doc) -> str:
    rows = [[r["kind"], r["concurrency"], f"{r['requests_per_s']:.2f}" if r["requests_per_s"] else "-",
             r["input_tokens_per_s"], r["output_tokens_per_s"], r["input_tokens_avg"], r["output_tokens_avg"],
             r["latency_p50_s"], r["latency_p95_s"],
             "-" if r["valid_tool_call_rate"] is None else f"{r['valid_tool_call_rate']:.2f}"] for r in doc["rows"]]
    return table(["requests", "in flight", "requests/s", "input tok/s", "output tok/s", "input tok/req",
                  "output tok/req", "p50 (s)", "p95 (s)", "valid tool call"], rows)


def heldout_table(rows: dict) -> str:
    names = {**NAMES, "polis-before": "Polis, before the fix"}
    seeds = sorted({r["seed"] for rs in rows.values() for r in rs})
    out = []
    for k in ["polis", "polis-before"] + ORDER[1:]:
        rs = rows.get(k)
        if rs:
            by = {r["seed"]: r["accuracy"] for r in rs}
            out.append([names[k]] + [f3(by.get(s)) for s in seeds] + [f3(pooled(rs)), f3(pooled(rs, "goal_completion")),
                       f3(pooled(rs, "coverage")), f3(pooled(rs, "stale_rate")),
                       f"{pooled(rs, 'context_tokens_avg'):,.0f}"])
    return table(["harness"] + [f"seed {s}" for s in seeds] + ["mean accuracy", "goal completion", "coverage", "stale",
                                                                "context tokens per question"], out)


def heldout_large(rd: Path) -> str:
    """The held-out seed at a larger team, run for Polis and the runner-up only."""
    out = []
    for p in sorted((rd / "heldout").glob("goal_n*_seed*.json")):
        doc = json.load(open(p))
        rs = [r for r in doc["runs"] if r.get("ok")]
        if rs:
            out.append(f"**{rs[0]['n']:,} writers, seed {doc['seed']}** (Polis and the closest other harness only)\n\n" + table(
                ["harness", "accuracy", "goal completion", "coverage", "stale", "context tokens per question"],
                [[NAMES[r["fw"]], f3(r["accuracy"]), f3(r["goal_completion"]), f3(r["coverage"]), f3(r["stale_rate"]),
                  f"{r['context_tokens_avg']:,.0f}"] for r in rs]))
    return "\n\n".join(out)


def longmemeval_table(doc) -> str:
    heads = [("session", "whole sessions indexed"), ("turn2session", "turns indexed, session found"),
             ("turn", "turns indexed, exact turn found")]
    parts = []
    for lv, title in heads:
        rows = [[doc["systems"][k].replace("Polis (Engram)", "**Polis (Engram)**")] +
                [f"{doc['overall'][k][f'{lv}/{m}@{n}']:.3f}" for n in (5, 10) for m in ("recall_any", "recall_all", "ndcg_any")]
                for k in ("engram", "bm25", "bm25_official", "langgraph", "recency", "random")]
        parts.append(f"**{title[0].upper() + title[1:]}**\n\n" + table(
            ["system", "any evidence @5", "all evidence @5", "nDCG@5", "any evidence @10", "all evidence @10", "nDCG@10"], rows))
    types = doc["by_type"]
    rows = [[t, v["n"]] + [f"{v[k]['session/recall_all@5']:.3f}" for k in ("engram", "bm25", "bm25_official", "langgraph")]
            for t, v in types.items()]
    parts.append("**All evidence @5 by question type** (whole sessions indexed)\n\n" + table(
        ["type", "questions", "Polis (Engram)", "BM25, same tokenizer", "BM25, its own baseline", "LangGraph store"], rows))
    lo = doc["dataset"]["left_out"]
    parts.append(f"Left out, as the official script does: {lo['abstention']} abstention questions and "
                 f"{lo['no marked user turn']} with no marked user turn. Index: {doc['engram_index']}. Run {doc['utc']}.")
    return "\n\n".join(parts)


def locomo_table(doc) -> str:
    sysd = doc.get("systems") or {}
    cats = sorted({c for v in sysd.values() for c in (v.get("by_category") or {})})
    rows = []
    for k in PUBLIC_NAMES:
        v = sysd.get(k)
        if not v or not v.get("questions"):
            continue
        rows.append([PUBLIC_NAMES[k], v["questions"], f"{v['f1']:.3f} ± {v.get('f1_ci95') or 0:.3f}"] +
                    [f3((v["by_category"].get(c) or {}).get("f1")) for c in cats] +
                    [f"{v['input_tokens_avg']:,.0f}", v["errors"]])
    n = next((v["by_category"] for v in sysd.values() if v.get("by_category")), {})
    return table(["system", "questions", "F1 ± 95%"] + [f"{c} ({n.get(c, {}).get('n', '?')})" for c in cats] +
                 ["input tokens per question", "errors"], rows)


def mab_table(doc, retrieval) -> str:
    sysd = doc.get("systems") or {}
    pools = ("6k", "32k", "262k")

    def cell(v, p):
        r = v.get(p)
        return f"{r['accuracy']:.2f} ± {r['ci95']:.2f}" if r else "does not fit"
    rows = [[PUBLIC_NAMES[k]] + [cell(sysd[k], p) for p in pools] +
            [f"{next(iter(sysd[k].values()))['input_tokens_avg']:,}", sum(r["errors"] for r in sysd[k].values())]
            for k in PUBLIC_NAMES if k in sysd]
    facts = {p: next((v[p]["facts"] for v in sysd.values() if p in v), 0) for p in pools}
    out = table(["system"] + [f"{p} tokens ({facts[p]:,} facts)" for p in pools] + ["input tokens per question (first pool)",
                                                                                   "errors"], rows)
    if retrieval:
        rs = retrieval["systems"]
        rows = [[PUBLIC_NAMES[k]] + [f"{rs[k][p]['answer_in_context']:.2f} in {rs[k][p]['context_tokens_avg']:,} tokens"
                                     if p in rs[k] else "-" for p in pools] for k in PUBLIC_NAMES if k in rs]
        out += ("\n\n**Is the right answer in what memory hands over?** (all 100 questions per pool, no model)\n\n" +
                table(["system"] + [f"{p} tokens" for p in pools], rows))
    return out


def bfcl_table(doc) -> str:
    sysd = doc.get("systems") or {}
    cats = list(doc["sample"])
    rows = [[PUBLIC_NAMES[k], f"{sysd[k]['accuracy']:.2f} ± {sysd[k]['ci95']:.2f}"] +
            [f"{sysd[k]['by_category'][c]:.2f}" for c in cats] + [f"{sysd[k]['input_tokens_avg']:,.0f}", sysd[k]["errors"]]
            for k in PUBLIC_NAMES if k in sysd]
    return table(["system", "right ± 95%"] + [f"{c} ({doc['sample'][c]})" for c in cats] + ["input tokens", "errors"], rows)


def _write(doc: Path, blocks: dict) -> None:
    if not doc.exists():
        return
    body = doc.read_text()
    for name, text in blocks.items():
        s, e = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        if text and s in body and e in body:
            body = body[:body.index(s) + len(s)] + "\n\n" + text + "\n\n" + body[body.index(e):]
    doc.write_text(body)
    print("tables written to", doc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--charts-dir", default=str(DOCS))
    ap.add_argument("--no-doc", action="store_true")
    a = ap.parse_args(argv)
    rd, cd = Path(a.results_dir), Path(a.charts_dir)
    d = {k: _load(rd, f) for k, f in (("load", "loadtest.json"), ("goal", "goal.json"), ("locomo", "locomo_summary.json"),
                                      ("mab", "mab.json"), ("mabr", "mab_retrieval.json"), ("bfcl", "bfcl.json"))}
    if any(x and x.get("note") for x in d.values()) and (cd.resolve() == DOCS.resolve() or not a.no_doc):
        raise SystemExit("plumbing-test results: pass --charts-dir elsewhere and --no-doc")
    lme = _load(MEMORY, "longmemeval.json")
    held = heldout_rows(rd)
    made: list = []
    slm, pub = {}, {}
    if d["load"]:
        made += chart_throughput(d["load"], cd)
        slm["slm-load"] = loadtest_table(d["load"])
    if d["goal"]:
        made += chart_goal_accuracy(d["goal"], cd)
        slm["slm-goal"] = goal_tables(d["goal"])
    if held:
        made += chart_heldout(held, cd)
        slm["slm-heldout"] = "\n\n".join(x for x in (heldout_table(held), heldout_large(rd)) if x)
    if lme:
        made += chart_longmemeval(lme, cd)
        pub["longmemeval"] = longmemeval_table(lme)
    for k, chart, tab in (("locomo", chart_locomo, locomo_table), ("bfcl", chart_bfcl, bfcl_table)):
        if d[k]:
            made += chart(d[k], cd)
            pub[k] = tab(d[k])
    if d["mab"]:
        made += chart_mab(d["mab"], cd)
        pub["mab"] = mab_table(d["mab"], d["mabr"])
    print("charts:", ", ".join(made) or "none")
    if a.no_doc:
        print("\n\n".join([*slm.values(), *pub.values()]))
        return 0
    _write(DOC, slm)
    _write(PUBLIC, pub)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
