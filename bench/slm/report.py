"""Charts and tables of the small-model runs and the public benchmarks.

    python -m bench.slm.report                                 # from bench/results/slm/ and bench/results/memory/
    python -m bench.slm.report --results-dir /tmp/x --charts-dir /tmp/x --no-doc    # a plumbing test

Small model (docs/bench/SLM.md): loadtest.json, goal.json (several worlds). Development runs are in dev/, unused here.
Public benchmarks (docs/bench/PUBLIC.md): longmemeval.json (no model), locomo_summary.json, mab.json,
mab_retrieval.json, bfcl.json, tau.json, research.json (bench/research).
Charts go to docs/bench/fair_*.png and public_*.png; tables replace the marked blocks of the two pages.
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
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain", "search"]
NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI",
         "agents": "OpenAI Agents SDK", "opencode": "OpenCode", "dsh": "DeepSeek Harness", "plain": "Plain asyncio",
         "search": "Keyword search, no harness", "alone": "One search, one answer, no team"}
PUBLIC_NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "openai-agents": "OpenAI Agents SDK",
                "crewai": "CrewAI", "search": "Keyword search, no harness", "full-context": "Full context, no harness", "no-harness": "Model alone, no harness",
                "no-memory": "No memory"}
GREY = {"alone": "#a8a8a8", "search": "#6b6b6b", "full-context": "#8c8c8c", "no-harness": "#8c8c8c", "no-memory": "#c4c4c4"}     # baselines, not harnesses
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


def table(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


# -- charts ---------------------------------------------------------------------------------

def _hbars(ax, keys, vals, names, errs=None, fmt="{:.2f}", logos=True, offs=None):
    """Horizontal bars, best practice of plotstyle, with grey baselines and optional 95% intervals."""
    labels = [names[k] for k in keys]
    cols = [GREY.get(k) or ps.color(names[k].split(",")[0].split(" (")[0]) for k in keys]
    b = ax.barh(range(len(keys)), vals, color=cols, edgecolor=ps.SURFACE, linewidth=2, height=0.64)
    if errs:
        ax.errorbar(vals, range(len(keys)), xerr=errs, fmt="none", ecolor=ps.TEXT_2, elinewidth=1, capsize=3)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(labels if logos else [])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        ax.annotate(fmt.format(v), (v + (errs or offs or [0] * len(vals))[i], i), xytext=(5, 0), textcoords="offset points",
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


MEASURES = (("memory", "clean", "How well the harness manages memory",
             "needed facts in front of the agent, up to date and with nothing outdated or refuted beside them"),
            ("tasks", "goal_completion", "How many tasks get finished",
             "question tasks with all 8 answers right"))


def by_seed(doc: dict) -> dict:
    """(harness, writers) -> its finished runs, one per world."""
    out: dict = {}
    for r in doc.get("runs", []):
        if r.get("ok"):
            out.setdefault((r["fw"], r["n"]), []).append(r)
    return out


def seeds_of(doc: dict) -> str:
    """Every seed in the file; a resumed run's own argument names only the last ones."""
    return ", ".join(dict.fromkeys(str(r["seed"]) for r in doc.get("runs", []) if r.get("ok")))


def mean(rs: list, key: str) -> float:
    return sum(r[key] or 0.0 for r in rs) / len(rs)


def ahead(a: list, b: list, key: str) -> str:
    """Is ``a`` better than ``b``? Only when its worst world beats the other's best one; else the ranges overlap."""
    if min(r[key] for r in a) > max(r[key] for r in b):
        return "ahead"
    if max(r[key] for r in a) < min(r[key] for r in b):
        return "behind"
    return "too close to call"


def charts_goal(doc, out: Path) -> list:
    """One chart per measure, one panel per team size: the mean as a bar, every world as a dot."""
    runs, made = by_seed(doc), []
    sizes = sorted({n for _, n in runs})
    if not sizes:
        return []
    fws = [fw for fw in ORDER if any((fw, n) in runs for n in sizes)]
    for name, key, title, label in MEASURES:
        fig, axes = _panels(len(sizes), 4.2 + 3.0 * len(sizes), 4.9)
        for i, (ax, n) in enumerate(zip(axes, sizes)):
            have = [runs.get((f, n)) or [] for f in fws]
            vals = [mean(rs, key) if rs else 0.0 for rs in have]
            top = [max((r[key] for r in rs), default=0.0) - v for rs, v in zip(have, vals)]
            _hbars(ax, fws, vals, NAMES, logos=i == 0, offs=top)
            for j, rs in enumerate(have):
                ax.plot([r[key] for r in rs], [j] * len(rs), "o", ms=4, color=ps.TEXT, alpha=0.55, mec=ps.SURFACE, mew=0.6)
            ax.set_xlim(0, 1.18)
            ax.set_title(f"{n:,} writer agents", fontsize=11)
        fig.suptitle(title, fontsize=13, x=0.01, ha="left")
        axes[0].set_xlabel(textwrap.fill(label, 60), loc="left")
        r0 = next(iter(runs.values()))[0]
        ps.save(fig, str(out / f"fair_{name}.png"), note(doc, f"Worlds (seeds) {seeds_of(doc)}, the same for every harness; "
                         f"{r0['questions']} question agents x 8 facts each. Bar: mean. Dots: each world. The benchmark was "
                         "designed by Polis's authors, who also wrote every adapter."))
        made.append(f"fair_{name}.png")
    return made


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
    runs = by_seed(doc)
    sizes = sorted({n for _, n in runs})
    rng = lambda rs, k: (f"{mean(rs, k):.2f}" + (f" ({min(r[k] or 0 for r in rs):.2f}-{max(r[k] or 0 for r in rs):.2f})"  # noqa: E731
                                                 if len(rs) > 1 else ""))
    parts = []
    for n in sizes:
        rows, polis = [], runs.get(("polis", n)) or []
        for fw in ORDER:
            rs = runs.get((fw, n))
            if not rs:
                why = next((r.get("skipped") or r.get("error") for r in doc["runs"] if r["fw"] == fw and r["n"] == n), None)
                if why:
                    rows.append([NAMES[fw], f"did not finish: {why}"] + [""] * 9)
                continue
            vs = lambda k: "" if fw == "polis" or not polis else ahead(polis, rs, k)  # noqa: E731, B023
            rows.append([NAMES[fw], rng(rs, "clean"), rng(rs, "coverage"), rng(rs, "stale_rate"), rng(rs, "wrong_rate"),
                         vs("clean"), rng(rs, "goal_completion"), rng(rs, "accuracy"), rng(rs, "filed_right"),
                         vs("goal_completion"), f"{mean(rs, 'context_tokens_avg'):,.0f}"])
        some = next(rs for (f, m), rs in runs.items() if m == n)
        parts.append(f"**{n:,} writer agents, {some[0]['questions']} question agents, {len(some)} worlds**\n\n" + table(
            ["harness", "memory: found and clean", "found", "outdated value shown", "refuted value shown", "Polis is",
             "tasks finished", "answers right", "reports filed right", "Polis is", "context tokens per question"], rows))
    failed = [r for r in doc["runs"] if not r.get("ok")] + (doc.get("replaced_failures") or [])
    parts.append(f"Mean over the worlds, lowest and highest in brackets. \"Ahead\" or \"behind\" only when the two ranges "
                 f"do not overlap. Runs that failed or were skipped: {len(failed)}" +
                 (": " + "; ".join(f"{NAMES.get(r['fw'], r['fw'])} N={r['n']} seed {r.get('seed')} "
                                   f"({str(r.get('skipped') or r.get('error'))[:80]})" for r in failed) if failed else "") + ".")
    return "\n\n".join(parts)


def setups_table(dev: Path) -> str:
    """Every setup tried (bench/goal/setups.py) with its result on the tuning world."""
    from bench.goal.setups import CHOSEN, SETUPS
    doc = _load(dev, "tuning.json")
    if not doc:
        return ""
    rows = []
    for fw in ORDER:
        for name, what in SETUPS[fw].items():
            r = next((r for r in doc["runs"] if r.get("ok") and r["fw"] == f"{fw}@{name}"), None)
            pick = "**used**" if CHOSEN[fw] == name else ""
            rows.append([NAMES[fw], what, f3(r["coverage"]) if r else "-", f3(r["accuracy"]) if r else "not run", pick])
    return table(["harness", "setup", "found", "answers right", ""], rows) + "\n\n" + doc.get("about", "")


def loadtest_table(doc) -> str:
    rows = [[r["kind"], r["concurrency"], f"{r['requests_per_s']:.2f}" if r["requests_per_s"] else "-",
             r["input_tokens_per_s"], r["output_tokens_per_s"], r["input_tokens_avg"], r["output_tokens_avg"],
             r["latency_p50_s"], r["latency_p95_s"],
             "-" if r["valid_tool_call_rate"] is None else f"{r['valid_tool_call_rate']:.2f}"] for r in doc["rows"]]
    return table(["requests", "in flight", "requests/s", "input tok/s", "output tok/s", "input tok/req",
                  "output tok/req", "p50 (s)", "p95 (s)", "valid tool call"], rows)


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


RESEARCH_SETS = {"hotpot": "HotpotQA (2 steps)", "musique": "MuSiQue (2 to 4 steps)"}


def research_runs(doc: dict) -> dict:
    """(question set, harness) -> its finished runs, one per question sample."""
    out: dict = {}
    for r in doc.get("runs", []):
        if r.get("ok"):
            out.setdefault((r["set"], r["fw"].split("@")[0]), []).append(r)
    return out


def chart_research(doc, out: Path) -> list:
    runs = research_runs(doc)
    sets = [s for s in RESEARCH_SETS if any(k[0] == s for k in runs)]
    if not sets:
        return []
    fws = [f for f in [*ORDER, "alone"] if any((s, f) in runs for s in sets)]
    fig, axes = _panels(len(sets), 4.2 + 3.4 * len(sets), 5.2)
    for i, (ax, s) in enumerate(zip(axes, sets)):
        have = [runs.get((s, f)) or [] for f in fws]
        vals = [mean(rs, "f1") if rs else 0.0 for rs in have]
        top = [max((r["f1"] for r in rs), default=0.0) - v for rs, v in zip(have, vals)]
        _hbars(ax, fws, vals, NAMES, logos=i == 0, offs=top)
        for j, rs in enumerate(have):
            ax.plot([r["f1"] for r in rs], [j] * len(rs), "o", ms=4, color=ps.TEXT, alpha=0.55, mec=ps.SURFACE, mew=0.6)
        ax.set_xlim(0, max(0.1, max(v + t for v, t in zip(vals, top)) * 1.25))
        ax.set_title(RESEARCH_SETS[s], fontsize=11)
        ax.set_xlabel("official answer F1 (0 to 1)")
    fig.suptitle("Deep research in a team", fontsize=13, x=0.01, ha="left")
    ps.save(fig, str(out / "public_research.png"), note(doc, f"Question samples (seeds) {seeds_of(doc)}, {doc['projects']} questions "
                                                             "each, the same for every harness. Bar: mean. Dots: each sample."))
    return ["public_research.png"]


def research_tables(doc) -> str:
    runs, parts = research_runs(doc), []
    rng = lambda rs, k: (f"{mean(rs, k):.2f}" + (f" ({min(r[k] or 0 for r in rs):.2f}-{max(r[k] or 0 for r in rs):.2f})"  # noqa: E731
                                                 if len(rs) > 1 else "")) if any(r[k] is not None for r in rs) else "-"
    for s, title in RESEARCH_SETS.items():
        rows, polis = [], runs.get((s, "polis")) or []
        for fw in [*ORDER, "alone"]:
            rs = runs.get((s, fw))
            if not rs:
                continue
            vs = lambda k: "" if fw in ("polis", "alone") or not polis else ahead(polis, rs, k)  # noqa: E731, B023
            team = fw != "alone"
            rows.append([NAMES[fw], rng(rs, "f1"), rng(rs, "em"), vs("f1"), rng(rs, "support_read"),
                         rng(rs, "findings_kept") if team else "-", rng(rs, "support_in_context") if team else "-",
                         vs("findings_kept"), rng(rs, "unsupported"), f"{mean(rs, 'context_tokens_avg'):,.0f}"])
        if rows:
            some = next(rs for (x, _), rs in runs.items() if x == s)
            parts.append(f"**{title}: {len(some)} samples of {doc['projects']} questions, {some[0]['documents']:,} documents**\n\n" + table(
                ["harness", "answer F1", "exactly right", "Polis is", "right evidence read", "memory: own findings at hand",
                 "right evidence at hand", "Polis is", "answers nobody read", "context tokens"], rows))
    failed = [r for r in doc["runs"] if not r.get("ok")] + (doc.get("replaced_failures") or [])
    errors = sum(r.get("n_errors") or 0 for r in doc["runs"])
    parts.append(f"Mean over the samples, lowest and highest in brackets. Runs that failed: {len(failed)}. Agents that failed inside "
                 f"a finished run: {errors}.")
    return "\n\n".join(parts)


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
                                      ("mab", "mab.json"), ("mabr", "mab_retrieval.json"), ("bfcl", "bfcl.json"),
                                      ("research", "research.json"))}
    if any(x and x.get("note") for x in d.values()) and (cd.resolve() == DOCS.resolve() or not a.no_doc):
        raise SystemExit("plumbing-test results: pass --charts-dir elsewhere and --no-doc")
    lme = _load(MEMORY, "longmemeval.json")
    made: list = []
    slm, pub = {}, {}
    if d["load"]:
        made += chart_throughput(d["load"], cd)
        slm["slm-load"] = loadtest_table(d["load"])
    if d["goal"]:
        made += charts_goal(d["goal"], cd)
        slm["slm-goal"] = goal_tables(d["goal"])
    slm["slm-setups"] = setups_table(rd / "dev")
    if lme:
        made += chart_longmemeval(lme, cd)
        pub["longmemeval"] = longmemeval_table(lme)
    for k, chart, tab in (("locomo", chart_locomo, locomo_table), ("bfcl", chart_bfcl, bfcl_table),
                            ("research", chart_research, research_tables)):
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
