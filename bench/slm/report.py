"""Charts and tables of the small-model runs.

    python -m bench.slm.report                                 # from bench/results/slm/
    python -m bench.slm.report --results-dir /tmp/x --charts-dir /tmp/x --no-doc    # a plumbing test

Reads loadtest.json, goal.json and locomo_summary.json (whichever exist). Charts go to
docs/bench/slm_*.png; the tables replace the block between ``<!-- slm-tables:start -->`` and
``<!-- slm-tables:end -->`` in docs/bench/SLM.md. Results from the stub server (a plumbing test)
are refused for docs/bench.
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
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "plain"]
NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI",
         "agents": "OpenAI Agents SDK", "plain": "Plain asyncio"}
LOCOMO_NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "openai-agents": "OpenAI Agents SDK",
                "crewai": "CrewAI", "full-context": "Full context (cut)", "no-memory": "No memory"}


def _load(d: Path, name: str):
    p = d / name
    return json.load(open(p)) if p.exists() else None


def model_label(doc: dict) -> str:
    det = (doc.get("server") or {}).get("details") or {}
    bits = [doc.get("model", "?").partition("/")[2]]
    if det.get("parameter_size"):
        bits.append(det["parameter_size"])
    if det.get("quantization"):
        bits.append(det["quantization"])
    return ", ".join(bits)


def note(doc: dict, extra: str = "") -> str:
    m = doc.get("machine", {})
    base = (f"Small language model {model_label(doc)} on a local Ollama server, temperature 0, the same prompts "
            f"and tools in every framework; {m.get('cpu', '?')}, {m.get('cpus', '?')} vCPUs, no GPU. Not frontier-"
            f"model results.")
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

def chart_goal_accuracy(doc, out: Path) -> list:
    runs = ok_runs(doc)
    common = [n for n in sorted({n for _, n in runs}) if sum((fw, n) in runs for fw in ORDER) >= 3]
    if not common:
        return []
    n = max(common)
    fws = [fw for fw in ORDER if (fw, n) in runs]
    labels = [NAMES[f] for f in fws]
    fig, ax = ps.setup(7.8, 4.4)
    ps.bars(ax, labels, [runs[(f, n)]["accuracy"] or 0.0 for f in fws], fmt="{:.2f}", horizontal=True)
    ps.logo_ticks(ax, labels, axis="y", size=20)
    ax.set_xlim(0, 1.08)
    ax.set_title(f"Answer accuracy with a small model, {n:,} writer agents")
    ax.set_xlabel("share of needed facts answered with the fresh, correct value")
    ps.save(fig, str(out / "slm_goal_accuracy.png"), note(doc))
    return ["slm_goal_accuracy.png"]


def chart_goal_vs_n(doc, out: Path) -> list:
    runs = ok_runs(doc)
    sizes = sorted({n for _, n in runs})
    if len(sizes) < 2:
        return []
    from matplotlib.ticker import NullFormatter
    fig, ax = ps.setup(9.4, 4.6)
    for fw in ORDER:
        pts = [(n, runs[(fw, n)]["accuracy"]) for n in sizes if (fw, n) in runs]
        if pts:
            ps.line(ax, [p[0] for p in pts], [p[1] for p in pts], NAMES[fw], label_end=False)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n:,}" for n in sizes])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.05)
    ps.logo_legend(ax, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_xlabel("writer agents N (log scale)")
    ax.set_ylabel("answer accuracy")
    ax.set_title("Accuracy as the team grows, small model")
    ps.save(fig, str(out / "slm_goal_accuracy_vs_agents.png"), note(doc))
    return ["slm_goal_accuracy_vs_agents.png"]


def chart_tool_calls(doc, out: Path) -> list:
    runs = ok_runs(doc)
    fws = [fw for fw in ORDER if any(f == fw for f, _ in runs)]
    if not fws:
        return []
    labels, vals = [], []
    for fw in fws:
        rs = [r for (f, _), r in runs.items() if f == fw]
        writers = sum(r["writers"] for r in rs)
        unshared = sum(r["tasks_unshared"] for r in rs)
        labels.append(NAMES[fw])
        vals.append(unshared / writers if writers else 0.0)
    fig, ax = ps.setup(7.8, 4.0)
    ps.bars(ax, labels, vals, fmt="{:.1%}", horizontal=True)
    ps.logo_ticks(ax, labels, axis="y", size=20)
    ax.set_xlim(0, max(0.05, max(vals) * 1.25))
    ax.set_title("Writer agents whose finding never reached memory")
    ax.set_xlabel("share of writer tasks, all sizes (tool-call failures, give-ups, step limits)")
    ps.save(fig, str(out / "slm_goal_unshared.png"), note(doc))
    return ["slm_goal_unshared.png"]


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


def chart_locomo(doc, out: Path) -> list:
    sysd = {k: v for k, v in (doc.get("systems") or {}).items() if v.get("questions")}
    if not sysd:
        return []
    names = [k for k in LOCOMO_NAMES if k in sysd]
    labels = [LOCOMO_NAMES[k] for k in names]
    fig, ax = ps.setup(7.8, 3.8)
    vals = [sysd[k]["f1"] for k in names]
    grey = {"full-context": "#8c8c8c", "no-memory": "#c4c4c4"}        # baselines, as in bench/official/report.py
    cols = [grey.get(k) or ps.color(LOCOMO_NAMES[k]) for k in names]
    b = ax.barh(labels, vals, color=cols, edgecolor=ps.SURFACE, linewidth=2, height=0.62)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for rect, v in zip(b, vals):
        ax.annotate(f"{v:.3f}", (rect.get_width(), rect.get_y() + rect.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=ps.TEXT)
    ps.logo_ticks(ax, labels, axis="y", size=20)
    ax.set_xlim(0, max(0.1, max(sysd[k]["f1"] for k in names) * 1.25))
    ax.set_title(f"LoCoMo QA, official F1, small model ({doc.get('questions')} questions)")
    ax.set_xlabel("F1 (official LoCoMo scoring)")
    ps.save(fig, str(out / "slm_locomo_f1.png"), note(doc, f"Conversations {', '.join(doc.get('conversations', []))}."))
    return ["slm_locomo_f1.png"]


# -- tables ---------------------------------------------------------------------------------

def goal_tables(doc) -> str:
    runs = doc.get("runs", [])
    sizes = sorted({r["n"] for r in runs})
    parts = []
    for n in sizes:
        rows = []
        for fw in ORDER:
            r = next((x for x in runs if x["fw"] == fw and x["n"] == n), None)
            if r is None:
                continue
            if not r.get("ok"):
                rows.append([NAMES[fw], "skipped: " + r["skipped"] if r.get("skipped") else
                             f"did not finish: {r.get('error')}"] + [""] * 10)
                continue
            m = r.get("model") or {}
            rows.append([NAMES[fw], f3(r["accuracy"]), f3(r["goal_completion"]), f3(r["coverage"]),
                         f3(r["stale_rate"]), f3(r["wrong_rate"]), f"{r['tasks_unshared']:,}",
                         f"{m.get('repairs', 0):,} / {m.get('writer_gave_up_format', 0):,}",
                         f"{m.get('model_calls', 0):,}",
                         f"{(m.get('input_tokens', 0) + m.get('output_tokens', 0)):,}",
                         f"{r['wall_with_startup_s']:.0f}"])
        r0 = next((x for x in runs if x["n"] == n and x.get("ok")), None)
        head = (f"**N = {n:,} writer agents**" + (f" ({r0['facts']} facts, {r0['corrected']} corrected, "
                                                   f"{r0['disputed']} with a wrong claim; {r0['questions']} question "
                                                   f"agents x 8 facts; {r0['writers'] + r0['questions']:,} agents)"
                                                   if r0 else ""))
        parts.append(head + "\n\n" + table(
            ["framework", "accuracy", "goal completion", "coverage", "stale", "wrong", "writers unshared",
             "format repairs / give-ups", "model calls", "tokens (in+out)", "wall (s)"], rows))
    return "\n\n".join(parts)


def loadtest_table(doc) -> str:
    rows = [[r["kind"], r["concurrency"], f"{r['requests_per_s']:.2f}" if r["requests_per_s"] else "-",
             r["input_tokens_per_s"], r["output_tokens_per_s"], r["input_tokens_avg"], r["output_tokens_avg"],
             r["latency_p50_s"], r["latency_p95_s"],
             "-" if r["valid_tool_call_rate"] is None else f"{r['valid_tool_call_rate']:.2f}"] for r in doc["rows"]]
    return table(["requests", "in flight", "requests/s", "input tok/s", "output tok/s", "input tok/req",
                  "output tok/req", "p50 (s)", "p95 (s)", "valid tool call"], rows)


def locomo_table(doc) -> str:
    sysd = doc.get("systems") or {}
    cats = sorted({c for v in sysd.values() for c in (v.get("by_category") or {})})
    rows = []
    for k in LOCOMO_NAMES:
        v = sysd.get(k)
        if not v or not v.get("questions"):
            continue
        rows.append([LOCOMO_NAMES[k], v["questions"], f3(v["f1"])] +
                    [f3((v["by_category"].get(c) or {}).get("f1")) for c in cats] +
                    [f"{v['input_tokens_avg']:,.0f}", v["errors"], f"{v['seconds']:.0f}"])
    return table(["system", "questions", "F1"] + cats + ["input tokens / question", "errors", "wall (s)"], rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--charts-dir", default=str(DOCS))
    ap.add_argument("--no-doc", action="store_true")
    a = ap.parse_args(argv)
    rd, cd = Path(a.results_dir), Path(a.charts_dir)
    docs = {k: _load(rd, f) for k, f in (("load", "loadtest.json"), ("goal", "goal.json"),
                                         ("locomo", "locomo_summary.json"))}
    if any(d and d.get("note") for d in docs.values()) and (cd.resolve() == DOCS.resolve() or not a.no_doc):
        raise SystemExit("plumbing-test results: pass --charts-dir elsewhere and --no-doc")
    made, parts = [], []
    if docs["load"]:
        made += chart_throughput(docs["load"], cd)
        parts.append("### Server throughput\n\n" + loadtest_table(docs["load"]))
    if docs["goal"]:
        for fn in (chart_goal_accuracy, chart_goal_vs_n, chart_tool_calls):
            made += fn(docs["goal"], cd)
        parts.append("### Goal benchmark\n\n" + goal_tables(docs["goal"]))
    if docs["locomo"]:
        made += chart_locomo(docs["locomo"], cd)
        parts.append("### LoCoMo QA\n\n" + locomo_table(docs["locomo"]))
    print("charts:", ", ".join(made) or "none")
    text = "\n\n".join(parts)
    if not a.no_doc and DOC.exists():
        body = DOC.read_text()
        s, e = "<!-- slm-tables:start -->", "<!-- slm-tables:end -->"
        if s in body and e in body:
            DOC.write_text(body[:body.index(s) + len(s)] + "\n\n" + text + "\n\n" + body[body.index(e):])
            print("tables written to", DOC)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
