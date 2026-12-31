"""Charts and tables of the goal benchmark, from bench/results/goal/<mode>.json.

    /home/claude/benchenv/bin/python -m bench.goal.report full     # or: quick

Charts go to docs/bench/goal_*.png; the tables replace the block between
``<!-- goal-tables:start -->`` and ``<!-- goal-tables:end -->`` in
docs/bench/GOAL.md. Every number is a mean over the seeds that ran (the
tables also give the range when there was more than one seed).
"""

from __future__ import annotations

import json
import statistics
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bench"))
import plotstyle as ps  # noqa: E402

RESULTS = REPO / "bench" / "results" / "goal"
OUT = REPO / "docs" / "bench"
DOC = OUT / "GOAL.md"
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]     # the charts
TABLE_ORDER = ["polis", "polis-noresults", "polis-nodigests", "polis-http", "langgraph", "autogen", "crewai", "agents",
               "opencode", "dsh", "plain"]
NAMES = {"polis": "Polis", "polis-noresults": "Polis, ablation: no result records",
         "polis-nodigests": "Polis, ablation: no digests", "polis-http": "Polis (HTTP)", "langgraph": "LangGraph",
         "autogen": "AutoGen", "crewai": "CrewAI", "agents": "OpenAI Agents SDK", "plain": "Plain asyncio",
         "opencode": "OpenCode", "dsh": "DeepSeek Harness"}
MEMORY = {"polis": "Engram (automatic context + `remember`)",
          "polis-noresults": "Engram with `record_results=False`",
          "polis-nodigests": "Engram, question agents without digests (`engram.digests=False`)",
          "langgraph": "Store (`put`/`search`, hashing-embedder index) + checkpointer",
          "autogen": "`ListMemory` (newest entries that fit)",
          "crewai": "`Memory` (LanceDB, hashing embedder; recall limit 5) + checkpoints",
          "agents": "run context + dynamic instructions; `SQLiteSession` per task",
          "plain": "shared list, newest notes that fit",
          "polis-http": "Engram, as Polis; model over HTTP (`llm_openai`)",
          "opencode": "`instructions` file with the newest notes that fit; session storage",
          "dsh": "`AGENTS.md` with the newest notes that fit (its agent-instructions plugin); session files"}
ps.check_distinct([NAMES[f] for f in ORDER])


def load(mode: str) -> dict:
    return json.load(open(RESULTS / f"{mode}.json"))


def group(doc: dict) -> dict:
    """(fw, n, crash) -> list of ok runs (one per seed)."""
    g = defaultdict(list)
    for r in doc["runs"]:
        if r.get("ok"):
            g[(r["fw"], r["n"], float(r["crash"]))].append(r)
    return g


def failures(doc: dict) -> list:
    return [r for r in doc["runs"] if not r.get("ok")]


def mean(rows: list, key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(vals) if vals else None


def span(rows: list, key: str, nd: int = 3) -> str:
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return "-"
    m = statistics.fmean(vals)
    if len(vals) == 1 or max(vals) == min(vals):
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ({min(vals):.{nd}f}-{max(vals):.{nd}f})"


def note(doc: dict, extra: str = "") -> str:
    m = doc.get("machine", {})
    base = (f"Harness only: the same scripted agent policy in every framework, no LLM calls, no network. "
            f"Memory context budget 1,500 tokens, K = 8 facts per question; mean of seeds {doc.get('seeds')}. "
            f"{m.get('cpu', '?')}, {m.get('cpus', '?')} vCPUs, Python {m.get('python', '?')}.")
    return "\n".join(textwrap.wrap(base + (" " + extra if extra else ""), 150))


# -- charts ---------------------------------------------------------------------------------

def _bars_at(doc, g, n, crash, metric, fname, title, xlabel, fmt="{:.2f}", xmax=1.08, extra=""):
    fws = [fw for fw in ORDER if g.get((fw, n, crash))]
    if not fws:
        return []
    labels = [NAMES[f] for f in fws]
    vals = [mean(g[(f, n, crash)], metric) or 0.0 for f in fws]
    fig, ax = ps.setup(7.8, 4.4)
    ps.bars(ax, labels, vals, fmt=fmt, horizontal=True)
    ps.logo_ticks(ax, labels, axis="y", size=20)
    ax.set_xlim(0, xmax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ps.save(fig, str(OUT / fname), note(doc, extra))
    return [fname]


def chart_accuracy(doc, g) -> list:
    n = max(doc["sizes"])
    return _bars_at(doc, g, n, 0.0, "accuracy", "goal_accuracy.png",
                    f"Answer accuracy with {n:,} writer agents",
                    "share of needed facts answered with the fresh, correct value",
                    extra=f"{n:,} writer agents (clues, corrections, wrong claims) then question agents; "
                          "no crashes.")


def chart_completion(doc, g) -> list:
    n = max(doc["sizes"])
    return _bars_at(doc, g, n, 0.0, "goal_completion", "goal_completion.png",
                    f"Goal completion with {n:,} writer agents",
                    "share of question agents with all 8 facts right (1.0 = goal complete)",
                    extra="A question agent completes its part only when every one of its 8 answers is right.")


def chart_vs_n(doc, g) -> list:
    fig, ax = ps.setup(9.4, 4.6)
    for fw in ORDER:
        pts = [(n, mean(g[(fw, n, 0.0)], "accuracy")) for n in doc["sizes"] if g.get((fw, n, 0.0))]
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ps.line(ax, xs, ys, NAMES[fw], label_end=False)
    from matplotlib.ticker import NullFormatter
    ax.set_xscale("log")
    ax.set_xticks(doc["sizes"])
    ax.set_xticklabels([f"{n:,}" for n in doc["sizes"]])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.05)
    ax.set_xlim(min(doc["sizes"]) * 0.8, max(doc["sizes"]) * 1.25)
    ps.logo_legend(ax, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_xlabel("writer agents N (log scale)")
    ax.set_ylabel("answer accuracy")
    ax.set_title("Answer accuracy as the team grows")
    ps.save(fig, str(OUT / "goal_accuracy_vs_agents.png"), note(doc, "No crashes."))
    return ["goal_accuracy_vs_agents.png"]


def chart_quality(doc, g) -> list:
    n = max(doc["sizes"])
    fws = [fw for fw in ORDER if g.get((fw, n, 0.0))]
    if not fws:
        return []
    labels = [NAMES[f] for f in fws]
    fig, ax0 = ps.setup(12.0, 4.4)
    fig.clf()
    axes = [fig.add_subplot(1, 3, i + 1) for i in range(3)]
    for ax, (metric, title, xl) in zip(axes, (
            ("coverage", "Coverage", "needed facts whose fresh value is in context"),
            ("stale_rate", "Stale values in context", "corrected facts whose old value is in context"),
            ("wrong_rate", "Wrong claims in context", "facts whose rejected wrong value is in context"))):
        ax.set_axisbelow(True)
        ps.bars(ax, labels, [mean(g[(f, n, 0.0)], metric) or 0.0 for f in fws], fmt="{:.2f}", horizontal=True)
        ax.set_xlim(0, 1.2)
        ax.set_title(title)
        ax.set_xlabel(xl, fontsize=8)
        if ax is axes[0]:
            ps.logo_ticks(ax, labels, axis="y", size=18)
        else:
            ax.set_yticklabels([])
    ps.save(fig, str(OUT / "goal_context_quality.png"),
            note(doc, f"{n:,} writer agents, no crashes. Higher coverage is better; lower stale and wrong is better."))
    return ["goal_context_quality.png"]


def chart_crash(doc, g) -> list:
    n = max(doc["sizes"])
    fws = [fw for fw in ORDER if g.get((fw, n, 0.1))]
    if not fws:
        return []
    labels = [NAMES[f] for f in fws]
    fig, ax0 = ps.setup(11.0, 4.4)
    fig.clf()
    a1, a2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    for a in (a1, a2):
        a.set_axisbelow(True)
    lost = [mean(g[(f, n, 0.1)], "facts_lost") or 0.0 for f in fws]
    killed = mean(g[(fws[0], n, 0.1)], "killed") or 0
    ps.bars(a1, labels, lost, fmt="{:.0f}", horizontal=True)
    ps.logo_ticks(a1, labels, axis="y", size=18)
    a1.set_xlim(0, max(max(lost), killed) * 1.2 or 1)
    a1.set_title("Findings lost when agents crash")
    a1.set_xlabel(f"killed tasks whose finding never reached memory (of {killed:.0f} killed)")
    ps.bars(a2, labels, [mean(g[(f, n, 0.1)], "accuracy") or 0.0 for f in fws], fmt="{:.2f}", horizontal=True)
    a2.set_xlim(0, 1.15)
    a2.set_yticklabels([])
    a2.set_title("Answer accuracy with crashes")
    a2.set_xlabel("share of needed facts answered right")
    ps.save(fig, str(OUT / "goal_crash.png"),
            note(doc, f"{n:,} writer agents; 10 % of clue and correction tasks killed right after reading their "
                      "one-time field report, then finished by a successor through each framework's recovery path."))
    return ["goal_crash.png"]


# -- tables ---------------------------------------------------------------------------------

def table(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def tables(doc, g) -> str:
    parts = []
    for n in doc["sizes"]:
        rows = []
        for fw in TABLE_ORDER:
            rs = g.get((fw, n, 0.0))
            if not rs:
                fail = next((r for r in failures(doc) if r["fw"] == fw and r["n"] == n and not r["crash"]), None)
                if fail:
                    rows.append([NAMES[fw], f"did not finish: {fail.get('error')}"] + [""] * 7)
                continue
            rows.append([NAMES[fw], span(rs, "accuracy"), span(rs, "goal_completion"), span(rs, "coverage"),
                         span(rs, "stale_rate"), span(rs, "wrong_rate"), f"{mean(rs, 'memory_tokens_avg'):,.0f}",
                         f"{mean(rs, 'context_tokens_avg'):,.0f}", f"{mean(rs, 'wall_with_startup_s'):.1f}"])
        r0 = g.get(("polis", n, 0.0)) or next((v for k, v in g.items() if k[1] == n), [{}])
        q = r0[0].get("questions", "?")
        parts.append(f"**N = {n:,} writer agents** ({r0[0].get('facts', '?')} facts, "
                     f"{r0[0].get('corrected', '?')} corrected, {r0[0].get('disputed', '?')} with a wrong claim; "
                     f"{q} question agents x 8 facts; {r0[0].get('teams', '?')} teams)\n\n" + table(
                         ["framework", "accuracy", "goal completion", "coverage", "stale", "wrong",
                          "memory tokens", "all context tokens", "wall (s)"], rows))
    crash_rows = []
    for n in doc["sizes"]:
        for fw in TABLE_ORDER:
            rs = g.get((fw, n, 0.1))
            if not rs:
                continue
            crash_rows.append([f"{n:,}", NAMES[fw], f"{mean(rs, 'killed'):.0f}", f"{mean(rs, 'facts_lost'):.1f}",
                               f"{mean(rs, 'reports_reread'):.1f}", span(rs, "accuracy"),
                               span(rs, "goal_completion"), (rs[0].get("notes") or {}).get("crash_recovery", "")])
    parts.append("**Crash variant** (10 % of clue and correction tasks killed after reading their report)\n\n" +
                 table(["N", "framework", "killed", "findings lost", "successors that re-read a gone report",
                        "accuracy", "goal completion", "recovery path"], crash_rows))
    fails = failures(doc)
    if fails:
        parts.append("**Runs that did not finish**: " + "; ".join(
            f"{NAMES.get(r.get('fw'), r.get('fw'))} N={r.get('n')} crash={r.get('crash')} seed={r.get('seed')}: "
            f"{r.get('error')}"
            for r in fails))
    else:
        parts.append(f"Every one of the {len(doc['runs'])} runs finished (no watchdog stops, no errors).")
    rep = doc.get("replaced_failures") or []
    if rep:
        why = sorted({str(r.get("error")) for r in rep})
        parts.append(f"{len(rep)} runs failed at start-up the first time ({'; '.join(why)}: an import error in "
                     f"the `polis` package while other work was editing it; the CrewAI adapter imports Engram's "
                     f"hashing embedder) and were run again with `--retry-failed` at {doc.get('retried_at')}; the "
                     f"failed records are kept in the results file under `replaced_failures`.")
    errs = [(r["fw"], r["n"], r["crash"], r["seed"], r["errors"]) for r in doc["runs"] if r.get("errors")]
    if errs:
        parts.append("**Runs with task errors**: " + "; ".join(f"{NAMES[a]} N={b} crash={c} seed={d}: {e[:2]}"
                                                               for a, b, c, d, e in errs))
    net = sorted({x for r in doc["runs"] for x in (r.get("net_attempts") or [])})
    parts.append("Outbound network attempts recorded by the guard in the Python processes: " +
                 (", ".join(net) if net else "none") + ".")
    for fw in ("opencode", "dsh"):
        rs = [r for r in doc["runs"] if r.get("fw") == fw and (r.get("notes") or {}).get("network") is not None]
        if not rs:
            continue
        att: dict = {}
        socks = set()
        for r in rs:
            for x in r["notes"]["network"].get("proxy_attempts") or []:
                att[x] = att.get(x, 0) + 1
            socks.update(r["notes"]["network"].get("foreign_sockets") or [])
        parts.append(f"{NAMES[fw]} ({len(rs)} runs, one server each): requests its refusing proxy received: " +
                     ("; ".join(f"`{k}` ({v} of {len(rs)} runs)" for k, v in sorted(att.items())) or "none") +
                     "; non-loopback sockets seen: " + (", ".join(sorted(socks)) or "none") + "." +
                     (" The registry request is OpenCode installing `@opencode-ai/plugin` into its config directory "
                      "at start-up (no setting turns it off); it was refused and OpenCode carried on."
                      if any("registry.npmjs.org" in k for k in att) else ""))
    m = doc["machine"]
    pk = doc["packages"]
    parts.append(f"Machine: {m.get('cpu')}, {m.get('cpus')} vCPUs, {m.get('ram_gb')} GB RAM, {m.get('os')}, "
                 f"Python {m.get('python')}. Packages: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v) +
                 f". Run {doc.get('started')} to {doc.get('finished')} ({doc.get('seconds')} s), mode {doc['mode']}, "
                 f"seeds {doc['seeds']}." + (
                     f" The Polis rows (and its ablations) were run again on {doc['polis_rerun'].get('started')} "
                     f"to {doc['polis_rerun'].get('finished')} ({doc['polis_rerun'].get('seconds')} s) on the round-2 "
                     f"code (polis/*.py sha256 {(doc['polis_rerun'].get('polis_source') or {}).get('polis_py_sha256')}); the other frameworks' code did "
                     f"not change and their rows are from the run above." if doc.get("polis_rerun") else ""))
    return "\n\n".join(parts)


# -- before / after (improvement rounds) -----------------------------------------------------

ROUND_KEYS = (("accuracy", "accuracy"), ("goal_completion", "goal completion"), ("coverage", "coverage"),
              ("stale_rate", "stale"), ("wrong_rate", "wrong"), ("memory_tokens_avg", "memory tokens"),
              ("wall_with_startup_s", "wall (s)"))


def _fmt(key: str, v) -> str:
    if v is None:
        return "-"
    if key == "memory_tokens_avg":
        return f"{v:,.0f}"
    if key == "wall_with_startup_s":
        return f"{v:.1f}"
    return f"{v:.3f}"


def rounds_table(doc) -> str:
    """Polis before and after, same seeds: the published round-1 rows, the fresh
    baseline of the tree before round 2 and the published round-2 rows (all three
    from ``bench/results/goal/previous/full.json``), and this run."""
    prev_p = RESULTS / "previous" / "full.json"
    prev = json.load(open(prev_p)) if prev_p.exists() else {}
    earlier = list(prev.get("earlier_polis_runs") or [])
    if prev.get("polis_rerun"):
        pr = prev["polis_rerun"]
        earlier.append({"label": "round 2 (published 2026-12-30)", "started": pr.get("started"),
                        "polis_source": pr.get("polis_source"),
                        "runs": [r for r in prev.get("runs", []) if str(r.get("fw", "")).startswith("polis")]})
    if not earlier:
        return ""
    sets = [(e["label"], group({"runs": e["runs"]})) for e in earlier] + [("this run", group(doc))]
    rows = []
    for crash in doc["crash_fracs"]:
        for fw in ("polis", "polis-noresults", "polis-nodigests"):
            for n in doc["sizes"]:
                for label, g in sets:
                    rs = g.get((fw, n, float(crash)))
                    if not rs:
                        continue
                    rows.append([f"{n:,}", f"{crash:g}", NAMES[fw], label] +
                                [_fmt(k, mean(rs, k)) for k, _ in ROUND_KEYS])
    head = ["N", "crash", "variant", "code"] + [h for _, h in ROUND_KEYS]

    def src(x) -> str:
        x = x or {}
        return f"git {str(x.get('git_head') or '?')[:7]}, polis/*.py sha256 {x.get('polis_py_sha256', '?')}"
    srcs = "; ".join(f"{e['label']}: started {e.get('started')}, {src(e.get('polis_source'))}" for e in earlier)
    return (table(head, rows) + "\n\nMeans of seeds " + str(doc["seeds"]) + ". " + srcs +
            f"; this run: started {doc.get('started')}, {src(doc.get('polis_source'))}. Wall time "
            "includes process start-up; the fresh baseline ran while tests ran on the same machine, and the "
            "published runs shared the machine with other benchmarks.")


def findings(doc, g) -> str:
    """The findings paragraph's numbers, from this run (so they cannot go stale)."""
    n = max(doc["sizes"])
    lo = min(doc["sizes"])

    def m(fw, nn, key, crash=0.0):
        return mean(g.get((fw, nn, crash)) or [], key)

    out = []
    pol = [(nn, c, m("polis", nn, "accuracy", c), m("polis", nn, "goal_completion", c),
            m("polis", nn, "stale_rate", c), m("polis", nn, "wrong_rate", c))
           for nn in doc["sizes"] for c in doc["crash_fracs"]]
    if pol and all(a == 1.0 and gc == 1.0 for _, _, a, gc, _, _ in pol if a is not None):
        stale_wrong = all((st or 0) == 0 and (wr or 0) == 0 for *_, st, wr in pol)
        out.append(f"* **Polis completes the goal at every size, with and without crashes**: accuracy 1.000 and "
                   f"goal completion 1.000 at " + ", ".join(f"{x:,}" for x in doc["sizes"]) +
                   " writers in every seed" + (", with no stale and no wrong value in any question agent's context"
                                                if stale_wrong else "") + ".")
    else:
        out.append("* **Polis**: " + "; ".join(f"N={nn:,} crash={c:g}: accuracy {a:.3f}, goal {gc:.3f}"
                                               for nn, c, a, gc, _, _ in pol if a is not None) + ".")
    rest = [(NAMES[fw], m(fw, n, "accuracy"), m(fw, n, "goal_completion")) for fw in ORDER if fw != "polis"
            and m(fw, n, "accuracy") is not None]
    rest.sort(key=lambda x: -x[1])
    if rest:
        out.append(f"* **At {n:,} writers** the others answer: " +
                   "; ".join(f"{nm} {a:.3f} / {gc:.3f}" for nm, a, gc in rest) + " (accuracy / goal completion).")
    full = [NAMES[fw] for fw in ORDER if fw != "polis" and m(fw, lo, "accuracy") == 1.0]
    if full:
        out.append(f"* **At {lo:,} writers** {', '.join(full)} also answer everything.")
    ab = [(NAMES[fw], m(fw, n, "accuracy"), m(fw, n, "memory_tokens_avg")) for fw in ("polis-noresults",
                                                                                         "polis-nodigests")]
    if all(a is not None for _, a, _ in ab):
        out.append(f"* **Ablations at {n:,} writers**: " + "; ".join(f"{nm}: accuracy {a:.3f}, {t:,.0f} memory tokens"
                                                                     for nm, a, t in ab) +
                   f" (Polis with both: {m('polis', n, 'memory_tokens_avg'):,.0f}).")
    if m("polis-http", n, "accuracy") is not None:
        out.append(f"* **Polis (HTTP)** (the same harness with its OpenAI-compatible adapter on the local stub) "
                   f"answers {m('polis-http', n, 'accuracy'):.3f} / {m('polis-http', n, 'goal_completion'):.3f} at "
                   f"{n:,} writers in {m('polis-http', n, 'wall_with_startup_s'):.1f} s (in process: "
                   f"{m('polis', n, 'wall_with_startup_s'):.1f} s).")
    if doc["crash_fracs"] and max(doc["crash_fracs"]) > 0:
        c = max(doc["crash_fracs"])
        kept = [NAMES[fw] for fw in ORDER + ["polis-http"] if g.get((fw, n, c)) and m(fw, n, "facts_lost", c) == 0]
        lost = [(NAMES[fw], m(fw, n, "facts_lost", c), m(fw, n, "killed", c)) for fw in ORDER
                if g.get((fw, n, c)) and (m(fw, n, "facts_lost", c) or 0) > 0]
        out.append(f"* **Crashes ({c:.0%} of tasks killed after reading their one-time report), {n:,} writers**: "
                   f"no finding lost by {', '.join(kept) or 'none'}; lost by " +
                   (", ".join(f"{nm} ({l:.0f} of {k:.0f})" for nm, l, k in lost) if lost else "none") + ".")
    # where Polis loses: wall time and tokens
    pw = m("polis", n, "wall_with_startup_s")
    faster = [(NAMES[fw], m(fw, n, "wall_with_startup_s")) for fw in ORDER if fw != "polis"
              and m(fw, n, "wall_with_startup_s") is not None and m(fw, n, "wall_with_startup_s") < pw]
    lines = []
    if faster:
        lines.append(f"* **Wall time at {n:,} writers.** Polis {pw:.1f} s; faster: " +
                     ", ".join(f"{nm} {v:.1f} s" for nm, v in sorted(faster, key=lambda x: x[1])) + ". Most of "
                     "Polis's time is the writers' phase: every writer turn rebuilds its automatic memory context, "
                     "and because some agent writes to shared memory between almost any two turns, the context "
                     "cache rarely hits; the other harnesses do no retrieval for writers at all.")
    pt, pc = m("polis", lo, "memory_tokens_avg"), m("polis", lo, "context_tokens_avg")
    fewer = [(NAMES[fw], m(fw, lo, "context_tokens_avg")) for fw in ORDER if fw != "polis"
             and m(fw, lo, "accuracy") == 1.0 and (m(fw, lo, "context_tokens_avg") or 1e9) < pc]
    if fewer and pc:
        lines.append(f"* **Tokens at {lo:,} writers.** Polis sends {pc:,.0f} tokens of context per question agent "
                     f"({pt:,.0f} of them memory) for the same answers as " +
                     ", ".join(f"{nm} ({v:,.0f})" for nm, v in fewer) + ". Causes: the harness's own system "
                     "prompt (environment, tool and subagent rules) and digests filling the budget left over once "
                     "every raw hit is in (the no-digests ablation needs "
                     f"{m('polis-nodigests', lo, 'memory_tokens_avg') or 0:,.0f} memory tokens). For a model that "
                     "is cost and latency, not accuracy.")
    if lines:
        out.append("\n**Where Polis loses.**\n\n" + "\n".join(lines))
    return "\n".join(out)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    mode = argv[0] if argv else "full"
    doc = load(mode)
    g = group(doc)
    made = []
    for fn in (chart_accuracy, chart_completion, chart_vs_n, chart_quality, chart_crash):
        made += fn(doc, g)
    print("charts:", ", ".join(made))
    if DOC.exists():
        text = DOC.read_text()
        a, b = "<!-- goal-tables:start -->", "<!-- goal-tables:end -->"
        if a in text and b in text:
            text = text[:text.index(a) + len(a)] + "\n\n" + tables(doc, g) + "\n\n" + text[text.index(b):]
        a, b = "<!-- goal-rounds:start -->", "<!-- goal-rounds:end -->"
        rt = rounds_table(doc)
        if rt and a in text and b in text:
            text = text[:text.index(a) + len(a)] + "\n\n" + rt + "\n\n" + text[text.index(b):]
        a, b = "<!-- goal-findings:start -->", "<!-- goal-findings:end -->"
        if a in text and b in text:
            text = text[:text.index(a) + len(a)] + "\n\n" + findings(doc, g) + "\n\n" + text[text.index(b):]
        DOC.write_text(text)
        print("tables written to", DOC)
    else:
        print(tables(doc, g))
    return 0


if __name__ == "__main__":
    sys.exit(main())
