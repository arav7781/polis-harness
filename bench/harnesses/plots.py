"""Charts for the harness comparison, from bench/results/harnesses/*.json.

    python -m bench.harnesses.plots

Uses bench/plotstyle.py (fixed colour per system, Polis first, one y-axis,
log x for N, value labels on bars, a footnote with what was measured).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bench"))
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = REPO / "bench" / "results" / "harnesses"
OUT = REPO / "docs" / "bench"
NAMES = {"polis": "Polis", "polis-core": "Polis (core bundle)", "polis-http": "Polis (HTTP)", "langgraph": "LangGraph",
         "autogen": "AutoGen", "crewai": "CrewAI", "agents": "OpenAI Agents SDK", "plain": "Plain asyncio",
         "opencode": "OpenCode", "dsh": "DeepSeek Harness"}
#: Polis's variants share Polis's colour (bars) and are dashed (lines)
COLOR_OF = {"polis-core": "polis", "polis-http": "polis"}
ORDER = ["polis", "polis-http", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]
ps.check_distinct([NAMES[COLOR_OF.get(f, f)] for f in ORDER])


def _line(ax, fw, xs, ys):
    ps.line(ax, xs, ys, NAMES[fw], label_end=False, color_of=NAMES[COLOR_OF.get(fw, fw)],
            **({"linestyle": "--"} if fw in COLOR_OF else {}))
#: each system's logo next to its name (bench/logos, see its NOTICE.md); set False for plain labels
LOGOS = True


def load(name: str):
    p = RESULTS / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def note(extra: str = "") -> str:
    m = (load("machine") or {}).get("machine", {})
    base = (f"Harness only: deterministic scripted model, no LLM calls. {m.get('cpu', '?')}, "
            f"{m.get('cpus', '?')} vCPUs, {m.get('ram_gb', '?')} GB, Python {m.get('python', '?')}.")
    import textwrap
    return "\n".join(textwrap.wrap(base + (" " + extra if extra else ""), 150))


def _multi(n: int, width: float = 10.0, height: float = 4.2):
    fig, ax = ps.setup(width, height)
    fig.clf()
    axes = [fig.add_subplot(1, n, i + 1) for i in range(n)]
    for a in axes:
        a.set_axisbelow(True)
    return fig, axes


def scale_charts() -> list[str]:
    d = load("scale")
    if not d:
        return []
    made = []
    for metric, fname, ylab, title in (
            ("wall_s", "scale_wall_time.png", "wall time (s, log scale)", "Wall time for N concurrent agents"),
            ("peak_rss_mb", "scale_memory.png", "peak RSS (MB, log scale)", "Peak memory for N concurrent agents")):
        fig, ax = ps.setup(7.6, 4.4)
        for fw in ORDER:
            done = [r for r in d["results"].get(fw, []) if r.get("ok")]
            rows = [r for r in done if not r.get("failures") and not r.get("wrong")]      # a wrong answer isn't a finished run
            if not rows:
                continue
            xs = [r["n"] for r in rows]
            ys = [r[metric] for r in rows]
            _line(ax, fw, xs, ys)
            bad = next((r for r in done if r not in rows), None)
            if bad:
                ax.annotate(f"wrong answers from N={bad['n']:,}", (xs[-1], ys[-1]), xytext=(-4, 9) if xs[-1] < 5000 else (6, 5),
                            textcoords="offset points", ha="right" if xs[-1] < 5000 else "left", va="bottom", fontsize=8,
                            color=ps.TEXT_2)
            stop = next((r for r in d["results"].get(fw, []) if not r.get("ok") and r.get("stopped")), None)
            if stop:   # say where a framework hit the 10 min / 12 GB limit
                ax.annotate(f"N={stop['n']:,}: {stop['stopped']}", (xs[-1], ys[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=ps.TEXT_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("concurrent agents N (log scale)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        (ps.logo_legend(ax, loc="upper left") if LOGOS else ax.legend(loc="upper left"))
        ps.save(fig, str(OUT / fname), note("Each agent: 2 model calls (50 ms each) + 1 tool call; all N "
                                            "started at once. Solid: model in process. Dashed Polis (HTTP), "
                                            "OpenCode and DeepSeek Harness: the same scripted model behind a local HTTP stub. "
                                            + ("OpenCode's and DeepSeek Harness's memory is their server process plus the SDK driver."
                                               if metric == "peak_rss_mb" else "")))
        made.append(fname)
    return made


def overhead_chart() -> list[str]:
    d = load("overhead")
    if not d:
        return []
    fws = [fw for fw in ["polis", "polis-core", "polis-http", "langgraph", "autogen", "crewai", "agents", "opencode",
                         "dsh", "plain"] if d["results"].get(fw, {}).get("ok")]
    fig, (a1, a2) = _multi(2, 11.0, 4.6)
    labels = [NAMES[f] for f in fws]
    systems = [NAMES[COLOR_OF.get(f, f)] for f in fws]
    v1 = [d["results"][f]["tools_1"]["summary"]["median"] * 1000 for f in fws]
    v2 = [d["results"][f]["per_step_s"] * 1000 for f in fws]
    ps.bars(a1, labels, v1, systems=systems, fmt="{:.2f}", horizontal=True)
    if LOGOS:
        ps.logo_ticks(a1, systems, axis="y", size=18)
    a1.set_title("One agent run (ms, median)")
    a1.set_xlabel("ms per run: model, tool, model")
    ps.bars(a2, labels, v2, systems=systems, fmt="{:.2f}", horizontal=True)
    a2.set_title("Each extra step (ms)")
    a2.set_xlabel("ms per extra model call + tool call")
    a2.set_yticklabels([])
    ps.save(fig, str(OUT / "overhead.png"), note(f"0 ms model latency, {d['runs']} sequential runs after 10 "
                                                 "warm-up runs; extra step = (10-tool run - 1-tool run) / 9. "
                                                 "Polis (HTTP), OpenCode and DeepSeek Harness: every model call over HTTP to "
                                                 "a local stub (the last two's tool calls too, over MCP)."))
    return ["overhead.png"]


def fanout_chart() -> list[str]:
    d = load("fanout")
    if not d:
        return []
    fig, ax = ps.setup(7.6, 4.4)
    for fw in ORDER:
        rows = [r for r in d["results"].get(fw, []) if r.get("ok")]
        if rows:
            _line(ax, fw, [r["k"] for r in rows], [r["wall_s"] for r in rows])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sub-agents K (log scale)")
    ax.set_ylabel("wall time (s, log scale)")
    ax.set_title("One parent fans out to K sub-agents and merges")
    (ps.logo_legend(ax, loc="upper left") if LOGOS else ax.legend(loc="upper left"))
    ps.save(fig, str(OUT / "fanout.png"), note("50 ms model latency; each child 2 model calls + 1 tool call; "
                                               "every run returned all K correct answers unless the table says so."))
    return ["fanout.png"]


def lost_updates_chart() -> list[str]:
    d = load("contention")
    if not d:
        return []
    n = max(d["sizes"])
    best_mode = {"polis": "crdt", "langgraph": "reducer", "autogen": "memory", "crewai": "lock", "agents": "lock",
                 "plain": "lock", "opencode": "lock", "dsh": "lock"}
    fig, (a1, a2) = _multi(2, 11.0, 4.6)
    for ax, kind, title in ((a1, "naive", f"Naive read-modify-write, N = {n:,}"),
                            (a2, "best", f"Best primitive, N = {n:,}")):
        labels, vals, systems, notes = [], [], [], []
        for fw in ORDER:
            if fw not in best_mode:
                continue
            mode = "naive" if kind == "naive" else best_mode[fw]
            row = next((r for r in d["results"].get(fw, []) if r.get("mode") == mode and r.get("n") == n), None)
            if row is None or not row.get("ok"):
                continue
            labels.append(NAMES[fw] + (" (LWW key)" if fw == "polis" and kind == "naive" else
                                       " (CRDT)" if fw == "polis" else ""))
            systems.append(NAMES[fw])
            vals.append(row["lost_counter"] if row.get("lost_counter") is not None else 0)
        ps.bars(ax, labels, vals, systems=systems, fmt="{:,.0f}", horizontal=True)
        if LOGOS and ax is a1:
            ps.logo_ticks(ax, systems, axis="y", size=18)
        ax.set_title(title)
        ax.set_xlabel("lost updates (of N)")
        ax.set_xlim(0, n * 1.15)
        if ax is a2:
            ax.set_yticklabels([])
    ps.save(fig, str(OUT / "lost_updates.png"),
            note("10 ms model latency, all N agents start at once. Naive: read tool, model turn, write tool. "
                 "Best: Polis Engram CRDT, LangGraph reducers, AutoGen ListMemory, others (CrewAI, Agents SDK, "
                 "OpenCode, DeepSeek Harness, plain) a lock in application code."))
    return ["lost_updates.png"]


def crash_chart() -> list[str]:
    d = load("crash")
    if not d:
        return []
    fig, (a1, a2) = _multi(2, 11.0, 4.6)
    labels, twice, restart, ref, systems = [], [], [], [], []
    for fw in ORDER:
        rows = d["results"].get(fw) or []
        if not rows:
            continue
        labels.append(NAMES[fw])
        systems.append(NAMES[fw])
        twice.append(sum(r["done_twice"] for r in rows) / len(rows))
        restart.append(sum(r["restart_to_finish_s"] for r in rows) / len(rows))
        ref.append(sum(r["reference_s"] for r in rows) / len(rows))
    ps.bars(a1, labels, twice, systems=systems, fmt="{:.1f}", horizontal=True)
    if LOGOS:
        ps.logo_ticks(a1, systems, axis="y", size=18)
    a1.set_title("Tasks done twice after a crash")
    a1.set_xlabel(f"tasks whose side effect ran twice (of {d['tasks']}, mean of {d['reps']})")
    ps.bars(a2, labels, restart, systems=systems, fmt="{:.1f}", horizontal=True)
    a2.set_title("Restart to finish (s)")
    a2.set_xlabel("seconds from restart to job done (mean)")
    a2.set_yticklabels([])
    lost = sum(r["lost"] for rows in d["results"].values() for r in rows)
    wrong = sum(r["wrong"] for rows in d["results"].values() for r in rows)
    ps.save(fig, str(OUT / "crash_recovery.png"),
            note(f"{d['tasks']}-task job, {d['conc']} at a time, 50 ms model; SIGKILL when half the tasks had run "
                 f"their tool, then the same command again. Lost tasks over all runs: {lost}; wrong answers: {wrong}."))
    return ["crash_recovery.png"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    for fn in (scale_charts, overhead_chart, fanout_chart, lost_updates_chart, crash_chart):
        made += fn()
    print("charts:", ", ".join(made))
    return 0


if __name__ == "__main__":
    sys.exit(main())
