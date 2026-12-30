"""Charts for the memory benchmarks, drawn from the JSON in bench/results/memory/.

Colour scheme (on top of bench/plotstyle.py's fixed slots): Engram takes the
Polis colour and its ablations the same colour with a dashed or dotted line
(or hatched bars); BM25 and "flat notes + BM25" take the BM25 colour; random
and "no memory" take the No-memory colour; recency and "flat notes (newest)"
are a neutral grey reference. Engine micro-benchmarks compare settings of
one system, so they use shades of the Polis colour.
"""

from __future__ import annotations

import os

from bench import plotstyle as ps

from .common import CHARTS, machine_note, read_json

BLUE = ps.color("Polis")
BM25C = ps.color("BM25")
NONEC = ps.color("No memory")
GREY = "#8c8c8c"
SHADES = ["#9cc3f0", "#257de0", "#0d3f78"]          # light, base, dark Polis blue

STYLE = {
    "engram": dict(color=BLUE, ls="-"),
    "engram_digests": dict(color=BLUE, ls="--"),
    "engram_no_entities": dict(color=BLUE, ls=(0, (1, 1.5))),
    "engram_lexical": dict(color=BLUE, ls="--"),
    "engram_vector": dict(color=BLUE, ls=":"),
    "engram_rank_plain_pack": dict(color=BLUE, ls="-."),
    "bm25": dict(color=BM25C, ls="-"),
    "recency": dict(color=GREY, ls="-"),
    "random": dict(color=NONEC, ls="-"),
    "flat": dict(color=GREY, ls="-"),
    "flat_search": dict(color=BM25C, ls="-"),
    "none": dict(color=NONEC, ls="-"),
}


def _line(ax, x, y, key, label, values=None, fmt="{:.2f}"):
    """A series in its fixed style; ``values`` = "above" / "below" puts a value label at each point."""
    st = STYLE.get(key, dict(color=BLUE, ls="-"))
    ax.plot(x, y, color=st["color"], ls=st["ls"], marker="o", markersize=7, markeredgecolor=ps.SURFACE,
            markeredgewidth=1.5, lw=2, label=label)
    if values:
        off = 7 if values == "above" else -12
        for xi, yi in zip(x, y):
            ax.annotate(fmt.format(yi), (xi, yi), xytext=(0, off), textcoords="offset points", ha="center",
                        fontsize=7.5, color=ps.TEXT)


def _end_labels(ax, items, gap=0.05):
    """Direct labels at line ends, nudged apart vertically (gap in axis fraction)."""
    import math
    log = ax.get_yscale() == "log"
    tf = (lambda v: math.log10(v)) if log else (lambda v: v)
    inv = (lambda v: 10 ** v) if log else (lambda v: v)
    lo, hi = (tf(v) for v in ax.get_ylim())
    span = (hi - lo) or 1.0
    items = sorted(items, key=lambda t: -t[2])
    ys: list[float] = []
    for label, x, y in items:
        f = (tf(y) - lo) / span
        if ys and ys[-1] - f < gap:
            f = ys[-1] - gap
        ys.append(f)
        ax.annotate(label, (x, y), xytext=(x, inv(lo + f * span)), textcoords="data", va="center", fontsize=8.5,
                    color=ps.TEXT)


def _shift(ax, x, frac=1.12):
    """An x position a little right of ``x`` on a log or linear axis."""
    return x * frac if ax.get_xscale() == "log" else x + (ax.get_xlim()[1] - ax.get_xlim()[0]) * (frac - 1) / 3


def _note(what: str) -> str:
    return f"{what}\n{machine_note()}"


def _out(name: str) -> str:
    os.makedirs(CHARTS, exist_ok=True)
    return os.path.join(CHARTS, name)


# -- LoCoMo -----------------------------------------------------------------------------------

def locomo(r: dict) -> list[str]:
    made = []
    o = r["overall_answerable"]
    labels = r["systems"]
    ks = [1, 5, 10, 20]
    n = o["n_questions"]

    # recall@k
    fig, ax = ps.setup(7.6, 4.4)
    order = ["engram", "engram_lexical", "bm25", "engram_vector", "recency", "random"]
    for s in order:
        _line(ax, ks, [o["rank"][s][f"r@{k}"] for k in ks], s, labels[s],
              values={"engram": "above", "bm25": "below"}.get(s))
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlim(0.8, 70)
    ax.set_ylim(0, 1)
    _end_labels(ax, [(labels[s], _shift(ax, 20), o["rank"][s]["r@20"]) for s in order])
    ax.set_xlabel("k (turns retrieved)")
    ax.set_ylabel("evidence recall@k (turn level)")
    ax.set_title("LoCoMo: share of evidence turns in the top k")
    ax.legend(loc="upper left", ncol=2)
    ps.save(fig, _out("locomo_recall_at_k.png"),
            _note(f"LoCoMo, {n:,} answerable questions (categories 1-4), {r['dataset']['conversations_used']} conversations; "
                  "retrieval only, no LLM; Engram uses its hashing embedder"))
    made.append("locomo_recall_at_k.png")

    # by category: recall@10
    import numpy as np
    cats = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial"]
    systems = ["engram", "engram_no_entities", "bm25", "random"]
    fig, ax = ps.setup(8.4, 4.4)
    x = np.arange(len(cats))
    w = 0.2
    for i, s in enumerate(systems):
        vals = [r["by_category"][c]["rank"][s]["r@10"] for c in cats]
        st = STYLE[s]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, color=st["color"] if s != "engram_no_entities" else ps.SURFACE,
                      edgecolor=st["color"] if s == "engram_no_entities" else ps.SURFACE,
                      hatch="///" if s == "engram_no_entities" else None, linewidth=1.5 if s ==
                      "engram_no_entities" else 2, label=labels[s])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=6.8, color=ps.TEXT)
    counts = [r["by_category"][c]["n_questions"] for c in cats]
    ax.set_xticks(x, [f"{c}\n(n={k})" for c, k in zip(cats, counts)])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1)
    ax.set_ylabel("evidence recall@10 (turn level)")
    ax.set_title("LoCoMo: recall@10 by question category")
    ax.legend(loc="upper right", ncol=2)
    ps.save(fig, _out("locomo_by_category.png"),
            _note("categories as numbered in LoCoMo's task_eval code: 1 multi-hop, 2 temporal, 3 open-domain, "
                  "4 single-hop, 5 adversarial"))
    made.append("locomo_by_category.png")

    # budget
    budgets = [int(b) for b in o["budget"]]
    fig, ax = ps.setup(7.6, 4.4)
    order = ["engram", "engram_digests", "bm25", "recency", "random"]
    for s in order:
        _line(ax, budgets, [o["budget"][str(b)][s] for b in budgets], s, labels[s],
              values={"engram": "above", "bm25": "below", "recency": "below"}.get(s))
    ax.set_xticks(budgets, [f"{b:,}" for b in budgets])
    ax.set_xlim(700, 5600)
    ax.set_ylim(0, 1)
    _end_labels(ax, [(labels[s], budgets[-1] + 150, o["budget"][str(budgets[-1])][s]) for s in order])
    ax.set_xlabel("context budget (tokens)")
    ax.set_ylabel("share of evidence turns in the context")
    ax.set_title("LoCoMo: evidence inside a fixed context budget")
    ax.legend(loc="upper left")
    tok = r["dataset"]["conversation_tokens_avg"]
    ps.save(fig, _out("locomo_budget.png"),
            _note(f"{n:,} answerable questions; a whole conversation is ~{tok:,} tokens; Engram packs with recall() "
                  "(MMR, citations); baselines greedy-fill by rank"))
    made.append("locomo_budget.png")
    return made


# -- swarm ------------------------------------------------------------------------------------

SW_LABEL = {"engram": "Engram", "flat": "Flat notes (newest)", "flat_search": "Flat notes + BM25", "none": "No memory"}


def _swarm_lines(ax, xs, rows, metric):
    """No memory, flat, flat + BM25, then Engram on top. Value labels: Engram above; flat + BM25 above
    where it differs from Engram; flat above, or below where flat + BM25 is close above it."""
    order = ("engram", "flat_search", "flat", "none")
    ys = {c: [x["conditions"][c][metric] for x in rows] for c in order}
    for c in ("none", "flat", "flat_search", "engram"):
        _line(ax, xs, ys[c], c, SW_LABEL[c], values="above" if c == "engram" else None)

    def put(x, y, off):
        ax.annotate(f"{y:.2f}", (x, y), xytext=(0, off), textcoords="offset points", ha="center", fontsize=7.5,
                    color=ps.TEXT)
    for i, xi in enumerate(xs):
        fs, en, fl = ys["flat_search"][i], ys["engram"][i], ys["flat"][i]
        if abs(fs - en) > 0.005:
            put(xi, fs, 7)
        if abs(fl - fs) > 0.005 or abs(fl - en) > 0.005:
            put(xi, fl, -12 if 0 <= fs - fl < 0.1 else 7)
    h, l = ax.get_legend_handles_labels()
    want = [SW_LABEL[c] for c in order]
    pairs = sorted(zip(h, l), key=lambda t: want.index(t[1]) if t[1] in want else 99)
    ax._swarm_legend = pairs


def swarm(r: dict) -> list[str]:
    made = []
    s = r["summary"]
    rows = s["by_agents"]
    if rows:
        for metric, fname, ylab, title in (
                ("coverage", "swarm_coverage_vs_agents.png", "coverage: needed facts, fresh value, in context",
                 "Multi-agent memory: coverage vs number of agents"),
                ("accuracy", "swarm_accuracy_vs_agents.png", "accuracy of the scripted reader",
                 "Multi-agent memory: answers right vs number of agents")):
            fig, ax = ps.setup(7.6, 4.4)
            xs = [x["agents"] for x in rows]
            _swarm_lines(ax, xs, rows, metric)
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{x:,}" for x in xs])
            ax.minorticks_off()
            ax.set_xlim(xs[0] * 0.7, xs[-1] * 3.2)
            ax.set_ylim(-0.03, 1.32)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            _end_labels(ax, [(SW_LABEL[c], xs[-1] * 1.15, rows[-1]["conditions"][c][metric])
                             for c in ("engram", "flat_search", "flat", "none")])
            ax.set_xlabel("agents (clue writers)")
            ax.set_ylabel(ylab)
            ax.set_title(title)
            ax.legend(*zip(*ax._swarm_legend), loc="upper left", ncol=2)
            extra = ("; where Flat + BM25 overlaps Engram at 1.00 it also shows the stale and wrong values"
                     if metric == "coverage" else "; the reader takes the most trusted cited value, else the latest")
            ps.save(fig, _out(fname), _note("polis.engram_swarm, budget 1,500 tokens, K=8, seed 7" + extra))
            made.append(fname)

        # quality at the largest N: coverage / stale / wrong
        import numpy as np
        big = rows[-1]
        fig, ax = ps.setup(7.6, 4.2)
        metrics = [("coverage", "coverage"), ("stale_rate", "stale shown"), ("wrong_rate", "wrong shown")]
        conds = ("engram", "flat_search", "flat", "none")
        x = np.arange(len(metrics))
        w = 0.2
        for i, c in enumerate(conds):
            vals = [big["conditions"][c][m] or 0.0 for m, _ in metrics]
            bars = ax.bar(x + (i - 1.5) * w, vals, w, color=STYLE[c]["color"], edgecolor=ps.SURFACE, linewidth=2,
                          label=SW_LABEL[c])
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7, color=ps.TEXT)
        ax.set_xticks(x, [m for _, m in metrics])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("share")
        ax.set_title(f"Multi-agent memory at {big['agents']:,} agents: right, stale, wrong")
        ax.legend(loc="upper right", ncol=2)
        ps.save(fig, _out("swarm_quality.png"),
                _note("coverage higher is better; stale / wrong = share of corrected / wrongly claimed facts whose "
                      "bad value is in context (lower is better)"))
        made.append("swarm_quality.png")

    mem = [x for x in s["by_agents"] if x.get("peak_rss_mb")]
    if len(mem) > 1:
        fig, ax = ps.setup(7.6, 4.2)
        xs = [x["agents"] for x in mem]
        ys = [x["peak_rss_mb"] for x in mem]
        base = [x.get("rss_after_imports_mb") or 0 for x in mem]
        ax.plot(xs, ys, color=BLUE, marker="o", markersize=7, markeredgecolor=ps.SURFACE, lw=2,
                label="peak RSS of the experiment process")
        ax.plot(xs, base, color=GREY, marker="s", markersize=6, lw=1.5, ls="--", label="RSS after imports")
        for xi, yi in zip(xs, ys):
            ax.annotate(f"{yi:,.0f} MB", (xi, yi), xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=7.5, color=ps.TEXT)
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"{x:,}" for x in xs])
        ax.minorticks_off()
        ax.set_ylim(0, max(ys) * 1.25)
        ax.set_xlabel("agents (clue writers)")
        ax.set_ylabel("MB")
        ax.set_title("Multi-agent memory experiment: peak memory vs number of agents")
        ax.legend(loc="upper left")
        ps.save(fig, _out("swarm_memory.png"),
                _note("one process per point: harness, board, every agent and the Engram engine (7 conditions); "
                      "VmHWM from /proc/self/status of the child"))
        made.append("swarm_memory.png")

    rows = sorted({x["budget"]: x for x in s["by_budget"]}.values(), key=lambda x: x["budget"])
    if len(rows) > 1:
        fig, ax = ps.setup(7.6, 4.4)
        xs = [x["budget"] for x in rows]
        _swarm_lines(ax, xs, rows, "coverage")
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"{x:,}" for x in xs])
        ax.minorticks_off()
        ax.set_xlim(xs[0] * 0.8, xs[-1] * 2.4)
        ax.set_ylim(-0.03, 1.32)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        _end_labels(ax, [(SW_LABEL[c], xs[-1] * 1.12, rows[-1]["conditions"][c]["coverage"])
                         for c in ("engram", "flat_search", "flat", "none")])
        ax.set_xlabel("context budget (tokens)")
        ax.set_ylabel("coverage")
        ax.set_title(f"Multi-agent memory: coverage vs budget at {rows[0]['agents']:,} agents")
        ax.legend(*zip(*ax._swarm_legend), loc="upper left", ncol=2)
        ps.save(fig, _out("swarm_budget.png"), _note("polis.engram_swarm, K=8, seed 7; where Flat + BM25 overlaps "
                                                     "Engram at 1.00 it also shows the stale and wrong values"))
        made.append("swarm_budget.png")
    return made


# -- engine -----------------------------------------------------------------------------------

def micro(r: dict) -> list[str]:
    made = []
    wt = r.get("write_throughput") or []
    if wt:
        fig, ax = ps.setup(7.6, 4.4)
        ths = sorted({x["threads"] for x in wt})
        ends = []
        for idx in (True, False):
            for dur, col in zip(("none", "group", "sync"), SHADES):
                pts = sorted((x for x in wt if x["durability"] == dur and x["index"] == idx),
                             key=lambda x: x["threads"])
                if not pts:
                    continue
                xs = [p["threads"] for p in pts]
                ys = [p["records_per_s"] for p in pts]
                lab = f"{dur}, {'engine' if idx else 'log only'}"
                ax.plot(xs, ys, color=col, ls="-" if idx else "--", marker="o" if idx else "s", markersize=7,
                        markeredgecolor=ps.SURFACE, markeredgewidth=1.5, lw=2, label=lab)
                ends.append((f"{ys[-1]:,.0f}  {lab}", xs[-1] * 1.15, ys[-1]))
        raw = sorted((x for x in r.get("raw_store") or () if x["durability"] == "group"), key=lambda x: x["threads"])
        if raw:
            xs = [p["threads"] for p in raw]
            ys = [p["records_per_s"] for p in raw]
            lab = "group, store alone"
            ax.plot(xs, ys, color=SHADES[1], ls=":", marker="^", markersize=7, markeredgecolor=ps.SURFACE,
                    markeredgewidth=1.5, lw=2, label=lab)
            ends.append((f"{ys[-1]:,.0f}  {lab}", xs[-1] * 1.15, ys[-1]))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ths, [str(t) for t in ths])
        ax.minorticks_off()
        ax.set_xlim(0.7, ths[-1] * 9)
        ax.set_ylim(150, 60000)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        _end_labels(ax, ends, gap=0.045)
        ax.set_xlabel("writer threads")
        ax.set_ylabel("records committed per second (log scale)")
        ax.set_title("Engram write throughput on local disk (16 shards)")
        ax.legend(loc="upper left", ncol=3, fontsize=7.5)
        ps.save(fig, _out("engram_write_throughput.png"),
                _note("engine = catalog + hybrid index + feed; log only = Engram(store) with no index; store alone = "
                      "ShardedLogStore.append from the threads; ~110-char records"))
        made.append("engram_write_throughput.png")

    rl = r.get("recall_latency") or []
    if rl:
        fig, ax = ps.setup(7.6, 4.4)
        xs = [x["records"] for x in rl]
        ends = []
        for key, lab, col in (("search_all_k10", "search, all scopes", SHADES[2]),
                              ("search_scope_k10", "search, one scope", SHADES[0]),
                              ("recall_1500", "recall, 1,500-token pack", SHADES[1])):
            p50 = [x[key]["p50_ms"] for x in rl]
            p95 = [x[key]["p95_ms"] for x in rl]
            ax.plot(xs, p50, color=col, marker="o", markersize=7, markeredgecolor=ps.SURFACE, lw=2,
                    label=f"{lab} p50")
            ax.plot(xs, p95, color=col, marker="^", markersize=6, ls=":", lw=1.5, label=f"{lab} p95")
            ends.append((f"{p50[-1]:.1f} ms  {lab}", xs[-1] * 1.25, p50[-1]))
            ax.annotate(f"{p50[0]:.1f}", (xs[0], p50[0]), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=7.5, color=ps.TEXT)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs, [f"{x:,}" for x in xs])
        ax.minorticks_off()
        ax.set_xlim(xs[0] * 0.4, xs[-1] * 12)
        ax.set_ylim(0.2, 150)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        _end_labels(ax, ends, gap=0.06)
        ax.set_xlabel("records in memory")
        ax.set_ylabel("latency (ms, log scale); solid p50, dotted p95")
        ax.set_title("Engram search and recall latency vs memory size")
        ax.legend(loc="upper left", fontsize=7.5, ncol=2)
        ps.save(fig, _out("engram_recall_latency.png"),
                _note("one thread, mem:// store, k=10, 200 queries per size; IVF vectors above 20,000 records"))
        made.append("engram_recall_latency.png")

    cr = r.get("crash_recovery") or []
    if cr:
        fig, ax = ps.setup(7.6, 4.2)
        xs = [x["wal_mb"] for x in cr]
        for key, lab, col in (("engine_open_s", "Engram.open (replay + catalog + re-index)", SHADES[2]),
                              ("store_recovery_s", "log store recovery (WAL replay)", SHADES[0])):
            ys = [x[key] for x in cr]
            ax.plot(xs, ys, color=col, marker="o", markersize=7, markeredgecolor=ps.SURFACE, lw=2, label=lab)
            for xi, yi in zip(xs, ys):
                ax.annotate(f"{yi:.2f}s" if yi < 10 else f"{yi:.0f}s", (xi, yi), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=7.5, color=ps.TEXT)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(xs, [f"{x:g} MB\n{c['records'] // 1000}k rec" for x, c in zip(xs, cr)])
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(0.008, 400)
        ax.set_xlabel("WAL size after the crash (log scale)")
        ax.set_ylabel("seconds to reopen (log scale)")
        ax.set_title("Engram crash recovery time vs WAL size")
        ax.legend(loc="upper left")
        recs = ", ".join(f"{x['records'] // 1000}k" for x in cr)
        ps.save(fig, _out("engram_recovery.png"),
                _note(f"process killed with os._exit, nothing flushed to segments; {recs} records; "
                      + ("every acknowledged record recovered, also with a torn WAL tail"
                         if all(x["lost"] == 0 and x["torn_tail"]["lost"] == 0 for x in cr)
                         else "SOME ACKNOWLEDGED RECORDS WERE LOST: see micro.json")))
        made.append("engram_recovery.png")

    sd = r.get("slow_disk") or []
    if sd:
        fig, ax = ps.setup(7.6, 4.2)
        ends = []
        for one, ls_, mk in ((True, "-", "o"), (False, "--", "s")):
            for dur, col in (("group", SHADES[1]), ("sync", SHADES[2])):
                pts = sorted((x for x in sd if x["durability"] == dur and bool(x.get("one_scope")) == one),
                             key=lambda x: x["threads"])
                if not pts:
                    continue
                xs = [p["threads"] for p in pts]
                ys = [p["records_per_s"] for p in pts]
                ax.plot(xs, ys, color=col, ls=ls_, marker=mk, markersize=7, markeredgecolor=ps.SURFACE, lw=2,
                        label=f"{dur}, {'all threads on one scope (one shard)' if one else 'a scope per thread'}")
                if one:
                    for p, xi, yi in zip(pts, xs, ys):
                        ax.annotate(f"{yi:,.0f}\n{p['wal_syncs'] / p['records']:.2f} fs/rec", (xi, yi),
                                    xytext=(0, 8 if dur == "group" else -22), textcoords="offset points",
                                    ha="center", fontsize=7, color=ps.TEXT)
        ths = sorted({x["threads"] for x in sd})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ths, [str(t) for t in ths])
        ax.minorticks_off()
        ax.set_xlim(0.7, ths[-1] * 1.6)
        ax.set_ylim(min(x["records_per_s"] for x in sd) * 0.5, max(x["records_per_s"] for x in sd) * 3)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("writer threads")
        ax.set_ylabel("records committed per second (log scale)")
        ax.set_title(f"Group commit on a slow disk (every WAL fsync +{sd[0].get('fsync_extra_ms', 2):g} ms)")
        ax.legend(loc="upper left", fontsize=7.5, handlelength=3.5)
        ps.save(fig, _out("engram_group_commit_slow_disk.png"),
                _note("full engine (catalog + index + feed), 16 shards, local disk with a simulated fsync delay "
                      "(sleep); labels on the one-scope lines: records/s and WAL fsyncs per record"))
        made.append("engram_group_commit_slow_disk.png")

    cs = r.get("cold_start") or []
    if cs:
        import numpy as np
        fig, ax = ps.setup(7.6, 4.2)
        x = np.arange(len(cs))
        w = 0.27
        series = (("reindex_open_s", "full re-index (no snapshot)", SHADES[0]),
                  ("snapshot_tail_open_s", "snapshot + 5% tail after a crash", SHADES[1]),
                  ("snapshot_open_s", "snapshot, clean shutdown", SHADES[2]))
        for i, (key, lab, col) in enumerate(series):
            vals = [c[key] for c in cs]
            bars = ax.bar(x + (i - 1) * w, vals, w, color=col, edgecolor=ps.SURFACE, linewidth=1.5, label=lab)
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.1f}s", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7, color=ps.TEXT)
        ax.set_xticks(x, [f"{c['records'] // 1000}k records" for c in cs])
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("seconds for Engram.open")
        ax.set_title("Engram cold start: index snapshot vs full re-index")
        ax.legend(loc="upper left")
        same = all(c["same_search_results"] and c["tail_same_search_results"] for c in cs)
        ps.save(fig, _out("engram_cold_start.png"),
                _note("local disk, 16 shards; " + ("search results after a snapshot load equal those after a full "
                                                  "re-index at every size" if same else
                                                  "SEARCH RESULTS DIFFERED: see micro.json")))
        made.append("engram_cold_start.png")
    return made


def write_ab(r: dict) -> list[str]:
    """Before/after of the write path (bench/memory/write_ab.py): two panels, plain disk and slow disk."""
    pts = r.get("points") or []
    if not pts:
        return []
    import matplotlib.pyplot as plt
    f0, _ = ps.setup()                 # the shared style (rcParams)
    plt.close(f0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=160)
    for ax, slow, title in ((axes[0], False, "local disk (fsync ~0.1 ms)"),
                            (axes[1], True, "slow disk (fsync +2 ms), all writers on one scope")):
        ax.set_axisbelow(True)
        ends = []
        for tree, ls_, mk in (("before", "--", "s"), ("after", "-", "o")):
            for dur, col in (("group", SHADES[1]), ("sync", SHADES[2])):
                sel = sorted((x for x in pts if x["tree"] == tree and x["durability"] == dur
                              and bool(x.get("fsync_extra_ms")) == slow), key=lambda x: x["threads"])
                if not sel:
                    continue
                xs = [x["threads"] for x in sel]
                ys = [x["records_per_s"] for x in sel]
                ax.plot(xs, ys, color=col, ls=ls_, marker=mk, markersize=6, markeredgecolor=ps.SURFACE, lw=2,
                        label=f"{dur}, {tree}")
                if dur == "group":
                    ends.append((f"{ys[-1]:,.0f}", xs[-1] * 1.15, ys[-1]))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ths = sorted({x["threads"] for x in pts})
        ax.set_xticks(ths, [str(t) for t in ths])
        ax.minorticks_off()
        ax.set_xlim(0.7, ths[-1] * 2.2)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        _end_labels(ax, ends, gap=0.06)
        ax.set_xlabel("writer threads")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper left" if slow else "lower right", fontsize=7.5, handlelength=3.5)
    axes[0].set_ylabel("records committed per second (log)")
    fig.suptitle("Engram write path before and after the group-commit redesign (full engine)", fontweight="bold")
    ps.save(fig, _out("engram_group_commit_before_after.png"),
            _note("the same machine, points alternating before / after (commit 056dd5e vs this tree); 16 shards"))
    return ["engram_group_commit_before_after.png"]


def draw_all() -> list[str]:
    made = []
    for name, fn in (("locomo.json", locomo), ("swarm.json", swarm), ("micro.json", micro), ("write_ab.json", write_ab)):
        r = read_json(name)
        if r is not None:
            made += fn(r)
    return made


if __name__ == "__main__":
    print(draw_all())
