"""Tables and charts from the official-benchmark result files.

``python -m bench.official.report [--results-dir DIR] [--out docs/bench/OFFICIAL_RESULTS.md] [--include-dry-run]``

Writes ``docs/bench/OFFICIAL_RESULTS.md`` and PNG charts next to it
(``docs/bench/official_*.png``) with the shared chart style
(``bench/plotstyle.py``, logos at the axis where the style has them).

Rules the report follows so the numbers can be published as they are:

* harnesses are compared only on the items **every one of them finished**
  (same questions, same tau-bench task trials); the size of that common set
  is printed next to each table, and items one harness lacks are listed as
  missing, not scored as zero;
* each score has a 95% interval (normal approximation over items), so a
  difference smaller than the intervals is not claimed;
* dry-run files (scripted model, no network) are never mixed with real
  results; with ``--include-dry-run`` (or when there are no real results)
  they are shown in a separate section and their charts are stamped
  ``DRY RUN``;
* cost is the meter's estimate from reported token usage and *your* price
  table, labelled as such.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import defaultdict
from typing import Any, Optional

from .harnesses import LABELS
from .store import RESULTS, iter_result_files, read_meta, read_rows
from .tau import is_success, pass_hat_k

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(REPO, "docs", "bench")
BASELINES = ("full-context", "no-memory")
ORDER = ("polis", "langgraph", "autogen", "openai-agents", "crewai", "full-context", "no-memory")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _ci(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    m = _mean(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return 1.96 * sd / math.sqrt(n)


def _fmt(x: Optional[float], d: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{d}f}"


def _label(h: str) -> str:
    return LABELS.get(h, h)


def _sorted(hs: list[str]) -> list[str]:
    return sorted(hs, key=lambda h: (ORDER.index(h) if h in ORDER else 99, h))


# -- gather ---------------------------------------------------------------------------------------

def gather(root: Optional[str]) -> dict:
    """{(bench, model_dir): {harness: (rows, meta)}}"""
    out: dict = defaultdict(dict)
    for bench, model, harness, path in iter_result_files(root):
        rows = read_rows(path)
        if rows:
            out[(bench, model)][harness] = (rows, read_meta(path))
    return out


# -- LoCoMo ------------------------------------------------------------------------------------------

def locomo_table(group: dict) -> dict:
    keys = None
    for rows, _ in group.values():
        k = {r["key"] for r in rows}
        keys = k if keys is None else keys & k
    keys = keys or set()
    res: dict = {"common": len(keys), "harnesses": {}}
    for h, (rows, meta) in group.items():
        rs = [r for r in rows if r["key"] in keys]
        ans = [r for r in rs if r["category"] in (1, 2, 3, 4)]
        adv = [r for r in rs if r["category"] == 5]
        f1 = [r["f1"] for r in ans]
        judged = [r for r in ans if r.get("judge") is not None]
        agent_in = [r["usage"]["by_purpose"].get("agent", {}).get("input_tokens", 0) for r in rs]
        usd = sum(r["usage"].get("usd", 0) + (r.get("judge_usage") or {}).get("usd", 0) for r in rows)
        res["harnesses"][h] = {
            "n": len(rs), "n_answerable": len(ans), "f1": _mean(f1), "f1_ci": _ci(f1),
            "by_cat": {c: _mean([r["f1"] for r in rs if r["category"] == c]) for c in (1, 2, 3, 4)},
            "adv_acc": _mean([r["f1"] for r in adv]) if adv else None, "n_adv": len(adv),
            "bleu1": _mean([r["bleu1"] for r in ans if r.get("bleu1") is not None]),
            "judge": _mean([1.0 if r["judge"] else 0.0 for r in judged]) if judged else None,
            "judge_ci": _ci([1.0 if r["judge"] else 0.0 for r in judged]) if judged else None,
            "in_tokens": _mean(agent_in), "usd_total": usd, "usd_per_q": usd / len(rows) if rows else 0.0,
            "errors": sum(1 for r in rows if r.get("error")), "rows": len(rows), "meta": meta,
        }
    return res


def locomo_md(bench: str, model: str, t: dict, dry: bool) -> list[str]:
    L = [f"### LoCoMo QA, model `{model}`" + (" (DRY RUN: scripted model, not a result)" if dry else ""), ""]
    L.append(f"Common question set: **{t['common']}** questions answered by every system below "
             "(categories 1-4 scored with the official F1; category 5 is the adversarial accuracy).")
    L.append("")
    has_j = any(v["judge"] is not None for v in t["harnesses"].values())
    head = "| system | F1 (1-4) | ±95% | multi-hop | temporal | open-dom. | single-hop | adversarial (5) | BLEU-1 |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    if has_j:
        head += " J (judge) |"
        sep += "---:|"
    head += " input tok/q | $ total | errors |"
    sep += "---:|---:|---:|"
    L += [head, sep]
    for h in _sorted(list(t["harnesses"])):
        v = t["harnesses"][h]
        row = (f"| {_label(h)} | {_fmt(v['f1'])} | {_fmt(v['f1_ci'])} | " +
               " | ".join(_fmt(v["by_cat"][c]) for c in (1, 2, 3, 4)) +
               f" | {_fmt(v['adv_acc'])} | {_fmt(v['bleu1'])} |")
        if has_j:
            row += f" {_fmt(v['judge'])} |"
        row += f" {v['in_tokens']:,.0f} | {v['usd_total']:.2f} | {v['errors']} |"
        L.append(row)
    L.append("")
    any_meta = next(iter(t["harnesses"].values()))["meta"] if t["harnesses"] else {}
    s = any_meta.get("settings") or {}
    L.append(f"Settings: temperature {any_meta.get('temperature')}, answer limit {any_meta.get('max_tokens')} "
             f"tokens, LangGraph k={s.get('memory_k')}, Engram budget {s.get('memory_budget')} tokens, "
             f"embeddings `{s.get('embed')}`" + (f", judge `{any_meta.get('judge_model')}`"
                                                  if any_meta.get("judge_model") else "") + ".")
    L.append("")
    return L


# -- tau-bench -----------------------------------------------------------------------------------------

def tau_table(group: dict) -> dict:
    keys = None
    for rows, _ in group.values():
        k = {r["key"] for r in rows}
        keys = k if keys is None else keys & k
    keys = keys or set()
    res: dict = {"common": len(keys), "harnesses": {}}
    for h, (rows, meta) in group.items():
        rs = [r for r in rows if r["key"] in keys]
        pk = pass_hat_k(rs)
        succ = [1.0 if is_success(r["reward"]) else 0.0 for r in rs]
        res["harnesses"][h] = {
            "pass": {k: v for k, v in pk.items() if k.startswith("pass^")}, "avg_reward": pk.get("avg_reward"),
            "tasks": pk.get("tasks", 0), "trials": pk.get("trials", 0), "p1_ci": _ci(succ),
            "calls": _mean([r["model_calls"] for r in rs]),
            "tokens": _mean([r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in rs]),
            "agent_in": _mean([r["usage"]["by_purpose"].get("agent", {}).get("input_tokens", 0) for r in rs]),
            "usd_per_task": _mean([r["usage"]["usd"] for r in rs]),
            "usd_total": sum(r["usage"]["usd"] for r in rows),
            "step_limit": sum(1 for r in rs if r.get("step_limit_hit")),
            "errors": sum(1 for r in rows if r.get("error")), "meta": meta,
        }
    return res


def tau_md(bench: str, model: str, t: dict, dry: bool) -> list[str]:
    L = [f"### {bench}, agent model `{model}`" + (" (DRY RUN: scripted model and toy environment, not a result)"
                                                   if dry else ""), ""]
    hs = _sorted(list(t["harnesses"]))
    ks = sorted({k for h in hs for k in t["harnesses"][h]["pass"]}, key=lambda s: int(s.split("^")[1]))
    any_meta = t["harnesses"][hs[0]]["meta"] if hs else {}
    s = any_meta.get("settings") or {}
    trials = max((t["harnesses"][h]["trials"] for h in hs), default=0)
    tasks = max((t["harnesses"][h]["tasks"] for h in hs), default=0)
    L.append(f"Common set: **{tasks} tasks x {trials} trials** run by every harness below. User simulator "
             f"`{s.get('user_model')}`, step limit {s.get('max_steps')}, split `{s.get('task_split')}`, "
             f"environment {s.get('env')}.")
    L.append("")
    L.append("| harness | " + " | ".join(ks) + " | ±95% (pass^1) | avg reward | model calls/task | "
             "agent input tok/task | $ per task | step limit hit | errors |")
    L.append("|---|" + "---:|" * len(ks) + "---:|---:|---:|---:|---:|---:|---:|")
    for h in hs:
        v = t["harnesses"][h]
        L.append(f"| {_label(h)} | " + " | ".join(_fmt(v["pass"].get(k)) for k in ks) +
                 f" | {_fmt(v['p1_ci'])} | {_fmt(v['avg_reward'])} | {_fmt(v['calls'], 1)} | "
                 f"{v['agent_in']:,.0f} | {v['usd_per_task']:.4f} | {v['step_limit']} | {v['errors']} |")
    L.append("")
    return L


# -- charts ---------------------------------------------------------------------------------------------

def _style():
    import importlib
    return importlib.import_module("bench.plotstyle")


def _color(ps: Any, h: str) -> str:
    if h in BASELINES:
        return {"full-context": "#8c8c8c", "no-memory": "#c4c4c4"}[h]
    try:
        return ps.color(_label(h))
    except Exception:
        return "#8c8c8c"


def _stamp(fig: Any, dry: bool) -> None:
    if dry:
        fig.text(0.5, 0.5, "DRY RUN: scripted model, not a result", fontsize=22, color="#cc0000", alpha=0.25,
                 ha="center", va="center", rotation=20)


def _xerr(vals: list[float], cis: list[float]) -> list[list[float]]:
    """Asymmetric error bars clipped to [0, 1] (scores are shares)."""
    lo, hi = [], []
    for v, c in zip(vals, cis):
        c = 0.0 if (c is None or math.isnan(c) or math.isnan(v)) else c
        v = 0.0 if math.isnan(v) else v
        lo.append(min(c, v))
        hi.append(min(c, 1.0 - v))
    return [lo, hi]


def _logo_ticks(ps: Any, ax: Any, labels: list[str], axis: str = "x") -> None:
    fn = getattr(ps, "logo_ticks", None)
    if callable(fn):
        try:
            fn(ax, labels, axis=axis)
        except Exception:
            pass


def chart_locomo(t: dict, path: str, model: str, dry: bool) -> list[str]:
    ps = _style()
    made = []
    hs = _sorted(list(t["harnesses"]))
    labels = [_label(h) for h in hs]
    # 1. headline F1 (categories 1-4), horizontal bars with logos
    fig, ax = ps.setup(7.6, 0.55 * len(hs) + 1.6)
    vals = [t["harnesses"][h]["f1"] for h in hs]
    b = ax.barh(labels, vals, color=[_color(ps, h) for h in hs], edgecolor=ps.SURFACE, linewidth=2, height=0.62,
                xerr=_xerr(vals, [t["harnesses"][h]["f1_ci"] for h in hs]),
                error_kw={"ecolor": ps.TEXT_2, "elinewidth": 1, "capsize": 3, "zorder": 4})
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    cis = [0 if math.isnan(t["harnesses"][h]["f1_ci"]) else t["harnesses"][h]["f1_ci"] for h in hs]
    for rect, v, ci in zip(b, vals, cis):
        ax.annotate(_fmt(v), (min(1.0, rect.get_width() + ci), rect.get_y() + rect.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=ps.TEXT)
    ax.set_xlabel("official LoCoMo F1, categories 1-4 (higher is better)")
    ax.set_title(f"LoCoMo QA: answer accuracy by harness memory ({model})")
    ax.set_xlim(0, min(1.0, max([v + c for v, c in zip(vals, cis) if not math.isnan(v)] + [0.1]) * 1.18))
    _logo_ticks(ps, ax, labels, axis="y")
    _stamp(fig, dry)
    p = path + "_f1.png"
    ps.save(fig, p, f"{t['common']} common questions; error bars: 95% interval. Baselines in grey.")
    made.append(p)
    # 2. F1 vs context tokens (how much context each system spends for its accuracy)
    fig, ax = ps.setup(7.2, 4.4)
    by_x = sorted(hs, key=lambda h: (t["harnesses"][h]["in_tokens"], t["harnesses"][h]["f1"]))
    for i, h in enumerate(by_x):
        v = t["harnesses"][h]
        ax.scatter([v["in_tokens"]], [v["f1"]], s=70, color=_color(ps, h), edgecolor=ps.SURFACE, linewidth=1.5,
                   zorder=3, label=_label(h))
        ax.annotate(_label(h), (v["in_tokens"], v["f1"]), xytext=(7, 6 if i % 2 == 0 else -12),
                    textcoords="offset points", fontsize=8.5, color=ps.TEXT)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("input tokens per question (log scale)")
    ax.set_ylabel("F1 (categories 1-4)")
    ax.set_title("Accuracy against context spent")
    _stamp(fig, dry)
    p = path + "_tokens.png"
    ps.save(fig, p, "Up and to the left is better: more accuracy for fewer tokens.")
    made.append(p)
    # 3. by category
    import numpy as np
    fig, ax = ps.setup(8.4, 4.4)
    cats = [1, 2, 3, 4]
    names = ["multi-hop", "temporal", "open-domain", "single-hop"]
    w = 0.8 / max(1, len(hs))
    for i, h in enumerate(hs):
        xs = np.arange(len(cats)) + (i - (len(hs) - 1) / 2) * w
        ax.bar(xs, [t["harnesses"][h]["by_cat"][c] for c in cats], width=w, color=_color(ps, h),
               edgecolor=ps.SURFACE, linewidth=1, label=_label(h))
    ax.set_xticks(range(len(cats)), names)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("official F1")
    ax.set_title("LoCoMo QA by question category")
    ax.legend(ncol=min(4, len(hs)), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _stamp(fig, dry)
    p = path + "_by_category.png"
    ps.save(fig, p)
    made.append(p)
    return made


def chart_tau(t: dict, path: str, bench: str, model: str, dry: bool) -> list[str]:
    ps = _style()
    hs = _sorted(list(t["harnesses"]))
    made = []
    if max((t["harnesses"][h]["trials"] for h in hs), default=0) > 1:
        made += _chart_passk(ps, t, hs, path, bench, model, dry)
    return made + _chart_pass1(ps, t, hs, path, bench, model, dry)


def _chart_passk(ps: Any, t: dict, hs: list[str], path: str, bench: str, model: str, dry: bool) -> list[str]:
    fig, ax = ps.setup(7.2, 4.4)
    for h in hs:
        pk = t["harnesses"][h]["pass"]
        ks = sorted(pk, key=lambda s: int(s.split("^")[1]))
        xs = [int(k.split("^")[1]) for k in ks]
        ys = [pk[k] for k in ks]
        if len(xs) == 1:
            ax.scatter(xs, ys, s=70, color=_color(ps, h), label=_label(h), zorder=3)
        else:
            ps.line(ax, xs, ys, _label(h), label_end=len(hs) <= 4)
    ax.set_xlabel("k (all k trials of a task must succeed)")
    ax.set_ylabel("pass^k")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{bench}: goal completion, pass^k ({model})")
    ax.legend()
    _stamp(fig, dry)
    p = path + "_passk.png"
    ps.save(fig, p, f"{max((t['harnesses'][h]['tasks'] for h in hs), default=0)} common tasks.")
    return [p]


def _chart_pass1(ps: Any, t: dict, hs: list[str], path: str, bench: str, model: str, dry: bool) -> list[str]:
    made = []
    fig, ax = ps.setup(7.6, 0.55 * len(hs) + 1.6)
    labels = [_label(h) for h in hs]
    vals = [t["harnesses"][h]["pass"].get("pass^1", float("nan")) for h in hs]
    b = ax.barh(labels, vals, color=[_color(ps, h) for h in hs], edgecolor=ps.SURFACE, linewidth=2, height=0.62,
                xerr=_xerr(vals, [t["harnesses"][h]["p1_ci"] for h in hs]),
                error_kw={"ecolor": ps.TEXT_2, "elinewidth": 1, "capsize": 3})
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    cis = [0 if math.isnan(t["harnesses"][h]["p1_ci"]) else t["harnesses"][h]["p1_ci"] for h in hs]
    for rect, v, ci in zip(b, vals, cis):
        ax.annotate(_fmt(v), (min(1.0, rect.get_width() + ci), rect.get_y() + rect.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=ps.TEXT)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("pass^1 (share of task trials completed, higher is better)")
    ax.set_title(f"{bench}: goal completion by harness ({model})")
    _logo_ticks(ps, ax, labels, axis="y")
    _stamp(fig, dry)
    p = path + "_pass1.png"
    ps.save(fig, p, "Error bars: 95% interval over task trials.")
    made.append(p)
    return made


# -- page ------------------------------------------------------------------------------------------------

def build(root: Optional[str], out_md: str, include_dry: bool, charts: bool = True) -> str:
    data = gather(root)
    real = {k: v for k, v in data.items() if k[1] != "dry-run"}
    dry = {k: v for k, v in data.items() if k[1] == "dry-run"}
    out_dir = os.path.dirname(os.path.abspath(out_md))
    os.makedirs(out_dir, exist_ok=True)
    L = ["# Official benchmarks: results", "",
         "Generated by `python -m bench.official.report` from the result files under `bench/results/official/`. "
         "How the runs were made, what each number means and the caveats: [OFFICIAL.md](OFFICIAL.md).", ""]
    if not real:
        L += ["**No real-model results yet.** Nothing on this page is a measurement of any model or harness. "
              "Run the benchmarks with your own key (`python -m bench.official.run ...`, see "
              "OFFICIAL.md), then regenerate this page.", ""]

    def section(groups: dict, is_dry: bool) -> None:
        draw = charts and (not is_dry or include_dry)     # dry-run charts only when asked for
        for (bench, model_dir), group in sorted(groups.items()):
            tag = "dryrun_" if is_dry else ""
            metas = [m for _, m in group.values() if m.get("model")]
            model = metas[0]["model"] if metas else model_dir
            base = os.path.join(out_dir, f"official_{tag}{bench.replace('-', '_')}_{model_dir}".replace("/", "_"))
            if bench == "locomo-qa":
                t = locomo_table(group)
                L.extend(locomo_md(bench, model, t, is_dry))
                if draw and t["common"]:
                    for p in chart_locomo(t, base, model, is_dry):
                        L.append(f"![{os.path.basename(p)}]({os.path.basename(p)})")
                    L.append("")
            else:
                t = tau_table(group)
                L.extend(tau_md(bench, model, t, is_dry))
                if draw and t["common"]:
                    for p in chart_tau(t, base, bench, model, is_dry):
                        L.append(f"![{os.path.basename(p)}]({os.path.basename(p)})")
                    L.append("")

    if real:
        L += ["## Results", ""]
        section(real, False)
    if dry and (include_dry or not real):
        L += ["## Pipeline check (dry run, scripted model, no network)", "",
              "These rows prove that every runner, adapter, scorer and the cost meter work end to end. The model is "
              "a deterministic script and the tau-bench environment is a toy stand-in, so **the scores say nothing "
              "about any harness**. Token counts are real prompt sizes (characters / 4) and feed the cost estimate "
              "(`--estimate`).", ""]
        section(dry, True)
    text = "\n".join(L).rstrip() + "\n"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.official.report")
    ap.add_argument("--results-dir", default=None, help=f"default {RESULTS}")
    ap.add_argument("--out", default=os.path.join(DOCS, "OFFICIAL_RESULTS.md"))
    ap.add_argument("--include-dry-run", action="store_true")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args(argv)
    build(a.results_dir, a.out, a.include_dry_run, charts=not a.no_charts)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
