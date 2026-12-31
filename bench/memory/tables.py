"""Print the markdown tables of docs/bench/MEMORY.md from bench/results/memory/*.json.

    python -m bench.memory.tables            # print them
    python -m bench.memory.tables --write    # put them into the page, each over the table with the same header row
"""

from __future__ import annotations

import sys
from pathlib import Path

from .common import read_json

PAGE = Path(__file__).resolve().parents[2] / "docs" / "bench" / "MEMORY.md"

LOCOMO_ORDER = ("engram", "engram_prev", "engram_no_entities", "engram_lexical", "engram_vector", "bm25", "recency",
                "random")


def f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def locomo(r: dict) -> list[str]:
    o = r["overall_answerable"]
    L = r["systems"]
    out = [f"Turn level, {o['n_questions']} answerable questions (categories 1-4), "
           f"{o['n_evidence']} evidence turns:", "",
           "| system | R@1 | R@5 | R@10 | R@20 | MRR | nDCG@10 |", "|---|---|---|---|---|---|---|"]
    for s in LOCOMO_ORDER:
        m = o["rank"][s]
        b = "**" if s == "engram" else ""
        out.append(f"| {b}{L[s]}{b} | {f(m['r@1'])} | {f(m['r@5'])} | {f(m['r@10'])} | {f(m['r@20'])} | "
                   f"{f(m['mrr'])} | {f(m['ndcg@10'])} |")
    out += ["", "Session level (sessions ranked by their first retrieved turn):", "",
            "| system | R@1 | R@5 | MRR | nDCG@10 |", "|---|---|---|---|---|"]
    for s in LOCOMO_ORDER:
        m = o["rank"][s]
        out.append(f"| {L[s]} | {f(m['s_r@1'])} | {f(m['s_r@5'])} | {f(m['s_mrr'])} | {f(m['s_ndcg@10'])} |")
    out += ["", "Recall@10 (turn level) by category:", "",
            "| category | n | " + " | ".join(L[s] for s in LOCOMO_ORDER) + " |",
            "|---|---|" + "---|" * len(LOCOMO_ORDER)]
    for c, v in r["by_category"].items():
        out.append(f"| {c} | {v['n_questions']} | " + " | ".join(f(v["rank"][s]["r@10"]) for s in LOCOMO_ORDER)
                   + " |")
    bo = ("engram", "engram_digests", "engram_prev", "engram_no_entities", "engram_rank_plain_pack", "engram_lexical",
          "engram_vector", "bm25", "recency", "random")
    out += ["", "Evidence inside a fixed context budget (share of evidence turns in the packed context; in "
            "brackets: share of questions with all their evidence in context):", "",
            "| system | 1,000 tokens | 2,000 tokens | 4,000 tokens |", "|---|---|---|---|"]
    for s in bo:
        cells = [f"{f(o['budget'][b][s])} ({f(o['budget_all'][b][s], 2)})" for b in ("1000", "2000", "4000")]
        bb = "**" if s == "engram" else ""
        out.append(f"| {bb}{L[s]}{bb} | " + " | ".join(cells) + " |")
    out += ["", "Budget, by category (Engram / BM25, 2,000 tokens):", "", "| category | Engram | BM25 |",
            "|---|---|---|"]
    for c, v in r["by_category"].items():
        out.append(f"| {c} | {f(v['budget']['2000']['engram'])} | {f(v['budget']['2000']['bm25'])} |")
    sp = r.get("splits")
    if sp:
        out += ["", f"Held-out split (the {10 - len(sp['tune_conversations'])} conversations not used for tuning) "
                f"vs tune split ({', '.join(sp['tune_conversations'])}):", "",
                "| split | system | answerable R@10 | MRR | adversarial R@10 | 1,000 tok | 4,000 tok |",
                "|---|---|---|---|---|---|---|"]
        for name in ("heldout", "tune"):
            a, v = sp[f"{name}_answerable"], sp[f"{name}_adversarial"]
            for s_ in ("engram", "engram_prev", "bm25"):
                out.append(f"| {name} ({a['n_questions']} q) | {L[s_]} | {f(a['rank'][s_]['r@10'])} | "
                           f"{f(a['rank'][s_]['mrr'])} | {f(v['rank'][s_]['r@10'])} | "
                           f"{f(a['budget']['1000'][s_])} | {f(a['budget']['4000'][s_])} |")
    lat = r["latency_ms"]
    out += ["", "| latency (ms) | p50 | p95 |", "|---|---|---|"]
    for k, v in lat.items():
        out.append(f"| {k} | {v['p50']} | {v['p95']} |")
    return out


def swarm(r: dict) -> list[str]:
    s = r["summary"]
    conds = ("engram", "engram_no_push", "engram_chain", "engram_no_trust", "flat", "flat_search", "none")
    out = ["Budget 1,500 tokens, seed 7; cells: coverage / stale / wrong / accuracy:", "",
           "| condition | " + " | ".join(f"{x['agents']:,}" for x in s["by_agents"]) + " |",
           "|---|" + "---|" * len(s["by_agents"])]
    for c in conds:
        cells = []
        for x in s["by_agents"]:
            m = x["conditions"].get(c)
            cells.append("-" if m is None else
                         f"{f(m['coverage'])} / {f(m['stale_rate'])} / {f(m['wrong_rate'])} / {f(m['accuracy'])}")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    out += ["", "| run | " + " | ".join(f"{x['agents']:,}" for x in s["by_agents"]) + " |",
            "|---|" + "---|" * len(s["by_agents"])]
    rows = [("questions x K needed", lambda x: f"{x['questions']} x {x['k']}"),
            ("needed / corrected / wrongly claimed", lambda x: "{} / {} / {}".format(
                x['conditions']['engram']['needed'], x['conditions']['engram']['stale_n'],
                x['conditions']['engram']['wrong_n'])),
            ("Engram context tokens (avg)", lambda x: f"{x['conditions']['engram']['context_tokens_avg']:,.0f}"),
            ("agent runs", lambda x: f"{x['agents_run']:,}"),
            ("experiment wall time (s)", lambda x: f"{x['wall_s']:,.1f}"),
            ("auto-context latency p50 / p95 (ms)",
             lambda x: f"{x['recall_latency_ms']['p50']} / {x['recall_latency_ms']['p95']}"),
            ("CAS counter exact", lambda x: str(x["cas_exact"])),
            ("peak RSS (MB, VmHWM)", lambda x: f"{x['peak_rss_mb']:,.0f}" if x.get("peak_rss_mb") else "-"),
            ("board done / failed / lost leases",
             lambda x: f"{x['board'].get('done')} / {x['board'].get('failed')} / {x['board'].get('lost_leases')}")]
    for name, fn in rows:
        out.append(f"| {name} | " + " | ".join(fn(x) for x in s["by_agents"]) + " |")
    bud = sorted({x["budget"]: x for x in s["by_budget"]}.values(), key=lambda x: x["budget"])
    if bud:
        out += ["", f"Budget sweep at {bud[0]['agents']:,} agents (coverage / stale / wrong):", "",
                "| condition | " + " | ".join(f"{x['budget']:,}" for x in bud) + " |", "|---|" + "---|" * len(bud)]
        for c in conds:
            out.append(f"| {c} | " + " | ".join(
                f"{f(x['conditions'][c]['coverage'])} / {f(x['conditions'][c]['stale_rate'])} / "
                f"{f(x['conditions'][c]['wrong_rate'])}" for x in bud) + " |")
        out.append("| flat_search accuracy | " + " | ".join(
            f"{f(x['conditions']['flat_search']['accuracy'])}" for x in bud) + " |")
        out.append("| Engram accuracy | " + " | ".join(
            f"{f(x['conditions']['engram']['accuracy'])}" for x in bud) + " |")
        out.append("| Engram context tokens | " + " | ".join(
            f"{x['conditions']['engram']['context_tokens_avg']:,.0f}" for x in bud) + " |")
    if s["other_seeds"]:
        out += ["", "Second seed (11) vs seed 7, coverage / stale / wrong:", "",
                "| agents | condition | seed 7 | seed 11 |", "|---|---|---|---|"]
        base = {x["agents"]: x for x in s["by_agents"]}
        for x in s["other_seeds"]:
            for c in ("engram", "flat", "flat_search"):
                a = base[x["agents"]]["conditions"][c]
                b = x["conditions"][c]
                out.append(f"| {x['agents']:,} | {c} | {f(a['coverage'])} / {f(a['stale_rate'])} / "
                           f"{f(a['wrong_rate'])} | {f(b['coverage'])} / {f(b['stale_rate'])} / "
                           f"{f(b['wrong_rate'])} |")
    return out


def micro(r: dict) -> list[str]:
    out = []
    wt = r.get("write_throughput") or []
    if wt:
        ths = sorted({x["threads"] for x in wt})
        out += ["Records per second (fsyncs per record in brackets):", "",
                "| path | durability | " + " | ".join(f"{t} thr" for t in ths) + " |",
                "|---|---|" + "---|" * len(ths)]
        for idx in (True, False):
            for d in ("none", "group", "sync"):
                cells = []
                for t in ths:
                    x = next((x for x in wt if x["index"] == idx and x["durability"] == d and x["threads"] == t),
                             None)
                    cells.append("-" if x is None else
                                 f"{x['records_per_s']:,.0f} ({x['wal_syncs'] / x['records']:.2f})")
                out.append(f"| {'engine' if idx else 'log only'} | {d} | " + " | ".join(cells) + " |")
        for d in ("group", "sync"):
            raw = [x for x in r.get("raw_store") or () if x["durability"] == d]
            if raw:
                cells = []
                for t in ths:
                    x = next((x for x in raw if x["threads"] == t), None)
                    cells.append("-" if x is None else
                                 f"{x['records_per_s']:,.0f} ({x['wal_syncs'] / x['records']:.2f})")
                out.append(f"| store alone | {d} | " + " | ".join(cells) + " |")
    rl = r.get("recall_latency") or []
    if rl:
        out += ["", "| records | build (rec/s) | IVF | vector R@10 vs exact | search all p50 / p95 | "
                "search one scope p50 / p95 | recall 1,500 p50 / p95 |", "|---|---|---|---|---|---|---|"]
        for x in rl:
            out.append(f"| {x['records']:,} | {x['build_records_per_s']:,.0f} | {x['ivf']} | "
                       f"{x['vector_recall@10_vs_exact']} | {x['search_all_k10']['p50_ms']} / "
                       f"{x['search_all_k10']['p95_ms']} | {x['search_scope_k10']['p50_ms']} / "
                       f"{x['search_scope_k10']['p95_ms']} | {x['recall_1500']['p50_ms']} / "
                       f"{x['recall_1500']['p95_ms']} |")
    sd = r.get("slow_disk") or []
    if sd:
        ths = sorted({x["threads"] for x in sd})
        out += ["", f"Full engine, every WAL fsync +{sd[0].get('fsync_extra_ms')} ms (records/s, fsyncs per record):",
                "", "| durability | " + " | ".join(f"{t} thr" for t in ths) + " |", "|---|" + "---|" * len(ths)]
        for d in ("group", "sync"):
            cells = []
            for t in ths:
                x = next((x for x in sd if x["durability"] == d and x["threads"] == t), None)
                cells.append("-" if x is None else f"{x['records_per_s']:,.0f} ({x['wal_syncs'] / x['records']:.2f})")
            out.append(f"| {d} | " + " | ".join(cells) + " |")
    cs = r.get("cold_start") or []
    if cs:
        out += ["", "| records | snapshot (MB) | full re-index open (s) | snapshot open (s) | snapshot + 5% tail (s) | "
                "re-index of the same (s) | close incl. snapshot (s) | results equal | index state equal |",
                "|---|---|---|---|---|---|---|---|---|"]
        for x in cs:
            st = "-" if x["same_index_state"] is None else f"{x['same_index_state']} / {x['tail_same_index_state']}"
            out.append(f"| {x['records']:,} | {x['snapshot_mb']} | {x['reindex_open_s']} | {x['snapshot_open_s']} | "
                       f"{x['snapshot_tail_open_s']} | {x['reindex_tail_open_s']} | {x['close_with_snapshot_s']} | "
                       f"{x['same_search_results']} / {x['tail_same_search_results']} | {st} |")
    cr = r.get("crash_recovery") or []
    if cr:
        out += ["", "| records | WAL (MB) | log recovery (s) | replay MB/s | Engram.open (s) | recovered | "
                "torn tail: recovered |", "|---|---|---|---|---|---|---|"]
        for x in cr:
            out.append(f"| {x['records']:,} | {x['wal_mb']} | {x['store_recovery_s']} | {x['replay_mb_per_s']} | "
                       f"{x['engine_open_s']} | {x['recovered']:,} | {x['torn_tail']['recovered']:,} |")
    return out


def swarm_bench(r: dict, slow: dict | None) -> str:
    """The two tables of docs/ENGRAM_BENCH.md: context richness and throughput."""
    runs = {x["agents"]: x for x in (r["runs"].values() if isinstance(r["runs"], dict) else r["runs"]) if x["budget"] == 1500 and x["seed"] == 7 and x["agents"] >= 1000}
    ns = sorted(runs)
    out = ["### Context richness (budget 1,500 tokens, K = 8)", "",
           "Cells: coverage / stale / wrong / accuracy.", "",
           "| condition | " + " | ".join(f"{n:,} agents" for n in ns) + " |", "|---|" + "---|" * len(ns)]
    for c, name in (("engram", "**engram**"), ("engram_no_push",) * 2, ("engram_chain",) * 2, ("engram_no_trust",) * 2,
                    ("flat", "flat (newest notes)"), ("flat_search", "flat_search (BM25)"), ("none",) * 2):
        ms = [runs[n]["conditions"][c] for n in ns]
        out.append(f"| {name} | " + " | ".join(
            " / ".join(f(m[k]) for k in ("coverage", "stale_rate", "wrong_rate", "accuracy")) for m in ms) + " |")
    e = [runs[n]["conditions"]["engram"] for n in ns]
    out += ["", "Sample sizes (needed facts / corrected / wrongly claimed): " +
            ", ".join(f"{m['needed']:,} / {m['stale_n']:,} / {m['wrong_n']:,} at {n:,} agents" for n, m in zip(ns, e)) +
            ". Average memory context used by `engram`: " + ", ".join(f"{m['context_tokens_avg']:,.0f}" for m in e) +
            " tokens.", "", "### Throughput and correctness", ""]
    cols = [(f"{n:,}", runs[n]) for n in ns]
    if slow:
        cols.append((f"{slow['agents']:,}, {slow['latency'] * 1000:.0f} ms model latency", slow))
    out += ["| | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, fn in (
            ("agent runs in the harness (1)", lambda x: f"{x['agents_run']:,}"),
            ("wall time, total (s)", lambda x: f"{x['seconds']['total']:,.1f}"),
            ("&nbsp;&nbsp;write phase / consolidation / answer (s)", lambda x: " / ".join(
                f"{x['seconds'][k]:,.1f}" for k in ("write", "consolidate", "answer"))),
            ("agent runs per second", lambda x: f"{x['agents_per_s']}"),
            ("Engram records in the write phase", lambda x: f"{x['records_written']:,}"),
            ("Engram records per second (write phase)", lambda x: f"{x['records_per_s']:,.0f}"),
            ("digests written by consolidation", lambda x: f"{x['digests_written']:,}"),
            ("peak agents in flight: writing / answering",
             lambda x: f"{x['peak_by_phase']['write']} / {x['peak_by_phase']['answer']}"),
            ("auto-context (recall) latency p50 / p95 (ms)",
             lambda x: f"{x['recall_latency_ms']['p50']:.1f} / {x['recall_latency_ms']['p95']:.1f}"),
            ("board: tasks done / failed (= the wrong claims)", lambda x: f"{x['board']['done']:,} / {x['board']['failed']:,}"),
            ("lost leases / stale rejections", lambda x: f"{x['board']['lost_leases']} / {x['board']['stale_rejected']}"),
            ("CAS counter: increments = final = versions",
             lambda x: f"{x['cas']['increments']}" if x["cas"]["exact"] else f"NOT EXACT: {x['cas']}"),
            ("CAS conflicts retried", lambda x: f"{x['cas']['conflicts']:,}"),
            ("peak RSS (MB)", lambda x: f"{x.get('peak_rss_mb') or x.get('max_rss_mb'):,.0f}")):
        out.append(f"| {name} | " + " | ".join(fn(x) for _, x in cols) + " |")
    m = r["machine"]
    out += ["", f"Run {r['utc']} on {m.get('cpu', m) if isinstance(m, dict) else m}; raw results: "
            "`bench/results/memory/swarm.json`, `swarm_latency.json`."]
    return "\n".join(out)


def write_bench() -> None:
    page = PAGE.parents[1] / "ENGRAM_BENCH.md"
    s, e = "<!-- swarm-bench:start -->", "<!-- swarm-bench:end -->"
    body = page.read_text(encoding="utf-8")
    text = swarm_bench(read_json("swarm.json"), read_json("swarm_latency.json"))
    page.write_text(body[:body.index(s) + len(s)] + "\n\n" + text + "\n\n" + body[body.index(e):], encoding="utf-8")


def blocks(lines: list[str]) -> list[list[str]]:
    """The markdown tables in ``lines``, each as its own list of rows."""
    out, cur = [], []
    for ln in [*lines, ""]:
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            out.append(cur)
            cur = []
    return out


def write(tables: list[list[str]], page: Path = PAGE) -> tuple[int, list[str]]:
    """Replace each table of the page's results sections that has the same header row; return what had no match.

    Only tables after "## 1." are touched: the rounds above it are history."""
    new = {t[0]: t for t in tables}
    head, sep, body = page.read_text(encoding="utf-8").partition("\n## 1. ")
    lines, out, used, i = (sep + body).split("\n"), [], set(), 0
    while i < len(lines):
        if lines[i].startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            t = new.get(lines[i])
            out += t if t else lines[i:j]
            if t:
                used.add(lines[i])
            i = j
        else:
            out.append(lines[i])
            i += 1
    page.write_text(head + "\n".join(out), encoding="utf-8")
    return len(used), [h for h in new if h not in used]


def main() -> None:
    tables = []
    for name, fn in (("locomo.json", locomo), ("swarm.json", swarm), ("micro.json", micro)):
        r = read_json(name)
        if r is not None:
            out = fn(r)
            tables += blocks(out)
            if "--write" not in sys.argv:
                print(f"\n### {name}\n")
                print("\n".join(out))
    if "--write" in sys.argv:
        write_bench()
        n, missing = write(tables)
        print(f"{n} tables written")
        for h in missing:
            print("no table with this header in the page:", h)


if __name__ == "__main__":
    main()
