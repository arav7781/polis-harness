"""Before/after tables for docs/bench/MEMORY.md ("What we changed and why").

"Before" is the first benchmark run, kept in bench/results/memory/before/
(the code at commit 056dd5e); "after" is bench/results/memory/*.json.

    python -m bench.memory.compare
"""

from __future__ import annotations

import json
import os

from .common import RESULTS, read_json


def _before(name: str):
    path = os.path.join(RESULTS, "before", name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def group_commit(b: dict, a: dict) -> list[str]:
    out = ["| path | durability | threads | before rec/s (fsyncs/rec) | after rec/s (fsyncs/rec) |",
           "|---|---|---|---|---|"]

    def cell(rows, idx, d, t):
        x = next((x for x in rows if x["index"] == idx and x["durability"] == d and x["threads"] == t), None)
        return "-" if x is None else f"{x['records_per_s']:,.0f} ({x['wal_syncs'] / x['records']:.2f})"
    for idx in (True, False):
        for d in ("group", "sync", "none"):
            for t in (1, 8, 64, 256):
                out.append(f"| {'engine' if idx else 'log only'} | {d} | {t} | "
                           f"{cell(b['write_throughput'], idx, d, t)} | {cell(a['write_throughput'], idx, d, t)} |")
    return out


def recovery(b: dict, a: dict) -> list[str]:
    out = ["| records | before: Engram.open after a crash (s) | after: full re-index (s) | after: snapshot (s) | "
           "after: snapshot + 5% tail (s) |", "|---|---|---|---|---|"]
    bc = {x["records"]: x for x in b.get("crash_recovery") or ()}
    for x in a.get("cold_start") or ():
        old = bc.get(x["records"])
        out.append(f"| {x['records']:,} | {old['engine_open_s'] if old else '-'} | {x['reindex_open_s']} | "
                   f"{x['snapshot_open_s']} | {x['snapshot_tail_open_s']} |")
    return out


def swarm_budget(b: dict, a: dict) -> list[str]:
    def rows(r):
        return {x["budget"]: x for x in r["summary"]["by_budget"]}
    rb, ra = rows(b), rows(a)
    out = ["| budget | before: Engram coverage / accuracy | after: Engram coverage / accuracy | "
           "Flat + BM25 accuracy (after) |", "|---|---|---|---|"]
    for bud in sorted(set(rb) | set(ra)):
        x, y = rb.get(bud), ra.get(bud)
        def cov(z):
            if z is None:
                return "-"
            e = z["conditions"]["engram"]
            return f"{f(e['coverage'])} / {f(e['accuracy'])}"
        fs = f(y["conditions"]["flat_search"]["accuracy"]) if y else "-"
        out.append(f"| {bud:,} | {cov(x)} | {cov(y)} | {fs} |")
    return out


def locomo(b: dict, a: dict) -> list[str]:
    out = ["| metric (turn level) | before | after |", "|---|---|---|"]
    ob, oa = b["overall_answerable"], a["overall_answerable"]
    for m in ("r@1", "r@5", "r@10", "r@20", "mrr", "ndcg@10"):
        out.append(f"| answerable {m.upper().replace('MRR', 'MRR')} | {f(ob['rank']['engram'][m])} | "
                   f"{f(oa['rank']['engram'][m])} |")
    for c in ("single-hop", "multi-hop", "temporal", "open-domain", "adversarial"):
        out.append(f"| {c} R@10 | {f(b['by_category'][c]['rank']['engram']['r@10'])} | "
                   f"{f(a['by_category'][c]['rank']['engram']['r@10'])} |")
    for bud in ("1000", "2000", "4000"):
        out.append(f"| evidence in {int(bud):,}-token context | {f(ob['budget'][bud]['engram'])} | "
                   f"{f(oa['budget'][bud]['engram'])} |")
        out.append(f"| ... with digests | {f(ob['budget'][bud]['engram_digests'])} | "
                   f"{f(oa['budget'][bud]['engram_digests'])} |")
    return out


def main() -> None:
    pairs = (("micro.json", (group_commit, recovery)), ("swarm.json", (swarm_budget,)), ("locomo.json", (locomo,)))
    for name, fns in pairs:
        b, a = _before(name), read_json(name)
        if b is None or a is None:
            continue
        for fn in fns:
            print(f"\n### {fn.__name__} ({name})\n")
            print("\n".join(fn(b, a)))


if __name__ == "__main__":
    main()
