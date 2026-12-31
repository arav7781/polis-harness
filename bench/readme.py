"""Every benchmark table of README.md, written from the raw results.

    python -m bench.readme            # rewrite the marked blocks of README.md
    python -m bench.readme --check    # exit 1 if a block differs from the results (tests/test_readme_numbers.py)

A number in README.md that isn't inside a block is prose: keep those few, and check them by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import fmean

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "bench" / "results"
README = REPO / "README.md"
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]
NAMES = {"polis": "**Polis**", "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI",
         "agents": "OpenAI Agents SDK", "opencode": "OpenCode", "dsh": "DeepSeek Harness", "plain": "Plain asyncio"}


def load(rel: str):
    p = RESULTS / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def machine() -> str:
    d = load("goal/full.json")
    m, p = d["machine"], d["packages"]
    cpu = m["cpu"].replace("(R)", "").replace("  ", " ")
    return (f"Machine: {cpu}, {m['cpus']} virtual CPUs, {m['ram_gb']} GB RAM, Python {m['python']}, one process per run. "
            f"Frameworks: LangGraph {p['langgraph']}, AutoGen AgentChat {p['autogen-agentchat']}, CrewAI {p['crewai']}, "
            f"OpenAI Agents SDK {p['openai-agents']}, OpenCode and DeepSeek Harness through their official SDKs "
            "([exact versions](bench/results/harnesses/provenance.json)).")


def goal() -> str:
    d = load("goal/full.json")
    n = max(d["sizes"])
    rows = []
    for fw in ORDER:
        rs = [r for r in d["runs"] if r.get("ok") and r["fw"] == fw and r["n"] == n and not r["crash"]]
        if rs:
            v = [fmean(r[k] for r in rs) for k in ("accuracy", "goal_completion", "stale_rate", "wrong_rate")]
            rows.append([NAMES[fw]] + [f"{x:.3f}" for x in v] + [f"{fmean(r['wall_with_startup_s'] for r in rs):.1f}"])
    return table([f"{n:,} writer agents", "accuracy", "goal completed", "stale values in context",
                  "wrong values in context", "run time (s)"], rows)


def coordination() -> str:
    con, cr, z = (load(f"harnesses/{x}.json") for x in ("contention", "crash", "zombie"))
    keys = [k for k in ORDER if k != "plain"]
    n = max(r["n"] for rs in con["results"].values() for r in rs)

    def lost(fw, naive):
        """Lost updates of 1,000: the plain way, or with the framework's own primitive (not an app's lock)."""
        rs = [r for r in con["results"].get(fw, []) if r.get("ok") and r["n"] == n and r.get("counter") is not None
              and (r["mode"] == "naive") == naive and r["mode"] in ("naive", "crdt", "reducer", "memory")]
        return f"{min(r['lost_counter'] for r in rs):,}" if rs else "no such feature" if not naive else "-"

    def zom(fw):
        rs = [r for r in z["results"].get(fw, []) if "error" not in r]
        return f"{sum(bool(r['stale_result_accepted']) for r in rs)} of {len(rs)}" if rs else "not measured"

    def twice(fw):
        rs = cr["results"].get(fw) or []
        return f"{fmean(r['done_twice'] for r in rs):.1f}" if rs else "-"
    rows = [[f"{n:,} agents add 1 to a shared counter, plain read then write: updates lost"] + [lost(k, True) for k in keys],
            ["the same with the framework's own safe way"] + [lost(k, False) for k in keys],
            ["a frozen worker wakes after its task moved on: stale result accepted"] + [zom(k) for k in keys],
            [f"a {cr['tasks']}-task job killed half way: tasks done twice"] + [twice(k) for k in keys]]
    return table([""] + [NAMES[k] for k in keys], rows)


def scale() -> str:
    d = load("harnesses/scale.json")
    sizes = d["sizes"][-3:]
    rows = []
    for fw in ORDER:
        rs = {r["n"]: r for r in d["results"].get(fw, [])}
        if not rs:
            continue
        ok = [r for r in rs.values() if r.get("ok")]
        top = max(ok, key=lambda r: r["n"]) if ok else None
        rows.append([NAMES[fw]] + [f"{rs[n]['wall_s']:,.1f}" if rs.get(n, {}).get("ok") else "did not finish"
                                   if n in rs and not rs[n].get("skipped") else "not run" for n in sizes] +
                    [f"{top['peak_rss_mb']:,.0f} MB (N = {top['n']:,})" if top else "-"])
    return table(["seconds"] + [f"N = {n:,}" for n in sizes] + ["peak memory at the largest finished size"], rows)


def slm() -> str:
    d = load("slm/goal.json")
    sizes = sorted({r["n"] for r in d["runs"] if r.get("ok")})
    held: dict = {}
    for p in sorted((RESULTS / "slm" / "heldout").glob("goal_seed*.json")):
        for r in json.loads(p.read_text(encoding="utf-8"))["runs"]:
            if r.get("ok"):
                held.setdefault("before" if p.stem.endswith("_before") else r["fw"], []).append(r)
    rows = []
    for fw in ORDER:
        rs = {r["n"]: r for r in d["runs"] if r["fw"] == fw and r.get("ok")}
        rows.append([NAMES[fw]] + [f"{rs[n]['accuracy']:.2f}" if n in rs else "-" for n in sizes] +
                    [f"{fmean(r['accuracy'] for r in held[fw]):.2f}" if fw in held else "-"])
    if "before" in held:
        rows.insert(1, ["Polis before the fix"] + ["-"] * len(sizes) + [f"{fmean(r['accuracy'] for r in held['before']):.2f}"])
    n = held["polis"][0]["n"] if "polis" in held else 0
    seeds = " and ".join(str(s) for s in sorted({r["seed"] for r in held.get("polis", [])}))
    return table(["answers fresh and correct"] + [f"{x:,} writers" for x in sizes] +
                 [f"{n:,} writers, unseen worlds (seeds {seeds})"], rows)


def public() -> str:
    lme, loc, mab, bf = load("memory/longmemeval.json"), load("slm/locomo_summary.json"), load("slm/mab.json"), \
        load("slm/bfcl.json")
    cols = {"polis": ("engram", "polis"), "langgraph": ("langgraph", "langgraph"), "autogen": (None, "autogen"),
            "crewai": (None, "crewai"), "agents": (None, "openai-agents")}

    def cell(doc, key, fn):
        v = ((doc or {}).get("systems") or {}).get(key)
        return fn(v) if isinstance(v, dict) and v else "-"
    rows = []
    for fw, (mem, name) in cols.items():
        rows.append([NAMES[fw],
                     f"{lme['overall'][mem]['session/recall_all@5']:.2f}" if mem else "-",
                     cell(loc, name, lambda v: f"{v['f1']:.2f} ± {v.get('f1_ci95') or 0:.2f}" if v.get("questions") else "-"),
                     cell(mab, name, lambda v: f"{v['32k']['accuracy']:.2f} ± {v['32k']['ci95']:.2f}" if "32k" in v else "-"),
                     cell(bf, name, lambda v: f"{v['accuracy']:.2f} ± {v['ci95']:.2f}")])
    rows.append(["Baseline without a harness", f"{lme['overall']['bm25_official']['session/recall_all@5']:.2f} (BM25)",
                 cell(loc, "full-context", lambda v: f"{v['f1']:.2f} ± {v.get('f1_ci95') or 0:.2f} (whole conversation)"),
                 cell(mab, "no-memory", lambda v: f"{v['32k']['accuracy']:.2f} (no memory)" if "32k" in v else "-"),
                 cell(bf, "no-harness", lambda v: f"{v['accuracy']:.2f} ± {v['ci95']:.2f} (model alone)")])
    return table(["", "LongMemEval: all evidence in the top 5 (no model)", "LoCoMo: answer F1",
                  "MemoryAgentBench: right after facts changed (32k pool)", "BFCL v3: right function call"], rows)


def core() -> str:
    from bench.memory.core import table as t
    return t()


BLOCKS = {"machine": machine, "goal": goal, "coordination": coordination, "scale": scale, "slm": slm, "public": public,
          "core": core}


def render(body: str) -> str:
    for name, fn in BLOCKS.items():
        s, e = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        if s in body:
            body = body[:body.index(s) + len(s)] + "\n\n" + fn() + "\n\n" + body[body.index(e):]
    return body


def main() -> int:
    old = README.read_text(encoding="utf-8")
    new = render(old)
    if "--check" in sys.argv:
        print("README.md matches the results" if new == old else "README.md differs from bench/results: python -m bench.readme")
        return int(new != old)
    README.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
