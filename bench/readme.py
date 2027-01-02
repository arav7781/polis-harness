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
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain", "search"]
NOT_YET = "_Pending: the run on the frozen version has not finished yet._"
NAMES = {"polis": "**Polis**", "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI",
         "agents": "OpenAI Agents SDK", "opencode": "OpenCode", "dsh": "DeepSeek Harness", "plain": "Plain asyncio",
         "search": "Keyword search, no harness"}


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


def _rng(rs: list, key: str) -> str:
    v = [r[key] or 0.0 for r in rs]
    return f"{fmean(v):.2f}" + (f" ({min(v):.2f}-{max(v):.2f})" if len(v) > 1 else "")


def _measures(runs: list, n: int, first: str) -> str:
    rows = []
    for fw in ORDER:
        rs = [r for r in runs if r["fw"] == fw and r["n"] == n]
        if rs:
            rows.append([NAMES[fw], _rng(rs, "clean"), _rng(rs, "goal_completion"), _rng(rs, "accuracy")])
    return table([first, "memory: needed facts found, up to date and clean", "tasks finished, all answers right",
                  "single answers right"], rows)


def goal() -> str:
    d = load("goal/full.json")
    runs = [r for r in (d or {}).get("runs", []) if r.get("ok") and not r["crash"] and "clean" in r]
    if not runs:
        return NOT_YET
    n = max(r["n"] for r in runs)
    return _measures(runs, n, f"{n:,} writer agents, {len({r['seed'] for r in runs})} worlds, scripted model")


def coordination() -> str:
    con, cr, z = (load(f"harnesses/{x}.json") for x in ("contention", "crash", "zombie"))
    keys = [k for k in ORDER if k not in ("plain", "search")]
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
        bad = {n: (r.get("failures") or 0) + (r.get("wrong") or 0) for n, r in rs.items()}
        ok = [r for r in rs.values() if r.get("ok") and not bad[r["n"]]]
        top = max(ok, key=lambda r: r["n"]) if ok else None
        rows.append([NAMES[fw]] + [f"{rs[n]['wall_s']:,.1f}" + (" (broken runs)" if bad[n] else "") if rs.get(n, {}).get("ok") else "did not finish"
                                   if n in rs and not rs[n].get("skipped") else "not run" for n in sizes] +
                    [f"{top['peak_rss_mb']:,.0f} MB (N = {top['n']:,})" if top else "-"])
    def wall(fw, n):
        return next((r["wall_s"] for r in d["results"].get(fw, []) if r["n"] == n and r.get("ok") and not r.get("failures")
                     and not r.get("wrong")), float("inf"))
    faster = [NAMES[fw] for fw in ORDER if fw not in ("polis", "plain") and all(wall(fw, n) < wall("polis", n) for n in sizes)]
    return table(["seconds"] + [f"N = {n:,}" for n in sizes] + ["peak memory at the largest size without errors"], rows) + \
        (f"\n\nFaster than Polis at all three sizes: {', '.join(faster)}." if faster else "")


def slm() -> str:
    d = load("slm/goal.json")
    runs = [r for r in (d or {}).get("runs", []) if r.get("ok")]
    parts = []
    for n in sorted({r["n"] for r in runs}):
        k = len({r["seed"] for r in runs if r["n"] == n})
        parts.append(_measures(runs, n, f"{n:,} writer agents, {k} worlds, small model"))
    return "\n\n".join(parts) or NOT_YET


def public() -> str:
    lme, loc, mab, bf = load("memory/longmemeval.json"), load("slm/locomo_summary.json"), load("slm/mab.json"), \
        load("slm/bfcl.json")
    if not (lme and loc and mab and bf):
        return NOT_YET
    cols = {"polis": ("engram", "polis"), "langgraph": ("langgraph", "langgraph"), "autogen": (None, "autogen"),
            "crewai": (None, "crewai"), "agents": (None, "openai-agents"), "search": ("bm25_official", "search")}

    def cell(doc, key, fn):
        v = (doc.get("systems") or {}).get(key)
        return fn(v) if isinstance(v, dict) and v else "-"
    pm = lambda v, k, ci: f"{v[k]:.2f} ± {v.get(ci) or 0:.2f}"  # noqa: E731
    rows = []
    for fw, (mem, name) in cols.items():
        rows.append([NAMES[fw],
                     pm({"v": lme["overall"][mem]["session/recall_all@5"], "c": lme["ci95"][mem]["session/recall_all@5"]},
                        "v", "c") if mem else "-",
                     cell(loc, name, lambda v: pm(v, "f1", "f1_ci95") if v.get("questions") else "-"),
                     cell(mab, name, lambda v: pm(v["32k"], "accuracy", "ci95") if "32k" in v else "-"),
                     cell(bf, name if name != "search" else "no-harness", lambda v: pm(v, "accuracy", "ci95"))])
    return table(["", "LongMemEval: all the evidence in the top 5 (no model)", "LoCoMo: answer F1",
                  "MemoryAgentBench: right after facts changed (32k pool)", "BFCL v3: right function call"], rows)


def research() -> str:
    d = load("slm/research.json")
    if not d:
        return NOT_YET
    from bench.slm.runs import RESEARCH_SETS, mean, research_runs
    runs = research_runs(d)
    span = lambda rs, k: f"{mean(rs, k):.2f} ({min(r[k] or 0 for r in rs):.2f}-{max(r[k] or 0 for r in rs):.2f})"  # noqa: E731
    sets = [s for s in RESEARCH_SETS if (s, "polis") in runs]
    rows = [[label] + [c for s in sets for c in ((span(runs[s, fw], "f1"), span(runs[s, fw], "findings_kept") if fw != "alone" else "-")
                                                 if (s, fw) in runs else ("-", "-"))]
            for fw, label in [*NAMES.items(), ("alone", "One search, one answer, no team")]]
    k = len(runs[sets[0], "polis"])
    return table([f"{k} samples of {d['projects']} questions, small model"] +
                 [c for s in sets for c in (f"{RESEARCH_SETS[s]}: answer F1", "own findings at hand")], rows)


def core() -> str:
    from bench.memory.core import table as t
    return t() if load("memory/core.json") else NOT_YET


def memory() -> str:
    lo, sw = load("memory/locomo.json"), load("memory/swarm.json")
    held = lo["splits"]["heldout_answerable"]["rank"]
    runs = [r for r in (sw["runs"].values() if isinstance(sw["runs"], dict) else sw["runs"])
            if r["budget"] == 1500 and r["seed"] == 7]
    runs.sort(key=lambda r: r["agents"])
    eng = [r["conditions"]["engram"] for r in runs]
    flat = [r["conditions"]["flat"]["coverage"] for r in runs]
    low = min(e["coverage"] for e in eng)
    bad = max(max(e["stale_rate"], e["wrong_rate"]) for e in eng)
    return (f"* **LoCoMo, retrieval only** (Maharana et al., ACL 2024): Engram finds {held['engram']['r@10']:.1%} of the "
            f"evidence in its top 10, BM25 {held['bm25']['r@10']:.1%}.\n"
            f"* **Swarm, {runs[0]['agents']:,} to {runs[-1]['agents']:,} scripted agents**: Engram puts at least {low:.0%} of "
            f"the needed facts in context, with an outdated or refuted value for at most {bad:.0%} of the changed ones. "
            f"Newest-first shared notes hold {flat[0]:.0%} at {runs[0]['agents']:,} agents and {flat[-1]:.0%} at "
            f"{runs[-1]['agents']:,}.")


BLOCKS = {"memory": memory, "machine": machine, "goal": goal, "coordination": coordination, "scale": scale, "slm": slm, "public": public, "research": research,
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
