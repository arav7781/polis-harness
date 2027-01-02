"""Applies the win rules of SEEDS.md. Written while the first scored run was still going, before any result was looked at.

    python analyse.py <results dir>          # prints the tables, writes verdicts.json
"""
import json, random, sys
from pathlib import Path
D = Path(sys.argv[1]); NAMES = {"polis": "Polis", "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI", "agents": "OpenAI Agents SDK",
    "openai-agents": "OpenAI Agents SDK", "opencode": "OpenCode", "dsh": "DeepSeek Harness", "plain": "Plain asyncio", "search": "Keyword search, no harness",
    "alone": "One search, no team", "full-context": "Full context, no harness", "no-memory": "No memory", "no-harness": "Model alone"}
L = "+minilm"
out = {}
def load(n): p = D / n; return json.loads(p.read_text()) if p.exists() else None
def name(k): return NAMES[k.replace(L, "")] + (" (learned embedder)" if L in k else "")
mean = lambda x: sum(x) / len(x) if x else None
f = lambda v: "-" if v is None else f"{v:.3f}"

def goal():
    runs, seeds = {}, set()
    for file, tag in (("goal.json", ""), ("goal_learned.json", L)):
        d = load(file)
        for r in (d or {}).get("runs", []) + ((d or {}).get("replaced_failures") or []):
            seeds.add(r["seed"]); runs.setdefault((r["fw"] + tag, r["n"]), {}).setdefault(r["seed"], []).append(r)
    seeds = sorted(seeds)
    for n in sorted({n for _, n in runs}):
        keys = [k for k, m in runs if m == n]
        val = {k: {m: [] for m in ("clean", "goal_completion", "accuracy", "filed_right", "coverage", "stale_rate", "wrong_rate")} for k in keys}
        for k in keys:
            for s in seeds:
                rs = runs[k, n].get(s)
                if not rs: continue
                ok = next((r for r in rs if r.get("ok")), None)      # failed twice counts as 0
                for m in val[k]: val[k][m].append((ok or {}).get(m) or 0.0)
        print(f"\n### {n} writers, worlds {seeds}")
        print("| harness | memory (clean) | tasks finished | answers right | filed right | found | stale | wrong |\n|" + "---|" * 8)
        for k in sorted(keys, key=lambda k: -mean(val[k]["goal_completion"])):
            v = val[k]; g = lambda m: f"{f(mean(v[m]))} ({f(min(v[m]))}-{f(max(v[m]))})"
            print(f"| {name(k)} | {g('clean')} | {g('goal_completion')} | {g('accuracy')} | " + " | ".join(f(mean(v[m])) for m in ("filed_right", "coverage", "stale_rate", "wrong_rate")) + " |")
        for m in ("clean", "goal_completion"):
            P = val["polis"][m]; res = {}
            for k in keys:
                if k == "polis" or L in k: continue
                kk = max([x for x in (k, k + L) if x in keys], key=lambda x: mean(val[x][m]))     # the rival's better row
                V = val[kk][m]
                res[name(kk)] = "Polis ahead" if min(P) > max(V) else "Polis behind" if max(P) < min(V) else "too close to call"
            print(f"{n} writers, {m}:", res); out[f"goal/{n}/{m}"] = res

def boot(a, b, draws=10000):
    """95 % interval of the mean paired difference per question."""
    d = [x - y for x, y in zip(a, b)]; r = random.Random(1); n = len(d)
    s = sorted(sum(r.choices(d, k=n)) / n for _ in range(draws))
    return mean(d), s[int(.025 * draws)], s[int(.975 * draws) - 1]

def compare(title, rows, base="polis"):
    """rows: system -> {question: score}. Same questions for everybody; an absent answer is 0."""
    qs = sorted(set().union(*(set(v) for v in rows.values())), key=str)
    sc = {k: [v.get(q, 0.0) for q in qs] for k, v in rows.items()}
    print(f"\n### {title}: {len(qs)} questions"); res = {}
    for k in sorted(sc, key=lambda k: -mean(sc[k])): print(f"| {name(k)} | {f(mean(sc[k]))} |")
    if base in sc:
        for k in sc:
            if k == base or L in k: continue
            kk = max([x for x in (k, k + L) if x in sc], key=lambda x: mean(sc[x]))
            m, lo, hi = boot(sc[base], sc[kk])
            res[name(kk)] = ("Polis ahead" if lo > 0 else "Polis behind" if hi < 0 else "too close to call") + f" ({m:+.3f}, {lo:+.3f} to {hi:+.3f})"
        for k, v in res.items(): print("   vs", k, v)
    out[title] = {"means": {name(k): round(mean(v), 4) for k, v in sc.items()}, "polis_vs": res}

def research():
    for key, label in (("f1", "Deep research F1"), ("em", "Deep research exact match")):
        rows = {}
        for file, tag in (("research.json", ""), ("research_learned.json", L)):
            for r in (load(file) or {}).get("runs", []):
                if r.get("ok"):
                    for x in r["rows"]: rows.setdefault(r["fw"] + tag, {})[r["set"], r["seed"], x["id"]] = x[key]
        if rows: compare(label, rows)

def public():
    loc = {}
    for d, tag in ((D / "locomo", ""), (D / "learned/locomo", L)):
        for p in d.glob("*/*.jsonl"):
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if "f1" in r: loc.setdefault(p.stem + tag, {})[r["key"]] = r["f1"]
    if loc:
        compare("LoCoMo F1", loc)      # amendment of 2027-01-02 in SEEDS.md: no verdict against the one harness whose input didn't fit the model
        out["LoCoMo F1"]["polis_vs"]["OpenAI Agents SDK"] = "no verdict: 61 of 100 questions did not fit the model's window"
    for pool in ("6k", "32k", "262k"):
        rows = {}
        for d, tag in ((load("mab.json"), ""), (load("learned/mab.json"), L)):
            for s, by in (d or {}).get("rows", {}).items():
                if pool in by: rows[s + tag] = {x["q"]: float(x["right"]) for x in by[pool]}
        if rows: compare(f"MemoryAgentBench {pool}", rows)
    b = load("bfcl.json")
    if b: compare("BFCL", {s: {x["id"]: float(x["right"]) for x in r} for s, r in b["rows"].items()})
goal(); research(); public()
(D / "verdicts.json").write_text(json.dumps(out, indent=1))
