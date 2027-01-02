"""The learned-embedder table and the scorecard picture of the report, from verdicts.json and the raw results."""
import json, os, sys
from pathlib import Path
R = Path(os.environ["R"]); sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "bench"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotstyle as ps
S = Path.home() / "w/results"; V = json.loads((S / "verdicts.json").read_text())
L = " (learned embedder)"
# scripted goal benchmark at 1,000 writers: the same rule (worst world against best world)
full = [r for r in json.loads((R / "bench/results/goal/full.json").read_text())["runs"] if r["n"] == 1000 and not r["crash"]]
def scripted(m):
    g = {}
    for r in full: g.setdefault(r["fw"], []).append(r[m] or 0.0)
    N = {"langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI", "agents": "OpenAI Agents SDK", "opencode": "OpenCode", "dsh": "DeepSeek Harness", "plain": "Plain asyncio", "search": "Keyword search, no harness"}
    P = g["polis"]; return {n: "Polis ahead" if min(P) > max(g[k]) else "Polis behind" if max(P) < min(g[k]) else "too close to call" for k, n in N.items()}
TESTS = [("Tasks finished\n50 agents", V["goal/50/goal_completion"]), ("Tasks finished\n200 agents", V["goal/200/goal_completion"]), ("Memory\n50 agents", V["goal/50/clean"]),
         ("Memory\n200 agents", V["goal/200/clean"]), ("Tasks, scripted\n1,000 agents", scripted("goal_completion")), ("Deep\nresearch", V["Deep research F1"]["polis_vs"]), ("LoCoMo", V["LoCoMo F1"]["polis_vs"]),
         ("MemoryAgent-\nBench, 455 facts", V["MemoryAgentBench 6k"]["polis_vs"]), ("MemoryAgent-\nBench, 2,310", V["MemoryAgentBench 32k"]["polis_vs"]),
         ("MemoryAgent-\nBench, 18,332", V["MemoryAgentBench 262k"]["polis_vs"]), ("BFCL", V["BFCL"]["polis_vs"])]
ROWS = ["LangGraph", "AutoGen", "CrewAI", "OpenAI Agents SDK", "OpenCode", "DeepSeek Harness", "Keyword search, no harness"]
COL = {"ahead": ("#2a7de1", "white"), "level": ("#e6e6e3", "#444444"), "behind": ("#d9480f", "white"), "": ("#fafaf8", "#9a9a9a")}
fig, ax = plt.subplots(figsize=(14.4, 5.6))
count = {"ahead": 0, "level": 0, "behind": 0}
for j, (_, v) in enumerate(TESTS):
    for i, h in enumerate(ROWS):
        t = v.get(h) or v.get(h + L) or ("" if h != "Keyword search, no harness" else v.get("Model alone", ""))
        k = "ahead" if t.startswith("Polis ahead") else "behind" if t.startswith("Polis behind") else "level" if t.startswith("too close") else ""
        if k: count[k] += 1
        bg, fg = COL[k]
        ax.add_patch(plt.Rectangle((j + .03, i + .05), .94, .90, color=bg, lw=0))
        ax.text(j + .5, i + .5, {"ahead": "ahead", "level": "too close", "behind": "behind", "": "no verdict" if t else "not run"}[k], ha="center", va="center", color=fg, fontsize=9.5, weight="bold" if k in ("ahead", "behind") else "normal")
ax.axhline(6, color="#8a8a8a", lw=1); ax.axvline(6, ymin=0, ymax=1, color="#8a8a8a", lw=1); 
ax.set_xlim(0, len(TESTS)); ax.set_ylim(len(ROWS), 0); ax.set_xticks([j + .5 for j in range(len(TESTS))]); ax.set_xticklabels([t for t, _ in TESTS], fontsize=9)
ax.xaxis.tick_top(); ax.set_yticks([i + .5 for i in range(len(ROWS))]); ax.set_yticklabels(ROWS, fontsize=10.5); ax.tick_params(length=0); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.text(3, -1.02, "tasks designed by Polis's authors", ha="center", fontsize=10, color="#555555"); ax.text(8.5, -1.02, "benchmarks designed by others", ha="center", fontsize=10, color="#555555")
fig.suptitle("Polis against each of the others: clearly ahead, too close to call, clearly behind", x=.01, ha="left", fontsize=14)
fig.text(.01, .02, "Ahead or behind: no overlap between worlds (tasks, memory) or a 95% interval of the difference that leaves out zero (the others). Small model Qwen2.5-1.5B, except the scripted column. Not run: the harness has no memory\n"
         "that fits this test. No verdict: most questions didn't fit the small model's window. BFCL's last row is the model alone. Deep research: public questions, the team task was written by Polis's authors.", fontsize=8, color="#666666")
fig.subplots_adjust(left=.155, right=.995, top=.77, bottom=.11)
fig.savefig(R / "docs/bench/independent_scorecard.png", dpi=110, facecolor="white"); print(count)
# table
g = {}
for f, tag in (("goal.json", ""), ("goal_learned.json", L)):
    for r in json.loads((S / f).read_text())["runs"]:
        if r["n"] == 200: g.setdefault(r["fw"] + tag, []).append(r)
m = lambda k, a: sum(r[a] or 0 for r in g[k]) / len(g[k])
rows = []
for k, n in (("langgraph", "LangGraph"), ("autogen", "AutoGen"), ("crewai", "CrewAI")):
    for tag, e in (("", "Polis's hashing one"), (L, "all-MiniLM-L6-v2")):
        mab = " / ".join(f"{V[f'MemoryAgentBench {p}']['means'][n + tag]:.2f}" for p in ("6k", "32k", "262k"))
        rows.append(f"| {n} | {e} | {m(k + tag, 'clean'):.3f} | {m(k + tag, 'goal_completion'):.3f} | {V['Deep research F1']['means'][n + tag]:.3f} | {V['LoCoMo F1']['means'][n + tag]:.3f} | {mab} |")
(Path.home() / "w/draft/learned.md").write_text("\n".join(rows)); print("\n".join(rows))
