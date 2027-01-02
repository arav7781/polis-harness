"""The two headline measures, one run at a time in the same shuffled order run_goal uses, copied out after each run.
Takes the minutes it may run and stops by itself so that it can be started again; finished runs are kept (--append). A run that fails is
repeated once; every failure stays in the file (runs or replaced_failures)."""
import gzip, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
SEEDS = [229505, 288629, 428366, 700665]
FW = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain", "search"]
HOME = Path.home() / "w"; OUT = HOME / "results"; SHARE = Path("/mnt/project-files/polis/independent-test/results")
for d in (OUT, SHARE): d.mkdir(parents=True, exist_ok=True)
t0, limit = time.time(), float(sys.argv[1]) * 60
def load(f): return json.loads((OUT / f).read_text()) if (OUT / f).exists() else {"runs": []}
plan = []
for s in SEEDS:
    for n in (50, 200):
        o = list(FW); random.Random(f"{s}/{n}").shuffle(o); plan += [("goal.json", f, n, s) for f in o]
    o = ["langgraph", "autogen", "crewai"]; random.Random(f"{s}/200").shuffle(o); plan += [("goal_learned.json", f, 200, s) for f in o]
left = 0
for file, fw, n, s in plan:
    d = load(file); k = lambda r: (r.get("fw"), r.get("n"), r.get("seed")) == (fw, n, s)
    fails = sum(k(r) and not r.get("ok") for r in d["runs"] + (d.get("replaced_failures") or []))
    if any(k(r) and r.get("ok") for r in d["runs"]) or fails >= 2: continue
    left += 1
    if time.time() - t0 + 60 * (12 if n == 50 else 35 if fw == "crewai" else 24) > limit: continue      # would not finish in time: next start
    env = dict(os.environ)
    if "learned" in file: env["TESTER_EMBED"] = "minilm"
    with open(OUT / (file[:-5] + ".log"), "a") as log:
        subprocess.run([os.environ["PY"], "-m", "bench.slm.run_goal", "--model", "ollama/qwen2.5-1.5b-instruct-q8_0",
            "--results-dir", str(OUT), "--out", file, "--append", "--run-minutes", "180", "--total-hours", "100",
            "--seeds", str(s), "--sizes", str(n), "--only", fw], cwd=os.environ["R"], env=env, stdout=log, stderr=log)
    left -= 1
    with open(HOME / "slm/answers.jsonl", "rb") as a, gzip.open(OUT / "model-answers.jsonl.gz", "wb", 5) as b: shutil.copyfileobj(a, b)
    for p in OUT.iterdir(): shutil.copyfile(p, SHARE / p.name)
    r = next((r for r in load(file)["runs"] if k(r)), {})
    print(time.strftime("%H:%M"), "L" if "learned" in file else " ", s, n, fw, {x: r.get(x) for x in ("ok", "clean", "goal_completion", "accuracy", "filed_right", "error", "wall_with_startup_s", "stats")}, flush=True)
print("LEFT", left)
