"""Deep research, one run at a time in run.py's own shuffled order; the learned-embedder rows after each sample.
Takes the minutes it may run; finished runs are kept, a failed one is repeated once."""
import gzip, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
SEEDS = ["71037", "101748", "585055"]
FW = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain", "search", "alone"]
HOME = Path.home() / "w"; OUT = HOME / "results"; SHARE = Path("/mnt/project-files/polis/independent-test/results")
t0, limit, left = time.time(), float(sys.argv[1]) * 60, 0
load = lambda f: json.loads((OUT / f).read_text()) if (OUT / f).exists() else {"runs": []}
plan = []
for s in SEEDS:
    o = list(FW); random.Random(f"hotpot/{s}").shuffle(o); plan += [("research.json", f, s) for f in o]
    o = ["langgraph", "autogen", "crewai"]; random.Random(f"hotpot/{s}").shuffle(o); plan += [("research_learned.json", f, s) for f in o]
for file, fw, s in plan:
    k = lambda r: (r.get("fw"), str(r.get("seed"))) == (fw, s)
    d = load(file); fails = sum(k(r) and not r.get("ok") for r in d["runs"] + (d.get("replaced_failures") or []))
    if any(k(r) and r.get("ok") for r in d["runs"]) or fails >= 2: continue
    left += 1
    if time.time() - t0 + 12 * 60 > limit: continue
    env = dict(os.environ)
    if "learned" in file: env["TESTER_EMBED"] = "minilm"
    with open(OUT / (file[:-5] + ".log"), "a") as log:
        subprocess.run([os.environ["PY"], "-m", "bench.research.run", "--model", "ollama/qwen2.5-1.5b-instruct-q8_0", "--results-dir", str(OUT),
            "--out", file, "--append", "--run-minutes", "180", "--seeds", s, "--projects", "16", "--only", fw], cwd=os.environ["R"], env=env, stdout=log, stderr=log)
    left -= 1
    with open(HOME / "slm/answers.jsonl", "rb") as a, gzip.open(OUT / "model-answers.jsonl.gz", "wb", 5) as b: shutil.copyfileobj(a, b)
    for p in OUT.iterdir():
        if p.is_file(): shutil.copyfile(p, SHARE / p.name)
print("LEFT", left)
