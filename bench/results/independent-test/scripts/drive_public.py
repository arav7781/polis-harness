"""LoCoMo, MemoryAgentBench and BFCL with the small model: one piece at a time into results/parts, then merged into the files
the repository's own report reads. Needs the server started with start-long."""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path
HOME = Path.home() / "w"; OUT = HOME / "results"; P = OUT / "parts"; SHARE = Path("/mnt/project-files/polis/independent-test/results")
SAMPLE = "963852"; t0, limit, left = time.time(), float(sys.argv[1]) * 60, 0
LONG = ["--model", "ollama/qwen2.5-1.5b-instruct-q8_0", "--base-url", "http://127.0.0.1:11435/v1", "--seed", SAMPLE]
SYS = ["polis", "langgraph", "autogen", "crewai", "search", "openai-agents", "full-context", "no-memory"]; LEARN = ["langgraph", "autogen", "crewai"]
jobs = []
for p in ("6k", "32k", "262k"):
    jobs += [("mab", p, s, "") for s in SYS if p == "6k" or s not in ("openai-agents", "full-context")] + [("mab", p, s, "learned") for s in LEARN]
jobs += [("bfcl", "", s, "") for s in ("no-harness", "polis", "langgraph", "autogen", "openai-agents", "crewai")]
jobs += [("locomo", "", s, "") for s in SYS] + [("locomo", "", s, "learned") for s in LEARN]
OUTFILE = {"mab": "mab.json", "bfcl": "bfcl.json", "locomo": "locomo_summary.json"}
ONLY, SKIP = os.environ.get("ONLY", "."), os.environ.get("SKIP", "^$")     # two drivers may share the work
for b, pool, s, emb in jobs:
    tag = "-".join(x for x in (b, pool, s, emb) if x)
    if not re.search(ONLY, tag) or re.search(SKIP, tag): continue
    d = P / "-".join(x for x in (b, pool, s, emb) if x)
    if (d / OUTFILE[b]).exists() and "finished" in json.loads((d / OUTFILE[b]).read_text()): continue
    left += 1
    need = 75 if b == "locomo" and s in ("openai-agents", "full-context") else 25
    if time.time() - t0 + need * 60 > limit: continue
    if subprocess.run(['curl','-sf','-m','20','--noproxy','127.0.0.1','http://127.0.0.1:11435/health'],capture_output=True).returncode: print('MODEL SERVER IS OFF'); break
    d.mkdir(parents=True, exist_ok=True); env = dict(os.environ)
    if emb: env["TESTER_EMBED"] = "minilm"
    extra = {"mab": ["--pools", pool], "bfcl": [], "locomo": ["--conversations", "conv-42,conv-43,conv-47", "--tasks", "100", "--concurrency",
        "1" if s in ("openai-agents", "full-context") else "4"]}[b]
    t = time.time()
    with open(d / "log.txt", "a") as log:
        subprocess.run([os.environ["PY"], "-m", f"bench.slm.run_{b}", *LONG, "--systems", s, "--results-dir", str(d), *extra], cwd=os.environ["R"], env=env, stdout=log, stderr=log)
    ok = (d / OUTFILE[b]).exists()
    left -= ok
    print(time.strftime("%H:%M"), d.name, "done" if ok else "FAILED", f"{time.time() - t:.0f}s", flush=True)
for b, emb in (("mab", ""), ("bfcl", ""), ("locomo", ""), ("mab", "learned"), ("locomo", "learned")):      # merge what is there
    doc = None; dst = OUT / emb if emb else OUT; dst.mkdir(exist_ok=True)
    for jb, pool, s, je in jobs:
        f = P / "-".join(x for x in (jb, pool, s, je) if x) / OUTFILE[jb]
        if (jb, je) != (b, emb) or not f.exists(): continue
        d = json.loads(f.read_text())
        if doc is None: doc = d; 
        elif b == "mab":
            for part in ("systems", "rows"): doc[part].setdefault(s, {}).update(d[part][s])
        elif b == "bfcl": doc["systems"][s], doc["rows"][s] = d["systems"][s], d["rows"][s]
        else: doc["systems"][s] = d["systems"][s]
        if b == "locomo":
            for j in f.parent.glob("locomo/*/*.jsonl"):
                q = dst / j.relative_to(f.parent); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(j, q)
    if doc: (dst / OUTFILE[b]).write_text(json.dumps(doc, indent=1))
shutil.copytree(OUT, SHARE, dirs_exist_ok=True)
print("LEFT", left)
