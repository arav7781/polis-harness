"""bench.goal.run --full with the same plan, order, limits and file, but it can be stopped and started again."""
import json, os, random, sys, time
sys.path.insert(0, os.environ["R"])
from bench.goal import run as G
seeds, sizes, crashes = [487026, 774029, 904618], [50, 200, 1000], [0.0, 0.1]
path = G.RESULTS / "full.json"; mark = G.RESULTS / ".independent"
t0, limit = time.time(), float(sys.argv[1]) * 60
if not mark.exists():
    doc = {"mode": "full", "polis_source": G.source_fingerprint(), "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "machine": G.machine_info(),
           "packages": G.package_versions(), "sizes": sizes, "seeds": seeds, "crash_fracs": crashes, "time_limit_s": G.TIME_LIMIT_S,
           "mem_limit_mb": G.MEM_LIMIT_MB, "runs": []}
    path.write_text(json.dumps(doc)); mark.write_text("the runs in full.json are the independent tester's")
doc = json.loads(path.read_text()); done = {(r["fw"], r["n"], r["crash"], r["seed"]) for r in doc["runs"]}
capped = {(r["fw"], r["crash"]) for r in doc["runs"] if r.get("stopped")}; left = 0
for n in sizes:
    for crash in crashes:
        for seed in seeds:
            order = list(G.ORDER); random.Random(f"{seed}/{n}/{crash}").shuffle(order)
            for fw in order:
                if (fw, n, crash, seed) in done or (fw, crash) in capped: continue
                left += 1
                if time.time() - t0 + 11 * 60 > limit: continue
                r = G.run_one(fw, n, crash, seed); r.setdefault("fw", fw); doc["runs"].append(r); left -= 1
                if r.get("stopped"): capped.add((fw, crash))
                path.write_text(json.dumps(doc, indent=1, default=str))
                print(fw, n, crash, seed, r.get("ok"), r.get("accuracy"), r.get("error"), flush=True)
if not left: doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z"); path.write_text(json.dumps(doc, indent=1, default=str))
print("LEFT", left)
