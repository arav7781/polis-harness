"""Copies the raw results into the repository's bench/results, where its own report reads them. The runs came one at a time, so the
header's list of seeds named only the last one: it gets all of them here. Nothing else changes."""
import json, os, shutil
from pathlib import Path
S, D = Path.home() / "w/results", Path(os.environ["R"]) / "bench/results/slm"
for src, dst in (("goal.json", "goal.json"), ("research.json", "research.json"), ("goal_learned.json", "learned/goal.json"), ("research_learned.json", "learned/research.json")):
    d = json.loads((S / src).read_text()); d["seeds"] = ", ".join(sorted({str(r["seed"]) for r in d["runs"]})); (D / dst).parent.mkdir(exist_ok=True)
    (D / dst).write_text(json.dumps(d, indent=1))
for f in ("mab.json", "bfcl.json", "locomo_summary.json", "hosts.json", "discarded.json", "verdicts.json"): shutil.copyfile(S / f, D / f)
for f in ("mab.json", "locomo_summary.json"): shutil.copyfile(S / "learned" / f, D / "learned" / f)
for a in ("locomo", "learned/locomo"): shutil.copytree(S / a, D / a, dirs_exist_ok=True)
shutil.copytree(S / "set-aside", D / "set-aside", dirs_exist_ok=True)
m = [json.loads(p.read_text()) for p in (S / "retr-others/mab_retrieval.json", S / "retr-crewai/mab_retrieval.json", S / "retr-crewai-262k/mab_retrieval.json") if p.exists()]
if m:
    for x in m[1:]:
        for s, v in x["systems"].items(): m[0]["systems"].setdefault(s, {}).update(v)
        for s, v in (x.get("rows") or {}).items(): m[0].setdefault("rows", {}).setdefault(s, {}).update(v)
    (D / "mab_retrieval.json").write_text(json.dumps(m[0], indent=1))
