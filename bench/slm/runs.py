"""Reading the small-model result files; no chart library needed (bench/readme.py uses it in the tests)."""

from __future__ import annotations

RESEARCH_SETS = {"hotpot": "HotpotQA (2 steps)", "musique": "MuSiQue (2 to 4 steps)"}


def mean(rs: list, key: str) -> float:
    return sum(r[key] or 0.0 for r in rs) / len(rs)


def research_runs(doc: dict) -> dict:
    """(question set, harness) -> its finished runs, one per question sample."""
    out: dict = {}
    for r in doc.get("runs", []):
        if r.get("ok"):
            out.setdefault((r["set"], r["fw"].split("@")[0]), []).append(r)
    return out
