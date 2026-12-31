"""Benchmark 1: harness overhead per agent run and per extra step.

Model latency 0 ms (the scripted model still yields to the event loop once
per call), sequential runs in one fresh process per framework, after 10
warm-up runs. Two shapes:

* 1 tool call:  model -> tool -> model           (one "agent run")
* 10 tool calls: (model -> tool) x 10 -> model

Per-step cost = (median of the 10-tool run - median of the 1-tool run) / 9,
where one step is one model call plus one tool call. Peak RSS per agent
comes from the scale benchmark (bench_scale.py), not from here.
"""

from __future__ import annotations

import argparse

from .proc import log, run_worker, save_merged, selected

FRAMEWORKS = ["polis", "polis-core", "polis-http", "langgraph", "autogen", "crewai", "agents", "plain", "opencode", "dsh"]


def run(quick: bool, frameworks=None) -> dict:
    runs = 50 if quick else 300
    out = {"runs": runs, "results": {}}
    for fw in selected(FRAMEWORKS, frameworks):
        log(f"overhead {fw} ({runs} runs)")
        r = run_worker([fw, "overhead", "--runs", str(runs)])
        if r.get("ok"):
            m1 = r["tools_1"]["summary"]["median"]
            m10 = r["tools_10"]["summary"]["median"]
            r["per_step_s"] = (m10 - m1) / 9
        out["results"][fw] = r
    save_merged("overhead", out, frameworks)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
