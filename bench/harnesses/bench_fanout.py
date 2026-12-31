"""Benchmark 3: one parent spawns K sub-agents and merges their answers.

50 ms model latency. Each child: 2 model calls + 1 tool call. The parent:
one planning turn, the fan-out, one merge turn. Each framework uses its own
fan-out idiom (see the adapters): Polis ``fan_out`` tool, LangGraph
``Send`` map-reduce, AutoGen parallel tool calls each running a child
AssistantAgent, Agents SDK agents-as-tools, CrewAI ``akickoff_for_each``,
plain ``asyncio.gather``. Correct means: every one of the K expected child
answers came back, and nothing else.
"""

from __future__ import annotations

import argparse

from .proc import log, run_worker, save_merged, selected

FRAMEWORKS = ["polis", "polis-http", "langgraph", "autogen", "crewai", "agents", "plain", "opencode", "dsh"]


def run(quick: bool, latency: float = 0.05, frameworks=None) -> dict:
    ks = [10, 100] if quick else [10, 100, 1000]
    out = {"latency": latency, "ks": ks, "results": {}}
    for fw in selected(FRAMEWORKS, frameworks):
        rows = []
        for k in ks:
            log(f"fanout {fw} K={k}")
            r = run_worker([fw, "fanout", "--k", str(k), "--latency", str(latency)])
            r.setdefault("k", k)
            rows.append(r)
            if r.get("ok"):
                log(f"  {r['wall_s']:.2f}s correct={r['correct']}")
            else:
                log(f"  failed: {r.get('error')}")
        out["results"][fw] = rows
    save_merged("fanout", out, frameworks)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
