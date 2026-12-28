"""One agent fans out N subagents in parallel (no model API needed).

    python -m polis.fanout_demo --children 25 --latency 0.3

A lead agent gets a goal, calls the ``fan_out`` tool once with N jobs, and N
``explorer`` subagents run at the same time, each with its own session, its
own Polis identity spawned (narrowed) from the lead's, and its own tool
calls. Their answers come back to the lead, which writes the final summary.
The model is ``llm_scripted``; ``--latency`` simulates model time so you can
see the children overlap. Swap in a real model with
``--profile headless`` and a ``DEEPSEEK_API_KEY`` (paid calls).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
from typing import Any

from .kernel.types import AgentSpec, Message
from .sdk import Polis


def _lead_policy(n: int):
    from .plugins.llm_scripted import last_tool_results, step

    def policy(req: Any) -> Any:
        if step(req) == 0:
            jobs = [{"agent": "explorer", "prompt": f"Count the lines of polis-part-{i}.txt and report it."}
                    for i in range(n)]
            return {"tool": "fan_out", "args": {"jobs": jobs, "concurrency": n}}
        res = last_tool_results(req)
        text = res[0].content if res else ""
        done = text.count("(completed")
        return f"All {done} of {n} subagents finished. Their reports:\n{text}"
    return policy


def _child_policy(req: Any) -> Any:
    from .plugins.llm_scripted import last_tool_results, step, user_text
    import re
    name = re.search(r"polis-part-\d+\.txt", user_text(req))
    if step(req) == 0 and name:
        return {"tool": "read_file", "args": {"path": name.group(0)}}
    res = last_tool_results(req)
    lines = len([l for l in (res[0].content if res else "").splitlines() if "\t" in l])
    return f"{name.group(0) if name else 'file'} has {lines} lines."


async def run(children: int = 25, latency: float = 0.3, workspace: str | None = None,
              out=sys.stdout) -> dict:
    ws = workspace or tempfile.mkdtemp(prefix="polis-fanout-")
    for i in range(children):
        with open(os.path.join(ws, f"polis-part-{i}.txt"), "w") as f:
            f.write("\n".join(f"line {k}" for k in range(i + 1)) + "\n")
    patches = [[{"id": "llm", "use": "polis.plugins.llm_scripted", "config": {"latency_seconds": latency}}]]
    peak = running = 0
    async with Polis(profile="test", patches=patches, workspace=ws,
                     settings={"subagents": {"max_concurrency": max(children, 1)}}) as p:
        ctx = p.ctx
        ctx.llm.register("lead", _lead_policy(children))
        ctx.llm.register("explorer", _child_policy)

        def on_status(agent: Any, status: Any = None) -> None:
            nonlocal peak, running
            if getattr(agent, "depth", 0) < 1:
                return
            if status == "running":
                running += 1
                peak = max(peak, running)
            elif status in ("completed", "error", "cancelled", "max_steps", "budget_exceeded"):
                running -= 1
        ctx.on("agent/status", on_status)
        lead = AgentSpec(name="lead", instructions="Split the work across subagents with fan_out.",
                         tools=["fan_out", "task", "read_file"], capabilities=["task:*", "spawn"])
        t0 = time.time()
        result = await p.run("Count the lines in every polis-part file.", agent=lead)
        took = time.time() - t0
        kids = ctx.sessions.list(parent=result.session_id)
    print(result.output.splitlines()[0], file=out)
    print(f"subagent sessions: {len(kids)}, peak running at once: {peak}, "
          f"wall time {took:.2f}s (one model turn takes {latency:.2f}s)", file=out)
    return {"output": result.output, "status": result.status, "children": len(kids), "peak": peak,
            "seconds": took, "workspace": ws}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--children", type=int, default=25)
    ap.add_argument("--latency", type=float, default=0.3)
    ap.add_argument("--workspace")
    a = ap.parse_args(argv)
    r = asyncio.run(run(a.children, a.latency, a.workspace))
    return 0 if r["status"] == "completed" and r["children"] == a.children else 1


if __name__ == "__main__":
    sys.exit(main())
