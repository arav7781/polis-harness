"""(a) Call Polis from your existing Python code: one agent, a live event
stream, and a swarm of workers, with one of your functions as a tool.

    python examples/integrate/01_sdk.py            # offline: scripted model, no key, no network
    POLIS_LIVE=1 DEEPSEEK_API_KEY=... python examples/integrate/01_sdk.py   # a real model

Offline, the harness is the real one (headless profile: agent loop, tools,
Engram memory, board, orchestrator); only the model is swapped for the
deterministic scripted model, and the script below tells it what to answer.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile

from polis.sdk import Polis

LIVE = os.environ.get("POLIS_LIVE") == "1"
OFFLINE = [[{"id": "llm", "use": "polis.plugins.llm_scripted"}]]   # swap only the model

CRM = {"C-1042": "Acme Ltd, plan pro, renews 2027-03-01, owner priya@acme.example"}


def script_the_model(p: Polis) -> None:
    """What the offline model answers (a real model decides this itself)."""
    from polis.plugins.llm_scripted import last_tool_results, user_text

    def general(req):
        if req.messages and req.messages[-1].role == "tool":            # tool result came back
            return f"Customer record: {last_tool_results(req)[-1].content}"
        m = re.search(r"C-\d+", user_text(req) or "")
        return {"tool": "lookup_customer", "args": {"customer_id": m.group(0)}} if m else "No customer id."

    def worker(req):                                                     # swarm workers
        task = user_text(req) or ""
        m = re.search(r"invoice (INV-\d+)", task)
        return f"{m.group(1)}: matched" if m else "done"

    llm = p.ctx.require("llm")
    llm.register("general", general)
    llm.register("worker", worker)


async def main() -> int:
    workspace = tempfile.mkdtemp(prefix="polis-sdk-")
    kw = dict(profile="headless", workspace=workspace, yes=True)
    if LIVE:
        kw["model"] = os.environ.get("POLIS_MODEL", "deepseek-chat")
    else:
        kw["patches"] = OFFLINE
    async with Polis(**kw) as p:
        if not LIVE:
            script_the_model(p)

        # 1. Your function becomes a tool (schema from the type hints and docstring).
        @p.tool(permission="read")
        def lookup_customer(customer_id: str) -> str:
            """Look up a customer in our CRM.

            Args:
                customer_id: the CRM id, e.g. C-1042
            """
            return CRM.get(customer_id, "not found")

        # 2. One agent run, result back in your code.
        result = await p.run("Who is customer C-1042 and when do they renew?", agent="general")
        print("run:", result.status, "|", result.output, "| tokens", result.usage.input_tokens)
        assert result.status == "completed" and "2027-03-01" in result.output

        # 3. The same, streamed: forward these events to your UI, logs or queue.
        kinds = []
        async for ev in p.stream("Look up C-1042", agent="general"):
            kinds.append(ev["type"])
            if ev["type"] == "tool_call":
                print("  tool call:", ev["name"], ev["arguments"])
        print("stream events:", " ".join(kinds))
        assert {"tool_call", "tool_result", "result"} <= set(kinds)

        # 4. A swarm: your task list, N workers claiming tasks from the board, a verifier gate.
        tasks = [{"id": f"t{i}", "title": f"check invoice INV-{i:03d}",
                  "instructions": f"Reconcile invoice INV-{i:03d} against the ledger."} for i in range(12)]
        report = await p.swarm("Reconcile this week's invoices", workers=4, tasks=tasks)
        states = {t: v["state"] for t, v in report["tasks"].items()}
        print(f"swarm: {report['status']}, {report['done']}/{report['total']} tasks done")
        assert report["done"] == 12 and set(states.values()) == {"done"}, states
    print("OK 01_sdk")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
