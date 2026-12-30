"""(h) Migrate step by step: keep an existing LangGraph graph and call it from Polis.

You do not have to rewrite working agents to get Polis's coordination and
memory. Wrap the compiled graph (or a CrewAI crew's ``kickoff_async``, an
AutoGen team's ``run``) as a Polis tool; Polis agents and swarms call it,
and its results land in Engram like any tool result. Port pieces to native
Polis agents later, one at a time.

    pip install langgraph
    python examples/integrate/11_wrap_existing_agent.py        # offline: scripted Polis model, no LLM in the graph
"""

from __future__ import annotations

import asyncio
import operator
import os
import re
import sys
import tempfile
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from polis.sdk import Polis


# -- your existing LangGraph app (unchanged) ---------------------------------------------------------
class State(TypedDict):
    invoice: str
    checks: Annotated[list, operator.add]


def check_format(s: State) -> dict:
    return {"checks": ["format ok" if re.fullmatch(r"INV-\d{4}", s["invoice"]) else "bad format"]}


def check_duplicate(s: State) -> dict:
    return {"checks": ["duplicate" if s["invoice"] == "INV-0007" else "unique"]}


builder = StateGraph(State)
builder.add_node("format", check_format)
builder.add_node("duplicate", check_duplicate)
builder.add_edge(START, "format")
builder.add_edge("format", "duplicate")
builder.add_edge("duplicate", END)
invoice_graph = builder.compile()


# -- Polis around it ------------------------------------------------------------------------------
async def main() -> int:
    live = os.environ.get("POLIS_LIVE") == "1"
    kw = dict(profile="headless", workspace=tempfile.mkdtemp(prefix="polis-wrap-"), yes=True)
    if not live:
        kw["patches"] = [[{"id": "llm", "use": "polis.plugins.llm_scripted"}]]
    async with Polis(**kw) as p:
        @p.tool(permission="read")
        async def check_invoice(invoice: str) -> str:
            """Run our existing invoice-check graph (LangGraph) on one invoice.

            Args:
                invoice: invoice number, e.g. INV-0042
            """
            out = await invoice_graph.ainvoke({"invoice": invoice, "checks": []})
            return f"{invoice}: " + ", ".join(out["checks"])

        if not live:
            from polis.plugins.llm_scripted import user_text

            def worker(req):                    # what a real model would decide
                results = [m.content for m in req.messages if m.role == "tool"]
                inv = re.search(r"INV-\d+", user_text(req) or "").group(0)
                return results[-1] if results else {"tool": "check_invoice", "args": {"invoice": inv}}
            p.ctx.require("llm").register("worker", worker)

        tasks = [{"id": f"inv{i}", "title": f"check INV-{i:04d}",
                  "instructions": f"Check invoice INV-{i:04d} with check_invoice and report."} for i in range(3, 11)]
        report = await p.swarm("Check this batch of invoices", workers=4, tasks=tasks)
        outputs = sorted(str(v) for v in report["results"].values())      # task id -> worker's answer
        print(f"swarm: {report['done']}/{report['total']} done")
        for line in outputs:
            print(" ", line)
        assert report["done"] == 8 and any("INV-0007: format ok, duplicate" in o for o in outputs), outputs
    print("OK 11_wrap_existing_agent")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
