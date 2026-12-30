"""(d) Plug your existing tools in: Python functions and MCP servers.

Two ways, usable together:

* a **Python function** becomes a tool with ``@p.tool`` (SDK) or a two-line
  plugin (any harness, the CLI and the Studio backend; see
  ``07_studio_with_your_tools.py``);
* an **MCP server** you already run (stdio) is listed under settings
  ``mcp.servers``; each of its tools appears as ``mcp__<server>__<tool>``.

    python examples/integrate/06_tools_and_mcp.py          # offline, scripted model

Tool calls go through Polis's guarded pipeline: approval presets
(``read-only``, ``workspace-write``, ``full-auto``), timeouts, result spill.
The MCP server process gets only a small passthrough environment plus its own
``env`` (``${VAR}`` is filled from your environment), so other API keys in
your environment do not leak into third-party servers.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile

from polis.sdk import Polis

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.environ.get("POLIS_LIVE") == "1"

SETTINGS = {
    "mcp": {"servers": {
        # your server: ["npx", "-y", "@acme/inventory-mcp"], ["uvx", "acme-mcp"], ["/opt/acme/mcp"] ...
        "inventory": {"command": [sys.executable, os.path.join(HERE, "inventory_mcp_server.py")],
                      "permission": "read",
                      "env": {"INVENTORY_API_TOKEN": "${INVENTORY_API_TOKEN}"},   # passed through, if set
                      "timeout": 30},
    }},
}


def script_the_model(p: Polis) -> None:
    """Offline only: the scripted model checks stock over MCP, then files a reorder through our function."""
    from polis.plugins.llm_scripted import user_text

    def general(req):
        sku = re.search(r"SKU-\d+", user_text(req) or "").group(0)
        results = [m.content for m in req.messages if m.role == "tool"]
        if not results:
            return {"tool": "mcp__inventory__stock_level", "args": {"sku": sku}}
        if len(results) == 1 and " 0 units" in results[0]:
            return {"tool": "open_purchase_order", "args": {"sku": sku, "units": 50}}
        return "Stock check done. " + " | ".join(results)

    p.ctx.require("llm").register("general", general)


async def main() -> int:
    kw = dict(profile="headless", workspace=tempfile.mkdtemp(prefix="polis-tools-"), settings=SETTINGS, yes=True)
    if not LIVE:
        kw["patches"] = [[{"id": "llm", "use": "polis.plugins.llm_scripted"}]]
    orders: list = []
    async with Polis(**kw) as p:
        if not LIVE:
            script_the_model(p)

        @p.tool(permission="write", timeout=20)
        async def open_purchase_order(sku: str, units: int) -> str:
            """Open a purchase order in our ERP.

            Args:
                sku: the stock keeping unit
                units: how many to order
            """
            orders.append((sku, units))                  # call your ERP client here
            return f"PO-{len(orders):05d} opened for {units} x {sku}"

        names = sorted(n for n in p.ctx.require("tools").names() if n.startswith("mcp__") or n == "open_purchase_order")
        print("tools from MCP and Python:", names)
        assert "mcp__inventory__stock_level" in names and "open_purchase_order" in names

        r = await p.run("SKU-2 is selling fast: check stock and reorder if we are out.", agent="general")
        print("agent:", r.status, "|", r.output)
        assert r.status == "completed" and orders == [("SKU-2", 50)] and "PO-00001" in r.output
    print("OK 06_tools_and_mcp")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
