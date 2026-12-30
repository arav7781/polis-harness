"""Your in-house functions as a Polis plugin, so every harness gets them:
the CLI (``polis --patch acme_tools=acme_tools run ...``), the SDK
(``Polis(patches=[[{"id": "acme_tools", "use": "acme_tools"}]])``) and the
Studio backend (``07_studio_with_your_tools.py``), where flow steps and agents
can call them.
"""

from __future__ import annotations

from polis.kernel import Plugin as _Plugin
from polis.sdk import function_tool

ORDERS = {"5521": {"status": "delivered", "total": 129.0, "currency": "EUR"}}


def lookup_order(order_id: str) -> dict:
    """Look up an order in the order system.

    Args:
        order_id: the order number, e.g. 5521
    """
    return ORDERS.get(order_id.lstrip("#"), {"status": "unknown"})   # call your service here


def refund_quote(total: float, damaged: bool = True) -> dict:
    """Refund our policy allows: everything for damaged goods, 80 % otherwise."""
    return {"refund": round(total if damaged else total * 0.8, 2)}


class Plugin(_Plugin):
    name = "acme_tools"
    requires = ("tools",)

    def setup(self) -> None:
        for fn, perm in ((lookup_order, "read"), (refund_quote, "none")):
            self.ctx.effect(self.ctx.tools.register(function_tool(fn, permission=perm)))
