"""(d) Run the Studio backend with your own tools and MCP servers.

The stock backend (``python -m polis.studio.server``) loads Polis's own
plugins. To give flows your tools, start it from a few lines of Python that
add plugin rows: your plugin (``acme_tools.py``) and the MCP servers you run.
A flow's ``tool`` step (or an agent step's ``tools: [...]`` list, with a model
that supports tools) can then call them.

    POLIS_STUDIO_TOKEN=... python examples/integrate/07_studio_with_your_tools.py --port 8080 --demo
    python examples/integrate/07_studio_with_your_tools.py --selftest      # starts, checks, stops

In a container, use this file as the backend's command instead of
``python -m polis.studio.server`` (same environment variables; see deploy/README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXTRA_PLUGINS = [
    {"id": "acme_tools", "use": "acme_tools"},                         # your Python tools
    {"id": "mcp", "config": {"servers": {                              # your MCP servers
        "inventory": {"command": [sys.executable, os.path.join(HERE, "inventory_mcp_server.py")],
                      "permission": "read"}}}},
]


def serve(host: str, port: int, data_dir: str | None, demo: bool) -> int:
    import uvicorn

    from polis.studio.api import create_app
    from polis.studio.app import Studio
    from polis.studio.config import StudioConfig

    cfg = StudioConfig.from_env(data_dir=data_dir, demo=demo or None)
    studio = Studio(cfg, harness_patch=EXTRA_PLUGINS)
    if cfg.token_generated:
        print(f"access token: {cfg.token}", flush=True)
    print(f"Polis Studio backend (with acme_tools + MCP inventory) on http://{host}:{port}", flush=True)
    uvicorn.run(create_app(studio), host=host, port=port, log_level="warning")
    return 0


def selftest() -> int:
    import tempfile

    from polis_client import StudioClient

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    token = "selftest-token-0123456789"
    env = dict(os.environ, POLIS_STUDIO_TOKEN=token)
    data = tempfile.mkdtemp(prefix="polis-studio-tools-")
    proc = subprocess.Popen([sys.executable, __file__, "--port", str(port), "--data-dir", data, "--demo"],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", token)
        for _ in range(100):
            try:
                c.health()
                break
            except OSError:
                time.sleep(0.1)
        flow = c.create_flow({
            "name": "Refund check with our tools",
            "nodes": [
                {"id": "start", "type": "input", "label": "Order",
                 "config": {"fields": [{"name": "order_id", "type": "text", "required": True}]}},
                {"id": "order", "type": "tool", "label": "Look up order",
                 "config": {"tool": "lookup_order", "args": {"order_id": "{{input.order_id}}"}}},
                {"id": "quote", "type": "tool", "label": "Refund quote",
                 "config": {"tool": "refund_quote", "args": {"total": "{{order.output.total}}"}}},
                {"id": "stock", "type": "tool", "label": "Replacement in stock? (MCP)",
                 "config": {"tool": "mcp__inventory__stock_level", "args": {"sku": "SKU-1"}}},
                {"id": "out", "type": "output", "label": "Result",
                 "config": {"template": "refund {{quote.output.refund}}; {{stock.output.content.0.text}}"}}],
            "edges": [{"id": "a", "source": "start", "target": "order"},
                      {"id": "b", "source": "order", "target": "quote"},
                      {"id": "c", "source": "quote", "target": "stock"},
                      {"id": "d", "source": "stock", "target": "out"}]})
        run = c.wait(c.start_run(flow["id"], {"order_id": "5521"})["id"], timeout=60, poll=0.1)
        print("run:", run["status"], run.get("error") or "", "|", json.dumps(run["outputs"]))
        assert run["status"] == "succeeded" and run["outputs"]["out"] == "refund 129.0; SKU-1: 42 units"
    finally:
        proc.send_signal(signal.SIGTERM)                       # stop the server we started, by its pid
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("OK 07_studio_with_your_tools")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    return selftest() if a.selftest else serve(a.host, a.port, a.data_dir, a.demo)


if __name__ == "__main__":
    sys.exit(main())
