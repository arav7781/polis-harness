"""OpenCode (``opencode serve`` driven by the official ``@opencode-ai/sdk``), used
the way its docs show, against the same scripted model as every other row.

OpenCode is a coding-agent server, not a multi-agent framework, and it is not
written in Python: it talks to models over HTTP and to outside tools over MCP.
So, unlike the in-process rows:

* Model: a custom OpenAI-compatible provider in OpenCode's config whose ``baseURL``
  is our scripted stub (``http_stub.py``, a separate Python process on 127.0.0.1)
  applying the same ``decide`` behaviour with the same latency per call.
* Tool: ``work`` (and the contention tools) served by the same stub as an MCP
  server (``type: remote``); OpenCode exposes it to the model as ``bench_work``.
* Agent: one agent per role in the config (``mode: primary``) with every built-in
  tool off and only the benchmark tool on (``tools: {"*": false, "bench_work": true}``).
* One agent run = ``session.create`` + ``session.prompt`` through the SDK (in
  ``opencode/driver.mjs``); the answer is the text of the assistant message the
  prompt returns. The SDK driver is a Node process; the Python worker sends it
  one line per run, so a run's time includes that hop (well under 1 ms).
* Fan-out: OpenCode's own sub-agent tool ``task`` (``subagent_type`` = a
  ``mode: subagent`` agent); the parent's model calls it K times in one turn and
  OpenCode runs the K child sessions concurrently. Child answers are read from
  the ``<task_result>`` blocks of the tool results.
* Contention: OpenCode has no shared-state primitive for concurrent sessions; the
  naive row is read and write tools on one shared value in the MCP server, the
  lock row an ``asyncio.Lock`` there (application code, as in the CrewAI, Agents
  SDK and plain rows).
* Memory: ``peak_rss_mb`` here is the SDK driver plus the OpenCode server process
  (sampled every 100 ms), not the Python worker or the model stub.
"""

from __future__ import annotations

import asyncio
import re

from . import oc
from .common import prompt_for

NAME = "OpenCode"
TASK_RESULT = re.compile(r"<task_result>\s*(.*?)\s*</task_result>", re.S)


def agents() -> dict:
    only = lambda *names: {"*": False, **{n: True for n in names}}  # noqa: E731
    return {
        "bench": {"mode": "primary", "description": "Benchmark agent.", "prompt": "Benchmark agent.",
                  "tools": only("bench_work")},
        "lead": {"mode": "primary", "description": "Fan-out parent.", "prompt": "Fan out.", "tools": only("task")},
        "benchchild": {"mode": "subagent", "description": "Runs one benchmark job.", "prompt": "Benchmark agent.",
                       "tools": only("bench_work")},
        "contend": {"mode": "primary", "description": "Contention agent.", "prompt": "Contention.",
                    "tools": only("bench_read_shared", "bench_write_shared", "bench_add_shared")},
    }


class Adapter:
    name = NAME

    async def start(self, latency: float, root=None) -> None:
        self.latency = latency
        self.stub, self.port = await oc.start_stub_process(latency)
        self.oc = oc.OpenCode()
        await self.oc.start(oc.config(self.port, agents()), root=root)
        self.model_errors: list = []

    async def stop(self) -> None:
        try:
            self.stats = await oc.http_json(self.port, "GET", "/stats")
        except Exception:  # noqa: BLE001
            self.stats = {}
        self.network = self.oc.network_report()
        await self.oc.stop()
        await oc.stop_process(self.stub)

    # numbers the worker adds to its results (see worker.py)
    def extra(self) -> dict:
        return {"harness_rss_peak_mb": self.oc.peak_rss_mb, "stub_stats": getattr(self, "stats", {}),
                "network": getattr(self, "network", {}), "versions": oc.versions(),
                "opencode_startup_ms": self.oc.ready.get("startup_ms")}

    def peak_rss_mb(self) -> float:
        return self.oc.peak_rss_mb

    def current_rss_mb(self) -> float:
        return self.oc.tree_rss_mb()

    async def _run(self, agent: str, text: str, title: str) -> dict:
        r = await self.oc.request("run", title=title, agent=agent, text=text)
        if r.get("error"):
            raise RuntimeError(f"opencode: {r['error']}")
        return r

    async def run_agent(self, task: str, n_tools: int = 1) -> str:
        r = await self._run("bench", prompt_for(task, n_tools), f"task {task}")
        return r["text"]

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        r = await self._run("lead", f"Fan out {k} jobs.", "lead")
        return TASK_RESULT.findall(r["text"])

    async def contention(self, n: int, mode: str) -> dict:
        await oc.http_json(self.port, "POST", "/policy", {"name": "naive" if mode == "naive" else "atomic"})
        await asyncio.gather(*(self._run("contend", f"agent a{i} contention", f"c{i}") for i in range(n)))
        import json
        st = json.loads((await oc.http_json(self.port, "POST", "/mcp", {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "get_state", "arguments": {}}}))["result"]["content"][0]["text"])
        return {"counter": st["counter"], "items": st["items"],
                "primitive": "MCP tool on a shared value (no lock)" if mode == "naive"
                else "asyncio.Lock in the MCP tool (application code)"}
