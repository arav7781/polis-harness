"""DeepSeek Harness (``dsh``, driven by its official SDK) against the same scripted model as
every other row.

DeepSeek Harness is a TypeScript agent runtime ("everything is a plugin"); like OpenCode it is
not a Python library, so it reaches the scripted model over HTTP (``http_stub.py``) and the
``work`` tool over MCP on the same stub. Compare it with the other HTTP rows.

* Agent run: ``DeepSeekHarness.session().run(text)`` of ``@deepseek-ai/dsh-sdk-client`` on a new
  session; the answer is the run's ``finalResponse``. All sessions share one runtime process.
* Profile: ``sdk-minimal`` (the one its ``BENCHMARK.md`` names) with only the benchmark's tool.
  Sessions are persisted as JSONL files, the profile's default.
* Fan-out: its own ``subagent`` tool over the in-process ``spawn`` backend, called K times in one
  turn. The tool returns as soon as a child starts; a finished child reports to its parent in a
  message, which starts another parent turn. ``maxActiveSubagents`` (default 8) is raised to K,
  and the row waits with ``session/wait``.
* Contention: no shared-state primitive for concurrent sessions, so the same two MCP tools as
  OpenCode (naive read and write; an ``asyncio.Lock`` in the tool, application code).
* Memory: the SDK driver plus the runtime process, sampled every 100 ms.
"""

from __future__ import annotations

import asyncio
import json

from . import ds, oc
from .common import expected_output, prompt_for

NAME = "DeepSeek Harness"
SUBAGENT_ROWS = [
    {"id": "subagent", "name": "@deepseek-ai/dsh-subagent", "config": {"maxActiveSubagents": 100_000}},
    {"id": "subagent-spawn", "name": "@deepseek-ai/dsh-subagent-spawn-in-process", "config": {"providerName": "spawn"}},
    {"id": "tool-subagent", "name": "@deepseek-ai/dsh-tool-subagent",
     "config": {"provider": "spawn", "toolName": "subagent"}},
]


class Adapter:
    name = NAME

    async def start(self, latency: float, root=None, subagents: bool = False) -> None:
        self.latency, self.root = latency, root
        self.stub, self.port = await oc.start_stub_process(latency)
        self.dsh = None
        await self._boot(subagents)

    async def _boot(self, subagents: bool) -> None:
        if self.dsh is not None:
            await self.dsh.stop()
        self.dsh = ds.DSH()
        await self.dsh.start(ds.patch(self.port, "Benchmark agent.", SUBAGENT_ROWS if subagents else None),
                             root=self.root)

    async def stop(self) -> None:
        try:
            self.stats = await oc.http_json(self.port, "GET", "/stats")
        except Exception:  # noqa: BLE001
            self.stats = {}
        self.network = self.dsh.network_report()
        await self.dsh.stop()
        await oc.stop_process(self.stub)

    def extra(self) -> dict:
        return {"harness_rss_peak_mb": self.dsh.peak_rss_mb, "stub_stats": getattr(self, "stats", {}),
                "network": getattr(self, "network", {}), "versions": ds.versions(),
                "dsh_startup_ms": self.dsh.ready.get("startup_ms")}

    def peak_rss_mb(self) -> float:
        return self.dsh.peak_rss_mb

    def current_rss_mb(self) -> float:
        return self.dsh.tree_rss_mb()

    async def _run(self, op: str, **kw) -> dict:
        r = await self.dsh.request(op, **kw)
        if r.get("error"):
            raise RuntimeError(f"dsh: {r['error']}")
        return r

    async def run_agent(self, task: str, n_tools: int = 1) -> str:
        return (await self._run("run", text=prompt_for(task, n_tools)))["text"]

    async def prepare_fanout(self) -> None:
        """A second boot with the sub-agent plugins (not timed)."""
        await self._boot(True)
        await self.run_agent("warmup")

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        r = await self._run("tree", text=f"Fan out {k} jobs.")
        return [ln for ln in r["text"].splitlines() if ln.startswith("done ")]

    async def contention(self, n: int, mode: str) -> dict:
        await oc.http_json(self.port, "POST", "/policy", {"name": "naive" if mode == "naive" else "atomic"})
        await asyncio.gather(*(self._run("run", text=f"agent a{i} contention") for i in range(n)))
        st = json.loads((await oc.http_json(self.port, "POST", "/mcp", {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "get_state", "arguments": {}}}))["result"]["content"][0]["text"])
        return {"counter": st["counter"], "items": st["items"],
                "primitive": "MCP tool on a shared value (no lock)" if mode == "naive"
                else "asyncio.Lock in the MCP tool (application code)"}


__all__ = ["Adapter", "NAME", "expected_output"]
