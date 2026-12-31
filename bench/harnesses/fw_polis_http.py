"""Polis with its OpenAI-compatible model adapter, against the same HTTP stub as OpenCode.

The in-process Polis row runs the scripted behaviour as a policy on
``polis.plugins.llm_scripted``. This row changes only the model plugin:
``Polis(profile="test")`` with ``{"id": "llm", "use": "polis.plugins.llm_openai"}``
whose ``base_url`` is the scripted stub (``http_stub.py``, a separate process on
127.0.0.1, the same server and the same ``decide`` behaviour OpenCode gets), so
every model call is a real HTTP round trip with JSON encoding on both sides, as it
is for OpenCode. Tools stay Polis tools (in process). ``max_concurrency`` (the
adapter's documented thread-pool size, default 64) is raised to 512 so 10,000
agents are not held to 64 requests in flight; OpenCode's HTTP client has no such
limit.

Fan-out: the parent's planning and merge turns come from the stub too (one
``fan_out`` call with K jobs, then the children's answers), as for OpenCode's
``task`` tool. Memory: ``peak_rss_mb`` is the Polis process (the stub is not
counted, as it is not for OpenCode).
"""

from __future__ import annotations

from . import oc
from .common import prompt_for
from .fw_polis import Adapter as PolisAdapter

NAME = "Polis (HTTP)"
MAX_CONCURRENCY = 512


class Adapter(PolisAdapter):
    name = NAME

    async def start(self, latency: float, subagent_limit: int = 20_000) -> None:
        import tempfile

        from polis.kernel import Tool
        from polis.sdk import Polis

        from .common import work
        self.latency = latency
        self.stub, self.port = await oc.start_stub_process(latency)
        self.ws = tempfile.mkdtemp(prefix="polis-hbench-http-")
        settings = {"subagents": {"max_concurrency": subagent_limit, "max_children_per_agent": subagent_limit,
                                  "max_total": subagent_limit}}
        caps = ["mem:read:task:*", "mem:read:run:*", "mem:read:team:*", "mem:read:org", "mem:write:org"]
        llm = {"id": "llm", "use": "polis.plugins.llm_openai",
               "config": {"base_url": f"http://127.0.0.1:{self.port}/v1", "model": "scripted", "require_key": False,
                          "max_concurrency": MAX_CONCURRENCY, "timeout": 600}}
        self.p = Polis(profile="test", workspace=self.ws, settings=settings, yes=True,
                       patches=[[{"id": "engram", "config": {"url": "mem://", "agent_caps": caps}}], [llm]])
        await self.p.start()
        ctx = self.ctx = self.p.ctx
        self._tools = [Tool("work", "Do the work for a task.",
                            {"type": "object", "properties": {"task": {"type": "string"}, "i": {"type": "integer"}},
                             "required": ["task", "i"]},
                            lambda a, inv: work(a["task"], a["i"]))]
        for t in self._tools:
            ctx.tools.register(t)

    async def stop(self) -> None:
        try:
            self.stats = await oc.http_json(self.port, "GET", "/stats")
        except Exception:  # noqa: BLE001
            self.stats = {}
        await self.p.close()
        await oc.stop_process(self.stub)

    def extra(self) -> dict:
        return {"stub_stats": getattr(self, "stats", {}), "llm_max_concurrency": MAX_CONCURRENCY}

    async def fanout(self, k: int, parent: str = "P") -> list[str]:
        children: list[str] = []

        def on_finish(agent, result=None):
            if getattr(agent, "depth", 0) >= 1 and result is not None:
                children.append(result.output)

        off = self.ctx.on("agent/finish", on_finish)
        try:
            self.ctx.agents.register_preset(self._spec("bench_child", budget=1e6))
            spec = self._spec("bench_lead", tools=("fan_out", "task", "work"), capabilities=["task:*", "spawn"],
                              budget=1e12)
            await self._run(f"Fan out {k} jobs.", spec)
        finally:
            if callable(off):
                off()
        return children

    async def contention(self, n: int, mode: str) -> dict:
        raise NotImplementedError("Polis (HTTP) runs overhead, scale and fan-out only")


__all__ = ["Adapter", "NAME", "prompt_for"]
