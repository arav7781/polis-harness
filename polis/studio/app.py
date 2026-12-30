"""The Polis Studio composition root.

:class:`Studio` builds every service the HTTP API (:mod:`polis.studio.api`)
calls, from one :class:`~polis.studio.config.StudioConfig`:

* ``connections``: provider catalog, connections and the encrypted vault
  (:class:`~polis.studio.connections.Connections` at ``data_dir``);
* ``docs`` / ``flows`` / ``runs``: flows, run records and event logs in a
  :class:`~polis.studio.state.DocStore` at ``data_dir``;
* ``engine`` / ``consolidator`` / ``memory``: Engram shared memory at
  ``config.engram_url`` and the :class:`~polis.studio.memory.EngramMemory`
  that both the API and flow steps use;
* ``harness``: one Polis harness shared by every run (profile ``gst``, so
  rule steps have the GST Lex pack), started by :meth:`Studio.start` and
  stopped by :meth:`Studio.close`. Its ``llm`` is :class:`StudioLLMPlugin`:
  the connection router (``"<conn_id>/<model_id>"`` refs, the same state
  directory as the API) plus, in demo mode, a free scripted model at ref
  ``demo/scripted`` so people can try flows before they have a key.

After every run the scopes it wrote are consolidated up the context pyramid
(``run`` -> ``team`` -> ``org``) in a background thread; :meth:`Studio.idle`
waits for that.
"""

from __future__ import annotations

import asyncio
import logging
import os
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.types import LLMRequest, LLMResponse, StreamChunk

from .config import StudioConfig
from .connections import Connections
from .executor import FlowExecutor
from .flows import Flows
from .memory import EngramMemory, team_slug
from .runs import Runs
from .state import DocStore
from .types import ModelInfo, Provider

log = logging.getLogger("polis.studio.app")

__all__ = ["Studio", "StudioLLM", "StudioLLMPlugin", "DEMO_REF", "DEMO_CONNECTION", "demo_policy",
           "demo_provider", "demo_model"]

DEMO_CONNECTION = "demo"
DEMO_MODEL = "scripted"
DEMO_REF = f"{DEMO_CONNECTION}/{DEMO_MODEL}"
DEMO_NAME = "Demo model (free, scripted)"
PROFILE = "gst"
_MEMORY_SPLIT = "\n\n---\n\n"


# -- the demo model -----------------------------------------------------------------

def demo_model() -> ModelInfo:
    return ModelInfo(id=DEMO_MODEL, name=DEMO_NAME, context=128000, input_price=0.0, output_price=0.0,
                     tools=False, vision=False)


def demo_provider() -> Provider:
    return Provider(id=DEMO_CONNECTION, name="Polis demo", logo="../glaux.svg", style="openai", local=True,
                    fields=[], models=[demo_model().to_dict()],
                    tagline="Free, scripted answers so you can try flows before you add a key.",
                    docs_url="", keys_url="")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def demo_policy(req: LLMRequest) -> str:
    """The demo model's answer: a short, deterministic summary of its task.

    It names the step's instructions, the task it was given (without the
    recalled-memory preamble) and how many memories it was shown."""
    from polis.plugins.llm_scripted import user_text
    task = user_text(req) or ""
    memories = 0
    if task.startswith("What the team's memory holds") and _MEMORY_SPLIT in task:
        head, task = task.split(_MEMORY_SPLIT, 1)
        memories = sum(1 for ln in head.splitlines() if ln.startswith("["))
    # the system prompt opens "You are <name>, an agent ...", then the step's own instructions
    paras = [p.strip() for p in re.split(r"\n\s*\n", req.system or "") if p.strip()]
    instructions = ""
    if len(paras) > 1 and paras[0].startswith("You are") and not paras[1].endswith(":") \
            and not paras[1].split("\n", 1)[0].rstrip().endswith(":"):
        instructions = paras[1]
    shaped = _demo_json(instructions or (req.system or ""), task)
    if shaped is not None:
        return shaped
    words = _squash(task).split(" ")
    summary = " ".join(words[:40]) + (" …" if len(words) > 40 else "")
    parts = [f"Demo answer: {summary}" if summary else "Demo answer: (no task text)"]
    if instructions:
        parts.append(f"(Instructions: {_clip(_squash(instructions), 120)})")
    if memories:
        parts.append(f"(Used {memories} shared memor{'y' if memories == 1 else 'ies'}.)")
    return " ".join(parts)


def _demo_json(instructions: str, task: str) -> Optional[str]:
    """When a step asks for "JSON only: {...}", answer with an object of that
    shape so demo flows can reach their rule and approval steps. Numbers are
    made up from a hash of the task (so the same task always gets the same
    answer), and a field whose name ends in ``total`` is the sum of the other
    numbers, so tie-out checks pass. Strings echo the task where it fits."""
    m = re.search(r"JSON only:?\s*(\{.*?\})", instructions, re.S)
    if not m:
        return None
    try:
        shape = json.loads(m.group(1))
    except ValueError:
        return None
    if not isinstance(shape, dict):
        return None
    seed = int(hashlib.blake2b(task.encode(), digest_size=4).hexdigest(), 16)
    out: dict = {}
    for i, (k, v) in enumerate(shape.items()):
        if isinstance(v, bool):
            out[k] = bool((seed >> i) & 1)
        elif isinstance(v, (int, float)):
            out[k] = round(((seed >> (i * 3)) % 90000) / 100 + 100, 2)
        elif isinstance(v, list):
            out[k] = []
        else:
            out[k] = _clip(_squash(task), 60) if i == 0 else "demo value"
    nums = [k for k, v in shape.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    totals = [k for k in nums if k.endswith("total")]
    if totals:
        rest = round(sum(out[k] for k in nums if k not in totals), 2)
        for k in totals:
            out[k] = rest
    return json.dumps(out)


class StudioLLM:
    """The harness ``llm``: refs ``demo/...`` go to the scripted demo model
    (when there is one), everything else to the connection router."""

    def __init__(self, router: Any, scripted: Any = None):
        self.router = router
        self.scripted = scripted
        if scripted is not None:
            # scripted policies (demo mode only); gst_agents and tests use it
            self.register = scripted.register

    def _for(self, model: Optional[str]) -> Any:
        if self.scripted is not None and model and (str(model).startswith(DEMO_CONNECTION + "/")
                                                    or model == DEMO_MODEL):
            return self.scripted
        return self.router

    def _default(self, req: LLMRequest) -> None:
        if not req.model and self.scripted is not None and not getattr(self.router, "default_model", ""):
            req.model = DEMO_REF

    @property
    def default_model(self) -> str:
        return getattr(self.router, "default_model", "") or (DEMO_REF if self.scripted is not None else "")

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self._default(req)
        return await self._for(req.model).complete(req)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        self._default(req)
        async for chunk in self._for(req.model).stream(req):
            yield chunk

    def __getattr__(self, name: str) -> Any:
        if name in ("router", "scripted"):
            raise AttributeError(name)
        return getattr(self.router, name)


@dataclass
class _LLMConfig:
    state_dir: Optional[str] = None
    demo: bool = False
    default_model: Optional[str] = None
    demo_latency: float = 0.0


class StudioLLMPlugin(_BasePlugin):
    """Provides ``llm`` = :class:`StudioLLM` (router + optional demo model).

    Row: ``{"id": "llm", "use": "polis.studio.app:StudioLLMPlugin",
    "config": {"state_dir": ..., "demo": true}}``."""

    name = "studio_llm"
    provides = ("llm",)
    Config = _LLMConfig

    def setup(self) -> None:
        from polis.plugins.llm_router import Config as RouterConfig, build_router
        from polis.plugins.llm_scripted import ScriptedLLM
        cfg = self.config if isinstance(self.config, _LLMConfig) else _LLMConfig(**dict(self.config or {}))
        router = build_router(RouterConfig(state_dir=cfg.state_dir, default_model=cfg.default_model),
                              emit=self.ctx.emit)
        scripted = None
        if cfg.demo:
            ctx = self.ctx
            scripted = ScriptedLLM(latency_seconds=cfg.demo_latency, model=DEMO_REF,
                                   on_stream=lambda chunk, meta: ctx.emit("llm/stream", chunk, meta))
            scripted.register("*", demo_policy)
        self.llm = StudioLLM(router, scripted)
        self.ctx.provide("llm", self.llm, replace=True)


# -- Studio ---------------------------------------------------------------------------

class Studio:
    """Every Studio service, wired together. See the module docstring.

    ``transport`` is the HTTP transport connection tests use (tests point it
    at a local fake); ``engine`` an already open Engram; ``harness_rows``
    extra patch rows for the harness; ``fsync`` whether the document store
    fsyncs (tests turn it off)."""

    def __init__(self, config: Optional[StudioConfig] = None, *, transport: Any = None, engine: Any = None,
                 harness_patch: Optional[list] = None, fsync: bool = True, demo_latency: float = 0.0):
        self.config = config or StudioConfig.from_env()
        cfg = self.config
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.connections = Connections.open(cfg.state_dir, transport=transport)
        self.docs = DocStore(cfg.state_dir, fsync=fsync)
        self.flows = Flows(self.docs)
        if engine is None:
            from polis.engram import Engram, OpenPolicy
            if cfg.storage == "local":
                os.makedirs(cfg.engram_url, exist_ok=True)
            # one trusted writer (this server, behind its token) decides scopes for its flows
            # in memory there is nothing to fsync, so no group-commit wait either
            durability = "none" if cfg.storage == "memory" else "group"
            engine = Engram.open(cfg.engram_url, shards=cfg.engram_shards, durability=durability,
                                 access=OpenPolicy(), node="studio")
        self.engine = engine
        from polis.engram.consolidate import Consolidator
        self.consolidator = Consolidator(self.engine)
        self.memory = EngramMemory(self.engine, self.consolidator)
        self.harness_patch = list(harness_patch or [])
        self.demo_latency = float(demo_latency)
        self.harness: Any = None
        self._harness_lock: Optional[asyncio.Lock] = None
        self._background: set[asyncio.Future] = set()
        self.runs = Runs(self.docs, self.flows, self._executor)
        self._closed = False

    # -- the harness --------------------------------------------------------------------
    def harness_rows(self) -> list[dict]:
        cfg = self.config
        llm = {"id": "llm", "use": "polis.studio.app:StudioLLMPlugin",
               "config": {"state_dir": cfg.state_dir, "demo": cfg.demo, "demo_latency": self.demo_latency}}
        # Flow steps get Studio's Engram through the executor (EngramMemory). The harness's own
        # ``engram`` plugin would open a second store under the workspace and add its context to
        # every prompt a second time, so it stays off until it can share this engine.
        engram_off = {"id": "engram", "disable": True}
        return [llm, engram_off] + self.harness_patch

    def build_harness(self) -> Any:
        from polis.kernel.loader import Harness
        ws = os.path.join(self.config.data_dir, "workspace")
        os.makedirs(ws, exist_ok=True)
        return Harness.from_profile(PROFILE, patches=[self.harness_rows()], workspace=ws, read_files=False)

    async def get_harness(self) -> Any:
        if self._harness_lock is None:
            self._harness_lock = asyncio.Lock()
        async with self._harness_lock:
            if self.harness is None or not self.harness.started:
                h = self.build_harness()
                await h.start()
                self.harness = h
        return self.harness

    async def start(self) -> "Studio":
        """Start the shared harness (also done lazily by the first run)."""
        await self.get_harness()
        return self

    # -- runs ---------------------------------------------------------------------------------
    def _executor(self, sink: Any) -> FlowExecutor:
        ex = FlowExecutor(self.get_harness, memory=self.memory, max_agents=self.config.max_agents)

        def event_sink(type: str, node_id: Optional[str], data: dict) -> Any:
            out = sink(type, node_id, data)
            if type == "run.finished":
                self._after_run(ex)
            return out
        ex.event_sink = event_sink
        return ex

    def _after_run(self, ex: FlowExecutor) -> None:
        run, flow = ex.run, ex.flow
        if run is None or self._closed:
            return
        team = team_slug((flow.settings or {}).get("memory_team")) if flow is not None else "default"
        if not self.memory.written_by(run.id):
            return
        try:
            fut = asyncio.ensure_future(asyncio.to_thread(self._consolidate, run.id, team))
        except RuntimeError:   # no running loop (should not happen): do it now
            self._consolidate(run.id, team)
            return
        self._background.add(fut)
        fut.add_done_callback(self._background.discard)

    def _consolidate(self, run_id: str, team: str) -> None:
        try:
            written = self.memory.consolidate_run(run_id, team)
            log.info("run %s: %d digest(s) updated", run_id, len(written))
        except Exception:  # noqa: BLE001 - consolidation is best effort; the records are safe
            log.exception("consolidating the memory of run %s failed", run_id)

    async def idle(self, timeout: float = 30.0) -> None:
        """Wait for background consolidation to finish."""
        pending = list(self._background)
        if pending:
            await asyncio.wait(pending, timeout=timeout)

    # -- models and providers -----------------------------------------------------------------
    def providers(self) -> list[Provider]:
        out = self.connections.catalog()
        if self.config.demo:
            out = [demo_provider()] + out
        return out

    def models(self) -> list[dict]:
        out = self.connections.models()
        if self.config.demo:
            out = [{"ref": DEMO_REF, "connection_id": DEMO_CONNECTION, "provider": DEMO_CONNECTION,
                    "model": demo_model().to_dict()}] + out
        return out

    def instantiate(self, template_id: str, name: Optional[str] = None):
        """A flow from a template; in demo mode with no connections its
        agents default to the demo model so it runs at once."""
        flow = self.flows.instantiate(template_id, name)
        if self.config.demo and not (flow.settings or {}).get("default_model") \
                and not self.connections.list_connections():
            flow.settings = dict(flow.settings or {}, default_model=DEMO_REF)
            self.docs.put("flows", flow.id, flow.to_dict())
        return flow

    # -- shutdown --------------------------------------------------------------------------------
    async def close(self) -> None:
        """Cancel live runs, stop the harness, close the memory engine."""
        if self._closed:
            return
        self._closed = True
        try:
            await self.runs.close()
        except Exception:  # noqa: BLE001
            log.exception("cancelling runs on shutdown failed")
        await self.idle(timeout=30)
        if self.harness is not None and self.harness.started:
            try:
                await self.harness.stop()
            except Exception:  # noqa: BLE001
                log.exception("stopping the harness failed")
        try:
            self.engine.close()
        except Exception:  # noqa: BLE001
            log.exception("closing the memory engine failed")
