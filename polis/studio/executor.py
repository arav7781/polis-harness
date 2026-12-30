"""Running one Studio flow on the Polis harness.

:class:`FlowExecutor` takes a validated :class:`~polis.studio.types.Flow`
and a :class:`~polis.studio.types.Run` and runs the flow's steps on a
harness, updating the run in place and reporting every step through an
event sink (``RunService`` persists and streams them).

How a run goes
--------------
1. The flow is validated again and the run inputs are checked and converted
   (:func:`polis.studio.flows.check_inputs`); a problem fails the run with a
   plain message before anything starts.
2. A harness comes from ``harness_factory()`` (a Harness or an awaitable of
   one). If it is not started yet the executor starts it and stops it when
   the run ends; a started (shared) harness is left running.
3. Every step becomes an asyncio task that waits for the steps it is
   connected from, so independent branches run at the same time. A step
   receives the values on its *active* incoming connections: a connection is
   inactive when its source was skipped, or when its source is a Router that
   chose another branch. A step whose incoming connections are all inactive
   is skipped, so branches a Router did not choose are skipped transitively;
   a step where branches meet runs with whatever arrived.
4. The first failure fails the run: steps still running are cancelled, steps
   not started are marked skipped. ``cancel()`` cancels every step.

Step types
----------
``input``     the run inputs (only its fields when it has any).
``agent``     one harness agent, ``AgentSpec(name="flow:<flow>:<node>")``,
              whose prompt is ``config.prompt`` rendered, else the incoming
              values. With a :class:`FlowMemory`, recalled context from the
              ``memory.read`` scopes is put before the prompt and the answer
              is written as an episodic record to ``memory.write``.
``swarm``     one agent per item of the rendered ``over`` list, ``concurrency``
              at a time (a fixed pool of workers, so 10,000 items cost 16
              coroutines, not 10,000 tasks), then ``reduce``: ``list``,
              ``concat`` or ``agent`` (one more agent merges the results).
``router``    each route's ``when`` is a Lex expression over ``input`` (the
              incoming value; JSON text is parsed); the first true route wins,
              else ``default``.
``tool``      one harness tool through ``ctx.tools.execute`` (the full guarded
              pipeline); ``args`` may hold templates.
``memory``    ``recall`` (text for the next step) or ``remember`` (passes the
              value on) through the :class:`FlowMemory`.
``rule``      a Lex definition evaluated on ``input`` (a list is checked item
              by item), through the ``lex`` service.
``approval``  waits for a person: emits ``approval.requested``, sets the run
              ``waiting`` and resumes on :meth:`FlowExecutor.resolve_approval`;
              a rejection (or the optional ``timeout_s``) fails the step. On
              approval the incoming value passes on unchanged.
``output``    the rendered ``template`` (else the incoming value) goes into
              ``run.outputs[config.key or node id]``.

Limits
------
The run stops with a clear error when it would start more agents than
``min(max_agents, flow.settings.max_agents)`` or a swarm's own
``max_agents``, or when its spend passes ``flow.settings.budget_usd``
(a positive number; 0 or unset means no budget). Spend is the priced
``AgentResult.usage.cost``; each agent also gets the remaining budget as its
``max_cost``.

Events
------
``run.started``, ``node.started`` (``agents`` for a swarm), ``node.output``,
``node.finished``, ``node.failed``, ``node.skipped``, ``agent.spawned``,
``agent.message`` (``text``), ``tool.call``, ``memory.recall`` (``scope``,
``hits``), ``memory.write`` (``scope``), ``approval.requested``,
``approval.resolved`` (``decision``, ``decided_by``), ``log`` (``message``),
``run.finished``. A swarm reports the agent and memory events of its first
``sample_events`` agents only, plus progress ``log`` events (about twenty per
swarm), so a 10,000-agent swarm stays readable and cheap to store.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Protocol, runtime_checkable

from polis.kernel.services import ToolInvocation
from polis.kernel.types import AgentSpec, ToolCall, Usage

from .flows import (InvalidFlow, TemplateError, _edges, _nodes, as_flow, as_text, check_inputs, maybe_json,
                    render, validate_flow)
from .types import Edge, Flow, Node, NodeState, Run

log = logging.getLogger("polis.studio.executor")

__all__ = ["FlowExecutor", "FlowMemory", "InMemoryFlowMemory", "NodeError", "EventSink"]

EventSink = Callable[[str, Optional[str], dict], Any]
SCOPE_ORDER = ("agent", "task", "run", "team", "org")
PREVIEW_CHARS = 2000
_FAILED_AGENT = ("error", "cancelled", "budget_exceeded")


@runtime_checkable
class FlowMemory(Protocol):
    """What the executor needs from a memory layer (Engram or anything else).

    Both methods may be sync or async. ``chain`` lists scopes innermost first
    (``["run:run_1", "team:sales", "org"]``). ``recall_text`` returns the
    context text to put in a prompt; it may instead return an object or dict
    with ``context`` (and optionally ``hits``, a list or a count).
    ``remember`` returns the stored record (or its id); ``kind`` is an Engram
    kind (``episodic``, ``semantic`` ...); ``writer`` names the agent."""

    def recall_text(self, chain: list[str], query: str, budget: int) -> Any: ...

    def remember(self, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                 writer: str = "", meta: Optional[dict] = None) -> Any: ...


class InMemoryFlowMemory:
    """A small :class:`FlowMemory` kept in a list: for tests, demos and a
    server started without Engram. Recall scores records by shared words with
    the query (then recency) and packs them under ``budget`` tokens
    (4 characters a token). A keyed record replaces the earlier one with the
    same scope and key."""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self._keyed: dict[tuple[str, str], int] = {}

    def remember(self, scope: str, kind: str, content: Any, *, key: Optional[str] = None,
                 writer: str = "", meta: Optional[dict] = None) -> dict:
        rec = {"id": f"m_{uuid.uuid4().hex[:16]}", "scope": scope, "kind": kind, "key": key,
               "content": content, "writer": writer, "meta": dict(meta or {}), "ts": time.time()}
        if key is not None and (scope, key) in self._keyed:
            self.records[self._keyed[(scope, key)]] = rec
        else:
            if key is not None:
                self._keyed[(scope, key)] = len(self.records)
            self.records.append(rec)
        return rec

    def recall_text(self, chain: list[str], query: str, budget: int) -> dict:
        words = set(re.findall(r"\w+", (query or "").lower()))
        rank = {s: i for i, s in enumerate(chain)}
        scored = []
        for n, r in enumerate(self.records):
            if r["scope"] not in rank:
                continue
            text = as_text(r["content"])
            overlap = len(words & set(re.findall(r"\w+", text.lower())))
            scored.append((-overlap, rank[r["scope"]], -n, r, text))
        scored.sort(key=lambda t: t[:3])
        out, used, hits = [], 0, 0
        limit = max(0, int(budget)) * 4
        for _, _, _, r, text in scored:
            line = f"- [{r['scope']}{' ' + r['key'] if r['key'] else ''}] {text}"
            if used + len(line) > limit:
                continue
            out.append(line)
            used += len(line) + 1
            hits += 1
        return {"context": "\n".join(out), "hits": hits}


class NodeError(Exception):
    """A step failed; the message is shown to the person running the flow."""


@dataclass
class _Result:
    status: str                      # ok | skip | fail | cancelled
    value: Any = None
    chosen: Optional[str] = None     # the branch a router took
    reason: str = ""


@dataclass
class _Approval:
    entry: dict
    future: "asyncio.Future"


@dataclass
class _SwarmStats:
    items: int = 0
    concurrency: int = 0
    running: int = 0
    peak: int = 0
    done: int = 0
    extra: dict = field(default_factory=dict)


async def _maybe(v: Any) -> Any:
    return await v if inspect.isawaitable(v) else v


def preview(value: Any, n: int = PREVIEW_CHARS) -> Any:
    """A value cut down for an event: short values as they are, long ones as
    text with a note of how long they were."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = value if isinstance(value, str) else as_text(value)
    if len(text) <= n:
        return value
    if isinstance(value, list):
        return {"preview": text[:n] + "…", "items": len(value)}
    return text[:n] + f"… ({len(text):,} characters)"


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class FlowExecutor:
    """Runs one flow. Make a new executor for every run.

    ``harness_factory()`` returns a Harness (or an awaitable of one);
    ``memory`` is a :class:`FlowMemory` or None; ``lex`` a ``LexService``
    (default: the harness's ``lex`` service); ``event_sink(type, node_id,
    data)`` receives every event (it may return an awaitable, which is
    scheduled, not awaited); ``max_agents`` caps the agents one run may
    start, whatever the flow says."""

    def __init__(self, harness_factory: Callable[[], Any], memory: Optional[FlowMemory] = None,
                 lex: Any = None, event_sink: Optional[EventSink] = None, max_agents: int = 10000,
                 sample_events: int = 25):
        self.harness_factory = harness_factory
        self.memory = memory
        self.lex = lex
        self.event_sink = event_sink
        self.max_agents = int(max_agents)
        self.sample_events = int(sample_events)
        self.flow: Optional[Flow] = None
        self.run: Optional[Run] = None
        self.stats: dict[str, _SwarmStats] = {}
        self._used = False
        self._cancelled = False
        self._failure: Optional[tuple[str, str]] = None
        self._tasks: dict[str, asyncio.Task] = {}
        self._futures: dict[str, asyncio.Future] = {}
        self._results: dict[str, _Result] = {}
        self._values: dict[str, dict] = {}          # template context: node id -> {"output": value}
        self._inputs: dict = {}
        self._approvals: dict[str, _Approval] = {}
        self._agent_events: dict[str, int] = {}
        self._nodes: dict[str, Node] = {}
        self._incoming: dict[str, list[Edge]] = {}
        self._harness: Any = None
        self._ctx: Any = None
        self._lex: Any = None

    # -- events and state -------------------------------------------------------
    def _emit(self, type: str, node_id: Optional[str] = None, data: Optional[dict] = None) -> None:
        if self.event_sink is None:
            return
        try:
            r = self.event_sink(type, node_id, dict(data or {}))
            if inspect.isawaitable(r):
                asyncio.ensure_future(r)
        except Exception:  # a broken sink must not break the run
            log.exception("event sink failed for %s", type)

    def _state(self, node_id: str) -> dict:
        assert self.run is not None
        return self.run.nodes.setdefault(node_id, NodeState().to_dict())

    def _label(self, node_id: str) -> str:
        n = self._nodes.get(node_id)
        return (n.label or n.id) if n is not None else node_id

    def _sampled(self, node_id: str) -> bool:
        """Whether this agent's events are reported (the first N per step)."""
        k = self._agent_events.get(node_id, 0)
        self._agent_events[node_id] = k + 1
        if k == self.sample_events:
            self._emit("log", node_id, {"message": f"Showing the first {self.sample_events} agents of "
                                                   f"'{self._label(node_id)}'; the rest run quietly."})
        return k < self.sample_events

    # -- control ----------------------------------------------------------------------
    def cancel(self) -> None:
        """Cancel every step; the run ends ``cancelled``."""
        self._cancelled = True
        for t in self._tasks.values():
            t.cancel()

    def pending_approvals(self) -> list[dict]:
        return [a.entry for a in self._approvals.values() if a.entry.get("status") == "pending"]

    def resolve_approval(self, approval_id: str, decision: str, by: str, note: str = "") -> dict:
        """Decide a pending approval: ``decision`` is ``approve`` or ``reject``.
        ``KeyError`` for an unknown approval, ``ValueError`` for a bad
        decision or one that was already made. Returns the approval entry."""
        if decision not in ("approve", "reject"):
            raise ValueError("decision must be 'approve' or 'reject'")
        a = self._approvals.get(approval_id)
        if a is None:
            raise KeyError(f"approval {approval_id!r} not found")
        if a.entry.get("status") != "pending" or a.future.done():
            raise ValueError(f"this approval was already {a.entry.get('status')}")
        status = "approved" if decision == "approve" else "rejected"
        a.entry.update(status=status, decided_by=str(by or ""), note=str(note or ""), decided_at=time.time())
        node_id = a.entry["node_id"]
        self._emit("approval.resolved", node_id, {"approval_id": approval_id, "decision": decision,
                                                  "status": status, "decided_by": a.entry["decided_by"],
                                                  "note": a.entry["note"]})
        st = self._state(node_id)
        if st["status"] == "waiting":
            st["status"] = "running"
        if self.run is not None and self.run.status == "waiting" and not self.pending_approvals():
            self.run.status = "running"
        a.future.set_result(decision)
        return dict(a.entry)

    # -- the run -----------------------------------------------------------------------
    async def execute(self, flow: Any, run: Run) -> Run:
        """Run ``flow`` for ``run`` (updated in place and returned). Never
        raises for a failing flow: the run ends ``failed`` with an error."""
        if self._used:
            raise RuntimeError("a FlowExecutor runs one flow; make a new one for every run")
        self._used = True
        flow = as_flow(flow)
        self.flow, self.run = flow, run
        nodes = _nodes(flow)
        self._nodes = {n.id: n for n in nodes}
        edges = [e for e in _edges(flow) if e.source in self._nodes and e.target in self._nodes]
        self._incoming = {n.id: [] for n in nodes}
        for e in edges:
            self._incoming[e.target].append(e)
        for n in nodes:
            self._state(n.id)
        run.status = "running"
        run.started_at = time.time()
        self._emit("run.started", None, {"flow_id": flow.id, "flow_version": flow.version, "nodes": len(nodes)})

        v = validate_flow(flow)
        if not v.ok:
            return self._finish("failed", str(InvalidFlow(v)))
        values, issues = check_inputs(flow, run.inputs)
        if issues:
            return self._finish("failed", "Check the inputs: " + "; ".join(i["message"] for i in issues))
        self._inputs = values

        owned = False
        try:
            harness = await _maybe(self.harness_factory())
            if not getattr(harness, "started", True):
                await harness.start()
                owned = True
        except Exception as e:
            log.exception("harness for run %s did not start", run.id)
            return self._finish("failed", f"The agent harness could not start: {type(e).__name__}: {e}")
        self._harness = harness
        self._ctx = harness.ctx
        self._lex = self.lex if self.lex is not None else self._ctx.get("lex")

        loop = asyncio.get_running_loop()
        self._futures = {nid: loop.create_future() for nid in v.order}
        self._tasks = {nid: asyncio.create_task(self._node_task(nid), name=f"flow-node:{nid}")
                       for nid in v.order}
        outer_cancel = False
        try:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        except asyncio.CancelledError:
            outer_cancel = True
            self.cancel()
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        finally:
            if owned:
                try:
                    await harness.stop()
                except Exception:
                    log.exception("stopping the harness of run %s failed", run.id)
        if self._cancelled:
            self._finish("cancelled", "Cancelled.")
        elif self._failure is not None:
            nid, msg = self._failure
            self._finish("failed", f"{self._label(nid)}: {msg}")
        else:
            self._finish("succeeded", "")
        if outer_cancel:
            raise asyncio.CancelledError()
        return run

    def _finish(self, status: str, error: str) -> Run:
        run = self.run
        assert run is not None
        for nid in self._nodes:
            st = self._state(nid)
            if st["status"] in ("pending", "running", "waiting"):
                st["status"] = "cancelled" if status == "cancelled" or st["status"] != "pending" else "skipped"
                st["finished_at"] = st["finished_at"] or time.time()
        for a in self._approvals.values():
            if a.entry.get("status") == "pending":
                a.entry["status"] = "cancelled"
        run.status = status
        run.error = "" if status == "succeeded" else error
        run.finished_at = time.time()
        self._emit("run.finished", None, {"status": status, "error": run.error,
                                          "outputs": {k: preview(v) for k, v in run.outputs.items()},
                                          "agents_spawned": run.agents_spawned, "tokens": run.tokens,
                                          "cost_usd": run.cost_usd})
        return run

    def _fail(self, node_id: str, message: str) -> None:
        """The first failure fails the run: cancel every other step."""
        if self._failure is not None:
            return
        self._failure = (node_id, message)
        me = asyncio.current_task()
        for t in self._tasks.values():
            if t is not me:
                t.cancel()

    # -- one step -----------------------------------------------------------------------
    async def _node_task(self, nid: str) -> None:
        node = self._nodes[nid]
        st = self._state(nid)
        result = _Result("fail")
        try:
            incoming = self._incoming.get(nid, [])
            for e in incoming:
                await asyncio.shield(self._futures[e.source])
            active: list[tuple[Edge, Any]] = []
            reason = "the branch leading here was not taken"
            for e in incoming:
                r = self._results.get(e.source) or _Result("skip")
                if r.status != "ok":
                    if r.status in ("fail", "cancelled"):
                        reason = "an earlier step did not finish"
                    continue
                if self._nodes[e.source].type == "router" and (e.source_handle or "") != r.chosen:
                    continue
                active.append((e, r.value))
            if incoming and not active:
                st.update(status="skipped", finished_at=time.time())
                self._values[nid] = {"output": None}
                self._emit("node.skipped", nid, {"reason": reason})
                result = _Result("skip", reason=reason)
                return

            if len(active) == 1:
                value = active[0][1]
            elif active:
                value = {e.source: v for e, v in active}
            else:
                value = None
            cfg = dict(node.config or {})
            start = {"type": node.type, "label": node.label or node.id}
            items = None
            st.update(status="running", started_at=time.time())
            if node.type == "swarm":
                items = self._swarm_items(node, cfg)
                start["agents"] = len(items)
            self._emit("node.started", nid, start)
            out, chosen = await self._dispatch(node, cfg, value, active, items)
            st.update(status="succeeded", output=out, finished_at=time.time(), error="")
            self._values[nid] = {"output": out}
            done = {"status": "succeeded", "output": preview(out),
                    "seconds": round(st["finished_at"] - st["started_at"], 3),
                    "agents": st["agents"], "tokens": st["tokens"], "cost_usd": st["cost_usd"]}
            if nid in self.stats:
                s = self.stats[nid]
                done.update(peak_concurrency=s.peak, concurrency=s.concurrency)
            if chosen is not None:
                done["route"] = chosen
            self._emit("node.finished", nid, done)
            result = _Result("ok", out, chosen)
        except asyncio.CancelledError:
            if st["status"] in ("running", "waiting"):
                st.update(status="cancelled", finished_at=time.time())
                self._emit("node.finished", nid, {"status": "cancelled"})
            elif st["status"] == "pending":
                if self._cancelled:
                    st.update(status="cancelled", finished_at=time.time())
                else:
                    st.update(status="skipped", finished_at=time.time())
                    self._emit("node.skipped", nid, {"reason": "an earlier step failed"})
            result = _Result("cancelled")
        except Exception as e:
            msg = str(e) if isinstance(e, (NodeError, TemplateError)) else f"{type(e).__name__}: {e}"
            if not isinstance(e, (NodeError, TemplateError)):
                log.exception("step %s of run %s failed", nid, self.run.id if self.run else "?")
            st.update(status="failed", error=msg, finished_at=time.time())
            self._emit("node.failed", nid, {"error": msg})
            result = _Result("fail", reason=msg)
            self._fail(nid, msg)
        finally:
            self._results[nid] = result
            fut = self._futures.get(nid)
            if fut is not None and not fut.done():
                fut.set_result(result.status)

    def _template_ctx(self, extra: Optional[dict] = None) -> dict:
        ctx: dict[str, Any] = dict(self._values)
        ctx["input"] = self._inputs
        if extra:
            ctx.update(extra)
        return ctx

    async def _dispatch(self, node: Node, cfg: dict, value: Any, active: list, items: Optional[list]
                        ) -> tuple[Any, Optional[str]]:
        t = node.type
        if t == "input":
            fields = [f["name"] for f in cfg.get("fields") or [] if isinstance(f, dict) and f.get("name")]
            if not fields:
                return dict(self._inputs), None
            return {k: self._inputs[k] for k in fields if k in self._inputs}, None
        if t == "agent":
            return await self._agent_node(node, cfg, value, active), None
        if t == "swarm":
            return await self._swarm_node(node, cfg, items or []), None
        if t == "router":
            return self._router_node(node, cfg, value)
        if t == "tool":
            return await self._tool_node(node, cfg, value), None
        if t == "memory":
            return await self._memory_node(node, cfg, value), None
        if t == "rule":
            return await self._rule_node(node, cfg, value), None
        if t == "approval":
            return await self._approval_node(node, cfg, value), None
        if t == "output":
            return self._output_node(node, cfg, value), None
        raise NodeError(f"unknown step type {t!r}")

    # -- limits ----------------------------------------------------------------------
    def _budget(self) -> Optional[float]:
        b = _num((self.flow.settings or {}).get("budget_usd")) if self.flow else None
        return b if b is not None and b > 0 else None

    def _check_budget(self) -> None:
        b = self._budget()
        if b is not None and self.run is not None and self.run.cost_usd >= b:
            raise NodeError(f"the run has spent ${self.run.cost_usd:,.4f}, which reaches its budget of "
                            f"${b:,.2f}. Raise the budget in the flow's settings to go further.")

    def _reserve(self, node: Node, n: int) -> None:
        """Count ``n`` more agents against the run's limit, or fail clearly."""
        run = self.run
        assert run is not None and self.flow is not None
        limit, where = self.max_agents, "this server's limit"
        flim = (self.flow.settings or {}).get("max_agents")
        if isinstance(flim, int) and not isinstance(flim, bool) and 0 < flim < limit:
            limit, where = flim, "the flow's limit (Settings → max agents)"
        if run.agents_spawned + n > limit:
            raise NodeError(f"this step would start {n:,} agent{'s' if n != 1 else ''}, bringing the run to "
                            f"{run.agents_spawned + n:,}, over {where} of {limit:,}.")
        self._check_budget()
        run.agents_spawned += n

    def _account(self, node_id: str, usage: Optional[Usage]) -> None:
        if usage is None or self.run is None:
            return
        tokens = int(usage.input_tokens or 0) + int(usage.output_tokens or 0)
        cost = float(usage.cost or 0.0)
        st = self._state(node_id)
        st["tokens"] += tokens
        st["cost_usd"] += cost
        self.run.tokens += tokens
        self.run.cost_usd += cost
        b = self._budget()
        if b is not None and self.run.cost_usd > b:
            raise NodeError(f"the run spent ${self.run.cost_usd:,.4f}, over its budget of ${b:,.2f}, so it was "
                            "stopped. Raise the budget in the flow's settings to go further.")

    # -- memory scopes ------------------------------------------------------------------
    def _scope(self, kind: str, node: Node) -> str:
        assert self.run is not None and self.flow is not None
        if kind == "org":
            return "org"
        if kind == "team":
            team = str((self.flow.settings or {}).get("memory_team") or "default")
            return f"team:{re.sub(r'[^A-Za-z0-9_.-]+', '-', team) or 'default'}"
        if kind == "run":
            return f"run:{self.run.id}"
        if kind == "task":
            return f"task:{self.run.id}.{node.id}"
        if kind == "agent":
            return f"agent:{self.flow.id}.{node.id}"
        raise NodeError(f"unknown memory scope {kind!r}")

    def _chain(self, kinds: Iterable[str], node: Node) -> list[str]:
        ordered = sorted(set(kinds), key=lambda k: SCOPE_ORDER.index(k) if k in SCOPE_ORDER else 99)
        return [self._scope(k, node) for k in ordered]

    async def _recall(self, node: Node, chain: list[str], query: str, budget: int, report: bool) -> str:
        if self.memory is None or not chain or budget <= 0:
            return ""
        out = await _maybe(self.memory.recall_text(chain, query, budget))
        hits: Any = None
        if isinstance(out, dict):
            text, hits = out.get("context", ""), out.get("hits")
        elif isinstance(out, str) or out is None:
            text = out or ""
        else:
            text, hits = getattr(out, "context", "") or "", getattr(out, "hits", None)
        n = len(hits) if isinstance(hits, (list, tuple)) else hits if isinstance(hits, int) else None
        if n is None:
            n = sum(1 for ln in text.splitlines() if ln.strip())
        if report:
            self._emit("memory.recall", node.id, {"scope": chain[0], "scopes": chain, "hits": n,
                                                  "chars": len(text)})
        return text

    async def _remember(self, node: Node, scope: str, kind: str, content: Any, key: Optional[str],
                        writer: str, report: bool) -> Optional[str]:
        if self.memory is None:
            return None
        rec = await _maybe(self.memory.remember(scope, kind, content, key=key, writer=writer,
                                                meta={"flow_id": self.flow.id if self.flow else None,
                                                      "run_id": self.run.id if self.run else None,
                                                      "node_id": node.id}))
        rid = rec if isinstance(rec, str) else (rec.get("id") if isinstance(rec, dict) else getattr(rec, "id", None))
        if report:
            self._emit("memory.write", node.id, {"scope": scope, "kind": kind, "key": key, "record_id": rid})
        return rid

    # -- agents ------------------------------------------------------------------------
    def _spec(self, node: Node, cfg: dict, instructions: str, suffix: str = "") -> AgentSpec:
        assert self.flow is not None and self.run is not None
        model = cfg.get("model") or (self.flow.settings or {}).get("default_model") or None
        b = self._budget()
        tools = cfg.get("tools")
        max_steps = cfg.get("max_steps") or 8
        return AgentSpec(name=f"flow:{self.flow.id}:{node.id}{suffix}", instructions=instructions,
                         model=model, tools=list(tools) if isinstance(tools, list) else [],
                         max_steps=int(max_steps),
                         max_cost=(max(0.0, b - self.run.cost_usd) if b is not None else None),
                         meta={"flow_id": self.flow.id, "run_id": self.run.id, "node_id": node.id,
                               "temperature": cfg.get("temperature")})

    async def _run_agent(self, node: Node, cfg: dict, prompt: str, tctx: dict, suffix: str = "",
                         item: Optional[int] = None) -> str:
        """Create, run and account one agent; returns its answer."""
        self._check_budget()
        instructions = as_text(render(cfg.get("instructions") or "", tctx))
        spec = self._spec(node, cfg, instructions, suffix)
        report = self._sampled(node.id)
        mem = cfg.get("memory") if isinstance(cfg.get("memory"), dict) else None
        if mem and self.memory is not None:
            budget = int(mem.get("recall_budget", 1200) or 0)
            chain = self._chain(mem.get("read") or [], node)
            recalled = await self._recall(node, chain, prompt[:1000], budget, report)
            if recalled:
                prompt = f"What the team's memory holds that may help:\n{recalled}\n\n---\n\n{prompt}"
        agent = self._ctx.agents.create(spec)
        st = self._state(node.id)
        st["agents"] += 1
        if report:
            data = {"agent_id": agent.id, "name": spec.name, "model": spec.model}
            if item is not None:
                data["item"] = item
            self._emit("agent.spawned", node.id, data)
        res = await agent.run(prompt)
        self._account(node.id, res.usage)
        if report:
            self._emit("agent.message", node.id, {"agent_id": agent.id, "status": res.status,
                                                  "text": preview(res.output, 1000),
                                                  "tokens": res.usage.input_tokens + res.usage.output_tokens})
        if res.status in _FAILED_AGENT:
            why = res.error or res.status.replace("_", " ")
            where = f" (item {item + 1})" if item is not None else ""
            raise NodeError(f"the agent{where} stopped: {why}")
        if mem and self.memory is not None and mem.get("write"):
            content = {"text": res.output, "flow": self.flow.id if self.flow else None,
                       "node": node.id, "label": node.label or node.id}
            if item is not None:
                content["item"] = item
            await self._remember(node, self._scope(mem["write"], node), "episodic", content, None,
                                 spec.name, report)
        out = res.output
        # An agent told to answer in JSON hands its next step structured data,
        # not a string of JSON (so outputs and templates read naturally).
        if isinstance(out, str) and out.strip()[:1] in ("{", "["):
            parsed = maybe_json(out)
            if not isinstance(parsed, str):
                return parsed
        return out

    @staticmethod
    def _incoming_text(active: list, nodes: dict) -> str:
        if not active:
            return "Begin."
        if len(active) == 1:
            return as_text(active[0][1])
        parts = []
        for e, v in active:
            n = nodes.get(e.source)
            parts.append(f"## {(n.label or n.id) if n else e.source}\n{as_text(v)}")
        return "\n\n".join(parts)

    async def _agent_node(self, node: Node, cfg: dict, value: Any, active: list) -> str:
        self._reserve(node, 1)
        tctx = self._template_ctx()
        prompt = as_text(render(cfg["prompt"], tctx)) if cfg.get("prompt") else self._incoming_text(active, self._nodes)
        return await self._run_agent(node, cfg, prompt, tctx)

    def _swarm_items(self, node: Node, cfg: dict) -> list:
        items = maybe_json(render(cfg.get("over") or "", self._template_ctx()))
        if isinstance(items, dict):
            raise NodeError("'over' gave an object; it needs a list (one item per agent).")
        if isinstance(items, str):
            raise NodeError("'over' gave text; it needs a list, such as a JSON list from the input.")
        if items is None:
            raise NodeError("'over' gave nothing; check that the earlier step produced a list.")
        if not isinstance(items, (list, tuple)):
            raise NodeError(f"'over' gave a {type(items).__name__}; it needs a list.")
        cap = cfg.get("max_agents") or 1000
        if len(items) > int(cap):
            raise NodeError(f"there are {len(items):,} items but this swarm may start at most {int(cap):,} "
                            "agents (raise its 'max agents').")
        return list(items)

    async def _swarm_node(self, node: Node, cfg: dict, items: list) -> Any:
        n = len(items)
        reduce = cfg.get("reduce") or "list"
        self._reserve(node, n + (1 if reduce == "agent" and n else 0))
        conc = max(1, min(int(cfg.get("concurrency") or 16), max(n, 1)))
        stats = self.stats[node.id] = _SwarmStats(items=n, concurrency=conc)
        results: list[Any] = [None] * n
        base = self._template_ctx()
        every = max(1, n // 20)
        it = iter(range(n))
        prompt_tpl = cfg.get("prompt")

        async def worker() -> None:
            for i in it:  # a shared iterator: each index is taken by exactly one worker
                tctx = dict(base, item=items[i], index=i)
                prompt = as_text(render(prompt_tpl, tctx)) if prompt_tpl else as_text(items[i])
                stats.running += 1
                stats.peak = max(stats.peak, stats.running)
                try:
                    results[i] = await self._run_agent(node, cfg, prompt, tctx, item=i)
                finally:
                    stats.running -= 1
                stats.done += 1
                if stats.done % every == 0 or stats.done == n:
                    self._emit("log", node.id, {"message": f"{stats.done:,} of {n:,} agents finished",
                                                "done": stats.done, "total": n, "running": stats.running})

        workers = [asyncio.create_task(worker()) for _ in range(conc if n else 0)]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        if reduce == "concat":
            return "\n\n".join(as_text(r) for r in results)
        if reduce == "agent" and n:
            tctx = dict(base, items=results)
            merged = "\n\n".join(f"## Result {i + 1}\n{as_text(r)}" for i, r in enumerate(results))
            rcfg = dict(cfg, instructions=cfg.get("reduce_instructions")
                        or "Combine the results below into one clear answer. Keep every important detail.",
                        memory=None)
            return await self._run_agent(node, rcfg, merged, tctx, suffix=":reduce")
        return results

    # -- the other steps -----------------------------------------------------------------
    def _router_node(self, node: Node, cfg: dict, value: Any) -> tuple[Any, str]:
        from polis.lex.expr import ExprError, evaluate
        env = {"input": maybe_json(value)}
        chosen = str(cfg.get("default") or "else")
        for r in cfg.get("routes") or []:
            try:
                ok = evaluate(str(r.get("when") or ""), env)
            except ExprError as e:
                raise NodeError(f"the condition of route {r.get('handle')!r} could not be checked: {e}") from None
            if ok:
                chosen = str(r.get("handle"))
                break
        self._emit("node.output", node.id, {"route": chosen, "output": preview(value, 300)})
        return value, chosen

    async def _tool_node(self, node: Node, cfg: dict, value: Any) -> Any:
        name = str(cfg.get("tool") or "")
        tools = self._ctx.require("tools")
        tool = tools.get(name)
        if tool is None:
            raise NodeError(f"there is no tool called {name!r} on this server.")
        args = render(cfg.get("args") or {}, self._template_ctx())
        if not isinstance(args, dict):
            raise NodeError("the tool's arguments must be an object.")
        call = ToolCall(f"call_{uuid.uuid4().hex[:12]}", name, args)
        inv = ToolInvocation(call, tool, None, "", getattr(self._harness, "workspace", None))
        res = await tools.execute(inv)
        self._emit("tool.call", node.id, {"tool": name, "args": preview(args, 500), "is_error": bool(res.is_error),
                                          "result": preview(res.content, 1000)})
        if res.is_error:
            raise NodeError(f"the tool {name!r} failed: {res.content[:500]}")
        return res.data if res.data is not None else res.content

    async def _memory_node(self, node: Node, cfg: dict, value: Any) -> Any:
        if self.memory is None:
            raise NodeError("shared memory isn't connected on this server, so memory steps can't run.")
        tctx = self._template_ctx()
        op = cfg.get("op") or "recall"
        if op == "recall":
            kinds = cfg.get("scopes") if isinstance(cfg.get("scopes"), list) else [cfg.get("scope") or "run"]
            q = cfg.get("query")
            query = as_text(render(q, tctx)) if q else as_text(value)
            budget = int(cfg.get("budget_tokens") or 800)
            return await self._recall(node, self._chain(kinds, node), query, budget, True)
        v = cfg.get("value")
        content = render(v, tctx) if v not in (None, "") else value
        key = as_text(render(cfg.get("key"), tctx)) if cfg.get("key") else None
        kind = cfg.get("kind") or ("semantic" if key else "episodic")
        await self._remember(node, self._scope(cfg.get("scope") or "run", node), kind, content, key,
                             f"flow:{self.flow.id if self.flow else ''}:{node.id}", True)
        return content

    async def _rule_node(self, node: Node, cfg: dict, value: Any) -> Any:
        lex = self._lex
        if lex is None:
            raise NodeError("Lex (the shared business rules) isn't loaded on this server, so rule steps "
                            "can't run.")
        key = str(cfg.get("definition") or "")
        raw = render(cfg["input"], self._template_ctx()) if cfg.get("input") else value
        data = maybe_json(raw)
        many = isinstance(data, (list, tuple))

        def run_sync() -> dict:
            defn = lex.load(key)
            if defn is None:
                raise NodeError(f"there is no active Lex definition {key!r}.")
            params = list((defn.spec or {}).get("params") or [])

            def env_for(x: Any) -> dict:
                x = maybe_json(x)
                if defn.kind == "rule":
                    return x if isinstance(x, dict) and "row" in x else {"row": x}
                if defn.kind == "metric":
                    return x if isinstance(x, dict) and "rows" in x else {"rows": x}
                if isinstance(x, dict) and (not params or all(p in x for p in params)):
                    return x
                return {params[0]: x} if params else {}

            def one(x: Any, i: Optional[int]) -> Any:
                try:
                    return lex.evaluate_sync(key, env_for(x))[1]
                except NodeError:
                    raise
                except Exception as e:
                    where = f" on item {i + 1}" if i is not None else ""
                    raise NodeError(f"the rule {key} could not be checked{where}: {e}") from None

            out: dict[str, Any] = {"definition": key, "version": defn.version, "kind": defn.kind}
            if many:
                vals = [one(x, i) for i, x in enumerate(data)]
                out.update(values=vals, total=len(vals))
                if defn.kind == "rule":
                    passed = sum(1 for x in vals if x)
                    out.update(passed=passed, failed=len(vals) - passed, all_passed=passed == len(vals),
                               failing=[i for i, x in enumerate(vals) if not x][:100])
            else:
                val = one(data, None)
                out["value"] = val
                if defn.kind == "rule":
                    out.update(passed=bool(val), all_passed=bool(val))
            return out

        out = await asyncio.to_thread(run_sync)
        self._emit("node.output", node.id, {"output": preview(out, 500)})
        return out

    async def _approval_node(self, node: Node, cfg: dict, value: Any) -> Any:
        assert self.run is not None
        message = as_text(render(cfg.get("message") or "Please check this before the flow goes on.",
                                 self._template_ctx()))
        aid = f"apr_{uuid.uuid4().hex[:10]}"
        entry = {"id": aid, "node_id": node.id, "message": message, "status": "pending", "decided_by": "",
                 "note": "", "preview": preview(value, PREVIEW_CHARS), "requested_at": time.time(),
                 "decided_at": None}
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._approvals[aid] = _Approval(entry, fut)
        self.run.approvals.append(entry)
        self._state(node.id)["status"] = "waiting"
        self.run.status = "waiting"
        self._emit("approval.requested", node.id, {"approval_id": aid, "message": message,
                                                   "preview": entry["preview"]})
        timeout = _num(cfg.get("timeout_s"))
        try:
            decision = await asyncio.wait_for(asyncio.shield(fut), timeout if timeout and timeout > 0 else None)
        except asyncio.TimeoutError:
            entry.update(status="expired", decided_at=time.time())
            if not self.pending_approvals() and self.run.status == "waiting":
                self.run.status = "running"
            raise NodeError(f"no one decided within {timeout:g} seconds.") from None
        except asyncio.CancelledError:
            if entry["status"] == "pending":
                entry["status"] = "cancelled"
            raise
        if decision == "reject":
            who = f" by {entry['decided_by']}" if entry["decided_by"] else ""
            why = f": {entry['note']}" if entry["note"] else ""
            raise NodeError(f"rejected{who}{why}")
        return value

    def _output_node(self, node: Node, cfg: dict, value: Any) -> Any:
        assert self.run is not None
        tpl = cfg.get("template")
        out = render(tpl, self._template_ctx()) if tpl not in (None, "") else value
        key = str(cfg.get("key") or node.id)
        self.run.outputs[key] = out
        self._emit("node.output", node.id, {"key": key, "output": preview(out)})
        return out
