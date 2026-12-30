"""Runs: starting flows in the background, their records and event streams.

:class:`Runs` implements ``RunService``. Each run is

* a ``Run`` document in the store (collection ``runs``), rewritten whenever
  something a person would look at changes (a step starts or ends, an
  approval, the end of the run) and at most about once a second otherwise;
* an append-only event log ``run_events/<run id>.jsonl`` (one ``RunEvent``
  per line, ``seq`` from 1), so the history of a run survives a restart and
  can be replayed from any point;
* while it runs, an asyncio task driving a fresh
  :class:`~polis.studio.executor.FlowExecutor` made by
  ``executor_factory(event_sink)``.

``subscribe(run_id, since)`` replays the events after ``since`` and then
follows the live ones; it ends after ``run.finished``. Several subscribers
may follow one run.

When the process restarts, runs that were queued, running or waiting are
marked ``failed`` with the error "The server restarted during this run."
(their log gets a closing ``run.finished``), because the tasks that drove
them are gone.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Optional

from .flows import Flows, InvalidFlow, InvalidInputs, check_inputs
from .state import DocStore
from .types import NodeState, Run, RunEvent

log = logging.getLogger("polis.studio.runs")

__all__ = ["Runs", "RESTART_ERROR"]

RUNS = "runs"
EVENTS = "run_events"
RESTART_ERROR = "The server restarted during this run."
ACTIVE = ("queued", "running", "waiting")
_SAVE_ON = {"run.started", "node.started", "node.finished", "node.failed", "node.skipped",
            "approval.requested", "approval.resolved", "run.finished"}


@dataclass
class _Live:
    """A run this process is driving."""
    run: Run
    executor: Any = None
    task: Optional[asyncio.Task] = None
    events: list = field(default_factory=list)       # every RunEvent of the run, in order
    seq: int = 0
    finished: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    last_save: float = 0.0


class Runs:
    """``RunService`` over a :class:`DocStore`.

    ``executor_factory(event_sink)`` returns a new ``FlowExecutor`` whose
    events go to ``event_sink(type, node_id, data)``."""

    def __init__(self, store: DocStore, flows: Flows, executor_factory: Callable[[Callable], Any],
                 save_interval: float = 1.0):
        self.store = store
        self.flows = flows
        self.executor_factory = executor_factory
        self.save_interval = save_interval
        self._live: dict[str, _Live] = {}
        self.recovered = self._recover()

    # -- restart recovery --------------------------------------------------------------
    def _recover(self) -> list[str]:
        """Mark runs left active by a previous process as failed."""
        done = []
        for d in self.store.list(RUNS):
            if d.get("status") not in ACTIVE:
                continue
            run = Run.from_dict(d)
            now = time.time()
            run.status, run.error, run.finished_at = "failed", RESTART_ERROR, now
            for nid, st in run.nodes.items():
                if st.get("status") in ("running", "waiting"):
                    st.update(status="failed", error=RESTART_ERROR, finished_at=now)
                elif st.get("status") == "pending":
                    st["status"] = "skipped"
            for a in run.approvals:
                if a.get("status") == "pending":
                    a["status"] = "expired"
            last = 0
            for ev in self.store.iter_lines(EVENTS, run.id):
                last = max(last, int(ev.get("seq") or 0))
            self.store.append(EVENTS, run.id, RunEvent(last + 1, run.id, now, "run.finished", None,
                                                       {"status": "failed", "error": RESTART_ERROR}).to_dict())
            self.store.put(RUNS, run.id, run.to_dict())
            done.append(run.id)
        if done:
            log.warning("marked %d interrupted run(s) as failed", len(done))
        return done

    # -- events ------------------------------------------------------------------------------
    def _sink(self, live: _Live) -> Callable[[str, Optional[str], dict], RunEvent]:
        def sink(type: str, node_id: Optional[str], data: dict) -> RunEvent:
            if live.finished:  # nothing after run.finished
                return RunEvent(live.seq, live.run.id, time.time(), type, node_id, data)
            live.seq += 1
            ev = RunEvent(live.seq, live.run.id, time.time(), type, node_id, data)
            try:
                self.store.append(EVENTS, live.run.id, ev.to_dict())
            except Exception:
                log.exception("could not write event %s of run %s", ev.seq, live.run.id)
            live.events.append(ev)
            if type == "run.finished":
                live.finished = True
            if type in _SAVE_ON or time.monotonic() - live.last_save >= self.save_interval:
                self._save(live)
            # wake every subscriber: set the current event, hand out a fresh one
            old, live.changed = live.changed, asyncio.Event()
            old.set()
            return ev
        return sink

    def _save(self, live: _Live) -> None:
        live.last_save = time.monotonic()
        try:
            self.store.put(RUNS, live.run.id, live.run.to_dict())
        except Exception:
            log.exception("could not save run %s", live.run.id)

    # -- RunService ------------------------------------------------------------------------------
    async def start(self, flow_id: str, inputs: dict) -> Run:
        """Queue a run of the flow and start it in the background.

        ``KeyError`` for an unknown flow; :class:`InvalidFlow` (a ValueError
        carrying ``issues``) when the flow is not valid; :class:`InvalidInputs`
        (a ValueError carrying ``issues``) when the inputs do not fit."""
        flow = self.flows.get(flow_id)
        v = self.flows.validate(flow)
        if not v.ok:
            raise InvalidFlow(v)
        _, issues = check_inputs(flow, inputs)
        if issues:
            raise InvalidInputs(issues)
        run = Run(id=f"run_{uuid.uuid4().hex[:12]}", flow_id=flow.id, flow_version=flow.version,
                  status="queued", inputs=dict(inputs or {}), created_at=time.time(),
                  nodes={n["id"]: NodeState().to_dict() for n in flow.nodes})
        live = _Live(run)
        self._live[run.id] = live
        self._save(live)
        live.executor = self.executor_factory(self._sink(live))
        live.task = asyncio.create_task(self._drive(live, flow), name=f"flow-run:{run.id}")
        return Run.from_dict(run.to_dict())

    async def _drive(self, live: _Live, flow: Any) -> None:
        run = live.run
        try:
            await live.executor.execute(flow, run)
        except asyncio.CancelledError:
            if not live.finished:
                run.status, run.error, run.finished_at = "cancelled", "Cancelled.", time.time()
                self._sink(live)("run.finished", None, {"status": "cancelled", "error": run.error})
            raise
        except Exception as e:  # the executor should not raise; be safe anyway
            log.exception("run %s crashed", run.id)
            run.status, run.error, run.finished_at = "failed", f"{type(e).__name__}: {e}", time.time()
        finally:
            if not live.finished:
                if run.status in ACTIVE:
                    run.status, run.error = "failed", run.error or "The run ended unexpectedly."
                    run.finished_at = run.finished_at or time.time()
                self._sink(live)("run.finished", None, {"status": run.status, "error": run.error})
            self._save(live)
            self._live.pop(run.id, None)

    def get(self, run_id: str) -> Run:
        """The run (live state while it runs); ``KeyError`` when unknown."""
        live = self._live.get(run_id)
        if live is not None:
            return Run.from_dict(live.run.to_dict())
        try:
            return Run.from_dict(self.store.get(RUNS, run_id))
        except (KeyError, ValueError):
            raise KeyError(f"run {run_id!r} not found") from None

    def list(self, flow_id: Optional[str] = None, limit: int = 50) -> list[Run]:
        """Runs newest first, optionally of one flow."""
        runs = {d["id"]: Run.from_dict(d) for d in self.store.list(RUNS) if d.get("id")}
        for rid, live in self._live.items():
            runs[rid] = Run.from_dict(live.run.to_dict())
        out = [r for r in runs.values() if flow_id is None or r.flow_id == flow_id]
        out.sort(key=lambda r: r.created_at, reverse=True)
        return out[:max(0, int(limit))] if limit is not None else out

    async def cancel(self, run_id: str) -> Run:
        """Cancel a run; a finished run is returned unchanged."""
        live = self._live.get(run_id)
        if live is None:
            return self.get(run_id)
        if live.executor is not None:
            live.executor.cancel()
        if live.task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
            except asyncio.TimeoutError:
                live.task.cancel()
            except Exception:
                pass
        return self.get(run_id)

    def events(self, run_id: str, since: int = 0) -> list[RunEvent]:
        """Events with ``seq > since``, in order."""
        live = self._live.get(run_id)
        if live is not None:
            return [e for e in live.events if e.seq > since]
        self.get(run_id)  # KeyError when unknown
        return [RunEvent.from_dict(d) for d in self.store.iter_lines(EVENTS, run_id) if int(d.get("seq", 0)) > since]

    def subscribe(self, run_id: str, since: int = 0) -> AsyncIterator[RunEvent]:
        """Replay events after ``since``, then follow the run live; ends after
        ``run.finished``. ``KeyError`` (at once) for an unknown run."""
        self.get(run_id)
        return self._follow(run_id, since)

    async def _follow(self, run_id: str, since: int) -> AsyncIterator[RunEvent]:
        last = since
        while True:
            live = self._live.get(run_id)
            if live is None:  # finished (or from an earlier process): replay the log and stop
                for ev in self.events(run_id, last):
                    yield ev
                    if ev.type == "run.finished":
                        return
                return
            waiter = live.changed  # take it before reading, so no wake-up is lost
            for ev in [e for e in live.events if e.seq > last]:
                last = ev.seq
                yield ev
                if ev.type == "run.finished":
                    return
            if live.finished:
                # events added after the snapshot above (the last steps and
                # run.finished) are still owed to this reader: read once more
                for ev in [e for e in live.events if e.seq > last]:
                    last = ev.seq
                    yield ev
                    if ev.type == "run.finished":
                        return
                return
            await waiter.wait()

    async def resolve_approval(self, run_id: str, approval_id: str, decision: str, by: str,
                               note: str = "") -> Run:
        """Approve or reject a pending approval. ``KeyError`` for an unknown
        run or approval; ``ValueError`` for a bad decision, a decided
        approval or a run that is no longer running."""
        live = self._live.get(run_id)
        if live is None:
            run = self.get(run_id)
            if not any(a.get("id") == approval_id for a in run.approvals):
                raise KeyError(f"approval {approval_id!r} not found")
            raise ValueError("this run is no longer running, so its approvals can't change")
        live.executor.resolve_approval(approval_id, decision, by, note)
        self._save(live)
        await asyncio.sleep(0)  # let the waiting step resume
        return self.get(run_id)

    # -- helpers ------------------------------------------------------------------------------------
    async def wait(self, run_id: str, timeout: Optional[float] = None) -> Run:
        """Wait until a run ends (or the timeout passes) and return it."""
        live = self._live.get(run_id)
        if live is not None and live.task is not None:
            await asyncio.wait_for(asyncio.shield(live.task), timeout)
        return self.get(run_id)

    async def wait_for_status(self, run_id: str, status: str, timeout: float = 10.0) -> Run:
        """Wait until a run has ``status`` (e.g. ``waiting``)."""
        deadline = time.monotonic() + timeout
        while True:
            run = self.get(run_id)
            if run.status == status:
                return run
            if run.status not in ACTIVE or time.monotonic() > deadline:
                raise TimeoutError(f"run {run_id} is {run.status}, not {status}")
            await asyncio.sleep(0.01)

    async def close(self) -> None:
        """Cancel every live run (server shutdown)."""
        for run_id in list(self._live):
            await self.cancel(run_id)
