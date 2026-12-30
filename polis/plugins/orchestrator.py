"""The orchestrator plugin: a Polis agent team for one goal.

Service ``orchestrator`` (protocol ``polis.kernel.services.Orchestrator``) and
two model tools, ``orchestrate`` (permission ``spawn``) and ``post_tasks``
(permission ``board``).

One run works like this::

    goal -> planner agent --post_tasks--> board (tasks with deps)
         -> N worker identities, each looping:
              claim (lease) -> fresh worker agent under keep_alive -> submit
         -> verifier gate (user checks, an LLM verifier, or a default check)
              pass: done, CV +1          fail: reopened, CV -1, retried
         -> report (states, attempts, outputs, CVs, cost, time)

Nothing important lives only in this process. Tasks, leases, results and
verdicts are in the board, the journals and the CV log (``polis`` service),
so a run can be resumed by calling ``run`` again with the same ``run_id`` and
``tasks``: posting is idempotent, finished tasks stay finished, and failure
counts are read back from the task journals.

Design notes:

* **Deps.** Tasks are posted with ``deps=`` (board-side gating). If the
  ``polis`` service has no ``deps`` keyword, the run gates locally instead and
  posts a task only once its dependencies are done. A task whose dependency
  failed is ``blocked``.
* **Max attempts.** A task that failed verification ``max_attempts`` times
  (counted from its journal's verdicts) is failed, and every task that depends
  on it is ``blocked``. Both are *parked* on the board: ``polis.fail`` /
  ``board.fail`` where the core has a ``failed`` state, otherwise the task
  stays ``open`` (recoverable, per the spec) but is reserved for the pseudo
  agent ``orchestrator:quarantine`` so that no worker claims it again. Tasks
  the core itself gives up (state ``failed``) are reported as failed too.
* **Verifier.** ``Verifier`` checks are synchronous ``(payload, result)``
  callables. Asynchronous judges (the LLM verifier, async user checks) are
  computed before the verifier round, by the worker right before it submits
  and by the verifier loop for anything submitted from elsewhere; verdicts are
  cached by ``(task_id, sha256(result))``. One lock serialises verifier rounds
  across concurrent runs, and the checks passed to ``polis.verify`` dispatch
  each task to the run that posted it (``payload["run_id"]``).
* **Routing.** Each round, open runnable tasks are reserved for idle workers
  with the best CV score for their type (``polis.cv.best`` + ``board.assign``).
* **Fencing.** A worker whose ``keep_alive`` reports the lease lost cancels
  its agent and drops the result; it never submits under a dead lease.

Events: ``emit("orchestrator/progress", dict)`` with ``event`` one of
``run_started, planned, posted, claimed, submitted, rejected, lost, done,
failed, blocked, worker_error, run_finished``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from polis.kernel import Context
from polis.kernel import Plugin as KernelPlugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import AgentResult, AgentSpec, ToolResult, Usage

log = logging.getLogger("polis.orchestrator")

QUARANTINE = "orchestrator:quarantine"
TERMINAL = ("done", "failed", "blocked")
PROGRESS = "orchestrator/progress"

Verdict = tuple  # (passed: bool, reason: str)


@dataclass
class Config:
    workers: int = 8                 # default team size
    max_workers: int = 1024          # hard cap per run
    max_attempts: int = 3            # failed verdicts before a task is failed
    max_tasks: int = 10_000          # per run
    timeout: float = 3600.0          # seconds per run
    poll: float = 0.1                # idle worker poll (they are also woken by events)
    verify_interval: float = 0.05    # verifier loop cadence when nothing is submitted
    route: bool = True               # CV routing of open tasks to idle workers
    route_ttl: float = 2.0           # how long a routing reservation holds
    quarantine_ttl: float = 10 * 365 * 86400.0
    respawn: bool = True             # replace workers that die (retired, over budget)
    verifier_concurrency: int = 16   # concurrent LLM verifier agents per run
    preview_chars: int = 300         # task output preview in the report
    dep_result_chars: int = 4000     # per dependency result in a worker prompt
    final_chars: int = 4000          # per sink task in the orchestrate tool summary
    drain_seconds: float = 2.0       # grace for workers to stop after a run ends
    resume_tasks: bool = True        # a worker taking over a task continues the dead holder's transcript


# ---------------------------------------------------------------- helpers ---

def result_hash(result: Any) -> str:
    """Canonical SHA-256 of a result (same as the board's)."""
    try:
        from polis.board import result_hash as _rh
        return _rh(result)
    except Exception:  # pragma: no cover - board always importable in-repo
        import hashlib
        return hashlib.sha256(json.dumps(result, sort_keys=True, default=str).encode()).hexdigest()


def default_check(payload: Any, result: Any) -> Verdict:
    """Pass any result whose status is ``completed`` and whose output is non-empty."""
    if isinstance(result, dict):
        status = result.get("status", "completed")
        out = result.get("output")
        if status != "completed":
            return False, f"agent status {status}" + (f": {result.get('error')}" if result.get("error") else "")
        if out is None or (isinstance(out, str) and not out.strip()):
            return False, "empty output"
        return True, "completed with output"
    return (bool(result), "non-empty result" if result else "empty result")


def _json_candidates(text: str, limit: int = 200) -> Iterable[Any]:
    """Every JSON value found in ``text``: fenced blocks first, then raw scans."""
    if not isinstance(text, str):
        return
    for m in re.finditer(r"```(?:json|JSON)?\s*\n?(.*?)```", text, re.S):
        try:
            yield json.loads(m.group(1).strip())
        except Exception:
            pass
    dec = json.JSONDecoder()
    tries = 0
    for i, ch in enumerate(text):
        if ch in "{[":
            tries += 1
            if tries > limit:
                return
            try:
                v, _ = dec.raw_decode(text, i)
                yield v
            except Exception:
                continue


_TRUE = {"pass", "passed", "true", "yes", "ok", "approved", "accept", "accepted", "valid", "correct"}
_FALSE = {"fail", "failed", "false", "no", "rejected", "reject", "invalid", "incorrect"}


def parse_verdict(text: str) -> Verdict:
    """Read ``{"passed": bool, "reason": str}`` from a verifier's reply.

    Robust to code fences, prose around the JSON and a few key spellings.
    Anything that cannot be read is a failure."""
    for cand in _json_candidates(text):
        if not isinstance(cand, dict):
            continue
        for key in ("passed", "pass", "ok", "approved", "valid", "verdict", "result"):
            if key not in cand:
                continue
            v = cand[key]
            reason = str(cand.get("reason") or cand.get("explanation") or cand.get("why") or "")
            if isinstance(v, bool):
                return v, reason
            if isinstance(v, str) and v.strip().lower() in _TRUE:
                return True, reason
            if isinstance(v, str) and v.strip().lower() in _FALSE:
                return False, reason
    snippet = (text or "").strip().replace("\n", " ")[:120]
    return False, f"unparsable verdict: {snippet!r}"


def extract_tasks(text: str) -> list[dict]:
    """Fallback for planners that reply with a JSON task list instead of calling the tool."""
    for cand in _json_candidates(text):
        if isinstance(cand, dict) and isinstance(cand.get("tasks"), list):
            cand = cand["tasks"]
        if isinstance(cand, list) and cand and all(isinstance(t, (dict, str)) for t in cand):
            if all(isinstance(t, str) or ("title" in t or "instructions" in t) for t in cand):
                return list(cand)
    return []


def normalize_tasks(tasks: list, existing: Iterable[str] = ()) -> list[dict]:
    """Validate a task batch and return it in dependency (topological) order.

    Each item: ``{id, title, instructions, type?, deps?, payload?}`` or a
    plain string. ``existing`` are local ids already in the run (valid deps).
    Raises ``ValueError`` for duplicate ids, unknown deps or cycles."""
    if not isinstance(tasks, list):
        raise ValueError("tasks must be a list")
    existing = set(existing)
    batch: dict[str, dict] = {}
    for i, t in enumerate(tasks):
        if isinstance(t, str):
            t = {"title": t[:80], "instructions": t}
        if not isinstance(t, dict):
            raise ValueError(f"task {i} is not an object")
        tid = str(t.get("id") or f"t{len(existing) + len(batch) + 1}").strip()
        if not tid:
            raise ValueError(f"task {i} has an empty id")
        if tid in batch:
            raise ValueError(f"duplicate task id {tid!r}")
        title = str(t.get("title") or t.get("name") or tid)
        instructions = str(t.get("instructions") or t.get("description") or t.get("prompt") or title)
        deps = t.get("deps") or t.get("depends_on") or []
        if isinstance(deps, str):
            deps = [deps]
        deps = [str(d) for d in deps]
        extra = t.get("payload") if isinstance(t.get("payload"), dict) else {}
        batch[tid] = {"id": tid, "title": title, "instructions": instructions,
                      "type": t.get("type"), "deps": list(dict.fromkeys(deps)), "payload": dict(extra),
                      "probation_ok": bool(t.get("probation_ok", True))}
    for tid, t in batch.items():
        for d in t["deps"]:
            if d not in batch and d not in existing:
                raise ValueError(f"task {tid!r} depends on unknown task {d!r}")
    order: list[dict] = []
    state: dict[str, int] = {}  # 1 visiting, 2 done

    def visit(tid: str, path: list[str]) -> None:
        if state.get(tid) == 2:
            return
        if state.get(tid) == 1:
            raise ValueError("dependency cycle: " + " -> ".join(path + [tid]))
        state[tid] = 1
        for d in batch[tid]["deps"]:
            if d in batch:
                visit(d, path + [tid])
        state[tid] = 2
        order.append(batch[tid])

    for tid in batch:
        visit(tid, [])
    return order


def _preview(v: Any, n: int) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str, ensure_ascii=False)
    s = s or ""
    return s if len(s) <= n else s[: n - 1] + "…"


def _reason_of(e: BaseException) -> str:
    return str(getattr(e, "reason", "") or type(e).__name__)


_FATAL_CLAIM = {"over_budget", "identity", "stale_epoch"}


# ------------------------------------------------------------------ worker --

class _Worker:
    def __init__(self, index: int):
        self.index = index
        self.identity: Any = None
        self.agent_id: Optional[str] = None
        self.idle = True
        self.alive = True
        self.tasks = 0
        self.submitted = 0
        self.error: Optional[str] = None
        self.task: Optional[asyncio.Task] = None


# --------------------------------------------------------------------- run --

class Run:
    """One orchestrated goal. Created by ``OrchestratorService.run``."""

    def __init__(self, svc: "OrchestratorService", goal: str, *, run_id: str, workers: int,
                 planner: Any, worker: Any, verifier: Any, checks: Optional[dict],
                 parent: Any, task_type: str, max_attempts: int, timeout: float,
                 max_rounds: Optional[int]):
        self.svc = svc
        self.cfg = svc.cfg
        self.goal = goal
        self.run_id = run_id
        self.external: set[str] = set()  # deps on tasks posted by earlier runs
        self.n_workers = workers
        self.planner_name = planner
        self.worker_name = worker
        self.verifier_name = verifier
        self.checks = dict(checks or {})
        self.parent = parent
        self.task_type = task_type
        self.max_attempts = max(1, int(max_attempts))
        self.timeout = timeout
        self.max_rounds = max_rounds

        self.tasks: dict[str, dict] = {}      # full task id -> normalized spec (+ "local", "full_deps")
        self.order: list[str] = []
        self.local: dict[str, str] = {}       # local id -> full id
        self.types: set[str] = set()
        self.pending: set[str] = set()        # not yet posted (local dep gating)
        self.lazy = False
        self.terminal: dict[str, str] = {}
        self.reasons: dict[str, str] = {}
        self.failures: dict[str, int] = {}
        self.fail_hints: dict[str, set] = {}
        self.parked: set[str] = set()
        self.rows: dict[str, dict] = {}
        self._sig: dict[str, tuple] = {}
        self.verdicts: dict[tuple, Verdict] = {}
        self.done_order: list[str] = []
        self.workers: list[_Worker] = []
        self.respawns = 0
        self._worker_budget: Any = None
        self.cost = 0.0
        self.stale_rejected = 0
        self.lost = 0
        self.dropped = 0
        self.routed = 0
        self.rounds = 0
        self.status = "running"
        self.error: Optional[str] = None
        self.planner_agent: Any = None
        self.planner_status: Optional[str] = None
        self.started = time.monotonic()
        self.finished = asyncio.Event()
        self._wake = asyncio.Event()
        self._submitted = asyncio.Event()
        self._vsem = asyncio.Semaphore(max(1, self.cfg.verifier_concurrency))

    # -- services ------------------------------------------------------------
    @property
    def polis(self) -> Any:
        return self.svc.ctx.require("polis")

    @property
    def agents(self) -> Any:
        return self.svc.ctx.require("agents")

    def emit(self, event: str, **data: Any) -> None:
        self.svc.ctx.emit(PROGRESS, {"run_id": self.run_id, "event": event, **data})

    def signal(self) -> None:
        """Wake every idle worker."""
        old, self._wake = self._wake, asyncio.Event()
        old.set()

    async def _sleep(self, seconds: float) -> None:
        ev = self._wake
        try:
            await asyncio.wait_for(ev.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    # -- tasks ---------------------------------------------------------------
    def full_id(self, local_id: str) -> str:
        if local_id.startswith(self.run_id + ":"):
            return local_id
        return f"{self.run_id}:{local_id}"

    async def add_tasks(self, tasks: list) -> list[str]:
        """Validate and post a batch of tasks. Returns the posted local ids.
        Ids already in the run are skipped (idempotent re-posting)."""
        fresh = []
        for t in tasks:
            tid = t.get("id") if isinstance(t, dict) else None
            if tid is not None and self.full_id(str(tid)) in self.tasks:
                continue
            fresh.append(t)
        # A dependency may name a task that already exists on the board from an
        # earlier run (e.g. last month's reconciliation of the same supplier).
        # Such ids are kept as they are instead of being prefixed with this run.
        batch_ids = {str(t.get("id")) for t in fresh if isinstance(t, dict) and t.get("id")}
        board = getattr(self.polis, "board", None)
        for t in fresh:
            if not isinstance(t, dict):
                continue
            deps = t.get("deps") or t.get("depends_on") or []
            for d in ([deps] if isinstance(deps, str) else deps):
                d = str(d)
                if d in batch_ids or d in self.local or d in self.external:
                    continue
                if board is not None and await asyncio.to_thread(board.task, d) is not None:
                    self.external.add(d)
        batch = normalize_tasks(fresh, existing=set(self.local.keys()) | self.external)
        if len(self.tasks) + len(batch) > self.cfg.max_tasks:
            raise ValueError(f"a run may hold at most {self.cfg.max_tasks} tasks")
        posted = []
        for t in batch:
            full = self.full_id(t["id"])
            t["local"] = t["id"]
            t["task_id"] = full
            t["full_deps"] = [d if d in self.external else self.full_id(d) for d in t["deps"]]
            t["type"] = t["type"] or self.task_type
            self.tasks[full] = t
            self.local[t["id"]] = full
            self.order.append(full)
            self.types.add(t["type"])
            if self.lazy and t["full_deps"]:
                self.pending.add(full)
            else:
                await self._post(full)
            posted.append(t["id"])
        if posted:
            self.emit("posted", tasks=posted)
            self.signal()
        return posted

    def _payload(self, t: dict) -> dict:
        p = dict(t.get("payload") or {})
        p.update(title=t["title"], instructions=t["instructions"], goal=self.goal, run_id=self.run_id,
                 task_id=t["task_id"], id=t["local"], deps=list(t["full_deps"]))
        return p

    async def _post(self, full: str) -> None:
        t = self.tasks[full]
        payload = self._payload(t)
        deps = t["full_deps"] or None
        if not self.lazy:
            try:
                await self.polis.post(t["type"], payload, task_id=full, deps=deps, probation_ok=t["probation_ok"])
                return
            except TypeError as e:
                err = e
            if "probation_ok" in str(err):
                try:
                    await self.polis.post(t["type"], payload, task_id=full, deps=deps)
                    return
                except TypeError as e:
                    err = e
            if "deps" not in str(err):
                raise err
            log.warning("polis.post has no deps keyword; gating dependencies in the orchestrator")
            self.lazy = True
        if t["full_deps"] and not self.deps_done(full):
            self.pending.add(full)
            return
        self.pending.discard(full)
        await self.polis.post(t["type"], payload, task_id=full)

    def deps_done(self, full: str) -> bool:
        t = self.tasks.get(full)
        return t is None or all(self.terminal.get(d) == "done" or self.rows.get(d, {}).get("state") == "done"
                                or (d in self.external and self._board_state(d) == "done")
                                for d in t["full_deps"])

    def _board_state(self, task_id: str) -> Optional[str]:
        """State of a task posted by another run (read from the board)."""
        try:
            row = self.polis.board.task(task_id)
        except Exception:
            return None
        return (row or {}).get("state")

    def exhausted(self, full: str) -> bool:
        return max(self.failures.get(full, 0), len(self.fail_hints.get(full, ()))) >= self.max_attempts

    # -- planning ------------------------------------------------------------
    async def plan(self) -> None:
        spec = self.svc.spec(self.planner_name, "planner")
        if spec.tools is not None and "post_tasks" not in spec.tools:
            spec = dataclasses.replace(spec, tools=list(spec.tools) + ["post_tasks"])
        prompt = (
            f"Goal: {self.goal}\n\n"
            "Break this goal into tasks for a team of worker agents that run in parallel. "
            "Call the `post_tasks` tool with the full list. Each task needs an `id` (short and unique), "
            "a `title`, `instructions` (complete and self-contained: a worker sees only these, the goal "
            "and the results of the tasks it depends on) and `deps` (ids of the tasks whose results it "
            "needs). Prefer many small independent tasks over a long chain, and finish with one task "
            "that combines the results if the goal needs a single answer. Then reply with a one-line summary."
        )
        result: Optional[AgentResult] = None
        try:
            agent = self.agents.create(spec, parent=self.parent)
            agent.meta["orchestrator.run"] = self
            agent.meta["orchestrator.role"] = "planner"
            self.planner_agent = agent
            result = await agent.run(prompt)
            self.planner_status = result.status
            self.cost += _cost(result)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # the planner failing must not lose the goal
            log.exception("planner failed")
            self.planner_status = f"error: {type(e).__name__}: {e}"
        if not self.tasks and result is not None:
            parsed = extract_tasks(result.output)
            if parsed:
                try:
                    await self.add_tasks(parsed)
                except ValueError as e:
                    self.planner_status = f"bad task list: {e}"
        if not self.tasks:
            await self.add_tasks([{"id": "t1", "title": self.goal[:80], "instructions": self.goal}])
        self.emit("planned", tasks=[self.tasks[t]["local"] for t in self.order], planner=self.planner_status)

    # -- workers ---------------------------------------------------------------
    def _worker_parent(self) -> Any:
        return self.planner_agent if self.planner_agent is not None else self.parent

    def _shell_spec(self) -> AgentSpec:
        """The worker spec for identity shells. Unless the spec names a budget,
        each worker gets an equal share of its parent identity's available
        budget (the core's default would halve what is left for every worker)."""
        spec = self.svc.spec(self.worker_name, "worker")
        if spec.budget is not None or self._worker_budget is False:
            return spec
        if self._worker_budget is None:
            self._worker_budget = False
            parent = self._worker_parent()
            pid = getattr(getattr(parent, "identity", None), "agent_id", None)
            reg = getattr(self.polis, "registry", None)
            try:
                row = reg.get(pid) if pid and reg is not None else None
                if row is not None:
                    avail = float(row["budget"]) - float(row["spent"]) - float(row["reserved"])
                    if avail > 0:
                        self._worker_budget = avail * 0.9 / (2 * max(1, self.n_workers))
            except Exception:
                log.debug("no parent budget to share", exc_info=True)
        if self._worker_budget:
            return dataclasses.replace(spec, budget=self._worker_budget)
        return spec

    async def _ensure_identity(self, w: _Worker) -> None:
        spec = self._shell_spec()
        shell = self.agents.create(spec, parent=self._worker_parent())
        shell.meta["orchestrator.run"] = self
        shell.meta["orchestrator.role"] = "worker-shell"
        ident = getattr(shell, "identity", None)
        if ident is None:
            ident = await self.polis.identity_for(shell)
            try:
                shell.identity = ident
            except Exception:
                pass
        w.identity = ident
        w.agent_id = getattr(ident, "agent_id", None) or getattr(shell, "id", f"worker-{w.index}")

    def start_worker(self) -> _Worker:
        w = _Worker(len(self.workers))
        self.workers.append(w)
        w.task = asyncio.ensure_future(self._worker_loop(w))
        self.svc._tasks.add(w.task)
        w.task.add_done_callback(self.svc._tasks.discard)
        return w

    async def _worker_loop(self, w: _Worker) -> None:
        try:
            await self._ensure_identity(w)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            w.alive, w.error = False, f"identity: {type(e).__name__}: {e}"
            self.emit("worker_error", worker=w.index, error=w.error)
            self._on_worker_death(w)
            return
        failures_in_row = 0
        while not self.finished.is_set():
            types = sorted(self.types)
            if not types:
                await self._sleep(self.cfg.poll)
                continue
            try:
                lease = await self.polis.claim(w.identity, types)
                failures_in_row = 0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if _reason_of(e) in _FATAL_CLAIM or "retired" in str(e):
                    w.alive, w.error = False, f"claim: {e}"
                    self.emit("worker_error", worker=w.agent_id, error=w.error)
                    self._on_worker_death(w)
                    return
                failures_in_row += 1
                log.warning("claim failed for %s: %s", w.agent_id, e)
                await asyncio.sleep(min(1.0, self.cfg.poll * failures_in_row))
                continue
            if lease is None:
                if self.finished.is_set():
                    break
                await self._sleep(self.cfg.poll)
                continue
            w.idle = False
            try:
                await self._work(w, lease)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # never let one task kill the worker
                log.exception("worker %s failed on %s", w.agent_id, getattr(lease, "task_id", "?"))
                self.emit("worker_error", worker=w.agent_id, task=getattr(lease, "task_id", None),
                          error=f"{type(e).__name__}: {e}")
            finally:
                w.idle = True
        w.alive = False

    def _on_worker_death(self, w: _Worker) -> None:
        if (self.cfg.respawn and not self.finished.is_set() and w.identity is not None
                and self.respawns < self.n_workers):
            self.respawns += 1
            self.start_worker()

    async def _work(self, w: _Worker, lease: Any) -> None:
        tid = lease.task_id
        payload = getattr(lease, "payload", None)
        if payload is None:
            row = self.polis.board.task(tid) or {}
            payload = row.get("payload")
        run = self.svc.run_for(payload) or self
        if run.terminal.get(tid) or (tid in run.tasks and run.exhausted(tid)):
            run.dropped += 1  # failed or blocked task claimed in a race: leave it to lapse
            return
        w.tasks += 1
        run.emit("claimed", task=tid, worker=w.agent_id, fence=getattr(lease, "fence", None))
        async with self.polis.keep_alive(w.identity, lease) as ka:
            if tid in run.tasks and not await run._wait_deps(tid, ka):
                return
            cur = getattr(ka, "lease", None) or lease
            spec = run.svc.spec(run.worker_name, "worker")
            prompt = run.worker_prompt(tid, payload)
            made: list = []
            watchers: list = []

            def setup(agent: Any) -> None:
                agent.meta["polis.lease"] = cur
                agent.meta["orchestrator.run"] = run
                agent.meta["orchestrator.task"] = tid
                agent.meta["orchestrator.role"] = "worker"
                made.append(agent)
                watchers.append(asyncio.ensure_future(_watch_lost(ka, agent)))

            run_task = getattr(self.polis, "run_task", None)
            octx = getattr(self.svc, "ctx", None)
            sessions = octx.get("sessions") if octx is not None else None
            try:
                if callable(run_task) and sessions is not None and self.cfg.resume_tasks:
                    # the run's session goes into the task journal; a worker that
                    # takes over from a dead one continues its transcript
                    result = await run_task(run.agents, sessions, w.identity, cur, spec, prompt,
                                            parent=run._worker_parent(), setup=setup)
                else:
                    agent = run.agents.create(spec, parent=run._worker_parent(), identity=w.identity)
                    setup(agent)
                    result = await agent.run(prompt)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                agent = made[-1] if made else None
                result = AgentResult("", "error", getattr(getattr(agent, "session", None), "id", ""),
                                     error=f"{type(e).__name__}: {e}")
            finally:
                for wt in watchers:
                    wt.cancel()
            cost = _cost(result)
            run.cost += cost
            if getattr(ka, "lost", False):
                run.lost += 1
                run.emit("lost", task=tid, worker=w.agent_id)
                return
            cur = getattr(ka, "lease", None) or cur
            out = {"output": result.output, "status": result.status, "session": result.session_id,
                   "fence": getattr(cur, "fence", None), "worker": w.agent_id}
            if result.error:
                out["error"] = result.error
            ttype = getattr(lease, "task_type", None) or (run.tasks.get(tid) or {}).get("type") or run.task_type
            if run.async_judge(ttype):
                await run.judge(tid, ttype, payload, out)
            if getattr(ka, "lost", False):
                run.lost += 1
                run.emit("lost", task=tid, worker=w.agent_id)
                return
            try:
                r = await self.polis.submit(w.identity, cur, out, cost=cost)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                run.stale_rejected += 1
                run.emit("rejected", task=tid, worker=w.agent_id, reason=_reason_of(e))
                return
            w.submitted += 1
            run.emit("submitted", task=tid, worker=w.agent_id, outcome=r)
            run._submitted.set()

    async def _wait_deps(self, tid: str, ka: Any) -> bool:
        """Defence in depth: if the board handed out a task before its deps
        were done, hold the lease until they are (or the run ends)."""
        while not self.deps_done(tid):
            if self.finished.is_set() or getattr(ka, "lost", False) or self.terminal.get(tid):
                self.dropped += 1
                return False
            await self._sleep(self.cfg.poll)
        return True

    def worker_prompt(self, tid: str, payload: Any) -> str:
        if not isinstance(payload, dict):
            return f"{_preview(payload, 100_000)}\n\nReply with the final result."
        parts = []
        if payload.get("goal"):
            parts.append(f"You are one worker on a team. The team's goal: {payload['goal']}")
        parts.append(f"Your task ({payload.get('id', tid)}): {payload.get('title', '')}")
        parts.append(str(payload.get("instructions") or ""))
        deps = payload.get("deps") or []
        if deps:
            lines = ["Results of the tasks this one depends on:"]
            for d in deps:
                row = None
                try:
                    row = self.polis.board.task(d)
                except Exception:
                    pass
                res = (row or {}).get("result")
                out = res.get("output") if isinstance(res, dict) else res
                title = ((row or {}).get("payload") or {}).get("title", "") if isinstance((row or {}).get("payload"), dict) else ""
                lines.append(f"### {d.split(':', 1)[-1]}: {title}\n{_preview(out or '(no result)', self.cfg.dep_result_chars)}")
            parts.append("\n\n".join(lines))
        why = self.reasons.get(tid)
        if why and self.failures.get(tid):
            parts.append(f"An earlier attempt at this task was rejected by the verifier: {why}\nFix that.")
        parts.append("Reply with the final result.")
        return "\n\n".join(p for p in parts if p)

    # -- verification ----------------------------------------------------------
    def _check_for(self, ttype: str) -> Optional[Callable]:
        return self.checks.get(ttype)

    def async_judge(self, ttype: str) -> bool:
        c = self._check_for(ttype)
        if c is not None:
            return inspect.iscoroutinefunction(c)
        return self.verifier_name is not None

    async def judge(self, tid: str, ttype: str, payload: Any, result: Any) -> Verdict:
        """Compute and cache the verdict for one result."""
        key = (tid, result_hash(result))
        if key in self.verdicts:
            return self.verdicts[key]
        check = self._check_for(ttype)
        try:
            if check is not None:
                v = check(payload, result)
                if inspect.isawaitable(v):
                    v = await v
                v = _norm_verdict(v)
            elif self.verifier_name is not None:
                v = await self._llm_verdict(payload, result)
            else:
                v = default_check(payload, result)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            v = (False, f"check raised {type(e).__name__}: {e}")
        self.verdicts[key] = v
        return v

    def verdict_sync(self, payload: Any, result: Any) -> Verdict:
        """The check ``polis.verify`` calls (in its own thread, maybe)."""
        tid = payload.get("task_id") if isinstance(payload, dict) else None
        t = self.tasks.get(tid) if tid else None
        ttype = t["type"] if t else self.task_type
        key = (tid, result_hash(result))
        v = self.verdicts.get(key)
        if v is None:
            if self.async_judge(ttype):
                v = (False, "verdict was not ready")
            else:
                check = self._check_for(ttype)
                try:
                    v = _norm_verdict(check(payload, result)) if check is not None else default_check(payload, result)
                except Exception as e:
                    v = (False, f"check raised {type(e).__name__}: {e}")
                self.verdicts[key] = v
        if not v[0] and tid:
            self.fail_hints.setdefault(tid, set()).add(key[1])
        return v

    async def _llm_verdict(self, payload: Any, result: Any) -> Verdict:
        ok, why = default_check(payload, result)
        if not ok:
            return False, why
        p = payload if isinstance(payload, dict) else {"instructions": payload}
        out = result.get("output") if isinstance(result, dict) else result
        prompt = (
            "You are the verifier. Check whether the result below correctly and completely does the task.\n\n"
            f"Goal: {p.get('goal', '')}\nTask: {p.get('title', '')}\nInstructions:\n{p.get('instructions', '')}\n\n"
            f"Result:\n{_preview(out, 20_000)}\n\n"
            'Reply with only JSON: {"passed": true or false, "reason": "one sentence"}'
        )
        async with self._vsem:
            spec = self.svc.spec(self.verifier_name, "verifier")
            agent = self.agents.create(spec, parent=self._worker_parent())
            agent.meta["orchestrator.run"] = self
            agent.meta["orchestrator.role"] = "verifier"
            res = await agent.run(prompt)
        self.cost += _cost(res)
        if res.status != "completed":
            return False, f"verifier status {res.status}"
        return parse_verdict(res.output)

    async def _verifier_loop(self) -> None:
        while not self.finished.is_set():
            try:
                await self.round()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("verifier round failed")
            if self.finished.is_set():
                break
            self.rounds += 1
            if self.max_rounds is not None and self.rounds >= self.max_rounds:
                self.status = "max_rounds"
                self.finished.set()
                break
            if not any(w.alive for w in self.workers) and self.workers:
                self.status, self.error = "stalled", "no live workers"
                self.finished.set()
                break
            self._submitted.clear()
            try:
                await asyncio.wait_for(self._submitted.wait(), self.cfg.verify_interval)
            except asyncio.TimeoutError:
                pass
        self.signal()

    async def round(self) -> None:
        """One verifier round: post ready tasks, judge, verify, update, route."""
        self.rows = self._read_rows()
        for full in [t for t in self.order if t in self.pending]:
            if self.deps_done(full):
                await self._post(full)
        submitted = [(tid, r) for tid, r in self.rows.items() if r["state"] == "submitted"]
        jobs = [self.judge(tid, r["type"], r["payload"], r["result"]) for tid, r in submitted
                if self.async_judge(r["type"])]
        if jobs:
            await asyncio.gather(*jobs)
        if submitted:
            await self.svc.verify_round()
            self.rows = self._read_rows()
        changed = self._update()
        await self._park_all()
        self._check_done()
        self._route()
        if changed or submitted:
            self.signal()

    def _read_rows(self) -> dict[str, dict]:
        board = self.polis.board
        try:
            try:
                rows = board.tasks(prefix=self.run_id + ":")   # only this run's tasks
            except TypeError:                                   # a board without prefix filtering
                rows = board.tasks()
            return {r["task_id"]: r for r in rows if r["task_id"] in self.tasks}
        except Exception:
            out = {}
            for tid in self.order:
                r = board.task(tid)
                if r:
                    out[tid] = r
            return out

    def _update(self) -> bool:
        changed = False
        journal = self.svc.journal_reader()
        for tid in self.order:
            if tid in self.terminal:
                continue
            r = self.rows.get(tid)
            if r is None:
                continue
            sig = (r["state"], r.get("result_fence"), r.get("fence"))
            prev = self._sig.get(tid)
            if prev != sig:
                self._sig[tid] = sig
                changed = True
                self._count_verdicts(tid, r, prev, journal)
            if r["state"] == "done":
                self._finish(tid, "done", "passed")
            elif r["state"] == "failed":  # given up on the board (by the core, or a cascade)
                why = str(r.get("fail_reason") or self.reasons.get(tid) or "failed")
                self.parked.add(tid)
                self._finish(tid, "blocked" if why.startswith("dependency") else "failed", why)
            elif r["state"] in ("open", "claimed") and self.exhausted(tid):
                self._finish(tid, "failed", self.reasons.get(tid) or "failed verification")
        for tid in self.order:  # a task whose dependency failed can never run
            if tid not in self.terminal:
                bad = [d for d in self.tasks[tid]["full_deps"] if self.terminal.get(d) in ("failed", "blocked")]
                if bad:
                    self.pending.discard(tid)
                    self._finish(tid, "blocked", f"dependency {bad[0].split(':', 1)[-1]} did not finish")
        return changed

    def _check_done(self) -> None:
        """Finish the run once every task is terminal (call after parking:
        setting ``finished`` lets ``execute`` cancel this loop)."""
        if self.order and all(t in self.terminal for t in self.order):
            done = sum(1 for s in self.terminal.values() if s == "done")
            self.status = "completed" if done == len(self.order) else "partial"
            self.finished.set()

    async def _park_all(self) -> None:
        """Take failed and blocked tasks out of circulation on the board."""
        for tid, st in list(self.terminal.items()):
            if st == "done" or tid in self.parked:
                continue
            r = self.rows.get(tid)
            if r is None or r["state"] not in ("open", "claimed"):
                continue
            if await self._park(tid, r["state"], self.reasons.get(tid) or st):
                self.parked.add(tid)

    async def _park(self, tid: str, state: str, reason: str) -> bool:
        """Give the task up: ``polis.fail`` / ``board.fail`` where the core has
        a ``failed`` state, else reserve it for the quarantine pseudo agent
        (it stays ``open``, so it is recoverable, but no worker claims it)."""
        polis, board = self.polis, self.polis.board
        try:
            fail = getattr(polis, "fail", None)
            if callable(fail):
                out = fail(tid, reason)
                if inspect.isawaitable(out):
                    out = await out
                return tid in out if isinstance(out, (list, tuple, set)) else True
            if callable(getattr(board, "fail", None)):
                return tid in board.fail(tid, reason, from_states=(state,))
            if state == "open":
                return bool(board.assign(tid, QUARANTINE, self.cfg.quarantine_ttl))
            return False  # claimed in a race: try again once its lease lapses
        except TypeError:
            try:
                return bool(board.assign(tid, QUARANTINE, self.cfg.quarantine_ttl)) if state == "open" else False
            except Exception:
                return True
        except Exception:
            log.debug("could not park %s", tid, exc_info=True)
            return True  # nothing more this board can do

    def _finish(self, tid: str, state: str, reason: str) -> None:
        self.terminal[tid] = state
        if state != "done":
            self.reasons[tid] = reason
        else:
            self.done_order.append(tid)
        self.emit(state, task=self.tasks[tid]["local"], reason=reason)

    def _count_verdicts(self, tid: str, r: dict, prev: Optional[tuple], journal: Any) -> None:
        if journal is not None:
            try:
                verdicts = [e for e in journal.entries(tid) if e.get("kind") == "verdict"]
                fails = [e for e in verdicts if not (e.get("body") or {}).get("passed")]
                self.failures[tid] = len(fails)
                if fails:
                    self.reasons[tid] = str((fails[-1].get("body") or {}).get("reason") or "rejected")
                return
            except Exception:
                log.debug("journal unreadable for %s", tid, exc_info=True)
        # no journal: infer from board transitions (a passed task never reopens)
        if prev and prev[0] == "submitted" and not (r["state"] == "submitted" and r.get("result_fence") == prev[1]):
            if not (r["state"] == "done" and r.get("result_fence") == prev[1]):
                self.failures[tid] = self.failures.get(tid, 0) + 1
                why = [v for (t, _), v in self.verdicts.items() if t == tid and not v[0]]
                self.reasons[tid] = why[-1][1] if why else "rejected"

    def _route(self) -> None:
        if not self.cfg.route:
            return
        polis = self.polis
        cv, board = getattr(polis, "cv", None), getattr(polis, "board", None)
        if cv is None or not hasattr(cv, "best") or not hasattr(board, "assign"):
            return
        idle = [w.agent_id for w in self.workers if w.alive and w.idle and w.agent_id]
        if not idle:
            return
        store = getattr(polis, "store", None)
        now = store.now() if store is not None and hasattr(store, "now") else time.time()
        for tid in self.order:
            if not idle:
                break
            r = self.rows.get(tid)
            if (r is None or r["state"] != "open" or tid in self.terminal or not self.deps_done(tid)
                    or (r.get("assigned_to") and (r.get("assign_expires") or 0) > now)):
                continue
            eligible = list(idle)
            try:
                if hasattr(cv, "on_probation") and not r.get("probation_ok", 1):
                    eligible = [a for a in eligible if not cv.on_probation(a)]
                pick = cv.best(r["type"], eligible)
                if pick and board.assign(tid, pick, self.cfg.route_ttl):
                    idle.remove(pick)
                    self.routed += 1
            except Exception:
                log.debug("routing failed", exc_info=True)
                return

    # -- running -------------------------------------------------------------
    async def execute(self, tasks: Optional[list]) -> dict:
        self.emit("run_started", goal=self.goal)
        if tasks:
            await self.add_tasks(list(tasks))
        else:
            await self.plan()
        self.rows = self._read_rows()
        self._update()  # resumed runs may already be finished
        await self._park_all()
        self._check_done()
        verifier = None
        try:
            if not self.finished.is_set():
                n = max(1, min(self.n_workers, self.cfg.max_workers, max(1, len(self.order))))
                for _ in range(n):
                    self.start_worker()
                verifier = asyncio.ensure_future(self._verifier_loop())
                try:
                    await asyncio.wait_for(self.finished.wait(), self.timeout)
                except asyncio.TimeoutError:
                    self.status = "timeout"
                    self.finished.set()
        finally:
            self.finished.set()
            self.signal()
            if verifier is not None:
                verifier.cancel()
            live = [w.task for w in self.workers if w.task is not None and not w.task.done()]
            if live:
                _, still = await asyncio.wait(live, timeout=self.cfg.drain_seconds)
                for t in still:
                    t.cancel()
                if still:
                    await asyncio.gather(*still, return_exceptions=True)
            if verifier is not None:
                await asyncio.gather(verifier, return_exceptions=True)
        try:
            self.rows = self._read_rows()
        except Exception:
            pass
        report = self.report()
        self.emit("run_finished", status=self.status, done=report["done"], failed=report["failed"])
        return report

    def report(self) -> dict:
        tasks: dict[str, dict] = {}
        results: dict[str, Any] = {}
        for tid in self.order:
            t, r = self.tasks[tid], self.rows.get(tid) or {}
            res = r.get("result")
            out = res.get("output") if isinstance(res, dict) else res
            state = self.terminal.get(tid) or r.get("state") or ("pending" if tid in self.pending else "unknown")
            tasks[t["local"]] = {
                "task_id": tid, "title": t["title"], "type": t["type"], "deps": t["deps"],
                "state": state, "attempts": r.get("attempts", 0), "failures": self.failures.get(tid, 0),
                "worker": r.get("result_by"), "output": _preview(out, self.cfg.preview_chars) if out is not None else None,
                "reason": self.reasons.get(tid),
            }
            if state == "done":
                results[t["local"]] = out
        cvs: dict[str, dict] = {}
        cv = getattr(self.polis, "cv", None)
        for w in self.workers:
            if not w.agent_id:
                continue
            entry = {"tasks": w.tasks, "submitted": w.submitted, "alive": w.alive}
            try:
                rec = cv.record_for(w.agent_id)
                entry.update(passed=sum(x.passed for x in rec.by_type.values()),
                             attempted=sum(x.attempted for x in rec.by_type.values()), stale=rec.stale)
            except Exception:
                pass
            if w.error:
                entry["error"] = w.error
            cvs[w.agent_id] = entry
        states = [v["state"] for v in tasks.values()]
        return {
            "run_id": self.run_id, "goal": self.goal, "status": self.status, "error": self.error,
            "tasks": tasks, "results": results,
            "done_order": [self.tasks[t]["local"] for t in self.done_order],
            "total": len(tasks), "done": states.count("done"), "failed": states.count("failed"),
            "blocked": states.count("blocked"),
            "stale_rejected": self.stale_rejected, "lost_leases": self.lost, "dropped": self.dropped,
            "routed": self.routed, "rounds": self.rounds,
            "workers": {"spawned": len(self.workers), "used": sum(1 for w in self.workers if w.tasks),
                        "respawned": self.respawns},
            "cv": cvs, "planner": self.planner_status, "lazy_deps": self.lazy,
            "cost": round(self.cost, 9), "seconds": round(time.monotonic() - self.started, 3),
        }


def _cost(result: Any) -> float:
    u = getattr(result, "usage", None)
    try:
        return float(getattr(u, "cost", 0.0) or 0.0)
    except Exception:
        return 0.0


def _norm_verdict(v: Any) -> Verdict:
    if isinstance(v, tuple) and v:
        return bool(v[0]), str(v[1]) if len(v) > 1 else ""
    if isinstance(v, dict):
        return bool(v.get("passed")), str(v.get("reason", ""))
    return bool(v), ""


async def _watch_lost(ka: Any, agent: Any) -> None:
    """Cancel the agent as soon as its lease is lost: its work is fenced anyway."""
    while True:
        await asyncio.sleep(0.05)
        if getattr(ka, "lost", False):
            cancel = getattr(agent, "cancel", None)
            if callable(cancel):
                cancel()
            return


# ----------------------------------------------------------------- service --

class OrchestratorService:
    """The ``orchestrator`` service."""

    def __init__(self, ctx: Context, cfg: Config):
        self.ctx = ctx
        self.cfg = cfg
        self._runs: dict[str, Run] = {}
        self._tasks: set[asyncio.Task] = set()
        self._vlock: Optional[asyncio.Lock] = None
        self._journal: Any = None

    # -- lookups ---------------------------------------------------------------
    def spec(self, name_or_spec: Any, default: str) -> AgentSpec:
        if isinstance(name_or_spec, AgentSpec):
            return name_or_spec
        name = name_or_spec or default
        try:
            presets = self.ctx.require("agents").presets()
        except Exception:
            presets = {}
        return presets.get(name) or AgentSpec(name=name)

    def run_for(self, payload: Any) -> Optional[Run]:
        if isinstance(payload, dict):
            return self._runs.get(payload.get("run_id"))
        return None

    def runs(self) -> dict[str, Run]:
        return dict(self._runs)

    def journal_reader(self) -> Any:
        """Something with ``entries(task_id)``: the polis journal, or one built on its store."""
        polis = self.ctx.get("polis")
        j = getattr(polis, "journal", None)
        if hasattr(j, "entries"):
            return j
        if self._journal is None and getattr(polis, "store", None) is not None and getattr(polis, "board", None) is not None:
            try:
                from polis.journal import Journal
                self._journal = Journal(polis.store, polis.board)
            except Exception:
                return None
        return self._journal

    def _dispatch(self, payload: Any, result: Any) -> Verdict:
        run = self.run_for(payload)
        if run is None:
            return default_check(payload, result)
        return run.verdict_sync(payload, result)

    async def verify_round(self) -> Any:
        """One ``polis.verify`` round for every live run, serialised."""
        if self._vlock is None:
            self._vlock = asyncio.Lock()
        async with self._vlock:
            types = {t for r in self._runs.values() for t in r.types}
            if not types:
                return {}
            return await self.ctx.require("polis").verify({t: self._dispatch for t in types})

    # -- the protocol ------------------------------------------------------------
    async def run(self, goal: str, *, workers: Optional[int] = None, planner: Any = "planner",
                  worker: Any = "worker", verifier: Any = None, checks: Optional[dict] = None,
                  tasks: Optional[list] = None, parent: Any = None, task_type: str = "task",
                  max_attempts: Optional[int] = None, timeout: Optional[float] = None,
                  max_rounds: Optional[int] = None, run_id: Optional[str] = None) -> dict:
        """Run a goal with a team: plan (or take ``tasks``), work, verify, report."""
        self.ctx.require("polis")
        self.ctx.require("agents")
        run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        if run_id in self._runs:
            raise ValueError(f"run {run_id} is already running")
        r = Run(self, goal, run_id=run_id, workers=int(workers or self.cfg.workers), planner=planner,
                worker=worker, verifier=verifier, checks=checks, parent=parent, task_type=task_type,
                max_attempts=max_attempts or self.cfg.max_attempts,
                timeout=timeout if timeout is not None else self.cfg.timeout, max_rounds=max_rounds)
        self._runs[run_id] = r
        try:
            return await r.execute(tasks)
        finally:
            self._runs.pop(run_id, None)

    async def close(self) -> None:
        for r in list(self._runs.values()):
            r.finished.set()
        for t in list(self._tasks):
            t.cancel()


def summarize(report: dict, final_chars: int = 4000) -> str:
    """A readable summary of a run report (what the ``orchestrate`` tool returns)."""
    head = (f"Run {report['run_id']}: {report['status']}. {report['done']}/{report['total']} tasks done, "
            f"{report['failed']} failed, {report['blocked']} blocked; {report['workers']['used']} workers used; "
            f"{report['seconds']:.1f}s; cost ${report['cost']:.4f}.")
    lines = [head]
    if report.get("error"):
        lines.append(f"Error: {report['error']}")
    for lid, t in report["tasks"].items():
        extra = f" ({t['reason']})" if t["state"] != "done" and t.get("reason") else ""
        lines.append(f"- [{t['state']}] {lid}: {t['title']}{extra}")
    needed = {d for t in report["tasks"].values() for d in t["deps"]}
    sinks = [lid for lid in report["tasks"] if lid not in needed and lid in report["results"]]
    if sinks:
        lines.append("\nResults:")
        for lid in sinks:
            lines.append(f"## {lid}\n{_preview(report['results'][lid], final_chars)}")
    return "\n".join(lines)


# ------------------------------------------------------------------- tools --

TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "description": "short unique id, e.g. 'research-1'"},
        "title": {"type": "string"},
        "instructions": {"type": "string", "description": "complete, self-contained instructions"},
        "deps": {"type": "array", "items": {"type": "string"}, "description": "ids of tasks whose results this needs"},
        "type": {"type": "string", "description": "task type (optional)"},
    },
    "required": ["id", "title", "instructions"],
}


def _find_run(agent: Any) -> Optional[Run]:
    a, hops = agent, 0
    while a is not None and hops < 64:
        r = (getattr(a, "meta", None) or {}).get("orchestrator.run")
        if isinstance(r, Run):
            return r
        a, hops = getattr(a, "parent", None), hops + 1
    return None


def make_tools(svc: OrchestratorService) -> list[Tool]:
    async def post_tasks(args: dict, inv: ToolInvocation) -> ToolResult:
        run = _find_run(inv.agent)
        if run is None:
            return ToolResult("post_tasks works only inside an orchestrator run (use `orchestrate`).", is_error=True)
        if run.finished.is_set():
            return ToolResult("this run has finished; no more tasks can be posted.", is_error=True)
        try:
            posted = await run.add_tasks(list(args.get("tasks") or []))
        except ValueError as e:
            return ToolResult(f"tasks rejected: {e}", is_error=True)
        return ToolResult(f"posted {len(posted)} tasks to run {run.run_id}: {', '.join(posted) or '(none new)'}",
                          data={"run_id": run.run_id, "posted": posted})

    async def orchestrate(args: dict, inv: ToolInvocation) -> ToolResult:
        goal = str(args.get("goal") or "").strip()
        if not goal:
            return ToolResult("orchestrate needs a goal", is_error=True)
        try:
            report = await svc.run(goal, workers=int(args.get("workers") or svc.cfg.workers),
                                   tasks=args.get("tasks") or None, parent=inv.agent)
        except ValueError as e:
            return ToolResult(f"orchestrate failed: {e}", is_error=True)
        return ToolResult(summarize(report, svc.cfg.final_chars), is_error=report["done"] == 0,
                          data=report)

    return [
        Tool("post_tasks",
             "Post tasks for the worker team of the current orchestrator run. Tasks run in parallel unless "
             "one lists another in `deps`; a task sees the results of its deps.",
             {"type": "object", "properties": {"tasks": {"type": "array", "items": TASK_SCHEMA}},
              "required": ["tasks"]},
             post_tasks, permission="board"),
        Tool("orchestrate",
             "Solve a large goal with a team: a planner splits it into tasks, many worker agents do them in "
             "parallel on the Polis board, a verifier checks every result (failed ones are retried). "
             "Returns a summary with the final results.",
             {"type": "object", "properties": {
                 "goal": {"type": "string"},
                 "workers": {"type": "integer", "minimum": 1, "description": "team size (default 8)"},
                 "tasks": {"type": "array", "items": TASK_SCHEMA,
                           "description": "optional: predefined tasks instead of planning"}},
              "required": ["goal"]},
             orchestrate, permission="spawn"),
    ]


# ------------------------------------------------------------------ plugin --

class Plugin(KernelPlugin):
    """Provides ``orchestrator`` and the tools ``orchestrate`` and ``post_tasks``.

    Uses ``agents`` and ``polis`` at run time (looked up lazily, so load
    order does not matter); registers its tools when ``tools`` exists, now or
    at ``harness/ready``."""

    name = "orchestrator"
    requires = ()
    provides = ("orchestrator",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.service = OrchestratorService(self.ctx, cfg)
        self.ctx.provide("orchestrator", self.service)
        self.ctx.effect(self.service.close)
        self._registered = False
        if self.ctx.get("tools") is not None:
            self._register()
        else:
            self.ctx.on("harness/ready", lambda *_: self._register())

    def _register(self) -> None:
        tools = self.ctx.get("tools")
        if tools is None or self._registered:
            return
        self._registered = True
        for t in make_tools(self.service):
            self.ctx.effect(tools.register(t))


__all__ = ["Plugin", "Config", "OrchestratorService", "Run", "default_check", "parse_verdict",
           "extract_tasks", "normalize_tasks", "summarize", "make_tools", "QUARANTINE"]
