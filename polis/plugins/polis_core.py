"""Plugin ``polis_core``: the Polis coordination core as the ``polis`` service.

It opens the durable store (one SQLite file, by default
``<workspace>/.polis/polis.db``) and wraps the synchronous core modules
(``polis.store``, ``identity``, ``board``, ``journal``, ``memory``, ``cv``,
``verifier``) behind the async ``services.PolisCore`` protocol. Every call
runs in a worker thread (``asyncio.to_thread``); SQLite connections in
``polis.store`` are thread-local, so that is safe.

What it adds on top of the core:

* ``identity_for(agent)``: every model agent on the board gets a Polis
  identity. A top-level agent gets a root identity named after the agent; a
  subagent's identity is *spawned* from its parent's, so capabilities and
  budget only ever narrow (``IdentityError`` otherwise).
* ``keep_alive(identity, lease)``: an async context manager that heartbeats
  the lease every ``lease_ttl / 3`` seconds while a (slow) model works on it.
  If a heartbeat is refused the task was lost: ``.lost`` becomes True.
* ``run_task(agents, sessions, identity, lease, spec, prompt)``: runs the
  task's agent and records its session in the task journal (fenced); when an
  earlier holder died mid-task, the new holder continues its transcript
  from the durable session log instead of starting over (``task_agent``).
* Identities are group-committed: concurrent ``identity_for`` calls are made
  in one transaction (a savepoint each), a fan-out's new subagents in a few
  multi-row statements.
* ``verify(checks)``: one verifier round with the given checks; tasks that
  failed their check ``max_attempts`` times are given up (state ``failed``).
* ``board/event`` is emitted for post, claim, submit, verdict, failed and
  reject, so a UI or telemetry can follow the board.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from polis.kernel import Plugin as _Plugin
from polis.board import Board, Lease, Rejected
from polis.cv import CV
from polis.identity import EPS, IdentityError, Registry, Session
from polis.journal import Journal
from polis.memory import Fact, Memory
from polis.store import Store
from polis.verifier import Verifier

log = logging.getLogger("polis.plugins.polis_core")

Check = Callable[[Any, Any], tuple]


@dataclass
class Config:
    db: Optional[str] = None             # default <workspace>/.polis/polis.db
    lease_ttl: float = 30.0              # seconds; model calls are slow
    fencing: bool = True
    max_in_flight: Optional[int] = None  # board backpressure (None = off)
    max_depth: int = 8                   # identity spawn depth
    max_attempts: int = 5                # failing verdicts before a task is given up
    cascade_failures: bool = False       # also fail the dependants of a given-up task
    probation_tasks: int = 3
    min_attempts: int = 5
    retire_below: float = 0.3
    root_budget: float = 1e9
    default_caps: list = field(default_factory=lambda: ["task:*", "spawn"])
    child_budget_fraction: float = 0.5
    verifier_id: str = "verifier"


class KeepAlive:
    """Heartbeats a lease in the background while the ``async with`` body runs.

    ``lease`` is always the newest lease (with the extended expiry). ``lost``
    becomes True, and heartbeating stops, as soon as the board refuses a
    heartbeat (the lease expired and someone else took the task, the identity
    was woken elsewhere, or it was retired). ``reason`` says why.
    ``pause()``/``resume()`` stop and restart heartbeating without leaving
    the block (a suspended agent; tests use it to simulate a frozen worker).
    """

    def __init__(self, core: "PolisCoreService", identity: Session, lease: Lease,
                 interval: Optional[float] = None):
        self.core = core
        self.identity = identity
        self.lease = lease
        self.interval = interval if interval is not None else max(core.config.lease_ttl / 3.0, 0.01)
        self.lost = False
        self.reason: Optional[str] = None
        self.beats = 0
        self._paused = False
        self._task: Optional[asyncio.Task] = None

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    async def _run(self) -> None:
        while not self.lost:
            await asyncio.sleep(self.interval)
            if self._paused:
                continue
            try:
                self.lease = await self.core.heartbeat(self.identity, self.lease)
                self.beats += 1
            except Rejected as e:
                self.lost = True
                self.reason = e.reason
                return
            except asyncio.CancelledError:
                raise
            except Exception:  # a transient store error: try again next beat
                log.exception("heartbeat for %s failed", self.lease.task_id)

    async def __aenter__(self) -> "KeepAlive":
        self._task = asyncio.ensure_future(self._run())
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None


class PolisCoreService:
    """The ``polis`` service (``services.PolisCore``)."""

    def __init__(self, config: Config, db_path: str, emit: Optional[Callable[[str, Any], None]] = None):
        self.config = config
        self.db_path = db_path
        self._emit = emit or (lambda *a: None)
        self.store = Store(db_path)
        self.registry = Registry(self.store, max_depth=config.max_depth)
        self.cv = CV(self.store, self.registry, probation_tasks=config.probation_tasks,
                     min_attempts=config.min_attempts, retire_below=config.retire_below)
        self.board = Board(self.store, self.registry, lease_ttl=config.lease_ttl,
                           max_in_flight=config.max_in_flight, fencing=config.fencing, gate=self.cv.gate)
        self.memory = Memory(self.store, self.board)
        self.journal_ = Journal(self.store, self.board)
        self._verifier: Optional[Verifier] = None
        self._verify_lock = asyncio.Lock()
        # identity requests waiting for the next group commit (see identity_for)
        self._id_queue: list[tuple[Any, Optional[Session], "asyncio.Future"]] = []
        self._id_drainer: Optional["asyncio.Task"] = None
        self.identity_batches = 0          # commits made for identities (for tests and stats)

    # The protocol names both an attribute ``journal`` and an async method
    # ``journal(identity, lease, kind, body)``. This property serves both:
    # calling it appends; its other attributes are the Journal's read API
    # (``polis.journal.entries(t)``, ``.verify(t)``, ``.resume(t)``).
    @property
    def journal(self) -> "_JournalFacade":
        return _JournalFacade(self)

    def emit(self, op: str, **data: Any) -> None:
        try:
            self._emit("board/event", {"op": op, **data})
        except Exception:  # pragma: no cover - a broken listener must not break the board
            log.exception("board/event listener failed")

    # -- identities ---------------------------------------------------------
    async def identity_for(self, agent: Any) -> Session:
        """The agent's Polis identity, woken at a new epoch (made on first use).

        No parent, or a parent without an identity: a root identity with
        ``agent_id = agent.id``, ``role = spec.name``, caps
        ``spec.capabilities`` or ``default_caps`` (+ ``memory:seed`` when
        ``spec.meta["seed"]``), budget ``spec.budget`` or ``root_budget``.
        Otherwise a child spawned from the parent's identity: caps
        ``spec.capabilities`` or the parent's (``spawn`` dropped at the depth
        limit), budget ``spec.budget`` or ``child_budget_fraction`` of the
        parent's available budget. Raises ``IdentityError`` if that would widen.
        An identity that already exists in the store (a restart) is re-woken."""
        if getattr(agent, "identity", None) is not None:
            return agent.identity
        parent = getattr(agent, "parent", None)
        parent_s = getattr(parent, "identity", None) if parent is not None else None
        # Group commit: requests that arrive while a commit is in flight are
        # made together in the next one, one transaction and one fsync for
        # all of them (each in its own savepoint, so one request's
        # IdentityError does not undo the others). Every identity is durable
        # before its agent gets it, exactly as with one commit per identity;
        # a fan-out of K subagents costs about one commit instead of 2K.
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        d = self._id_drainer
        if d is not None and not d.done() and d.get_loop() is not loop:
            # a drainer left behind on another (closed) loop: its requests are gone with it
            self._id_queue = [r for r in self._id_queue if r[2].get_loop() is loop]
            d = None
        self._id_queue.append((agent, parent_s, fut))
        if d is None or d.done():
            self._id_drainer = asyncio.ensure_future(self._drain_identities())
        return await asyncio.shield(fut)

    async def _drain_identities(self) -> None:
        while self._id_queue:
            batch, self._id_queue = self._id_queue[:256], self._id_queue[256:]
            todo: list[tuple[Any, Optional[Session]]] = []
            waiting: dict[int, list["asyncio.Future"]] = {}
            for agent, parent_s, fut in batch:
                if getattr(agent, "identity", None) is not None:
                    if not fut.done():
                        fut.set_result(agent.identity)
                    continue
                if id(agent) not in waiting:          # one identity per agent object
                    waiting[id(agent)] = []
                    todo.append((agent, parent_s))
                waiting[id(agent)].append(fut)
            if not todo:
                continue
            try:
                results = await asyncio.to_thread(self._identity_batch_sync, todo)
            except BaseException as e:  # the commit itself failed: every request fails
                results = [(None, e)] * len(todo)
                if isinstance(e, asyncio.CancelledError):
                    for futs in waiting.values():
                        for f in futs:
                            if not f.done():
                                f.cancel()
                    raise
            for (agent, _), (sess, err) in zip(todo, results):
                if sess is not None and getattr(agent, "identity", None) is None:
                    agent.identity = sess
                for f in waiting[id(agent)]:
                    if f.done():
                        continue
                    if err is not None:
                        f.set_exception(err)
                    else:
                        f.set_result(agent.identity if agent.identity is not None else sess)

    def _identity_batch_sync(self, reqs: list[tuple[Any, Optional[Session]]]) -> list[tuple]:
        """Make or wake every identity in ``reqs`` in one transaction."""
        out: list[Optional[tuple]] = [None] * len(reqs)
        with self.store.tx() as c:
            if len(reqs) > 1:
                self._spawn_children_bulk(c, reqs, out)
            for i, (agent, parent_s) in enumerate(reqs):
                if out[i] is not None:
                    continue
                c.execute("SAVEPOINT polis_identity")
                try:
                    sess = self._identity_sync(agent, parent_s)
                except Exception as e:
                    c.execute("ROLLBACK TO polis_identity")
                    c.execute("RELEASE polis_identity")
                    out[i] = (None, e)
                    continue
                c.execute("RELEASE polis_identity")
                out[i] = (sess, None)
        self.identity_batches += 1
        return out  # type: ignore[return-value]

    def _spawn_children_bulk(self, c: Any, reqs: list[tuple[Any, Optional[Session]]],
                             out: list[Optional[tuple]]) -> None:
        """The common case of a batch, new subagents of live parents (a
        fan-out), in a few multi-row statements instead of about a dozen per
        identity: the same rows, events and checks as ``_identity_sync`` ->
        ``Registry.spawn`` + ``Registry.wake`` would make, one after another,
        in request order. Requests it does not cover (no parent, an identity
        that already exists, an odd spec) are left for the general path."""
        from polis.identity import caps_within, check_current, has_cap, new_key, pub_bytes
        from polis.store import dumps
        cand = [i for i, (a, ps) in enumerate(reqs) if ps is not None and isinstance(getattr(a, "id", None), str)]
        if len(cand) < 2:
            return
        ids = [reqs[i][0].id for i in cand]
        existing: set = set()
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            existing.update(r[0] for r in c.execute(
                f"SELECT agent_id FROM identities WHERE agent_id IN ({','.join('?' * len(chunk))})", chunk))
        seen: set = set()
        groups: dict[str, list[int]] = {}
        for i in cand:
            aid = reqs[i][0].id
            if aid in existing or aid in seen:
                continue                 # a re-wake or a duplicate: the general path
            seen.add(aid)
            groups.setdefault(reqs[i][1].agent_id, []).append(i)
        now = self.store.now()
        ident_rows: list[tuple] = []
        key_rows: list[tuple] = []
        event_rows: list[tuple] = []
        done: list[tuple[int, Session]] = []
        reserved: dict[str, float] = {}
        for pid, idx in groups.items():
            parent_s = reqs[idx[0]][1]
            try:
                p = check_current(self.store, c, parent_s)      # the parent's live epoch, or raise
            except Exception as e:
                for i in idx:
                    out[i] = (None, e)
                continue
            pcaps = json.loads(p["caps"])
            available = p["budget"] - p["spent"] - p["reserved"]
            for i in idx:
                agent = reqs[i][0]
                spec = agent.spec
                try:
                    if not parent_s.can("spawn"):
                        raise IdentityError(f"{parent_s.agent_id} may not spawn")
                    child_depth = p["depth"] + 1
                    if spec.capabilities is not None:
                        caps = list(spec.capabilities)
                    else:
                        caps = sorted(parent_s.caps)
                        if child_depth >= self.registry.max_depth:
                            caps = [x for x in caps if x != "spawn"]
                    if bool((spec.meta or {}).get("seed")) and "memory:seed" not in caps:
                        caps.append("memory:seed")
                    if spec.budget is not None:
                        budget = float(spec.budget)
                    else:
                        budget = self.config.child_budget_fraction * available
                        if budget <= EPS:
                            raise IdentityError(f"{parent_s.agent_id} has no budget left to give")
                    caps = sorted(set(caps))
                    if not has_cap(pcaps, "spawn"):
                        raise IdentityError("parent may not spawn")
                    if not caps_within(caps, pcaps):
                        raise IdentityError("child capabilities must be within the parent's")
                    if child_depth > self.registry.max_depth:
                        raise IdentityError("spawn depth limit reached")
                    if budget <= 0 or budget > available + EPS:
                        raise IdentityError(f"budget {budget} exceeds parent's available {available:.4f}")
                    if p["deadline"] is not None and now > p["deadline"]:
                        raise IdentityError(f"{agent.id} is past its deadline")   # what wake() would say
                except Exception as e:
                    out[i] = (None, e)
                    continue
                available -= budget
                reserved[pid] = reserved.get(pid, 0.0) + budget
                key = new_key()
                pub = pub_bytes(key)
                cj = dumps(caps)
                ident_rows.append((agent.id, pid, spec.name, cj, float(budget), child_depth, p["deadline"],
                                   1, pub, "active", now))
                key_rows.append((agent.id, 1, pub, now))
                event_rows.append((now, "identity_created", agent.id, None, None, None,
                                   dumps({"role": spec.name, "parent": pid})))
                event_rows.append((now, "wake", agent.id, 1, None, None, dumps({})))
                done.append((i, Session(agent.id, 1, spec.name, frozenset(caps), key)))
                self.registry._touched(agent.id, pid, created=(agent.id, float(budget)))
        if not done:
            return
        for pid, amount in reserved.items():
            c.execute("UPDATE identities SET reserved = reserved + ? WHERE agent_id=?", (amount, pid))

        def insert(table: str, cols: str, rows: list[tuple]) -> None:
            width = len(rows[0])
            step = max(1, 900 // width)          # stay under SQLite's variable limit
            one = "(" + ",".join("?" * width) + ")"
            for k in range(0, len(rows), step):
                part = rows[k:k + step]
                c.execute(f"INSERT INTO {table}({cols}) VALUES " + ",".join([one] * len(part)),
                          [v for r in part for v in r])
        insert("identities", "agent_id, parent_id, role, caps, budget, depth, deadline, epoch, pubkey, status,"
               " created_at", ident_rows)
        insert("epoch_keys", "agent_id, epoch, pubkey, woken_at", key_rows)
        insert("events", "at, kind, agent_id, epoch, task_id, fence, detail", event_rows)
        for i, sess in done:
            out[i] = (sess, None)

    def _identity_sync(self, agent: Any, parent_s: Optional[Session]) -> Session:
        spec = agent.spec
        seed = bool((spec.meta or {}).get("seed"))
        existing = self.registry.get(agent.id)
        if parent_s is None:
            if existing is None:
                caps = list(spec.capabilities) if spec.capabilities is not None else list(self.config.default_caps)
                if seed and "memory:seed" not in caps:
                    caps.append("memory:seed")
                budget = spec.budget if spec.budget is not None else self.config.root_budget
                self.registry.create_root(spec.name, caps, budget, agent_id=agent.id)
            elif existing["parent_id"] is not None:
                raise IdentityError(f"{agent.id} exists as a child of {existing['parent_id']}")
            return self.registry.wake(agent.id)
        if existing is not None:
            if existing["parent_id"] != parent_s.agent_id:
                raise IdentityError(f"{agent.id} exists with parent {existing['parent_id']},"
                                    f" not {parent_s.agent_id}")
            return self.registry.wake(agent.id)
        prow = self.registry.get(parent_s.agent_id)
        if prow is None:
            raise IdentityError(f"unknown parent identity {parent_s.agent_id}")
        if not parent_s.can("spawn"):
            raise IdentityError(f"{parent_s.agent_id} may not spawn")
        child_depth = prow["depth"] + 1
        if spec.capabilities is not None:
            caps = list(spec.capabilities)
        else:
            caps = sorted(parent_s.caps)
            if child_depth >= self.registry.max_depth:
                caps = [c for c in caps if c != "spawn"]
        if seed and "memory:seed" not in caps:
            caps.append("memory:seed")
        available = prow["budget"] - prow["spent"] - prow["reserved"]
        if spec.budget is not None:
            budget = float(spec.budget)
        else:
            budget = self.config.child_budget_fraction * available
            if budget <= EPS:
                raise IdentityError(f"{parent_s.agent_id} has no budget left to give")
        self.registry.spawn(parent_s, spec.name, caps, budget, agent_id=agent.id)
        return self.registry.wake(agent.id)

    # -- board ----------------------------------------------------------------
    async def post(self, task_type: str, payload: Any, task_id: Optional[str] = None,
                   deps: Optional[list[str]] = None, probation_ok: bool = True,
                   parent_task: Optional[str] = None) -> str:
        tid = await asyncio.to_thread(self.board.post, task_type, payload, task_id, parent_task,
                                      probation_ok, deps)
        self.emit("post", task_id=tid, type=task_type, deps=list(deps or []))
        return tid

    async def claim(self, identity: Session, types: Optional[list[str]] = None) -> Optional[Lease]:
        try:
            lease = await asyncio.to_thread(self.board.claim, identity, types)
        except Rejected as e:
            self.emit("reject", what="claim", agent_id=identity.agent_id, reason=e.reason)
            raise
        if lease is not None:
            self.emit("claim", task_id=lease.task_id, agent_id=identity.agent_id, fence=lease.fence,
                      type=lease.task_type)
        return lease

    async def heartbeat(self, identity: Session, lease: Lease) -> Lease:
        try:
            return await asyncio.to_thread(self.board.heartbeat, identity, lease)
        except Rejected as e:
            self.emit("reject", what="heartbeat", task_id=lease.task_id, agent_id=identity.agent_id,
                      fence=lease.fence, reason=e.reason)
            raise

    async def submit(self, identity: Session, lease: Lease, result: Any, cost: float = 0.0) -> str:
        try:
            r = await asyncio.to_thread(self.board.submit, identity, lease, result, cost)
        except Rejected as e:
            self.emit("reject", what="submit", task_id=lease.task_id, agent_id=identity.agent_id,
                      fence=lease.fence, reason=e.reason)
            raise
        self.emit("submit", task_id=lease.task_id, agent_id=identity.agent_id, fence=lease.fence, status=r)
        return r

    def keep_alive(self, identity: Session, lease: Lease, interval: Optional[float] = None) -> KeepAlive:
        return KeepAlive(self, identity, lease, interval)

    async def fail(self, task_id: str, reason: str, cascade: Optional[bool] = None) -> list[str]:
        """Give a task up (state ``failed``); returns the ids that changed."""
        cascade = self.config.cascade_failures if cascade is None else cascade
        ids = await asyncio.to_thread(self.board.fail, task_id, reason, cascade)
        for t in ids:
            self.emit("failed", task_id=t, reason=reason if t == task_id else f"dependency {task_id} failed")
        return ids

    async def results(self, task_ids: list[str]) -> dict[str, Any]:
        return await asyncio.to_thread(self.board.results, list(task_ids))

    async def task(self, task_id: str) -> Optional[dict]:
        return await asyncio.to_thread(self.board.task, task_id)

    async def tasks(self, state: Optional[str] = None) -> list[dict]:
        return await asyncio.to_thread(self.board.tasks, state)

    # -- verification -----------------------------------------------------
    async def verify(self, checks: dict) -> dict:
        """One verifier round. Returns the verifier's counts (``passed``,
        ``failed`` = failing verdicts, ``stale``, ``over_budget``, ``retired``)
        plus ``failed_tasks`` (tasks given up after ``max_attempts``) and
        ``failed_ids``."""
        async with self._verify_lock:
            out, verdicts, gave_up = await asyncio.to_thread(self._verify_sync, dict(checks))
        for tid, worker, passed in verdicts:
            self.emit("verdict", task_id=tid, agent_id=worker, passed=passed)
        for tid, reason in gave_up:
            self.emit("failed", task_id=tid, reason=reason)
        return out

    def _verify_sync(self, checks: dict) -> tuple[dict, list, list]:
        if self._verifier is None:
            self._verifier = Verifier(self.store, self.registry, self.board, self.cv, self.journal_,
                                      checks, agent_id=self.config.verifier_id)
        v = self._verifier
        v.checks = checks
        before = {t["task_id"]: t for t in self.board.tasks("submitted") if t["type"] in checks}
        out: dict = dict(v.run_once())
        verdicts: list = []
        gave_up: list = []
        for tid, t in before.items():
            now = self.board.task(tid)
            if now is None:
                continue
            if now["state"] == "done":
                verdicts.append((tid, t["result_by"], True))
            elif now["state"] == "open" or now["state"] == "claimed":
                verdicts.append((tid, t["result_by"], False))
                if now["state"] == "open" and now["attempts"] >= self.config.max_attempts:
                    reason = f"failed its check {now['attempts']} times"
                    for f in self.board.fail(tid, reason, cascade=self.config.cascade_failures,
                                             from_states=("open",)):
                        gave_up.append((f, reason if f == tid else f"dependency {tid} failed"))
        out["failed_tasks"] = len(gave_up)
        out["failed_ids"] = [g[0] for g in gave_up]
        return out, verdicts, gave_up

    # -- memory and journal ---------------------------------------------------
    async def memory_get(self, key: str, version: Optional[int] = None) -> Optional[Fact]:
        return await asyncio.to_thread(self.memory.get, key, version)

    async def memory_put(self, identity: Session, lease: Optional[Lease], key: str, value: Any,
                         expected_version: int, source: Any) -> Fact:
        try:
            return await asyncio.to_thread(self.memory.put, identity, lease, key, value,
                                           expected_version, source)
        except Rejected as e:
            self.emit("reject", what="memory", task_id=lease.task_id if lease else None,
                      agent_id=identity.agent_id, fence=lease.fence if lease else None, reason=e.reason)
            raise

    async def memory_latest(self, prefix: str) -> dict:
        return await asyncio.to_thread(self.memory.latest, prefix)

    async def memory_history(self, key: str) -> list:
        return await asyncio.to_thread(self.memory.history, key)

    async def journal_append(self, identity: Session, lease: Lease, kind: str, body: Any) -> dict:
        try:
            return await asyncio.to_thread(self.journal_.append, identity, lease, kind, body)
        except Rejected as e:
            self.emit("reject", what="journal", task_id=lease.task_id, agent_id=identity.agent_id,
                      fence=lease.fence, reason=e.reason)
            raise

    async def resume(self, task_id: str) -> dict:
        return await asyncio.to_thread(self.journal_.resume, task_id)

    # -- resumable task runs -------------------------------------------------
    async def task_agent(self, agents: Any, sessions: Any, identity: Session, lease: Lease, spec: Any,
                         parent: Any = None, workspace: Optional[str] = None,
                         meta: Optional[dict] = None) -> tuple[Any, bool]:
        """An agent for the task under ``lease`` that carries on from where an
        earlier holder's run stopped. Returns ``(agent, resumed)``.

        Every run of a task records its session id in the task's journal
        (kind ``session``, fenced like any journal entry, durable before the
        agent starts). When a holder dies, the next one finds that entry and
        continues the dead holder's transcript instead of starting over: a
        tool call whose result was logged is not made again (its side effect
        happened once), and a tool call left without a result gets an
        ``interrupted`` result, so the model decides what to do about it.
        The transcript is copied into a new session first (same events, same
        seq numbers), so a frozen holder that wakes up and keeps writing to
        its old session cannot touch the successor's. Sessions from before a
        failed verdict are never resumed: the verifier rejected that work.

        Run the agent with ``run(None)`` when resumed (``run_task`` does all
        of this), with the task prompt otherwise."""
        from polis.kernel.types import EV_META, EV_SYSTEM
        meta = dict(meta or {})
        meta.setdefault("task", lease.task_id)
        prev_sid = None
        try:
            entries = await asyncio.to_thread(self.journal_.entries, lease.task_id)
        except Exception:  # an unreadable journal: start fresh, never fail the task for it
            log.exception("journal of %s unreadable; starting the task afresh", lease.task_id)
            entries = []
        for e in entries:
            if e.get("kind") == "verdict" and not (e.get("body") or {}).get("passed"):
                prev_sid = None
            elif e.get("kind") == "session" and int(e.get("fence") or 0) < int(lease.fence or 0):
                prev_sid = (e.get("body") or {}).get("session_id") or prev_sid
            elif e.get("kind") == "session":
                prev_sid = None   # this holder (same fence) already started a run of its own
        old = None
        if prev_sid and sessions.exists(prev_sid):
            try:
                old = sessions.open(prev_sid)
            except Exception:
                log.exception("session %s of task %s unreadable; starting afresh", prev_sid, lease.task_id)
                old = None
        if old is not None:
            evs = list(old.events())
            ses = sessions.create({**getattr(old, "meta", {}), **meta, "resumed_from": prev_sid,
                                   "parent_session": getattr(getattr(parent, "session", None), "id", None)
                                   if parent is not None else getattr(old, "meta", {}).get("parent_session")})
            for i, ev in enumerate(evs):
                if i == 0 and ev.type == EV_META:
                    continue  # the new session wrote its own first meta event
                ses.append(ev.type, ev.data)
            resumed = any(ev.type not in (EV_META, EV_SYSTEM) for ev in evs)
        else:
            ses = sessions.create(meta)
            resumed = False
        await self.journal_append(identity, lease, "session",
                                  {"session_id": ses.id, "resumed_from": prev_sid if old is not None else None})
        if resumed:
            agent = agents.resume(ses.id, spec=spec, parent=parent, workspace=workspace, identity=identity)
        else:
            agent = agents.create(spec, session=ses, parent=parent, workspace=workspace, identity=identity)
        return agent, resumed

    async def run_task(self, agents: Any, sessions: Any, identity: Session, lease: Lease, spec: Any,
                       prompt: str, parent: Any = None, workspace: Optional[str] = None,
                       meta: Optional[dict] = None, setup: Optional[Callable[[Any], Any]] = None) -> Any:
        """Run the task under ``lease`` to its result, resuming an earlier
        holder's transcript when there is one (see ``task_agent``). A resumed
        transcript that already ends in a final answer is not run again: its
        answer is the result. ``setup(agent)`` runs before the agent does."""
        from polis.kernel.types import AgentResult, Usage
        agent, resumed = await self.task_agent(agents, sessions, identity, lease, spec, parent=parent,
                                               workspace=workspace, meta=meta)
        agent.meta["polis.lease"] = lease
        agent.meta["polis.resumed"] = resumed
        if setup is not None:
            r = setup(agent)
            if asyncio.iscoroutine(r):
                await r
        if resumed:
            msgs = agent.session.messages()
            last = msgs[-1] if msgs else None
            if last is not None and last.role == "assistant" and not last.tool_calls:
                return AgentResult(last.content, "completed", agent.session.id, Usage(), 0)
            return await agent.run(None)
        return await agent.run(prompt)

    def counts(self) -> dict:
        return self.board.counts()

    def close(self) -> None:
        self.store.close()


class _JournalFacade:
    """``polis.journal`` is both callable (the protocol's async
    ``journal(identity, lease, kind, body)``) and the Journal's read API."""

    def __init__(self, core: PolisCoreService):
        self._core = core

    def __call__(self, identity: Session, lease: Lease, kind: str, body: Any) -> Any:
        return self._core.journal_append(identity, lease, kind, body)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._core.journal_, name)


def _db_path(ctx: Any, cfg: Config) -> str:
    path = cfg.db
    if path is None:
        settings = ctx.get("settings")
        if settings is not None:
            try:
                path = settings.get("polis.db", None)
            except Exception:
                path = None
    if path == ":memory:":
        # connections are per thread, so an in-memory DB would differ per thread
        path = os.path.join(tempfile.mkdtemp(prefix="polis-"), "polis.db")
    if path is None:
        ws = getattr(ctx.root(), "workspace", None) or os.getcwd()
        path = os.path.join(ws, ".polis", "polis.db")
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


class Plugin(_Plugin):
    name = "polis_core"
    requires: tuple = ()
    provides = ("polis",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.config = cfg
        self.service = PolisCoreService(cfg, _db_path(self.ctx, cfg), emit=self.ctx.emit)
        self.ctx.provide("polis", self.service)
        self.ctx.effect(self.service.close)
