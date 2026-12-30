"""Leases and fencing on the task board (polis.board) under random
interleavings, with a fake clock.

A hypothesis state machine has three workers claim, heartbeat and submit
(with current and stale leases, from current and restarted epochs), lets
time pass so leases expire, reaps, and settles submitted tasks as passed or
failed, all in random order. A small model of the documented rules predicts
every outcome. Invariants after every step:

* at most one live holder per task;
* fences never go down, and every claim raises the task's fence by one;
* a stale fence (or an expired lease, or a dead epoch) is never accepted;
* a done task never changes again, and the result it holds is the one
  committed under its last accepted fence.

At the end every task is driven to done, and each is done exactly once.
"""

from __future__ import annotations

import hypothesis.strategies as st
import pytest
from hypothesis import given
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from polis import Board, Registry, Rejected, Store

AGENTS = ("a", "b", "c")
TASKS = ("t0", "t1", "t2", "t3")
TTL = 5.0


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


class BoardMachine(RuleBasedStateMachine):
    @initialize()
    def setup(self):
        import tempfile
        self.dir = tempfile.TemporaryDirectory(prefix="polis-board-prop-")
        self.clock = Clock()
        self.store = Store(f"{self.dir.name}/polis.db", clock=self.clock)
        self.reg = Registry(self.store)
        self.board = Board(self.store, self.reg, lease_ttl=TTL)
        self.sessions = {}
        self.old_sessions = []
        for a in AGENTS:
            self.reg.create_root("worker", ["task:*"], 1e9, agent_id=a)
            self.sessions[a] = self.reg.wake(a)
        for t in TASKS:
            self.board.post("x", {"t": t}, task_id=t)
        # model
        self.m = {t: dict(state="open", fence=0, holder=None, epoch=None, expires=None,
                          result=None, rfence=None, rby=None) for t in TASKS}
        self.leases = []          # every lease ever issued: (session, lease)
        self.done_count = {t: 0 for t in TASKS}
        self.accepted = {t: [] for t in TASKS}   # (fence, result) accepted, in order

    def _now(self):
        return self.clock.t

    def _live(self, t):
        r = self.m[t]
        return r["state"] == "claimed" and r["expires"] is not None and r["expires"] >= self._now()

    def _current(self, s, lease):
        r = self.m[lease.task_id]
        return (self.sessions[s.agent_id].epoch == s.epoch and r["fence"] == lease.fence
                and r["state"] == "claimed" and r["holder"] == s.agent_id and r["epoch"] == s.epoch
                and r["expires"] is not None and r["expires"] >= self._now())

    # -- rules --
    @rule(agent=st.sampled_from(AGENTS))
    def claim(self, agent):
        s = self.sessions[agent]
        cands = [t for t in sorted(TASKS) if self.m[t]["state"] == "open"
                 or (self.m[t]["state"] == "claimed" and self.m[t]["expires"] < self._now())]
        lease = self.board.claim(s)
        if not cands:
            assert lease is None
            return
        assert lease is not None and lease.task_id == cands[0]
        r = self.m[lease.task_id]
        assert lease.fence == r["fence"] + 1, "a claim must raise the fence by exactly one"
        r.update(state="claimed", fence=lease.fence, holder=agent, epoch=s.epoch, expires=self._now() + TTL)
        self.leases.append((s, lease))

    @rule(data=st.data())
    def heartbeat(self, data):
        if not self.leases:
            return
        s, lease = data.draw(st.sampled_from(self.leases))
        ok = self._current(s, lease)
        if ok:
            new = self.board.heartbeat(s, lease)
            self.m[lease.task_id]["expires"] = self._now() + TTL
            self.leases.append((s, new))
        else:
            with pytest.raises(Rejected):
                self.board.heartbeat(s, lease)

    @rule(data=st.data(), result=st.integers(0, 2))
    def submit(self, data, result):
        if not self.leases:
            return
        s, lease = data.draw(st.sampled_from(self.leases))
        r = self.m[lease.task_id]
        dup = (r["state"] in ("submitted", "done") and r["rfence"] == lease.fence and r["result"] == result
               and r["rby"] == s.agent_id)
        if dup:
            assert self.board.submit(s, lease, {"v": result}) == "duplicate"
            return
        if self._current(s, lease):
            assert self.board.submit(s, lease, {"v": result}) == "accepted"
            r.update(state="submitted", result=result, rfence=lease.fence, rby=s.agent_id, expires=None)
            self.accepted[lease.task_id].append((lease.fence, result))
        else:
            with pytest.raises(Rejected) as e:
                self.board.submit(s, lease, {"v": result})
            assert e.value.reason in ("fenced", "not_holder", "expired", "stale_epoch")

    @rule(task=st.sampled_from(TASKS), passed=st.booleans())
    def settle(self, task, passed):
        r = self.m[task]
        with self.store.tx() as c:
            if r["state"] != "submitted":
                with pytest.raises(Rejected):
                    self.board.settle(c, task, r["rfence"] or 0, passed)
                return
            self.board.settle(c, task, r["rfence"], passed)
        if passed:
            r["state"] = "done"
            self.done_count[task] += 1
        else:
            r.update(state="open", holder=None, epoch=None, expires=None)

    @rule(dt=st.sampled_from([0.5, 2.0, 4.9, 5.0, 5.1, 12.0]))
    def advance(self, dt):
        self.clock.t += dt

    @rule()
    def reap(self):
        n = self.board.reap()
        want = [t for t in TASKS if self.m[t]["state"] == "claimed" and self.m[t]["expires"] < self._now()]
        assert n == len(want)
        for t in want:
            self.m[t].update(state="open", holder=None, epoch=None, expires=None)

    @rule(agent=st.sampled_from(AGENTS))
    def restart(self, agent):
        """The worker process dies and its identity wakes in a new process."""
        self.old_sessions.append(self.sessions[agent])
        self.sessions[agent] = self.reg.wake(agent)

    # -- invariants --
    @invariant()
    def board_matches_model(self):
        if not hasattr(self, "board"):
            return
        now = self._now()
        for t in TASKS:
            row = self.board.task(t)
            r = self.m[t]
            assert row["state"] == r["state"], t
            assert row["fence"] == r["fence"], t
            live = [x for x in AGENTS if row["state"] == "claimed" and row["holder"] == x
                    and row["lease_expires"] is not None and row["lease_expires"] >= now]
            assert len(live) <= 1
            assert self.done_count[t] <= 1, f"{t} was done twice"
            if row["state"] in ("submitted", "done"):
                assert self.accepted[t] and row["result"] == {"v": self.accepted[t][-1][1]}
                assert row["result_fence"] == self.accepted[t][-1][0] == r["fence"]
            # accepted fences only ever go up
            fences = [f for f, _ in self.accepted[t]]
            assert fences == sorted(fences)

    def teardown(self):
        if not hasattr(self, "board"):
            return
        # drive every task to done; each ends done exactly once
        for t in TASKS:
            if self.m[t]["state"] == "submitted":
                with self.store.tx() as c:
                    self.board.settle(c, t, self.m[t]["rfence"], True)
                self.done_count[t] += 1
        for _ in range(4 * len(TASKS)):
            self.clock.t += TTL * 3
            for a in AGENTS:
                s = self.sessions[a]
                lease = self.board.claim(s)
                if lease is None:
                    continue
                assert self.board.submit(s, lease, {"v": 9}) == "accepted"
                with self.store.tx() as c:
                    self.board.settle(c, lease.task_id, lease.fence, True)
                self.done_count[lease.task_id] += 1
        assert all(self.board.task(t)["state"] == "done" for t in TASKS)
        assert all(n == 1 for n in self.done_count.values()), self.done_count
        # no stale commit was ever recorded as accepted
        assert self.store.count_events("stale_accepted") == 0
        self.store.close()
        self.dir.cleanup()


TestBoardLeases = BoardMachine.TestCase


# -- routing liveness ------------------------------------------------------------------

@given(steps=st.lists(st.floats(0.01, 0.3), min_size=40, max_size=80))
def test_router_never_starves_a_task_on_an_agent_that_does_not_claim(steps):
    """Regression (found by tests/chaos/test_board_chaos.py): the router
    re-reserved an open task for the same idle agent on every pass, before
    the reservation could lapse, so a frozen or dead agent with the best CV
    kept the task from everyone else forever (5 of 50 chaos seeds stalled).
    Here "zz-frozen" ranks first and never claims; "alive" must get the task
    within a few reservation periods, whatever the timing."""
    import tempfile

    from polis.cv import CV, Router
    ttl = 0.25
    with tempfile.TemporaryDirectory(prefix="polis-router-prop-") as d:
        clock = Clock()
        store = Store(f"{d}/polis.db", clock=clock)
        reg = Registry(store)
        sessions = {}
        for a in ("alive", "zz-frozen"):
            reg.create_root("worker", ["task:*"], 1e9, agent_id=a)
            sessions[a] = reg.wake(a)
        cv = CV(store, reg, probation_tasks=0)
        board = Board(store, reg, lease_ttl=5.0, gate=cv.gate)
        router = Router(board, cv)
        board.post("x", {}, task_id="t1")
        waited = 0.0
        got = None
        for dt in steps:
            router.assign(["alive", "zz-frozen"], ttl=ttl)
            clock.t += dt
            waited += dt
            got = board.claim(sessions["alive"])
            if got is not None:
                break
            assert waited <= 3 * ttl + 0.3 + 1e-9, "the task is starved on an agent that never claims"
        store.close()
        assert got is not None or waited <= 3 * ttl + 0.3
