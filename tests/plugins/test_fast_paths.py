"""The faster default code paths keep their guarantees.

Each test pins down one of the changes made after profiling the harness
benchmarks (docs/bench/HARNESSES.md, "What we changed and why"): the
behaviour stays what it was, only the work per agent step went down.
No model API is called; every agent runs on the scripted model.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time

import pytest

from polis.kernel.loader import Harness
from polis.kernel.types import EV_TOOL_RESULT, AgentSpec, new_id
from polis.kernel import Tool


def run(coro):
    return asyncio.run(coro)


def harness(tmp_path, engram=None, keep=(), **kw):
    cfg = {"url": "mem://", "consolidate_every_s": 0}
    cfg.update(engram or {})
    patch = [{"id": "engram", "config": cfg}, {"id": "gst", "disable": True}]
    for pid in ("lex", "telemetry"):
        if pid not in keep:
            patch.append({"id": pid, "disable": True})
    patch.extend(kw.pop("patch", []))
    return Harness.from_profile("test", patches=[patch], workspace=str(tmp_path), read_files=False, **kw)


# -- ids -------------------------------------------------------------------------------------------

def test_new_id_format_and_uniqueness():
    ids = [new_id("ses") for _ in range(20_000)]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"ses_[0-9a-f]{12}", i) for i in ids)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_new_id_pool_is_not_shared_with_a_forked_child():
    # in a fresh single-threaded interpreter, so the fork itself is safe
    import subprocess
    import sys
    code = (
        "import os\n"
        "from polis.kernel.types import new_id\n"
        "new_id('x')\n"                                  # the parent's pool is filled
        "r, w = os.pipe()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.write(w, ' '.join(new_id('x') for _ in range(5)).encode()); os._exit(0)\n"
        "os.close(w); child = os.read(r, 4096).decode().split(); os.waitpid(pid, 0)\n"
        "parent = [new_id('x') for _ in range(5)]\n"
        "assert len(child) == 5 and not set(child) & set(parent), (child, parent)\n"
        "print('ok')\n")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


# -- session log -----------------------------------------------------------------------------------

def test_session_create_is_exclusive_and_cache_follows_open_files_limit(tmp_path):
    from polis.plugins.session import JsonlStore, SessionStore, default_max_open_files
    import resource
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    assert default_max_open_files() == max(128, min(16384, soft // 2))
    store = JsonlStore(str(tmp_path))
    assert store.max_open == default_max_open_files()
    ss = SessionStore(store)
    s = ss.create({"a": 1}, session_id="fixed")
    s.append("message/user", {"role": "user", "content": "hi"})
    with pytest.raises(ValueError):
        ss.create(session_id="fixed")             # live in this process
    ss2 = SessionStore(JsonlStore(str(tmp_path)))
    with pytest.raises(ValueError):
        ss2.create(session_id="fixed")            # only on disk: O_EXCL refuses it too
    assert [e.type for e in ss2.open("fixed").events()] == ["session/meta", "message/user"]


def test_session_handle_cache_evicts_oldest_idle_and_stays_correct(tmp_path):
    from polis.plugins.session import JsonlStore, SessionStore
    store = JsonlStore(str(tmp_path), max_open_files=8)
    ss = SessionStore(store)
    sessions = [ss.create({"i": i}) for i in range(40)]
    for rnd in range(3):
        for i, s in enumerate(sessions):
            s.append("message/user", {"role": "user", "content": f"{i}-{rnd}"})
    assert len(store._handles) <= 8
    fresh = SessionStore(JsonlStore(str(tmp_path)))
    for i, s in enumerate(sessions):
        evs = fresh.open(s.id).events()
        assert [e.seq for e in evs] == [1, 2, 3, 4]
        assert [e.data.get("content") for e in evs[1:]] == [f"{i}-{r}" for r in range(3)]


# -- system prompt ---------------------------------------------------------------------------------

def test_project_file_negative_cache_sees_a_new_file(tmp_path):
    from polis.plugins.system_prompt import Config, SystemPromptService
    from polis.testing import make_ctx

    async def go():
        ctx = await make_ctx()
        svc = SystemPromptService(ctx, Config())
        old = time.time() - 60
        os.utime(tmp_path, (old, old))            # an old directory: the cache may trust its mtime
        assert svc.read_project(str(tmp_path)) == (None, "")
        assert str(tmp_path) in svc._project_absent
        assert svc.read_project(str(tmp_path)) == (None, "")      # answered from the cache
        (tmp_path / "AGENTS.md").write_text("be brief")           # creating a file changes the dir mtime
        assert svc.read_project(str(tmp_path)) == ("AGENTS.md", "be brief")
        os.unlink(tmp_path / "AGENTS.md")
        assert svc.read_project(str(tmp_path)) == (None, "")
        # a directory changed in the last two seconds is never trusted
        (tmp_path / "x").write_text("")
        assert svc.read_project(str(tmp_path)) == (None, "")
        assert str(tmp_path) not in svc._project_absent
    run(go())


# -- telemetry -------------------------------------------------------------------------------------

def test_telemetry_compaction_still_masks_and_redacts():
    from polis.plugins.telemetry import compact
    out = compact({"api_key": "abc", "note": "use sk-ABCDEFGHIJKLMNOP now", "token": "t",
                   "Authorization": "Bearer abcdefghijklmnop", "n": 3, "f": 1.5, "ok": True,
                   "nested": {"password": "p", "text": "plain"}, 7: "x"})
    assert out["api_key"] == "***" and out["token"] == "***" and out["Authorization"] == "***"
    assert out["note"] == "use sk-*** now" and out["nested"] == {"password": "***", "text": "plain"}
    assert out["n"] == 3 and out["f"] == 1.5 and out["ok"] is True and out["7"] == "x"
    assert compact("Bearer abcdefghijklmnopq") == "Bea***"
    assert compact("x" * 50, max_chars=10).startswith("x" * 10 + "...[truncated 40")


# -- Engram: per-turn context cache, readable-only search, off-loop writes ------------------------

def _agent(ctx, name="w", **meta):
    a = ctx.agents.create(AgentSpec(name=name))
    a.meta.update(meta)
    return a


def test_context_cache_hits_until_something_readable_changes(tmp_path):
    async def go():
        async with harness(tmp_path, engram={"agent_caps": ["mem:read:task:*", "mem:read:run:*",
                                                             "mem:read:team:*", "mem:write:org"]}) as h:
            ctx, svc = h.ctx, h.ctx.engram
            org = _agent(ctx, "seed")
            svc.remember(org, "the invoice cutoff is the 25th", scope="org")
            a = _agent(ctx, **{"engram.query": "when is the invoice cutoff"})
            first = svc.context(a)
            assert "cutoff is the 25th" in first
            hits = svc.stats["context_cached"]
            assert svc.context(a) == first and svc.stats["context_cached"] == hits + 1
            # another agent's private record is invisible to `a`: still a hit
            other = _agent(ctx, "other")
            svc.remember(other, "my private invoice note", scope="agent")
            assert svc.context(a) == first and svc.stats["context_cached"] == hits + 2
            # a record `a` may read: recomputed, and it shows
            svc.remember(org, "the invoice cutoff moved to the 20th", scope="org")
            second = svc.context(a)
            assert "moved to the 20th" in second and svc.stats["context_cached"] == hits + 2
            # its own private scope counts too
            svc.remember(a, "I already checked the invoice cutoff", scope="agent")
            assert "already checked" in svc.context(a)
            # the cache is the same text a fresh recall gives
            svc.cfg.context_cache = False
            assert svc.context(a) == svc.context(a)
            fresh = svc.context(a)
            svc.cfg.context_cache = True
            a.meta.pop("engram.context_cache", None)
            assert svc.context(a) == fresh
    run(go())


def test_context_cache_expires_with_working_memory_ttl(tmp_path):
    async def go():
        async with harness(tmp_path, engram={"agent_caps": ["mem:write:org"]}) as h:
            ctx, svc = h.ctx, h.ctx.engram
            now = [1000.0]
            svc.engine.clock = lambda: now[0]
            seed = _agent(ctx, "seed")
            rec = svc.remember(seed, "the deploy window is open", scope="org")
            ids, args, kw = svc._write_args(seed, "the deploy freeze is on", None, None, "org", 0.5, (), None,
                                            None, None, (), (), None, True)
            svc.engine.remember(*args, **kw, ttl=5.0)
            a = _agent(ctx, **{"engram.query": "deploy window freeze"})
            assert "freeze is on" in svc.context(a)
            now[0] += 10                          # the working memory expires: no stale hit
            text = svc.context(a)
            assert "freeze is on" not in text and "window is open" in text
            assert rec.id
    run(go())


def test_wide_search_leaves_out_other_agents_private_scopes(tmp_path):
    async def go():
        async with harness(tmp_path, engram={"agent_caps": ["mem:read:task:*", "mem:write:org"]}) as h:
            ctx, svc = h.ctx, h.ctx.engram
            for i in range(30):                   # a swarm's private notes, all on the same words
                svc.remember(_agent(ctx, f"p{i}"), f"zebra report {i} private", scope="agent")
            svc.remember(_agent(ctx, "seed"), "zebra report shared with everyone", scope="org")
            t = _agent(ctx, "t", **{"engram.task": "t9"})
            svc.remember(t, "zebra report for task t9", scope="task")
            a = _agent(ctx, **{"engram.query": "zebra report"})
            actor = svc.actor(a)
            scopes = svc._readable_scopes(actor)
            assert scopes[0] == f"agent:{actor.agent_id}" and "org" in scopes and "task:t9" in scopes
            assert not any(s.startswith("agent:") for s in scopes[1:])
            hits, _ = svc.candidates(a, "zebra report")
            texts = {str(h.record.content) for h in hits}
            assert "zebra report shared with everyone" in texts and "zebra report for task t9" in texts
            assert not any("private" in t for t in texts)
            # with a capability that reaches other agents' scopes, everything is searched again
            svc.cfg.agent_caps = list(svc.cfg.agent_caps) + ["mem:read:agent:*"]
            svc.pump()
            assert svc._readable_scopes(svc.actor(a)) is None
    run(go())


def test_finish_episode_is_written_off_the_event_loop(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, svc = h.ctx, h.ctx.engram
            loop_thread = []
            orig = svc.engine.remember

            def spy(*a, **k):
                import threading
                loop_thread.append(threading.current_thread() is threading.main_thread())
                return orig(*a, **k)
            svc.engine.remember = spy

            async def pol(req):
                return "all done here"
            ctx.llm.register("w", pol)
            agents = [_agent(ctx) for _ in range(20)]
            res = await asyncio.gather(*(a.run("go") for a in agents))
            assert all(r.status == "completed" for r in res)
            assert loop_thread and not any(loop_thread)          # never on the loop's thread
            for a in agents:                                    # and recorded before run() returned
                rid = a.meta["engram.written"][-1]
                assert "all done here" in str(svc.engine.get(rid).content)
    run(go())


# -- identities: group commit ---------------------------------------------------------------------

def test_identity_requests_share_commits_and_fail_alone(tmp_path):
    from polis.identity import IdentityError, Session
    from polis.plugins import polis_core
    from polis.testing import make_ctx
    from tests.plugins.test_polis_core import FakeAgent

    async def go():
        root = await make_ctx()
        await root.plugin(polis_core.Plugin, polis_core.Config(db=str(tmp_path / "p.db")))
        p = root.polis
        lead = FakeAgent("lead", AgentSpec(name="lead", budget=1000.0))
        await p.identity_for(lead)
        before = p.identity_batches
        kids = [FakeAgent(f"k{i}", AgentSpec(name="kid", budget=1.0), parent=lead) for i in range(60)]
        bad = FakeAgent("bad", AgentSpec(name="kid", capabilities=["verify"]), parent=lead)   # would widen
        out = await asyncio.gather(*(p.identity_for(k) for k in kids[:30]), p.identity_for(bad),
                                   *(p.identity_for(k) for k in kids[30:]), return_exceptions=True)
        assert isinstance(out[30], IdentityError)
        good = out[:30] + out[31:]
        assert all(isinstance(s, Session) for s in good)
        assert len({s.agent_id for s in good}) == 60 and all(k.identity is s for k, s in zip(kids, good))
        assert p.identity_batches - before < 30                   # shared commits, not one per identity
        assert p.registry.get("bad") is None                      # the refused one left nothing behind
        for k in kids:                                            # every other one is in the store
            row = p.registry.get(k.id)
            assert row is not None and row["parent_id"] == "lead" and row["epoch"] == 1
        assert p.registry.get("lead")["reserved"] == pytest.approx(60.0)
        again = await asyncio.gather(p.identity_for(kids[0]), p.identity_for(kids[0]))
        assert again[0] is again[1] is kids[0].identity           # one identity per agent
        await root.dispose()
    run(go())


# -- resumable task runs ---------------------------------------------------------------------------

def _work_tool(calls):
    def work(a, inv):
        calls.append(a["task"])
        return f"{a['task']}:ok"
    return Tool("work", "Do the work.", {"type": "object", "properties": {"task": {"type": "string"}},
                                         "required": ["task"]}, work)


def _policy(gate=None):
    from polis.plugins.llm_scripted import user_text

    async def pol(req):
        results = [m.content for m in req.messages if m.role == "tool"]
        task = user_text(req).split()[-1]
        if not results:
            return {"tool": "work", "args": {"task": task}}
        if gate is not None:
            await gate.wait()                    # the holder "dies" while the model works
        return f"done {task}: {results[-1]}"
    return pol


def test_run_task_resumes_a_dead_holders_transcript_without_redoing_tools(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, polis = h.ctx, h.ctx.polis
            calls: list[str] = []
            ctx.tools.register(_work_tool(calls))
            gate = asyncio.Event()
            ctx.llm.register("job", _policy(gate))
            spec = AgentSpec(name="job", tools=["work"], max_steps=6, permission_preset="full-auto")
            await polis.post("t", {"x": 1}, task_id="T1")

            async def worker(name):
                shell = ctx.agents.create(AgentSpec(name=name))
                return await polis.identity_for(shell)
            wa, wb = await worker("wa"), await worker("wb")
            la = await polis.claim(wa)
            first = asyncio.ensure_future(polis.run_task(ctx.agents, ctx.sessions, wa, la, spec, "handle T1"))
            for _ in range(200):                  # until the tool result is in A's durable log
                await asyncio.sleep(0.01)
                if calls:
                    break
            await asyncio.sleep(0.05)
            first.cancel()                        # A dies after the tool, before its answer
            with pytest.raises(asyncio.CancelledError):
                await first
            assert calls == ["T1"]
            with polis.store.tx() as c:           # its lease runs out ...
                c.execute("UPDATE tasks SET lease_expires=? WHERE task_id='T1'", (polis.store.now() - 1,))
            lb = await polis.claim(wb)            # ... and B takes the task over
            assert lb.task_id == "T1" and lb.fence == la.fence + 1
            gate.set()
            res = await polis.run_task(ctx.agents, ctx.sessions, wb, lb, spec, "handle T1")
            assert res.status == "completed" and res.output == "done T1: T1:ok"
            assert calls == ["T1"]                # the tool was not called again
            ses = ctx.sessions.open(res.session_id)
            old_sid = ses.meta["resumed_from"]
            assert old_sid and old_sid != res.session_id
            tools = [e for e in ses.events() if e.type == EV_TOOL_RESULT]
            assert [t.data["content"] for t in tools] == ["T1:ok"]
            kinds = [(e["kind"], e["fence"]) for e in polis.journal.entries("T1")]
            assert kinds == [("session", la.fence), ("session", lb.fence)]
            # the dead holder's session is untouched by the successor
            assert ctx.sessions.open(old_sid).last_seq < ses.last_seq
            await polis.submit(wb, lb, res.output)
    run(go())


def test_run_task_does_not_resume_work_the_verifier_rejected(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, polis = h.ctx, h.ctx.polis
            calls: list[str] = []
            ctx.tools.register(_work_tool(calls))
            ctx.llm.register("job", _policy())
            spec = AgentSpec(name="job", tools=["work"], max_steps=6, permission_preset="full-auto")
            await polis.post("t", {}, task_id="T2")
            shell = ctx.agents.create(AgentSpec(name="w"))
            w = await polis.identity_for(shell)
            lease = await polis.claim(w)
            res = await polis.run_task(ctx.agents, ctx.sessions, w, lease, spec, "handle T2")
            await polis.submit(w, lease, res.output)
            await polis.verify({"t": lambda payload, result: (False, "wrong")})   # rejected
            lease2 = await polis.claim(w)
            assert lease2 is not None and lease2.task_id == "T2"
            res2 = await polis.run_task(ctx.agents, ctx.sessions, w, lease2, spec, "handle T2")
            assert res2.status == "completed" and calls == ["T2", "T2"]          # done again, from scratch
            assert not ctx.sessions.open(res2.session_id).meta.get("resumed_from")
    run(go())


def test_run_task_returns_a_finished_answer_without_a_model_call(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, polis = h.ctx, h.ctx.polis
            calls: list[str] = []
            ctx.tools.register(_work_tool(calls))
            model_calls = []
            pol = _policy()

            async def counting(req):
                model_calls.append(1)
                return await pol(req)
            ctx.llm.register("job", counting)
            spec = AgentSpec(name="job", tools=["work"], max_steps=6, permission_preset="full-auto")
            await polis.post("t", {}, task_id="T3")
            shell = ctx.agents.create(AgentSpec(name="w"))
            w = await polis.identity_for(shell)
            la = await polis.claim(w)
            res = await polis.run_task(ctx.agents, ctx.sessions, w, la, spec, "handle T3")
            n = len(model_calls)
            # the holder died after its run, before submitting
            with polis.store.tx() as c:
                c.execute("UPDATE tasks SET lease_expires=? WHERE task_id='T3'", (polis.store.now() - 1,))
            lb = await polis.claim(w)
            res2 = await polis.run_task(ctx.agents, ctx.sessions, w, lb, spec, "handle T3")
            assert res2.output == res.output == "done T3: T3:ok"
            assert len(model_calls) == n and calls == ["T3"]
    run(go())


def test_orchestrator_workers_journal_their_sessions(tmp_path):
    async def go():
        async with harness(tmp_path) as h:
            ctx, polis = h.ctx, h.ctx.polis

            def worker(req):
                from polis.plugins.llm_scripted import user_text
                return "did " + user_text(req).split("TASK ")[1].split()[0]
            ctx.llm.register("doer", worker)
            ctx.agents.register_preset(AgentSpec(name="doer", tools=[]))
            tasks = [{"id": f"t{i}", "title": f"t{i}", "instructions": f"TASK t{i}"} for i in range(4)]
            rep = await ctx.orchestrator.run("jobs", workers=2, worker="doer", tasks=tasks, run_id="rj",
                                             checks={"task": lambda payload, result: (True, "ok")})
            assert rep["done"] == 4
            rows = [r for r in await polis.tasks() if r["state"] == "done"]
            assert len(rows) == 4
            for row in rows:
                sess = [e for e in polis.journal.entries(row["task_id"]) if e["kind"] == "session"]
                assert len(sess) == 1
                sid = sess[0]["body"]["session_id"]
                assert ctx.sessions.exists(sid)
                assert row["result"]["session"] == sid
    run(go())


def test_telemetry_fast_encoding_matches_compact_exactly():
    import random
    from polis.plugins.telemetry import compact, compact_json
    rng = random.Random(7)
    keys = ["a", "api_key", "token", "key", "Token", "keys", "input_tokens", "x", "password", "note", "KEY"]

    def key():
        if rng.random() < 0.1:
            return rng.choice([3, True, None, 2.5])
        k = rng.choice(keys)
        return k if rng.random() < .5 else k + str(rng.randint(0, 3))

    def value(d=0):
        r = rng.random()
        if d > 9 or r < 0.35:
            return rng.choice([None, True, False, 1, -3, 2.5, float("nan"), float("inf"), "", "x" * rng.randint(0, 2100),
                               "use sk-ABCDEFGHIJKLMNOPQ", "Bearer abcdefghijklmnopq", "plain, text", "ключ",
                               (1, 2), b"by", 'a\n"q"\\'])
        n = rng.randint(0, 220 if d == 0 and rng.random() < .05 else 4)
        if r < 0.7:
            return {key(): value(d + 1) for _ in range(n)}
        return [value(d + 1) for _ in range(n)]

    for _ in range(1500):
        o = value()
        for mc in (2000, 10, 0):
            assert compact_json(o, mc) == json.dumps(compact(o, mc), ensure_ascii=False, default=str)
    # and a whole trace line, as record() writes it
    from polis.plugins.telemetry import Telemetry
    t = Telemetry("/dev/null", "run1", clock=lambda: 12.3456789)
    t.record("session/event", {"session_id": "s", "data": {"content": "hi", "usage": {"input_tokens": 3}}})
    assert json.loads(t._buffer[-1]) == {"ts": 12.345679, "kind": "session/event", "run": "run1",
                                         "data": {"session_id": "s", "data": {"content": "hi",
                                                                              "usage": {"input_tokens": 3}}}}
    assert t._buffer[-1] == json.dumps(json.loads(t._buffer[-1]), ensure_ascii=False)


def test_session_line_encoding_is_byte_identical_to_asdict_dumps():
    from dataclasses import dataclass as _dc
    from polis.kernel.types import SessionEvent, Usage
    from polis.plugins.session import _dumps, _encode_event

    @_dc
    class Box:
        n: int

    cases = [{}, {"content": "héllo \"q\" \\ \n", "n": 1, "f": 0.1, "none": None, "l": [1, (2, 3)], 4: "int key"},
             {"usage": Usage(1, 2, 0, 0.5), "x": [Box(3)]}, {"s": {1, 2}}, {"nested": {"deep": [{"a": [[]]}]}}]
    plain = [True, True, False, True, True]          # dataclasses inside take the old path
    for data, fast in zip(cases, plain):
        ev = SessionEvent("message/user", data, "ses_1", 7, 123.456789, "ev_abc")
        line, data_json = _encode_event(ev)
        assert line == _dumps(ev.to_dict())
        assert (data_json is not None) == fast


def test_telemetry_trace_of_session_events_is_unchanged_by_the_shortcut(tmp_path):
    from polis.plugins.session import JsonlStore, SessionStore
    from polis.plugins.telemetry import Telemetry
    fast = Telemetry(str(tmp_path / "a.jsonl"), "r", clock=lambda: 1.0)
    slow = Telemetry(str(tmp_path / "b.jsonl"), "r", clock=lambda: 1.0)
    ss = SessionStore(JsonlStore(str(tmp_path / "s")))
    s = ss.create({"title": "t"})
    payloads = [{"role": "user", "content": "hi"}, {"content": "x" * 3000}, {"api_key": "k", "content": "c"},
                {"content": "use sk-ABCDEFGHIJKLMNOPQRS"}, {"usage": {"input_tokens": 3}, "content": ""}]
    seen = []
    ss.ctx = type("Ctx", (), {"emit": lambda self, name, ev: seen.append(ev)})()
    for d in payloads:
        ev = s.append("message/user", d)
        assert seen[-1] is ev and not hasattr(ev, "_data_json")   # only kept while listeners run
    for ev, d in zip(seen, payloads):
        ev._data_json = json.dumps(ev.data, ensure_ascii=False)
        fast.on_session_event(ev)
        ev2 = type(ev)(ev.type, ev.data, ev.session_id, ev.seq, ev.ts, ev.id)   # no encoded copy attached
        slow.on_session_event(ev2)
    assert fast._buffer == slow._buffer and len(fast._buffer) == len(payloads)


def test_identity_remaining_budget_cache_follows_every_change(tmp_path):
    from polis.board import Board
    from polis.identity import Registry
    from polis.store import Store
    store = Store(str(tmp_path / "p.db"))
    reg = Registry(store)
    root = reg.create_root("r", ["spawn", "task:*"], 100.0)
    s = reg.wake(root)
    assert reg.remaining(root) == 100.0
    assert reg.remaining(root) == 100.0                       # from memory now
    reg.spawn(s, "c", ["task:*"], 30.0)                       # a reservation: seen at once
    assert reg.remaining(root) == 70.0
    board = Board(store, reg, lease_ttl=30.0)
    board.post("t", {}, task_id="T")
    lease = board.claim(s)
    board.submit(s, lease, {"ok": 1}, cost=5.0)               # a charge inside the board's transaction
    assert reg.remaining(root) == 65.0
    try:                                                      # a rolled-back change leaves the cache alone
        with store.tx() as c:
            c.execute("UPDATE identities SET spent = spent + 50 WHERE agent_id=?", (root,))
            reg._touched(root)
            raise RuntimeError("abort")
    except RuntimeError:
        pass
    assert reg.remaining(root) == 65.0
    # a change made behind the registry's back (another process) shows within budget_cache_s
    with store.tx() as c:
        c.execute("UPDATE identities SET spent = spent + 15 WHERE agent_id=?", (root,))
    reg.budget_cache_s = 0.0
    assert reg.remaining(root) == 50.0
    other = Registry(store)                                   # another registry on the same file
    other.spawn(s, "c2", ["task:*"], 10.0)
    reg.budget_cache_s = 3600.0
    assert reg.remaining(root) == 40.0
    assert reg.remaining("nobody") is None


def test_bulk_spawn_writes_what_one_by_one_spawns_write(tmp_path):
    from polis.plugins import polis_core
    from polis.testing import make_ctx
    from tests.plugins.test_polis_core import FakeAgent

    def kids(lead):
        out = [FakeAgent(f"k{i}", AgentSpec(name="kid", budget=float(1 + i % 3)), parent=lead) for i in range(20)]
        out.append(FakeAgent("frac", AgentSpec(name="kid"), parent=lead))                 # half of what is left
        out.append(FakeAgent("wide", AgentSpec(name="kid", capabilities=["verify"]), parent=lead))
        out.append(FakeAgent("huge", AgentSpec(name="kid", budget=1e6), parent=lead))
        out.append(FakeAgent("seed", AgentSpec(name="kid", budget=1.0, meta={"seed": True}), parent=lead))
        out.append(FakeAgent("narrow", AgentSpec(name="kid", budget=1.0, capabilities=["task:x"]), parent=lead))
        return out

    async def build(db, bulk):
        root = await make_ctx()
        await root.plugin(polis_core.Plugin, polis_core.Config(db=str(db)))
        p = root.polis
        lead = FakeAgent("lead", AgentSpec(name="lead", budget=100.0))
        await p.identity_for(lead)
        reqs = [(k, lead.identity) for k in kids(lead)]
        if bulk:
            res = await asyncio.to_thread(p._identity_batch_sync, reqs)
        else:
            res = []
            for r in reqs:
                res.extend(await asyncio.to_thread(p._identity_batch_sync, [r]))   # one at a time
        conn = p.store._conn()
        idents = [tuple(r) for r in conn.execute(
            "SELECT agent_id, parent_id, role, caps, budget, spent, reserved, depth, deadline, epoch, status"
            " FROM identities ORDER BY agent_id")]
        keys = [tuple(r) for r in conn.execute("SELECT agent_id, epoch FROM epoch_keys ORDER BY agent_id, epoch")]
        evs = [tuple(r) for r in conn.execute("SELECT kind, agent_id, epoch, detail FROM events ORDER BY id")]
        shape = [(type(e).__name__ if e else None, s.agent_id if s else None,
                  sorted(s.caps) if s else None, s.epoch if s else None) for s, e in res]
        rem = {k: p.registry.remaining(k) for k, *_ in idents}
        await root.dispose()
        return idents, keys, evs, shape, rem

    async def go():
        one = await build(tmp_path / "one.db", bulk=False)
        many = await build(tmp_path / "many.db", bulk=True)
        assert one == many
        failed = [i for i, x in enumerate(one[3]) if x[0] == "IdentityError"]
        assert failed == [21, 22, 23]          # widening caps, over budget, memory:seed not held by the lead
        assert one[3][20][0] is None and one[3][24][0] is None   # the fraction and the narrowed one were made
    run(go())
