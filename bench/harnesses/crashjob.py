"""The 200-task job the crash benchmark kills and restarts.

    python -m bench.harnesses.crashjob <framework> --dir D [--tasks 200] [--conc 8] [--latency 0.02]

Each task is one agent run (model -> ``work`` tool -> model). The tool
appends one fsynced line to ``D/effects.log`` (see ``common.work``), which
stands for an external side effect; a task with two lines was done twice.
At the end the job writes ``D/results.json`` ({task: final answer}) read
back from the framework's own durable state where it has one.

Run the same command again after a SIGKILL and it resumes with whatever the
framework offers:

* polis: the Polis board (SQLite in D/.polis) with leases. Tasks are posted
  once with fixed ids; each of ``conc`` workers has a Polis identity, claims
  a task (lease, fencing number), runs a Polis agent under ``keep_alive``
  heartbeats with ``polis.run_task`` (the run's session id goes into the
  task journal), and submits; a verifier loop settles submissions. After a
  crash the dead process's leases expire (lease_ttl) and are reclaimed; the
  new holder continues the dead holder's transcript from the durable session
  log, so a tool whose result was logged is not run again.
* langgraph: ``create_react_agent`` with a durable checkpointer
  (lg_filesaver.FileLogSaver), one thread per task. On start each thread is
  inspected: finished -> skipped, interrupted -> resumed with
  ``ainvoke(None, config)``, never started -> started.
* opencode: OpenCode's own session storage (on disk under D/opencode); on start
  the application inspects each task's session (see ``opencode_job``): finished
  -> skipped, tool result logged but no answer -> continued in the same session,
  otherwise started again.
* dsh: DeepSeek Harness's own session logs (JSONL on disk under D/dsh), one session per
  task, with the same three cases as opencode (see ``dsh_job``).
* autogen, agents, crewai, plain: no built-in durable task execution, so a
  restart runs the whole job again.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import warnings

from .common import expected_output, install_net_guard, prompt_for

LEASE_TTL = 2.0       # Polis lease; the default is 30 s (sized for real model calls)


def _write_results(d: str, results: dict, info: dict) -> None:
    tmp = os.path.join(d, "results.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"results": results, "info": info}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(d, "results.json"))


def _log(d: str, **ev) -> None:
    with open(os.path.join(d, "runlog.jsonl"), "a") as f:
        f.write(json.dumps({"t": time.time(), "pid": os.getpid(), **ev}) + "\n")


# -- Polis -------------------------------------------------------------------------------

async def polis_job(d: str, tasks: list[str], conc: int, latency: float) -> dict:
    from polis.kernel import Tool
    from polis.kernel.types import AgentSpec
    from polis.sdk import Polis
    from .common import decide, sleep_latency, work
    from polis.plugins.llm_scripted import user_text

    patches = [[{"id": "polis_core", "config": {"lease_ttl": LEASE_TTL}}]]
    async with Polis(profile="test", workspace=d, patches=patches, yes=True) as p:
        ctx = p.ctx
        polis = ctx.polis

        async def policy(req):
            await sleep_latency(latency)
            kind, out = decide(user_text(req), [m.content for m in req.messages if m.role == "tool"])
            return out if kind == "final" else {"tool": out[0], "args": out[1]}

        ctx.llm.register("job", policy)
        ctx.tools.register(Tool("work", "Do the work.", {"type": "object", "properties": {
            "task": {"type": "string"}, "i": {"type": "integer"}}, "required": ["task", "i"]},
            lambda a, inv: work(a["task"], a["i"])))
        spec = AgentSpec(name="job", tools=["work"], max_steps=10, permission_preset="full-auto")

        existing = {t["task_id"] for t in await polis.tasks()}
        posted = 0
        for t in tasks:
            if t not in existing:
                await polis.post("bench.task", {"task": t}, task_id=t)
                posted += 1
        done_before = len(await polis.results(tasks))
        _log(d, ev="start", fw="polis", posted=posted, already_done=done_before)

        def check(payload, result):
            ok = result == expected_output(payload["task"])
            return ok, "matches" if ok else "wrong"

        stop = asyncio.Event()

        async def verifier():
            while not stop.is_set():
                await polis.verify({"bench.task": check})
                if len(await polis.results(tasks)) == len(tasks):
                    stop.set()
                    break
                await asyncio.sleep(0.05)

        stats = {"runs": 0, "lost_lease": 0, "submit_rejected": 0, "resumed": 0}

        async def worker(w: int):
            shell = ctx.agents.create(AgentSpec(name="job-worker"), session=ctx.sessions.create(meta={}))
            ident = await polis.identity_for(shell)
            while not stop.is_set():
                lease = await polis.claim(ident, ["bench.task"])
                if lease is None:
                    await asyncio.sleep(0.05)
                    continue
                task = lease.payload["task"] if isinstance(lease.payload, dict) else lease.payload
                async with polis.keep_alive(ident, lease) as ka:
                    # run_task records the run's session in the task journal and,
                    # when an earlier holder died mid-task, continues its transcript
                    # (a tool whose result was logged is not called again)
                    res = await polis.run_task(ctx.agents, ctx.sessions, ident, lease, spec, prompt_for(task),
                                               workspace=d)
                    stats["runs"] += 1
                    stats["resumed"] += bool(res.session_id and ctx.sessions.open(res.session_id).meta
                                             .get("resumed_from"))
                    if ka.lost:
                        stats["lost_lease"] += 1
                        continue
                    cur = ka.lease
                try:
                    await polis.submit(ident, cur, res.output)
                except Exception:
                    stats["submit_rejected"] += 1

        await asyncio.gather(verifier(), *(worker(i) for i in range(conc)))
        results = await polis.results(tasks)
        return {"results": results, "info": {"posted": posted, "already_done": done_before, **stats}}


# -- LangGraph ---------------------------------------------------------------------------

async def langgraph_job(d: str, tasks: list[str], conc: int, latency: float) -> dict:
    from .fw_langgraph import Adapter
    from .lg_filesaver import FileLogSaver
    saver = FileLogSaver(os.path.join(d, "checkpoints.log"))
    a = Adapter()
    await a.start(latency, checkpointer=saver)
    sem = asyncio.Semaphore(conc)
    counts = {"skipped_done": 0, "resumed": 0, "started": 0}

    async def one(t: str):
        cfg = {"configurable": {"thread_id": t}}
        async with sem:
            st = await a.agent.aget_state(cfg)
            # finished = a checkpoint with nothing left to run. `st.next` alone is
            # not enough: a step whose writes were saved but whose following
            # checkpoint was not shows next=() with a pending task in st.tasks
            # (our first version missed this and reported one wrong answer).
            if st.values.get("messages") and not st.next and not st.tasks:
                counts["skipped_done"] += 1
                return
            if st.next or st.tasks:                        # interrupted mid-run: resume from the checkpoint
                counts["resumed"] += 1
                await a.agent.ainvoke(None, config={**cfg, "recursion_limit": 20})
            else:
                counts["started"] += 1
                await a.agent.ainvoke({"messages": [("user", prompt_for(t))]}, config={**cfg, "recursion_limit": 20})

    _log(d, ev="start", fw="langgraph", replayed_frames=saver.replayed)
    await asyncio.gather(*(one(t) for t in tasks))
    results = {}
    for t in tasks:
        st = await a.agent.aget_state({"configurable": {"thread_id": t}})
        msgs = st.values.get("messages") or []
        if msgs and not st.next and not st.tasks:
            results[t] = msgs[-1].content
    saver.close()
    return {"results": results, "info": counts}


# -- OpenCode --------------------------------------------------------------------------------

async def opencode_job(d: str, tasks: list[str], conc: int, latency: float) -> dict:
    """OpenCode keeps every session (messages, tool calls and results) in its own
    storage on disk (here under D/opencode). It has no notion of a job, so, as for
    LangGraph, the application decides what to do with each task's session on
    start: a session whose last assistant message finished with text -> done,
    skipped; one whose ``work`` call completed but has no final answer ->
    continued in the same session with a new prompt (the model sees the logged
    tool result and does not call the tool again); anything else (no session, or a
    tool call that never completed) -> the task starts again in a new session."""
    from .fw_opencode import Adapter
    a = Adapter()
    await a.start(latency, root=os.path.join(d, "opencode"))
    by_title: dict = {}
    for s in await a.oc.request("list"):
        by_title.setdefault(s["title"], []).append(s["id"])
    counts = {"skipped_done": 0, "continued": 0, "started": 0, "restarted_incomplete_tool": 0}
    sem = asyncio.Semaphore(conc)
    final: dict = {}

    def finished(msgs) -> str | None:
        last = msgs[-1] if msgs else None
        if last and last["role"] == "assistant" and last.get("finish") == "stop" and not last.get("error") \
                and last.get("text"):
            return last["text"]
        return None

    async def one(t: str):
        title = f"task {t}"
        async with sem:
            for sid in by_title.get(title, []):
                msgs = await a.oc.request("messages", sessionID=sid)
                txt = finished(msgs)
                if txt is not None:
                    counts["skipped_done"] += 1
                    final[t] = txt
                    return
                tool_done = any(x.get("status") == "completed" for m in msgs for x in m.get("tools") or [])
                if tool_done:
                    counts["continued"] += 1
                    r = await a.oc.request("continue", sessionID=sid, agent="bench", text="Continue the task.")
                    final[t] = r["text"]
                    return
                counts["restarted_incomplete_tool"] += 1
            counts["started"] += 1
            r = await a.oc.request("run", title=title, agent="bench", text=prompt_for(t))
            final[t] = r["text"]

    _log(d, ev="start", fw="opencode", sessions_found=sum(len(v) for v in by_title.values()))
    await asyncio.gather(*(one(t) for t in tasks))
    await a.stop()
    return {"results": final, "info": {**counts, "network": a.network}}


# -- DeepSeek Harness -------------------------------------------------------------------------

def _dsh_session_state(root: str, sid: str) -> tuple[str, str]:
    """What a session's own log (``session.v4.jsonl``) says: ("none"|"done"|"tool_done"|"partial", answer)."""
    import glob
    paths = glob.glob(os.path.join(root, "dsh", "sessions", "*", sid, "session.*.jsonl"))
    if not paths:
        return "none", ""
    answer, results, ended = "", 0, False
    with open(paths[0], encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except ValueError:                         # a line cut short by the kill
                continue
            kind, data = ev.get("type"), ev.get("data") or {}
            if kind == "assistant/message":
                answer = "".join(b.get("text", "") for b in (data.get("message") or {}).get("content") or []
                                 if b.get("type") == "text")
            elif kind == "tool/result":
                results += 1
            elif kind == "turn/end":
                ended = (data.get("reason") or {}).get("kind") == "completed"
    if ended and answer:
        return "done", answer
    return ("tool_done" if results else "partial"), ""


async def dsh_job(d: str, tasks: list[str], conc: int, latency: float) -> dict:
    """DeepSeek Harness appends every session event to a JSONL log and can resume a session a dead
    runtime left (``resumeSession``). It has no notion of a job, so, as for LangGraph and OpenCode,
    the application decides per task on start: the session's log ends in a completed turn ->
    skipped; the ``work`` call's result is logged but no answer -> resumed and continued (the model
    sees the logged result); no session, or a call without a result -> a new session."""
    from .fw_dsh import Adapter
    root = os.path.join(d, "dsh-root")
    first = not os.path.isdir(root)
    a = Adapter()
    await a.start(latency, root=root)
    counts = {"skipped_done": 0, "continued": 0, "started": 0, "restarted_incomplete_tool": 0}
    sem = asyncio.Semaphore(conc)
    final: dict = {}

    async def one(t: str):
        async with sem:
            sid, state = f"task-{t}", "none"
            if not first:
                state, answer = _dsh_session_state(root, sid)
                if state == "done":
                    counts["skipped_done"] += 1
                    final[t] = answer
                    return
                if state == "tool_done":
                    counts["continued"] += 1
                    final[t] = (await a._run("resume", sessionID=sid, text="Continue the task."))["text"]
                    return
                if state == "partial":
                    counts["restarted_incomplete_tool"] += 1
                    sid = f"task-{t}-again-{os.getpid()}"
            counts["started"] += 1
            final[t] = (await a._run("run", sessionID=sid, text=prompt_for(t)))["text"]

    _log(d, ev="start", fw="dsh", first=first)
    await asyncio.gather(*(one(t) for t in tasks))
    await a.stop()
    return {"results": final, "info": {**counts, "network": a.network}}


# -- no built-in recovery ----------------------------------------------------------------

async def rerun_job(fw: str, d: str, tasks: list[str], conc: int, latency: float) -> dict:
    from .worker import make_adapter
    a = make_adapter(fw)
    await a.start(latency)
    sem = asyncio.Semaphore(conc)
    results = {}

    async def one(t: str):
        async with sem:
            results[t] = await a.run_agent(t)

    _log(d, ev="start", fw=fw)
    await asyncio.gather(*(one(t) for t in tasks))
    await a.stop()
    return {"results": results, "info": {"reran_all": True}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("framework")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tasks", type=int, default=200)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--latency", type=float, default=0.02)
    a = ap.parse_args(argv)
    install_net_guard()
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    os.environ["BENCH_EFFECTS"] = os.path.join(a.dir, "effects.log")
    tasks = [f"T{i:03d}" for i in range(a.tasks)]
    t0 = time.time()
    if a.framework == "polis":
        out = asyncio.run(polis_job(a.dir, tasks, a.conc, a.latency))
    elif a.framework == "langgraph":
        out = asyncio.run(langgraph_job(a.dir, tasks, a.conc, a.latency))
    elif a.framework == "opencode":
        out = asyncio.run(opencode_job(a.dir, tasks, a.conc, a.latency))
    elif a.framework == "dsh":
        out = asyncio.run(dsh_job(a.dir, tasks, a.conc, a.latency))
    else:
        out = asyncio.run(rerun_job(a.framework, a.dir, tasks, a.conc, a.latency))
    out["info"]["seconds"] = time.time() - t0
    _write_results(a.dir, out["results"], out["info"])
    _log(d=a.dir, ev="finish", seconds=out["info"]["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
