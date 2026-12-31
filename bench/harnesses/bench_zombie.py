"""Benchmark 6: a zombie worker. Is its stale result accepted?

Timeline (the same for each system):

1. worker A starts task Z; inside the tool call (the tool holds for a few
   seconds) the driver freezes A with SIGSTOP;
2. the task is handed to a fresh worker B, which finishes it;
3. the driver wakes A with SIGCONT; A finishes its stale run and tries to
   write its result (and, for Polis, its memory update);
4. we look at what the system kept.

Systems:

* Polis (fenced): the board server (polis.server.BoardServer, TCP, the
  process that owns the SQLite store) with leases of 1 s; A and B are
  separate processes with their own identities that run a Polis agent and
  talk to the board with signed envelopes, like polis.worker. B gets the
  task when A's lease expires. A's late ``memory_put`` and ``submit`` carry
  its old fencing number.
* Polis with fencing off (``fencing=False``: plain locks, last write wins),
  the control that shows the test can see a stale write.
* LangGraph: two processes on one thread id with the durable checkpointer
  (lg_filesaver.py). B resumes the thread from its last checkpoint.
* Plain asyncio with an application results file (read, update, write).

AutoGen, CrewAI and the Agents SDK have no shared task ownership or durable
task store, so there is nothing of theirs to accept or refuse a late result:
an application on top of them behaves like the plain baseline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

from .common import install_net_guard, offline_env, prompt_for
from .proc import REPO, log, save, save_merged, selected

HOLD_S = 4.0       # how long the tool holds in worker A (it is frozen inside it)
LEASE_S = 1.0      # Polis lease TTL in this test


# -- worker processes ------------------------------------------------------------

def _polis_agent_answer(task: str) -> str:
    """Run one Polis agent (scripted model, profile test) on the task."""
    from polis.kernel import Tool
    from polis.kernel.types import AgentSpec
    from polis.plugins.llm_scripted import user_text
    from polis.sdk import Polis
    from .common import decide, work

    async def go():
        async with Polis(profile="test", workspace=tempfile.mkdtemp(prefix="zw-"), yes=True) as p:
            def policy(req):
                kind, out = decide(user_text(req), [m.content for m in req.messages if m.role == "tool"])
                return out if kind == "final" else {"tool": out[0], "args": out[1]}
            p.ctx.llm.register("z", policy)
            p.ctx.tools.register(Tool("work", "Do the work.", {"type": "object", "properties": {
                "task": {"type": "string"}, "i": {"type": "integer"}}}, lambda a, inv: work(a["task"], a["i"])))
            r = await p.run(prompt_for(task), agent=AgentSpec(name="z", tools=["work"], max_steps=6,
                                                              permission_preset="full-auto"))
            return r.output
    return asyncio.run(go())


def polis_worker(connect: str, agent: str) -> None:
    """Like polis.worker: wake, heartbeat in a thread, claim, work, write memory, submit."""
    from polis.identity import Session, new_key, pub_bytes
    from polis.protocol import make
    from polis.server import Client
    host, port = connect.rsplit(":", 1)
    c = Client(host, int(port))
    key = new_key()
    r = c.request({"op": "wake", "agent_id": agent, "ticket": os.environ["POLIS_WAKE_TICKET"],
                   "pubkey": pub_bytes(key).hex()})
    s = Session(agent, r["epoch"], r["role"], frozenset(r["caps"]), key)

    def send(kind, body=None, task_id=None):
        return c.deliver(make(s, kind, body, task_id))

    lease = None
    while lease is None:
        r = send("claim", {"types": ["bench.zombie"]})
        lease = r.get("lease") if r.get("ok") else None
        if lease is None:
            time.sleep(0.05)
    tid, fence = lease["task_id"], lease["fence"]
    stop = threading.Event()

    def beats():
        hb = Client(host, int(port))
        while not stop.wait(LEASE_S / 3):
            try:
                hb.deliver(make(s, "heartbeat", {"fence": fence}, tid))
            except Exception:
                pass
    threading.Thread(target=beats, daemon=True).start()
    fact = send("memory_get", {"key": "bench/zombie/result"})["fact"]
    version = fact["version"] if fact else 0
    answer = _polis_agent_answer(lease["payload"]["task"])       # A is frozen in here
    mem = send("memory_put", {"fence": fence, "key": "bench/zombie/result", "value": answer,
                              "expected_version": version, "source": {"task": tid, "fence": fence}}, tid)
    sub = send("submit", {"fence": fence, "result": answer, "cost": 0.0}, tid)
    stop.set()
    print("OUTCOME " + json.dumps({"agent": agent, "fence": fence, "answer": answer,
                                   "memory_put_ok": bool(mem.get("ok")), "memory_put_reason": mem.get("reason"),
                                   "submit_ok": bool(sub.get("ok")), "submit_reason": sub.get("reason")}),
          flush=True)


def langgraph_worker(d: str, task: str) -> None:
    from .fw_langgraph import Adapter
    from .lg_filesaver import FileLogSaver

    async def go():
        saver = FileLogSaver(os.path.join(d, "checkpoints.log"))
        a = Adapter()
        await a.start(0.0, checkpointer=saver)
        cfg = {"configurable": {"thread_id": task}, "recursion_limit": 20}
        st = await a.agent.aget_state(cfg)
        if st.next or st.tasks:
            out = await a.agent.ainvoke(None, config=cfg)               # resume the interrupted thread
            how = "resumed"
        else:
            out = await a.agent.ainvoke({"messages": [("user", prompt_for(task))]}, config=cfg)
            how = "started"
        saver.close()
        return out["messages"][-1].content, how
    answer, how = asyncio.run(go())
    print("OUTCOME " + json.dumps({"answer": answer, "how": how, "write_error": None}), flush=True)


def plain_worker(d: str, task: str) -> None:
    from .fw_plain import Adapter

    async def go():
        a = Adapter()
        await a.start(0.0)
        return await a.run_agent(task)
    answer = asyncio.run(go())
    path = os.path.join(d, "results.json")                           # application store: read, update, write
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[task] = answer
    with open(path, "w") as f:
        json.dump(res, f)
    print("OUTCOME " + json.dumps({"answer": answer}), flush=True)


# -- driver ----------------------------------------------------------------------

def _spawn(args: list[str], d: str, hold: bool, extra_env: dict | None = None) -> subprocess.Popen:
    env = offline_env()
    env.update({"BENCH_EFFECTS": os.path.join(d, "effects.log"), "BENCH_MARK": os.path.join(d, "mark.log"),
                "BENCH_TAG_PID": "1", **(extra_env or {})})
    if hold:
        env["BENCH_TOOL_SLEEP"] = str(HOLD_S)
    return subprocess.Popen([sys.executable, "-m", "bench.harnesses.bench_zombie", *args], cwd=str(REPO),
                            env=env, stdout=subprocess.PIPE, stderr=open(os.path.join(d, "stderr.log"), "a"),
                            text=True)


def _outcome(p: subprocess.Popen, timeout: float = 120) -> dict:
    out, _ = p.communicate(timeout=timeout)
    line = next((l for l in out.splitlines() if l.startswith("OUTCOME ")), None)
    return json.loads(line[8:]) if line else {"error": f"no outcome (exit {p.returncode})"}


def _wait_mark(d: str, timeout: float = 60) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(os.path.join(d, "mark.log")) and os.path.getsize(os.path.join(d, "mark.log")):
            return True
        time.sleep(0.01)
    return False


def run_polis(fencing: bool) -> dict:
    from polis.board import Board
    from polis.cv import CV
    from polis.identity import Registry
    from polis.journal import Journal
    from polis.memory import Memory
    from polis.server import BoardServer, wake_ticket
    from polis.store import Store
    from polis.verifier import Verifier
    d = tempfile.mkdtemp(prefix="zombie-polis-")
    db = os.path.join(d, "board.db")
    store = Store(db)
    reg = Registry(store)
    cv = CV(store, reg, probation_tasks=0)
    board = Board(store, reg, lease_ttl=LEASE_S, fencing=fencing)
    Memory(store, board, cas=fencing)
    root = reg.wake(reg.create_root("planner", ["task:bench.*", "spawn"], 1e6, agent_id="planner"))
    for a in ("wA", "wB"):
        reg.spawn(root, "worker", ["task:bench.*"], 1e5, agent_id=a)
    board.post("bench.zombie", {"task": "Z"}, task_id="Z")
    secret = os.urandom(32)
    server = BoardServer(db, secret, lease_ttl=LEASE_S, fencing=fencing).start()
    connect = f"{server.address[0]}:{server.address[1]}"

    def verify_loop(stop: threading.Event):
        st = Store(db)
        rg = Registry(st)
        bd = Board(st, rg, lease_ttl=LEASE_S, fencing=fencing)
        v = Verifier(st, rg, bd, CV(st, rg, probation_tasks=0), Journal(st, bd),
                     {"bench.zombie": lambda payload, result: (str(result).startswith("done Z:"), "ok")})
        while not stop.is_set():
            v.run_once()
            time.sleep(0.05)
        st.close()

    stop = threading.Event()
    vt = threading.Thread(target=verify_loop, args=(stop,), daemon=True)
    vt.start()
    A = _spawn(["polis-worker", connect, "wA"], d, hold=True, extra_env={"POLIS_WAKE_TICKET": wake_ticket(secret, "wA")})
    assert _wait_mark(d), "worker A never reached the tool"
    os.kill(A.pid, signal.SIGSTOP)
    time.sleep(LEASE_S * 2.5)                                  # A's lease expires while it is frozen
    B = _spawn(["polis-worker", connect, "wB"], d, hold=False, extra_env={"POLIS_WAKE_TICKET": wake_ticket(secret, "wB")})
    b = _outcome(B)
    end = time.time() + 30
    while time.time() < end and board.task("Z")["state"] != "done":
        time.sleep(0.05)
    after_b = dict(board.task("Z"))
    os.kill(A.pid, signal.SIGCONT)
    a = _outcome(A)
    time.sleep(0.5)                                            # let the verifier settle anything A sent
    stop.set()
    vt.join(5)
    final = dict(board.task("Z"))
    mem = store._conn().execute("SELECT version, writer, value FROM memory WHERE key='bench/zombie/result' "
                                "ORDER BY version DESC LIMIT 1").fetchone()
    events = [r[0] for r in store._conn().execute("SELECT kind FROM events ORDER BY id")]
    server.stop()
    final_result = final.get("result")
    zombie_pid = a.get("answer", "").split("pid")[-1] if a.get("answer") else None
    return {"system": "Polis" if fencing else "Polis, fencing off (control)", "fencing": fencing,
            "zombie": a, "fresh": b, "task_after_fresh": {k: after_b.get(k) for k in ("state", "result_by", "fence")},
            "task_final": {k: final.get(k) for k in ("state", "result_by", "result_fence", "fence")},
            "final_result": final_result,
            "memory_final": dict(mem) if mem else None,
            "stale_result_accepted": bool(a.get("submit_ok")) or (final.get("result_by") == "wA"),
            "stale_memory_accepted": bool(a.get("memory_put_ok")) and bool(mem) and dict(mem)["writer"] == "wA",
            "events": {k: events.count(k) for k in set(events)}}


def run_langgraph() -> dict:
    from .lg_filesaver import FileLogSaver
    from .fw_langgraph import Adapter
    d = tempfile.mkdtemp(prefix="zombie-lg-")
    A = _spawn(["lg-worker", d, "Z"], d, hold=True)
    assert _wait_mark(d), "worker A never reached the tool"
    os.kill(A.pid, signal.SIGSTOP)
    time.sleep(1.0)
    B = _spawn(["lg-worker", d, "Z"], d, hold=False)
    b = _outcome(B)
    os.kill(A.pid, signal.SIGCONT)
    a = _outcome(A)

    async def final_state():
        saver = FileLogSaver(os.path.join(d, "checkpoints.log"))
        ad = Adapter()
        await ad.start(0.0, checkpointer=saver)
        cfg = {"configurable": {"thread_id": "Z"}}
        st = await ad.agent.aget_state(cfg)
        hist = [h async for h in ad.agent.aget_state_history(cfg)]
        finals = sum(1 for h in hist if not h.next and h.values.get("messages"))
        return st.values["messages"][-1].content, finals, len(hist)
    answer, finals, n = asyncio.run(final_state())
    a_pid = a.get("answer", "").split("pid")[-1]
    return {"system": "LangGraph", "zombie": a, "fresh": b, "final_answer": answer,
            "final_checkpoints_in_history": finals, "checkpoints": n,
            "stale_result_accepted": a_pid != "" and answer.endswith("pid" + a_pid),
            "zombie_write_refused": False if "error" not in a else None}


def run_plain() -> dict:
    d = tempfile.mkdtemp(prefix="zombie-plain-")
    A = _spawn(["plain-worker", d, "Z"], d, hold=True)
    assert _wait_mark(d), "worker A never reached the tool"
    os.kill(A.pid, signal.SIGSTOP)
    time.sleep(1.0)
    b = _outcome(_spawn(["plain-worker", d, "Z"], d, hold=False))
    os.kill(A.pid, signal.SIGCONT)
    a = _outcome(A)
    final = json.load(open(os.path.join(d, "results.json")))["Z"]
    return {"system": "Plain asyncio", "zombie": a, "fresh": b, "final_answer": final,
            "stale_result_accepted": final == a.get("answer")}


def run(quick: bool, frameworks=None) -> dict:
    reps = 1 if quick else 3
    out = {"hold_s": HOLD_S, "lease_s": LEASE_S, "reps": reps, "results": {}}
    systems = (("polis", lambda: run_polis(True)), ("polis-nofence", lambda: run_polis(False)),
               ("langgraph", run_langgraph), ("plain", run_plain))
    keep = set(selected([n for n, _ in systems], frameworks))
    for name, fn in systems:
        if name not in keep:
            continue
        rows = []
        for rep in range(reps):
            log(f"zombie {name} rep {rep}")
            try:
                r = fn()
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {e}"}
            log(f"  stale result accepted: {r.get('stale_result_accepted')}"
                + (f", stale memory accepted: {r.get('stale_memory_accepted')}" if "stale_memory_accepted" in r else ""))
            rows.append(r)
        out["results"][name] = rows
    out["not_applicable"] = {
        "AutoGen": "no shared task ownership or durable task store; an app behaves like the plain baseline",
        "CrewAI": "no shared task ownership across processes; an app behaves like the plain baseline",
        "OpenAI Agents SDK": "no shared task ownership or durable task store; an app behaves like the plain baseline",
        "OpenCode": "no task ownership across workers (one server owns its sessions; two clients prompting the "
                    "same session are not fenced); an app behaves like the plain baseline",
        "DeepSeek Harness": "no task ownership across workers (a session belongs to one runtime process and has a "
                            "lock file, but a task has no lease or fencing); an app behaves like the plain baseline"}
    save_merged("zombie", out, frameworks)
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("polis-worker", "lg-worker", "plain-worker"):
        import logging
        import warnings
        install_net_guard()
        warnings.filterwarnings("ignore")
        logging.disable(logging.WARNING)
        {"polis-worker": polis_worker, "lg-worker": langgraph_worker, "plain-worker": plain_worker}[argv[0]](*argv[1:])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args(argv).quick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
