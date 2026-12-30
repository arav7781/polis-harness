"""Crash handoff through Engram: a successor resumes with its predecessor's context.

    python -m polis.engram_crash_demo [--steps 5 --crash-after 3]

A worker agent claims a board task (a lease with fencing token f) and works
through numbered steps, recording each one in Engram (``remember``, task
scope). After ``crash_after`` steps it loses its lease (the demo expires the
lease on the board, as a frozen or partitioned worker would, and cancels the
agent). The Engram plugin's lifecycle hooks have already checkpointed a
capsule after every step that wrote, and save one more when the run ends
``cancelled``. A second identity claims the task (fence f + 1); when its agent
starts, the plugin loads the task's capsule, checks its hash and its
signature against the predecessor's session key, and injects
``restore_context(capsule)`` into the successor's system prompt. The
successor reads which steps are done and continues from the next one.

Checked: the text injected is byte-identical to ``restore_context`` of the
stored capsule; every step is recorded exactly once (the successor redid
nothing); the predecessor, now a zombie, cannot write any more (fenced by
the board's current fence).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
from typing import Any, Optional

STEP = re.compile(r"step (\d+) done")
TASK_TYPE = "ledger"


def _policy(steps: int, crash_after: int, crash_agents: set, crashed: asyncio.Event):
    from polis.plugins.llm_scripted import user_text

    async def policy(req: Any) -> Any:
        done = {int(n) for n in STEP.findall(req.system or "")}
        for m in req.messages:            # steps this agent recorded itself in this run
            if m.role == "assistant":
                for c in m.tool_calls:
                    mm = STEP.search(str(c.arguments.get("content", "")))
                    if mm:
                        done.add(int(mm.group(1)))
        nxt = next((s for s in range(1, steps + 1) if s not in done), None)
        if nxt is None:
            return f"All {steps} steps of {user_text(req)[:40]!r} are done."
        if req.meta.get("agent_id") in crash_agents and nxt > crash_after:
            crashed.set()
            await asyncio.sleep(3600)       # frozen: the demo takes its lease away and cancels it
        return {"tool": "remember", "args": {"content": f"step {nxt} done: reconciled ledger block {nxt}",
                                             "entities": ["engram:step"], "importance": 0.7}}
    return policy


async def run_demo(steps: int = 5, crash_after: int = 3, workspace: Optional[str] = None,
                   out: Any = None) -> dict:
    from polis.engram.capsule import load_capsule, restore_context, verify_capsule
    from polis.engram import Fenced
    from polis.kernel.loader import Harness
    from polis.kernel.types import AgentSpec

    out = out or sys.stdout
    ws = workspace or tempfile.mkdtemp(prefix="polis-engram-crash-")
    patches = [[{"id": "engram", "config": {"url": "mem://", "consolidate_every_s": 0}},
                {"id": "lex", "disable": True}, {"id": "gst", "disable": True}]]
    h = Harness.from_profile("test", patches=patches, workspace=ws, read_files=False)
    await h.start()
    try:
        ctx = h.ctx
        polis, eng = ctx.polis, ctx.engram
        crashed = asyncio.Event()
        crash_agents: set = set()
        prompts: dict[str, list[str]] = {}
        ctx.llm.register("ledger-worker", _policy(steps, crash_after, crash_agents, crashed))

        async def capture(req: Any, nxt: Any) -> Any:
            prompts.setdefault(req.meta.get("agent_id"), []).append(req.system)
            return await nxt(req)
        ctx.on("agent/request", capture)

        spec = AgentSpec(name="ledger-worker", tools=["remember", "recall"], max_steps=steps + 4,
                         capabilities=["task:*"])
        task_id = "crash-run:ledger-7"
        await polis.post(TASK_TYPE, {"run_id": "crash-run", "team": "ops", "title": "Reconcile ledger 7"},
                         task_id=task_id)

        async def worker(name: str) -> tuple[Any, Any]:
            shell = ctx.agents.create(AgentSpec(name=name, capabilities=["task:*"]))
            ident = await polis.identity_for(shell)
            lease = await polis.claim(ident, [TASK_TYPE])
            agent = ctx.agents.create(spec, identity=ident)
            agent.meta["polis.lease"] = lease
            return agent, lease

        a, lease_a = await worker("worker-a")
        crash_agents.add(a.id)
        run_a = asyncio.ensure_future(a.run(f"Reconcile ledger 7 in {steps} steps."))
        await asyncio.wait_for(crashed.wait(), 30)
        # the lease is lost: expired on the board (another worker may take the task) and the agent cancelled
        with polis.store.tx() as c:
            c.execute("UPDATE tasks SET lease_expires=? WHERE task_id=?", (polis.store.now() - 1, task_id))
        a.meta["polis.lease_lost"] = True
        a.cancel()
        res_a = await run_a

        stored = load_capsule(eng.engine, task_id)
        expected = restore_context(stored)
        pub = polis.registry.pubkey(stored.signer, stored.epoch)

        b, lease_b = await worker("worker-b")
        res_b = await b.run(f"Reconcile ledger 7 in {steps} steps.")

        injected = b.meta.get("engram.restored")
        first_prompt = (prompts.get(b.id) or [""])[0]
        recs = [r for r in eng.engine.scan(f"task:{task_id}", kinds=["episodic"]) if r.scope == f"task:{task_id}"]
        step_recs = [int(m.group(1)) for r in recs if (m := STEP.search(str(r.content)))]
        by_writer: dict[str, list[int]] = {}
        for r in recs:
            m = STEP.search(str(r.content))
            if m:
                by_writer.setdefault(r.writer, []).append(int(m.group(1)))
        try:
            eng.remember(a, "step 99 done: a zombie write", entities=["engram:step"])
            zombie = "accepted"
        except Fenced:
            zombie = "fenced"
        report = {
            "task": task_id, "fence_a": lease_a.fence, "fence_b": lease_b.fence,
            "status_a": res_a.status, "status_b": res_b.status,
            "capsule": stored.hash, "capsule_intact": stored.intact(),
            "capsule_signed_by_a": bool(pub) and verify_capsule(stored, pub),
            "restore_identical": injected == expected and expected in first_prompt,
            "steps_recorded": sorted(step_recs), "by_writer": {k: sorted(v) for k, v in by_writer.items()},
            "each_step_once": sorted(step_recs) == list(range(1, steps + 1)),
            "successor_started_at": min(by_writer.get(lease_b.agent_id, [0]) or [0]),
            "zombie_write": zombie, "output_b": res_b.output,
        }
        report["ok"] = bool(report["restore_identical"] and report["each_step_once"]
                            and report["capsule_signed_by_a"] and zombie == "fenced"
                            and report["successor_started_at"] == crash_after + 1)
    finally:
        await h.stop()
    print(json.dumps(report, indent=2), file=out)
    return report


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m polis.engram_crash_demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--crash-after", type=int, default=3)
    a = ap.parse_args(argv)
    r = asyncio.run(run_demo(a.steps, a.crash_after))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
