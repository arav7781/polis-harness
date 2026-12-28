"""The swarm demo: N worker agents reconcile synthetic GST data on the board.

    python -m polis.swarm_demo --workers 30 --suppliers 60 --months 2 [--latency 0.2]
    python -m polis.swarm_demo --model real      # DeepSeek; needs DEEPSEEK_API_KEY

Builds the ``test`` profile (scripted model, no network), loads the synthetic
dataset into the ``gst`` service and, month by month, runs
``ctx.orchestrator.run`` with N ``gst-worker`` agents. Each worker is a model
agent with its own Polis identity; it claims a task under a lease, reads the
supplier's pending late invoices from shared memory, writes them back with a
fenced compare-and-set and answers; the verifier gate checks every answer and
writes the worker's CV.

The report shows tasks verified and failed, stale rejections, the peak number
of agents running at once, the per-worker CV, model calls, a simulated cost
and whether memory carried across months is correct. Exit code 0 when every
task is verified and memory is correct.

All data is synthetic. Never put real taxpayer data in this harness.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

from . import gst as G

# DeepSeek list prices (USD per million tokens), used only to put a number on
# the scripted run's token counts.
PRICE_IN = 0.27
PRICE_OUT = 1.10


@dataclass
class Stats:
    worker: str = "gst-worker"
    running: set = field(default_factory=set)
    peak: int = 0
    requests_in_flight: int = 0
    peak_requests: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    board_events: dict = field(default_factory=lambda: defaultdict(int))
    progress: Any = None
    started: float = field(default_factory=time.monotonic)

    def agent_up(self, key: str) -> None:
        self.running.add(key)
        self.peak = max(self.peak, len(self.running))

    def agent_down(self, key: str) -> None:
        self.running.discard(key)

    @property
    def simulated_cost(self) -> float:
        return self.input_tokens / 1e6 * PRICE_IN + self.output_tokens / 1e6 * PRICE_OUT


def _is_worker(agent: Any, worker: str) -> bool:
    name = getattr(getattr(agent, "spec", None), "name", "") or ""
    return name == worker or name.startswith(worker)


def instrument(ctx: Any, stats: Stats, latency: float = 0.0, seed: int = 0) -> None:
    """Listen to the harness: concurrency, model calls, board events, progress.
    ``latency`` adds a simulated model latency (seconds, +-50% jitter)."""
    rng = random.Random(seed)

    def on_start(agent: Any, *_: Any) -> None:
        if _is_worker(agent, stats.worker):
            stats.agent_up(getattr(agent, "id", str(id(agent))))

    def on_finish(agent: Any, *_: Any) -> None:
        stats.agent_down(getattr(agent, "id", str(id(agent))))

    def on_status(agent: Any = None, status: Any = None, *_: Any) -> None:
        # agent_loop emits ("agent/status", agent, status); same key as agent/start
        if isinstance(agent, dict):
            agent, status = agent.get("agent"), agent.get("status")
        if agent is None or not _is_worker(agent, stats.worker):
            return
        key = getattr(agent, "id", str(id(agent)))
        if status == "running":
            stats.agent_up(key)
        elif status and status != "idle":
            stats.agent_down(key)

    async def on_request(req: Any, nxt: Any) -> Any:
        stats.model_calls += 1
        stats.requests_in_flight += 1
        stats.peak_requests = max(stats.peak_requests, stats.requests_in_flight)
        try:
            if latency > 0:
                await asyncio.sleep(latency * rng.uniform(0.5, 1.5))
            resp = await nxt(req)
        finally:
            stats.requests_in_flight -= 1
        u = getattr(resp, "usage", None)
        if u is not None:
            stats.input_tokens += int(getattr(u, "input_tokens", 0) or 0)
            stats.output_tokens += int(getattr(u, "output_tokens", 0) or 0)
        return resp

    def on_board(ev: Any) -> None:
        if isinstance(ev, dict):
            kind = str(ev.get("op") or ev.get("kind") or ev.get("type") or ev.get("event") or "event")
            reason = ev.get("reason")
            stats.board_events[f"{kind}:{reason}" if reason else kind] += 1

    def on_progress(*args: Any) -> None:
        stats.progress = args[0] if len(args) == 1 else args

    ctx.on("agent/start", on_start)
    ctx.on("agent/finish", on_finish)
    ctx.on("agent/status", on_status)
    ctx.on("agent/request", on_request, priority=-100)  # innermost: closest to the model
    ctx.on("board/event", on_board)
    ctx.on("orchestrator/progress", on_progress)


def progress_line(stats: Stats, period: str, total: int, counts: dict) -> str:
    done = counts.get("done", 0)
    p = stats.progress
    if isinstance(p, dict):
        done = int(p.get("done", p.get("verified", done)) or done)
    stale = sum(v for k, v in stats.board_events.items() if "stale" in k)
    return (f"\r[{period}] done {done:>4}/{total:<4} running agents {len(stats.running):>4} "
            f"(peak {stats.peak:>4})  model calls {stats.model_calls:>6}  stale {stale:>3}  "
            f"{time.monotonic() - stats.started:6.1f}s")


def _board_counts(core: Any, ids: set) -> dict:
    out: dict[str, int] = defaultdict(int)
    board = getattr(core, "board", None)
    if board is None:
        return out
    try:
        for t in board.tasks():
            if t.get("task_id") in ids:
                out[t.get("state", "?")] += 1
    except Exception:
        pass
    return out


def cv_table(core: Any, top: int = 10) -> list[dict]:
    """Per-worker CV rows from the signed CV log, best first."""
    cv = getattr(core, "cv", None)
    if cv is None:
        return []
    rows: dict[str, dict] = {}
    for e in cv.entries():
        r = rows.setdefault(e["agent_id"], {"agent": e["agent_id"], "pass": 0, "fail": 0, "stale": 0,
                                            "over_budget": 0, "cost": 0.0})
        r[e["outcome"]] = r.get(e["outcome"], 0) + 1
        r["cost"] += float(e.get("cost") or 0.0)
    for r in rows.values():
        att = r["pass"] + r["fail"]
        r["attempted"] = att
        r["score"] = (r["pass"] + 1) / (att + 2)
    return sorted(rows.values(), key=lambda r: (-r["score"], -r["pass"], r["agent"]))[:top]


def stale_count(core: Any, stats: Stats) -> int:
    store = getattr(core, "store", None)
    if store is not None and hasattr(store, "count_events"):
        try:
            return int(store.count_events("stale_rejected"))
        except Exception:
            pass
    return sum(v for k, v in stats.board_events.items() if "stale" in k)


async def run_swarm(workers: int = 30, suppliers: int = 60, months: int = 2, latency: float = 0.0,
                    seed: int = 7, workspace: Optional[str] = None, model: str = "scripted",
                    sloppy: int = 0, error_rate: float = 0.5, quiet: bool = False,
                    out: Any = None) -> dict:
    """Run the demo and return the report dict (``ok`` says whether it passed)."""
    from .kernel.loader import Harness

    out = out or sys.stdout
    workspace = workspace or tempfile.mkdtemp(prefix="polis-swarm-")
    profile = "test" if model == "scripted" else "gst"
    gst_cfg = {"seed": seed, "suppliers": suppliers, "months": months, "error_rate": error_rate if sloppy else 0.0,
               "sloppy": sloppy}
    settings = {"subagents": {"max_concurrency": max(32, workers), "max_total": max(1000, workers * 64),
                              "max_children_per_agent": max(1000, workers * 64)},
                "orchestrator": {"workers": workers}}
    h = Harness.from_profile(profile, patches=[[{"id": "gst", "config": gst_cfg}]], settings=settings,
                             workspace=workspace, read_files=(model != "scripted"))
    stats = Stats()
    report: dict = {"workspace": workspace, "months": [], "ok": False}
    await h.start()
    try:
        ctx = h.ctx
        svc = ctx.gst
        data = svc.load_dataset(seed=seed, suppliers=suppliers, months=months)
        instrument(ctx, stats, latency, seed)
        core = ctx.get("polis")
        print(f"Polis swarm demo: {workers} worker agents, {suppliers} suppliers x {months} month(s) of "
              f"synthetic GSTR-2B data ({sum(len(t['register']) for t in data['tasks'].values())} invoices), "
              f"model={model}, workspace {workspace}", file=out)
        checks = svc.checks()
        all_ids: set = set()
        prev_run = None
        for p in data["periods"]:
            run_id = f"gst-{p}"
            tasks = svc.tasks_for_month(p, prev_run_id=prev_run)
            prev_run = run_id
            ids = {f"{run_id}:{t['id']}" for t in tasks}
            all_ids |= ids
            goal = (f"Reconcile input tax credit for {len(tasks)} suppliers for {p} against GSTR-2B "
                    "(synthetic data); carry late filings in shared memory.")
            run = asyncio.ensure_future(ctx.orchestrator.run(goal, workers=workers, worker="gst-worker",
                                                             planner="gst-planner", tasks=tasks, checks=checks,
                                                             run_id=run_id))
            while not run.done():
                if not quiet:
                    print(progress_line(stats, p, len(tasks), _board_counts(core, ids)), end="", file=out, flush=True)
                await asyncio.wait({run}, timeout=0.25)
            res = run.result()
            counts = _board_counts(core, ids)
            if not quiet:
                print(progress_line(stats, p, len(tasks), counts), file=out)
            report["months"].append({"period": p, "tasks": len(tasks), "done": counts.get("done", 0),
                                     "result": res if isinstance(res, dict) else {"result": res}})
        counts = _board_counts(core, all_ids)
        verified = counts.get("done", 0)
        cv_rows = cv_table(core, top=10_000)
        failed_attempts = sum(r["fail"] for r in cv_rows)
        facts = await core.memory_latest("gst/") if core is not None else {}
        bad = G.memory_errors(data, facts)
        cost_total = None
        cost = ctx.get("cost")
        if cost is not None:
            try:
                cost_total = float(cost.total().cost)
            except Exception:
                cost_total = None
        report.update(
            tasks=len(all_ids), verified=verified, not_verified=len(all_ids) - verified,
            failed_attempts=failed_attempts, stale_rejections=stale_count(core, stats),
            parallel_peak=stats.peak, peak_model_requests=stats.peak_requests, model_calls=stats.model_calls,
            input_tokens=stats.input_tokens, output_tokens=stats.output_tokens,
            simulated_cost=stats.simulated_cost, metered_cost=cost_total, memory_errors=bad,
            cv=cv_rows[:10], elapsed=time.monotonic() - stats.started,
        )
        report["ok"] = verified == len(all_ids) and not bad and len(all_ids) > 0
        print_report(report, out)
    finally:
        await h.stop()
    return report


def print_report(r: dict, out: Any = None) -> None:
    out = out or sys.stdout
    w = lambda s="": print(s, file=out)  # noqa: E731
    w()
    w("=" * 72)
    w(f"tasks verified           {r['verified']}/{r['tasks']}")
    w(f"failed attempts (CV)     {r['failed_attempts']}  (reopened and redone)")
    w(f"stale rejections         {r['stale_rejections']}")
    w(f"parallel peak            {r['parallel_peak']} agents running at once "
      f"({r['peak_model_requests']} model requests in flight)")
    w(f"model calls              {r['model_calls']}  ({r['input_tokens']} in / {r['output_tokens']} out tokens)")
    w(f"simulated cost           ${r['simulated_cost']:.4f}  (at DeepSeek list prices)"
      + (f"; metered ${r['metered_cost']:.4f}" if r.get("metered_cost") else ""))
    mem = "correct" if not r["memory_errors"] else f"WRONG for {len(r['memory_errors'])} supplier(s)"
    w(f"memory across months     {mem}")
    w(f"elapsed                  {r['elapsed']:.1f}s")
    if r["cv"]:
        w()
        w("per-worker CV (top 10)       pass  fail stale  score")
        for c in r["cv"]:
            w(f"  {c['agent'][:26]:<26} {c['pass']:>5} {c['fail']:>5} {c['stale']:>5}  {c['score']:.2f}")
    w("=" * 72)
    w("PASS: every task verified and memory is correct" if r["ok"] else "FAIL")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m polis.swarm_demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--suppliers", type=int, default=60)
    ap.add_argument("--months", type=int, default=2)
    ap.add_argument("--latency", type=float, default=0.0, help="simulated model latency in seconds")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--model", choices=["scripted", "real"], default="scripted")
    ap.add_argument("--sloppy", type=int, default=0, help="number of sloppy scripted worker identities")
    ap.add_argument("--error-rate", type=float, default=0.5, help="mislabel rate of sloppy workers")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.model == "real":
        print("--model real uses profile 'gst' with DeepSeek (llm_openai) and needs DEEPSEEK_API_KEY; "
              "it makes paid API calls.")
        if not os.environ.get("DEEPSEEK_API_KEY"):
            print("DEEPSEEK_API_KEY is not set; not running.")
            return 2
    report = asyncio.run(run_swarm(a.workers, a.suppliers, a.months, a.latency, a.seed, a.workspace, a.model,
                                   a.sloppy, a.error_rate, a.quiet))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
