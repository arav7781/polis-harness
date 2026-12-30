"""Run the benchmarks on Claude Opus 5.6, Sonnet 5.6 and Haiku 5.5, with thousands of agents.

    python -m bench.claude.run dry-run                       # offline: measures every request size, $0
    python -m bench.claude.run estimate [--effort low] [--cache]
    python -m bench.claude.run pilot --models haiku,sonnet,opus --max-usd 5
    python -m bench.claude.run run --bench goal,locomo-qa,tau-retail,tau-airline \\
        --models haiku,sonnet,opus --max-usd 300

You run ``pilot`` and ``run`` yourself, on your machine, with your key in the
``ANTHROPIC_API_KEY`` environment variable (``export ANTHROPIC_API_KEY=...``
in that shell). The key is read once, given only to the benchmark's model
client and removed from the process environment before any agent framework
starts; it is never printed, logged or written.

* **Cap.** ``--max-usd`` is a hard cap for the whole command: every
  benchmark invocation gets what is left of it, and the meter refuses any
  call whose worst case would pass it (bench/official/llm.py). Spending is
  appended to ``bench/results/claude/ledger.jsonl``.
* **Resume.** Run the same command again (with a new cap): finished LoCoMo
  questions, tau-bench trials and goal runs are skipped.
* **Rate limits.** ``--concurrency`` (LoCoMo questions / tau tasks in
  parallel per harness) and ``--model-concurrency`` (goal: model requests in
  flight) keep you under your tier's requests and tokens per minute; 429s are
  retried after the server's ``retry-after``.
* **Order.** Cheapest model first, so a cap that runs out stops the expensive
  runs, not the cheap ones.

Results: LoCoMo and tau-bench rows in ``bench/results/official/<bench>/anthropic_claude-*/``
(read by ``python -m bench.official.report``); goal runs in
``bench/results/claude/goal/<model>/<framework>-n<N>-s<seed>.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from typing import Any, Optional

from . import claude_compat as cc

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.environ.get("POLIS_CLAUDE_RESULTS") or os.path.join(REPO, "bench", "results", "claude")
MEASURED = os.path.join(HERE, "measured")
HARNESSES = ["polis", "langgraph", "autogen", "openai-agents", "crewai"]
LOCOMO_SYSTEMS = HARNESSES + ["full-context", "no-memory"]
GOAL_FW = {"polis": "polis", "langgraph": "langgraph", "autogen": "autogen", "openai-agents": "agents",
           "crewai": "crewai", "plain": "plain"}
ORDER = {"haiku": 0, "sonnet": 1, "opus": 2}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# -- spending ledger -----------------------------------------------------------------------------

class Budget:
    def __init__(self, cap: float):
        self.cap, self.spent = float(cap), 0.0
        os.makedirs(RESULTS, exist_ok=True)
        self.path = os.path.join(RESULTS, "ledger.jsonl")

    @property
    def left(self) -> float:
        return max(0.0, self.cap - self.spent)

    def add(self, what: dict, usd: float) -> None:
        self.spent += usd
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "usd": round(usd, 4),
                                "command_total_usd": round(self.spent, 4), "cap_usd": self.cap, **what}) + "\n")


# -- the official benchmarks (LoCoMo QA, tau-bench), in process ------------------------------------

def run_official(bench: str, ref: str, harnesses: list, budget: Budget, key: Optional[str], a: Any,
                 dry: bool = False, results_dir: Optional[str] = None) -> float:
    from bench.official import run as R
    from bench.official.llm import slug
    models = cc.load_models()["models"]
    m = models.get(ref, {})
    mt = (m.get("max_tokens") or {}).get("locomo-qa" if bench == "locomo-qa" else "tau")
    argv = ["--bench", bench, "--harness", ",".join(harnesses), "--concurrency", str(a.concurrency),
            "--seed", str(a.seed)]
    if bench == "locomo-qa":
        argv += ["--tasks", str(a.locomo_tasks)]
        if a.judge:
            argv += ["--judge", "--judge-model", ref if dry else cc.model_ref(a.judge_model or "sonnet")]
    else:
        argv += ["--tasks", str(a.tau_tasks), "--trials", str(a.trials)]
        if not dry:
            argv += ["--user-model", cc.model_ref(a.user_model)]
    if dry:
        argv += ["--dry-run"]
    else:
        argv += ["--model", ref, "--max-usd", f"{budget.left:.4f}"]
        if mt:
            argv += ["--max-tokens", str(mt)]
    if results_dir:
        argv += ["--results-dir", results_dir]
    args = R.parse(argv)
    if not dry:
        args.temperature = None                         # these models reject sampling parameters
        cc.install(effort=a.effort, cache=a.cache)
        cc.use_prices(a.cache)
        orig = R.make_client

        def make_client(model, meter, aa, policy, purpose_max):
            if aa.dry_run:
                return orig(model, meter, aa, policy, purpose_max)
            return cc.claude_client(model, meter, key=key, max_tokens=purpose_max,
                                    concurrency=max(4, aa.concurrency * 2))
        R.make_client = make_client
    try:
        asyncio.run(R.main_async(args))
    finally:
        if not dry:
            R.make_client = orig
    base = os.path.join(results_dir or R.RESULTS, slug(bench), "dry-run" if dry else slug(args.model))
    spent = 0.0
    try:
        with open(os.path.join(base, "runs.jsonl"), encoding="utf-8") as f:
            spent = float(json.loads(f.readlines()[-1])["meter"]["spent_usd"])
    except (OSError, IndexError, KeyError, ValueError):
        pass
    if not dry:
        budget.add({"bench": bench, "model": ref, "harnesses": harnesses, "effort": a.effort, "cache": a.cache}, spent)
    return spent


# -- the goal benchmark, one process per run ----------------------------------------------------

def goal_path(ref: str, fw: str, n: int, seed: int, qref: Optional[str]) -> str:
    tag = ref.split("/", 1)[1] + (f"+q-{qref.split('/', 1)[1]}" if qref and qref != ref else "")
    return os.path.join(RESULTS, "goal", tag, f"{fw}-n{n}-s{seed}.json")


def run_goal(ref: str, frameworks: list, sizes: list, seeds: list, budget: Budget, key: Optional[str], a: Any,
             qref: Optional[str] = None) -> float:
    from bench.harnesses.common import offline_env
    total = 0.0
    for n in sizes:
        for seed in seeds:
            for fw in frameworks:
                out = goal_path(ref, fw, n, seed, qref)
                if os.path.exists(out) and json.load(open(out)).get("ok"):
                    log(f"goal {fw} N={n} seed={seed} {ref}: done before, skipped")
                    continue
                if budget.left <= 0.01:
                    log("cap reached; stopping (run again with a new --max-usd to resume)")
                    return total
                cmd = [sys.executable, "-m", "bench.claude.goal_worker", GOAL_FW[fw], "--n", str(n),
                       "--seed", str(seed), "--model", ref, "--max-usd", f"{budget.left:.4f}",
                       "--model-concurrency", str(a.model_concurrency), "--agents", str(a.agents)]
                if qref:
                    cmd += ["--question-model", qref]
                if a.effort:
                    cmd += ["--effort", a.effort]
                if a.cache:
                    cmd += ["--cache"]
                env = offline_env()                          # framework telemetry off, no other keys
                env["ANTHROPIC_API_KEY"] = key or ""         # the worker takes it out of its environment at once
                t0 = time.time()
                proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
                line = next((x for x in reversed(proc.stdout.splitlines()) if x.startswith("RESULT ")), None)
                res = json.loads(line[7:]) if line else {"ok": False, "error": f"exit {proc.returncode}",
                                                         "stderr_tail": proc.stderr[-1500:]}
                spent = float((res.get("meter") or {}).get("spent_usd") or 0.0)
                budget.add({"bench": "goal", "model": ref, "question_model": qref or ref, "framework": fw, "n": n,
                            "seed": seed}, spent)
                total += spent
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "w", encoding="utf-8") as f:
                    json.dump(res, f, indent=1, default=str)
                log(f"goal {fw:10} N={n:5} seed={seed} {ref}: ok={res.get('ok')} accuracy {res.get('accuracy')} "
                    f"goal {res.get('goal_completion')} ${spent:.2f} ({time.time() - t0:.0f}s; "
                    f"command total ${budget.spent:.2f} of ${budget.cap:.2f})")
    return total


# -- commands -----------------------------------------------------------------------------------

def take_key() -> str:
    key = os.environ.pop("ANTHROPIC_API_KEY", "")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set in this shell. Set it (export ANTHROPIC_API_KEY=...) "
                         "and run again; the key is read here and passed to the model client only.")
    return key


def cmd_dry_run(a: Any) -> int:
    """Offline measurements of every request size, into bench/claude/measured/ ($0, no network)."""
    out_dir = os.path.join(MEASURED, "official")
    a.judge = True
    a.locomo_tasks, a.tau_tasks, a.trials = "40", "4", 2         # what OFFICIAL.md's dry runs use
    for bench in ("locomo-qa", "tau-retail", "tau-airline"):
        hs = LOCOMO_SYSTEMS if bench == "locomo-qa" else HARNESSES
        log(f"dry run {bench}: {', '.join(hs)}")
        run_official(bench, "dry/scripted", hs, Budget(0), None, a, dry=True, results_dir=out_dir)
    path = os.path.join(MEASURED, f"goal-dry-n{a.goal_dry_n}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for fw in GOAL_FW.values():
            log(f"dry run goal {fw} N={a.goal_dry_n}")
            p = subprocess.run([sys.executable, "-m", "bench.claude.goal_worker", fw, "--n", str(a.goal_dry_n),
                                "--dry-run"], cwd=REPO, capture_output=True, text=True)
            line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
            if line:
                f.write(line[7:] + "\n")
    log(f"wrote {out_dir} and {path}; now: python -m bench.claude.run estimate")
    return 0


def plan(a: Any) -> list:
    refs = sorted((cc.model_ref(m) for m in a.models.split(",") if m.strip()),
                  key=lambda r: ORDER.get(r.split("-")[1], 9))
    benches = [b.strip() for b in a.bench.split(",") if b.strip()]
    return [(r, b) for r in refs for b in benches]


def cmd_run(a: Any, pilot: bool = False) -> int:
    if pilot:                                   # small, real: measures thinking/output tokens per model
        a.locomo_tasks, a.tau_tasks, a.trials = "20", "2", 1
        a.goal_sizes, a.seeds, a.frameworks = "50", "7", "polis"
        a.bench = a.bench or "goal,locomo-qa,tau-retail"
        a.harness = a.harness or "polis,langgraph"
        a.baselines = "no-memory"
    steps = plan(a)
    harnesses = [h.strip() for h in (a.harness or ",".join(HARNESSES)).split(",") if h.strip()]
    frameworks = [f.strip() for f in (a.frameworks or ",".join(GOAL_FW)).split(",") if f.strip()]
    sizes = [int(x) for x in str(a.goal_sizes).split(",") if x.strip()]
    seeds = [int(x) for x in str(a.seeds).split(",") if x.strip()]
    log("plan: " + "; ".join(f"{b} on {r.split('/')[1]}" for r, b in steps) + f"; cap ${a.max_usd}")
    if not a.yes:
        print(f"\nThis makes paid Anthropic API calls, up to ${a.max_usd:.2f} in total (hard cap). "
              "See docs/bench/CLAUDE_RUNS.md for the estimate. Type 'yes' to start: ", end="", flush=True)
        if sys.stdin.readline().strip().lower() != "yes":
            print("not started")
            return 1
    key = take_key()
    budget = Budget(a.max_usd)
    for ref, bench in steps:
        if budget.left <= 0.01:
            log("cap reached; stopping (run the same command with a new --max-usd to resume)")
            break
        log(f"== {bench} on {ref} (left ${budget.left:.2f})")
        if bench == "goal":
            qref = cc.model_ref(a.question_model) if a.question_model else None
            run_goal(ref, frameworks, sizes, seeds, budget, key, a, qref)
        elif bench == "locomo-qa":
            run_official(bench, ref, [h for h in harnesses + a.baselines.split(",") if h], budget, key, a)
        else:
            run_official(bench, ref, harnesses, budget, key, a)
    log(f"spent ${budget.spent:.2f} of ${budget.cap:.2f}; ledger {budget.path}")
    log("reports: python -m bench.official.report   (LoCoMo, tau-bench);  goal runs: bench/results/claude/goal/")
    return 0


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["estimate"]:                       # every other flag belongs to bench.claude.estimate
        from .estimate import main as est
        return est(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m bench.claude.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--effort", default="medium", choices=("low", "medium", "high", "xhigh", "max"))
    common.add_argument("--cache", action="store_true", help="automatic prompt caching on every request")
    common.add_argument("--concurrency", type=int, default=8, help="LoCoMo questions / tau tasks in parallel")
    common.add_argument("--seed", type=int, default=0, help="LoCoMo question sample seed")
    common.add_argument("--judge", action="store_true", help="LoCoMo: also the LLM judge (extra call per question)")
    common.add_argument("--judge-model", default="sonnet")
    common.add_argument("--user-model", default="sonnet", help="tau-bench user simulator (same for every agent model)")
    common.add_argument("--locomo-tasks", default="all")
    common.add_argument("--tau-tasks", default="all")
    common.add_argument("--trials", type=int, default=3)
    common.add_argument("--goal-dry-n", type=int, default=1000)
    common.add_argument("--model-concurrency", type=int, default=32, help="goal: model requests in flight")
    common.add_argument("--agents", type=int, default=64, help="goal: agents running at once")

    sub.add_parser("dry-run", parents=[common], help="offline measurements, no calls")
    sub.add_parser("estimate", help="cost tables from the measurements (flags: python -m bench.claude.estimate -h)")
    for name in ("pilot", "run"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--models", default="haiku,sonnet,opus")
        p.add_argument("--bench", default=None if name == "pilot" else "goal,locomo-qa,tau-retail,tau-airline")
        p.add_argument("--harness", default=None, help="comma list (default: the five harnesses)")
        p.add_argument("--baselines", default="full-context,no-memory", help="LoCoMo baselines ('' for none)")
        p.add_argument("--frameworks", default=None, help="goal frameworks (default: the five + plain)")
        p.add_argument("--goal-sizes", default="1000,2000,5000")
        p.add_argument("--seeds", default="7")
        p.add_argument("--question-model", default=None, help="goal: model for question agents (e.g. opus)")
        p.add_argument("--max-usd", type=float, required=True, help="hard cap for this whole command")
        p.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    a = ap.parse_args(argv)
    if a.cmd == "dry-run":
        return cmd_dry_run(a)
    return cmd_run(a, pilot=a.cmd == "pilot")


if __name__ == "__main__":
    raise SystemExit(main())
