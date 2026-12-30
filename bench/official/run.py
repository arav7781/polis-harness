"""One command for the official benchmarks.

::

    python -m bench.official.run --bench locomo-qa --harness polis,langgraph,autogen,openai-agents,crewai,full-context,no-memory \\
        --model openai/gpt-4.1-mini --max-usd 20 --tasks 100
    python -m bench.official.run --bench tau-retail --harness polis,langgraph,autogen,openai-agents,crewai \\
        --model openai/gpt-4.1-mini --user-model openai/gpt-4.1-mini --max-usd 20 --tasks 10 --trials 3
    python -m bench.official.run --bench tau-airline ... --dry-run          # no network, scripted model
    python -m bench.official.run --bench locomo-qa ... --estimate           # cost estimate only, no calls

Keys come from the environment (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``,
``DEEPSEEK_API_KEY``, ... the variable the provider uses); the runner never
asks for, stores or prints one. See docs/bench/OFFICIAL.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from typing import Any, Optional

from .harnesses import HARNESSES, quiet_frameworks
from .llm import Meter, RouterClient, ScriptedClient, load_prices, price_for, slug
from .store import RESULTS, ResultFile, result_path

BENCHES = ("locomo-qa", "tau-retail", "tau-airline")
DRY_MODEL = "dry/scripted"


def parse(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m bench.official.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=BENCHES)
    ap.add_argument("--harness", default="polis,langgraph,autogen,openai-agents,crewai",
                    help="comma list; locomo-qa also takes full-context and no-memory")
    ap.add_argument("--model", default=None, help="provider/model, e.g. openai/gpt-4.1-mini, anthropic/claude-sonnet-5-6, "
                    "deepseek/deepseek-chat (the provider ids of polis/studio/catalog.json)")
    ap.add_argument("--base-url", default="", help="override the provider address (Ollama, a gateway)")
    ap.add_argument("--max-usd", type=float, default=None, help="hard spending cap for this invocation (required "
                    "for real runs)")
    ap.add_argument("--tasks", default="10", help="number of items (questions / tau tasks), or 'all'")
    ap.add_argument("--task-ids", default="", help="tau: explicit comma list of task ids (overrides --tasks)")
    ap.add_argument("--trials", type=int, default=1, help="tau: trials per task, for pass^k")
    ap.add_argument("--task-split", default="test", choices=("test", "train", "dev"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=None, help="answer limit per model call (default: 32 for "
                    "LoCoMo, as in the official code; 1024 for tau)")
    ap.add_argument("--max-steps", type=int, default=30, help="model calls per item (tau-bench default 30)")
    ap.add_argument("--concurrency", type=int, default=4, help="items in parallel per harness")
    ap.add_argument("--user-model", default=None, help="tau: user simulator model (default: --model; tau-bench's "
                    "own default is gpt-4o)")
    ap.add_argument("--judge", action="store_true", help="locomo: also score with the LLM judge (extra calls)")
    ap.add_argument("--judge-model", default=None, help="locomo: judge model (default: --model)")
    ap.add_argument("--memory-k", type=int, default=20, help="locomo: memories retrieved per question by LangGraph")
    ap.add_argument("--memory-budget", type=int, default=1200, help="locomo: Engram's automatic-context budget (tokens)")
    ap.add_argument("--context-tokens", type=int, default=128000, help="locomo full-context: context limit")
    ap.add_argument("--categories", default="1,2,3,4,5", help="locomo categories to ask")
    ap.add_argument("--embed", default="hash", help="locomo: embedding function for LangGraph/CrewAI stores")
    ap.add_argument("--seed", type=int, default=0, help="sample seed for --tasks")
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens (overrides prices.json)")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    ap.add_argument("--dry-run", action="store_true", help="scripted model, fake tau env, no network")
    ap.add_argument("--tau-env", default=None, choices=("fake", "official"), help="tau: environment (default: "
                    "fake for --dry-run, official otherwise); --dry-run --tau-env official runs the scripted model "
                    "against the installed tau-bench, for real prompt sizes")
    ap.add_argument("--estimate", action="store_true", help="print a cost estimate from dry-run token counts and exit")
    ap.add_argument("--results-dir", default=None, help=f"default {RESULTS}")
    ap.add_argument("--locomo-file", default=None, help="path to locomo10.json (default: download once, checked)")
    ap.add_argument("--keep-text", action="store_true", help="locomo: also store each question and gold answer "
                    "in the result rows (dataset text, CC BY-NC 4.0; off so result files can be shared)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    a.harnesses = [h.strip() for h in a.harness.split(",") if h.strip()]
    allowed = set(HARNESSES) | ({"full-context", "no-memory"} if a.bench == "locomo-qa" else set())
    bad = [h for h in a.harnesses if h not in allowed]
    if bad:
        ap.error(f"unknown harness {bad}; choose from {sorted(allowed)}")
    if a.max_tokens is None:
        a.max_tokens = 32 if a.bench == "locomo-qa" else 1024
    if not a.dry_run and not a.estimate:
        if not a.model:
            ap.error("--model is required (provider/model)")
        if a.max_usd is None:
            ap.error("--max-usd is required for a real run (the hard spending cap)")
    a.model = a.model or DRY_MODEL
    return a


def _n(tasks: str) -> Optional[int]:
    return None if str(tasks).lower() == "all" else int(tasks)


def install_net_guard(attempts: list) -> None:
    """Dry runs: refuse every non-loopback connection (and record it), so 'no network' is enforced."""
    allowed = ("127.", "::1", "localhost", "/")

    def hook(event: str, args: tuple) -> None:
        if event == "socket.connect":
            addr = args[1]
            host = addr[0] if isinstance(addr, tuple) else str(addr)
            if not str(host).startswith(allowed):
                attempts.append(f"connect {host}")
                raise ConnectionRefusedError(f"dry run: outbound connection to {host} refused")

    sys.addaudithook(hook)


def make_client(model: str, meter: Meter, a: argparse.Namespace, policy: Any, purpose_max: int) -> Any:
    common = dict(temperature=a.temperature, max_tokens=purpose_max, concurrency=max(4, a.concurrency * 2))
    if a.dry_run:
        return ScriptedClient(model, meter, policy, **common)
    return RouterClient(model, meter, base_url=a.base_url, **common)


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for p in ("polis-harness", "langgraph", "langchain-core", "autogen-agentchat", "openai-agents", "crewai",
              "tau_bench", "httpx"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


async def main_async(a: argparse.Namespace) -> int:
    quiet_frameworks()
    attempts: list = []
    if a.dry_run:
        install_net_guard(attempts)
    log = (lambda *x: None) if a.quiet else (lambda *x: print(*x, flush=True))
    models = {a.model}
    user_model = a.user_model or a.model
    judge_model = a.judge_model or a.model
    if a.bench.startswith("tau"):
        models.add(user_model)
    if a.bench == "locomo-qa" and a.judge:
        models.add(judge_model)
    table = load_prices()
    prices = {}
    for m in models:
        if a.dry_run:
            prices[m] = price_for(m, a.price_in, a.price_out, table, required=False)
        else:
            prices[m] = price_for(m, a.price_in if m == a.model else None, a.price_out if m == a.model else None,
                                  table, required=True)
    meter = Meter(a.max_usd, prices)
    t0 = time.time()
    summary: dict = {"bench": a.bench, "model": a.model, "dry_run": a.dry_run, "started": t0, "harnesses": {}}
    stop = False
    if a.bench == "locomo-qa":
        from . import locomo_qa as L
        raw = json.load(open(L.data_path(a.locomo_file), encoding="utf-8"))
        cats = {int(x) for x in a.categories.split(",") if x.strip()}
        items = L.select(L.questions(raw, cats), _n(a.tasks), a.seed)
        log(f"locomo-qa: {len(items)} questions from {len({i['conv'] for i in items})} conversations")
        for h in a.harnesses:
            if stop:
                break
            client = make_client(a.model, meter, a, L.dry_policy, a.max_tokens)
            judge = make_client(judge_model, meter, a, L.dry_policy, 256) if a.judge else None
            meta = {"bench": a.bench, "harness": h, "model": a.model, "temperature": a.temperature,
                    "max_tokens": a.max_tokens, "dry_run": a.dry_run, "versions": _versions(),
                    "settings": {"memory_k": a.memory_k, "memory_budget": a.memory_budget, "embed": a.embed,
                                 "context_tokens": a.context_tokens, "categories": sorted(cats)},
                    "judge_model": judge_model if a.judge else None}
            out = ResultFile(result_path(a.bench, a.model, h, a.dry_run, a.results_dir), meta)
            st = await L.run_system(h, client, judge, items, raw, out, a, log)
            summary["harnesses"][h] = st
            stop = st["budget_stop"]
            await client.aclose()
    else:
        from . import tau as T
        env_name = a.bench.split("-", 1)[1]
        tau_env = a.tau_env or ("fake" if a.dry_run else "official")
        if tau_env == "fake" and not a.dry_run:
            raise SystemExit("--tau-env fake is only for --dry-run")
        mods = T.TauModules(fake=tau_env == "fake")
        n_tasks = len(mods.make_env(env_name, a.task_split, 0).tasks)
        if a.task_ids:
            ids = [int(x) for x in a.task_ids.split(",") if x.strip()]
        else:
            n = _n(a.tasks)
            ids = list(range(n_tasks if n is None else min(n, n_tasks)))
        log(f"tau-{env_name}: tasks {ids[0]}..{ids[-1]} ({len(ids)}), {a.trials} trial(s), {mods.version}")
        for h in a.harnesses:
            if stop:
                break
            client = make_client(a.model, meter, a, T.dry_policy, a.max_tokens)
            user_client = make_client(user_model, meter, a, T.dry_policy, 512)
            meta = {"bench": a.bench, "harness": h, "model": a.model, "temperature": a.temperature,
                    "max_tokens": a.max_tokens, "dry_run": a.dry_run, "versions": _versions(),
                    "settings": {"user_model": user_model, "max_steps": a.max_steps, "task_split": a.task_split,
                                 "env": mods.version}}
            out = ResultFile(result_path(a.bench, a.model, h, a.dry_run, a.results_dir), meta)
            st = await T.run_harness(h, mods, client, user_client, env_name, a.task_split, ids, a.trials,
                                     a.max_steps, out, a.concurrency, log)
            summary["harnesses"][h] = st
            stop = st["budget_stop"]
            await client.aclose()
            await user_client.aclose()
    summary["meter"] = meter.snapshot()
    summary["seconds"] = round(time.time() - t0, 1)
    summary["network_attempts_refused"] = attempts[:20]
    base = os.path.join(a.results_dir or RESULTS, slug(a.bench), "dry-run" if a.dry_run else slug(a.model))
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(summary, default=str) + "\n")
    log(json.dumps({"spent_usd": summary["meter"]["spent_usd"], "calls": summary["meter"]["calls"],
                    "stopped_by_cap": stop, "harnesses": summary["harnesses"]}, indent=1))
    if stop:
        log(f"Stopped at the spending cap (${a.max_usd}). Results so far are saved; run the same command again "
            "with a new cap to resume.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    a = parse(argv)
    if a.estimate:
        from .estimate import estimate
        print(estimate(a))
        return 0
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    raise SystemExit(main())
