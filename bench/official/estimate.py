"""Cost estimate before a real run: dry-run token counts x the prices you entered.

``python -m bench.official.run --bench <b> --harness ... --model <m> --tasks N [--trials k] --estimate``

Reads the dry-run result files of the same benchmark
(``bench/results/official/<bench>/dry-run/<harness>.jsonl``; run ``--dry-run``
first) and, per harness, the mean tokens each item used for each purpose
(the agent's calls, tau-bench's user simulator, the LoCoMo judge, CrewAI's
memory analysis). Input tokens in a dry run come from the *real prompts*
each harness builds (system prompt, memory, history, tool schemas), counted
as characters / 4; output tokens come from the scripted model and are
replaced by bounds below. Two numbers per harness:

* **expected**: dry-run input tokens per item, plus output at half the
  ``--max-tokens`` limit per call;
* **ceiling**: input x 1.33 (a tokenizer at 3 characters per token) and the
  full output limit on every call; for tau-bench also every task running to
  the step limit (``--max-steps``) with the largest per-call input seen.

Neither is a quote. Prices come from ``bench/official/prices.json`` (or
``--price-in``/``--price-out``); a model without a price is reported as
unknown. The cap (``--max-usd``) is what actually bounds spending.
"""

from __future__ import annotations

from typing import Any

from .llm import load_prices, price_for
from .store import read_rows, result_path


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def estimate(a: Any) -> str:
    table = load_prices()
    lines = [f"Cost estimate for {a.bench}, model {a.model}"]
    n_items = None if str(a.tasks).lower() == "all" else int(a.tasks)
    if a.bench == "locomo-qa":
        n_items = n_items or 1986
        mult = n_items
        lines.append(f"{n_items} questions (1,986 in the full set), answer limit {a.max_tokens} tokens")
    else:
        full = 115 if a.bench == "tau-retail" else 50
        n_items = min(n_items or full, full)
        if a.task_ids:
            n_items = len([x for x in a.task_ids.split(",") if x.strip()])
        mult = n_items * a.trials
        lines.append(f"{n_items} tasks x {a.trials} trials, at most {a.max_steps} agent calls per task")
    p_agent = price_for(a.model, a.price_in, a.price_out, table, required=False)
    p_user = price_for(a.user_model or a.model, None, None, table, required=False)
    p_judge = price_for(a.judge_model or a.model, None, None, table, required=False)
    if p_agent is None:
        lines.append(f"(no price for {a.model} in prices.json: token counts only)")
    lines.append("")
    lines.append(f"{'harness':16s} {'dry rows':>8s} {'in tok/item':>12s} {'calls/item':>10s} {'expected $':>11s} "
                 f"{'ceiling $':>10s}")
    total_e = total_c = 0.0
    any_rows = False
    for h in a.harnesses:
        rows = read_rows(result_path(a.bench, a.model, h, True, a.results_dir))
        rows = [r for r in rows if r.get("usage")]
        if not rows:
            lines.append(f"{h:16s} {'0':>8s}   (no dry run yet: python -m bench.official.run --bench {a.bench} "
                         f"--harness {h} --dry-run --tasks 10)")
            continue
        any_rows = True
        exp = ceil = 0.0
        shown_in = shown_calls = 0.0
        for purpose in sorted({p for r in rows for p in r["usage"].get("by_purpose", {})}):
            per = [r["usage"]["by_purpose"].get(purpose, {}) for r in rows]
            inp = _mean([p.get("input_tokens", 0) for p in per])
            calls = _mean([p.get("calls", 0) for p in per])
            price = {"user": p_user, "judge": p_judge}.get(purpose, p_agent)
            out_lim = {"user": 512, "judge": 256}.get(purpose, a.max_tokens)
            if purpose == "agent":
                shown_in, shown_calls = inp, calls
            if price is None:
                continue
            exp += price.cost(int(inp), int(calls * out_lim / 2))
            c_in, c_calls = inp * 1.33, calls
            if a.bench != "locomo-qa" and purpose in ("agent", "user") and calls:
                per_call = max((p.get("input_tokens", 0) / max(1, p.get("calls", 1)) for p in per), default=0)
                c_calls = a.max_steps if purpose == "agent" else a.max_steps
                c_in = per_call * 1.33 * c_calls * 2
            ceil += price.cost(int(c_in), int(c_calls * out_lim))
        exp *= mult
        ceil *= mult
        total_e += exp
        total_c += ceil
        e_s = f"{exp:11.2f}" if p_agent else f"{'?':>11s}"
        c_s = f"{ceil:10.2f}" if p_agent else f"{'?':>10s}"
        lines.append(f"{h:16s} {len(rows):8d} {shown_in:12.0f} {shown_calls:10.1f} {e_s} {c_s}")
    if any_rows and p_agent:
        lines.append(f"{'all':16s} {'':8s} {'':12s} {'':10s} {total_e:11.2f} {total_c:10.2f}")
    lines.append("")
    if a.bench != "locomo-qa":
        lines.append("tau-bench dry runs use the toy environment unless you ran them with --tau-env official "
                     "(tau-bench installed): the real policy wiki and tool list are much longer, so run that dry "
                     "run first for a usable estimate.")
    lines.append("Token counts are characters/4 estimates of the real prompts; set --max-usd to what you are "
                 "willing to spend: the run stops before it would pass it.")
    return "\n".join(lines)
