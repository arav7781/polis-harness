"""Lex demo: shared business definitions under change (no model API needed).

    python -m polis.lex_demo [--workers 12] [--suppliers 24]

1. The GST rule pack is seeded as governed definitions. Month 1 runs with N
   worker agents; every task pins the exact rule versions it used, and the
   verifier checks results with the same rules.
2. Two analyst agents propose new versions of ``gst/amount_match`` through
   their own tool calls. One is a careful rewrite; the other quietly widens
   the tolerance to 15%, which would wave through invoices that are 10% off.
3. Lex runs both on the same sample invoices. The careful one agrees with
   the governed rule on every sample; the other disagrees, and the report
   shows on which invoices. A human steward rejects one and approves the
   other, and the impact report lists every month-1 task that relied on the
   old version and whether its answers would change.
4. Month 2 runs on the new version. Discovery turns finished work into
   learned facts about suppliers, and outcome scores show how well each
   rule's results held up with the verifier.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import tempfile
from typing import Any, Optional

from .kernel.loader import Harness
from .kernel.types import AgentSpec

KEY = "gst/amount_match"
CAREFUL_EXPR = 'abs(b.taxable - row.taxable) <= max(use("gst/amount_tolerance"), 0.00001 * row.taxable)'
SLOPPY_EXPR = "abs(b.taxable - row.taxable) <= 0.15 * row.taxable"


def _proposal(active: Any, expr: str, examples: list, title: str, body: str) -> dict:
    d = active.to_dict()
    d["spec"] = dict(d["spec"], expr=expr)
    d["title"] = title
    d["body"] = body
    d["examples"] = examples
    return {k: d[k] for k in ("key", "kind", "title", "spec", "body", "synonyms", "examples", "sources")}


def _analyst_policy(definition: dict, rationale: str):
    """Read the rule, propose a new version; if someone else wrote first
    (compare-and-set conflict), re-read and propose on top of it."""
    import re
    from .plugins.llm_scripted import last_tool_results, step

    def policy(req: Any) -> Any:
        n = step(req)
        if n == 0:
            return {"tool": "lex_get", "args": {"key": KEY}}
        last = last_tool_results(req)
        text = last[0].content if last else ""
        if n == 1 or (n <= 3 and "conflict on" in text):
            m = re.search(r"wrote version (\d+)", text)
            expected = int(m.group(1)) if m else 1
            return {"tool": "lex_propose", "args": {"definition": definition, "rationale": rationale,
                                                    "expected_version": expected}}
        return "Proposal sent for review."
    return policy


def _example_text(d: Any, c: Any) -> str:
    """One disagreement in plain numbers, found by re-running the sample."""
    from .lex.packs import gst as pack
    for s in pack.samples(d):
        r, b = s.get("row"), s.get("b")
        if r and b and _ten_percent_pair([s]):
            pct = abs(b["taxable"] - r["taxable"]) / r["taxable"] * 100
            return (f", e.g. register {r['taxable']:,.2f} vs GSTR-2B {b['taxable']:,.2f} ({pct:.0f}% apart): "
                    "it calls this a match, the governed rule does not")
    return ""


def r_session_events(result: Any, ctx: Any) -> list[str]:
    try:
        return [m.content for m in ctx.sessions.open(result.session_id).messages() if m.role == "tool"]
    except Exception:
        return []


def _ten_percent_pair(samples: list[dict]) -> Optional[dict]:
    for s in samples:
        r, b = s.get("row"), s.get("b")
        if r and b and r["taxable"] and 0.05 < abs(b["taxable"] - r["taxable"]) / r["taxable"] < 0.15:
            return s
    return None


async def run(workers: int = 12, suppliers: int = 24, workspace: Optional[str] = None,
              out: Any = None) -> dict:
    from .lex.packs import gst as pack
    out = out or sys.stdout
    say = lambda *a: print(*a, file=out)  # noqa: E731
    ws = workspace or tempfile.mkdtemp(prefix="polis-lex-")
    settings = {"subagents": {"max_concurrency": max(32, workers), "max_total": 5000,
                              "max_children_per_agent": 5000}}
    h = Harness.from_profile("test", patches=[[{"id": "gst", "config": {"suppliers": suppliers, "months": 2}}]],
                             settings=settings, workspace=ws, read_files=False)
    report: dict = {"workspace": ws}
    await h.start()
    try:
        ctx = h.ctx
        lex, svc, core = ctx.lex, ctx.gst, ctx.polis
        data = svc.load_dataset(suppliers=suppliers, months=2)
        checks = svc.checks()
        governed = lex.store.list(domain="gst", status="active")
        say(f"1. Seeded {len(governed)} governed GST definitions. Running month {data['periods'][0]} "
            f"with {workers} worker agents...")

        async def month(i: int, prev: Optional[str]) -> str:
            p = data["periods"][i]
            run_id = f"gst-{p}"
            tasks = svc.tasks_for_month(p, prev_run_id=prev)
            res = await ctx.orchestrator.run(f"Reconcile ITC for {p} (synthetic data)", workers=workers,
                                             worker="gst-worker", planner="gst-planner", tasks=tasks,
                                             checks=checks, run_id=run_id)
            await lex.drain()
            uses = lex.store.uses(key=KEY)
            pinned = {u["version"] for u in uses if str(u["task_id"]).startswith(run_id)}
            say(f"   {p}: {res['done']}/{res['total']} tasks verified; tasks pinned {KEY} "
                f"version(s) {sorted(pinned)}")
            report[p] = {"done": res["done"], "total": res["total"], "pinned": sorted(pinned)}
            return run_id

        run1 = await month(0, None)
        active = lex.store.get(KEY)
        samples = pack.samples(active)
        ten = _ten_percent_pair(samples)

        say("\n2. Two analyst agents propose new versions of the invoice amount rule.")
        careful = _proposal(active, CAREFUL_EXPR, copy.deepcopy([e.__dict__ for e in active.examples]),
                            "Taxable values agree within the tolerance (scaled for very large invoices)",
                            "Same as before, but allows 0.001% of the taxable value on very large invoices "
                            "so paise rounding on crore-sized bills is not flagged.")
        sloppy_examples = [e.__dict__ for e in active.examples if e.expect is True]
        if ten:
            sloppy_examples.append({"name": "10% apart is rounding", "input": ten, "expect": True})
        sloppy = _proposal(active, SLOPPY_EXPR, sloppy_examples,
                           "Taxable values agree within 15%",
                           "Differences up to 15% are rounding and should count as a match.")
        agents = ctx.agents
        for name, defn, why in (("careful-analyst", careful, "large invoices get flagged for paise rounding"),
                                ("sloppy-analyst", sloppy, "too many invoices end up as amount mismatches")):
            ctx.llm.register(name, _analyst_policy(defn, why))
            spec = AgentSpec(name=name, instructions="Improve the GST rules through lex_propose.",
                             tools=["lex_get", "lex_propose"], max_steps=5)
            r = await agents.create(spec).run(f"Review {KEY} and propose a fix: {why}.")
            conflicts = sum(1 for e in r_session_events(r, ctx) if "conflict on" in e)
            say(f"   {name}: {r.output}" + (f" (its first try hit a version conflict: someone had written "
                                             f"first, so it re-read and proposed on top)" if conflicts else ""))

        queue = lex.gov.queue(domain="gst")
        say(f"\n3. Evidence: each proposal was run on {len(samples)} sample invoice pairs "
            "against the governed rule.")
        verdicts = {}
        for item in queue:
            d, rep = item["definition"], item["report"]
            if d.key != KEY:
                continue
            c = next((x for x in rep.conflicts if x.other.startswith(KEY + "@")), None)
            agrees = c is None or c.differ == 0
            say(f"   {d.ref} by {d.author}: examples {'pass' if all(e.ok for e in rep.examples) else 'FAIL'}; "
                + ("agrees with the governed rule on every sample" if agrees else
                   f"disagrees with the governed rule on {c.differ} of {c.total} samples"
                   + _example_text(d, c)))
            verdicts[d.version] = (d, agrees)
        steward = "human:demo-steward"
        approved = None
        for v, (d, agrees) in sorted(verdicts.items()):
            if agrees:
                imp = await lex.approve(KEY, v, steward, note="equivalent on samples, clearer for large invoices")
                approved = (v, imp)
            else:
                await lex.reject(KEY, v, steward, reason="would accept invoices that are about 10% apart")
                say(f"   steward rejected {KEY}@{v}: would accept invoices that are about 10% apart")
        if approved:
            v, imp = approved
            ch = imp.changed_samples
            say(f"   steward approved {KEY}@{v}. Impact: {len(imp.tasks)} month-1 task(s) used version "
                f"{imp.old_version}; dependants {imp.dependants}; answers changed on "
                f"{ch.differ if ch else 0} of {ch.total if ch else 0} samples, so nothing needs redoing.")
            report["impact"] = {"tasks": len(imp.tasks), "dependants": imp.dependants,
                                "changed": ch.differ if ch else 0}
        say(f"\n4. Month {data['periods'][1]} runs on the new version...")
        await month(1, run1)

        from .lex import discovery
        found = discovery.discover(lex.store, core.board, gov=lex.gov) if hasattr(discovery, "discover") \
            else discovery.discover_gst(lex.store, core.board, gov=lex.gov)
        learned = [d for d in lex.store.list(domain="gst", status="active") if d.key.startswith("gst/supplier/")]
        late = [d for d in learned if d.key.endswith("/late_rate")]
        say(f"   discovery learned {len(learned)} supplier facts from finished tasks (bronze tier, each citing "
            f"its tasks), e.g. {late[0].key} = {late[0].spec.get('value')}" if late else
            f"   discovery learned {len(learned)} supplier facts")
        for key in ("gst/classify", KEY):
            s = await lex.scores(key)
            say(f"   outcome score {key}: {s.get('passed', 0)} verified tasks relied on it, "
                f"{s.get('failed', 0)} failed, score {s.get('score', 0):.2f}")
        hist = lex.store.history(KEY)
        say(f"   {KEY} history: " + ", ".join(f"v{d.version} {d.status}/{d.tier}" for d in hist))
        report.update(history=[(d.version, d.status, d.tier) for d in hist], learned=len(learned))
        report["ok"] = (all(report[p]["done"] == report[p]["total"] for p in data["periods"])
                        and approved is not None
                        and any(d.status == "rejected" for d in hist)
                        and report[data["periods"][1]]["pinned"] == [approved[0]])
        say("\nPASS" if report["ok"] else "\nFAIL")
    finally:
        await h.stop()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--suppliers", type=int, default=24)
    ap.add_argument("--workspace")
    a = ap.parse_args(argv)
    return 0 if asyncio.run(run(a.workers, a.suppliers, a.workspace))["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
