"""Lex discovery: learned facts mined from finished work.

Verified work on the board is evidence about the business. Discovery reads
finished tasks and proposes what they show as ``learned`` Lex facts, with
the tasks as sources, so the next agent (and the next month) starts from
what earlier tasks found instead of re-learning it.

GST (synthetic data only): for every supplier seen in ``gst.reconcile``
tasks in state ``done`` (i.e. passed by the verifier):

* ``gst/supplier/<GSTIN>/invoice_formats``: the invoice-number formats the
  supplier used in its GSTR-2B rows, e.g. ``INV-<n:04>`` (zero-padded to 4
  digits), ``inv/<n>`` (no padding), most frequent first, with counts;
* ``gst/supplier/<GSTIN>/late_rate``: invoices it filed late (cleared in a
  later month's GSTR-2B: the result's ``late_cleared``) divided by its
  register invoices in those tasks.

With a :class:`polis.lex.governance.Governance` the facts are *proposed*
(tier ``learned``; the default policy activates passing learned facts that
do not conflict with an active version); without one they are put directly
as ``learned`` + ``active``. Discovery is idempotent: a fact whose latest
version already has the same content is not written again.
"""

from __future__ import annotations

import copy
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

from .model import CheckReport, Definition, Example, Source

AUTHOR = "discovery:gst"
TASK_TYPE = "gst.reconcile"
_DIGITS = re.compile(r"\d+")


def invoice_format(inv: str) -> str:
    """The shape of an invoice number: every digit run becomes ``<n>``, or
    ``<n:0W>`` when it is zero-padded to width W (``"INV 0012"`` ->
    ``"INV <n:04>"``, ``"inv/12"`` -> ``"inv/<n>"``)."""
    def repl(m: re.Match) -> str:
        d = m.group(0)
        return f"<n:0{len(d)}>" if len(d) > 1 and d.startswith("0") else "<n>"
    return _DIGITS.sub(repl, str(inv))


def _task_rows(board_or_rows: Any) -> list[dict]:
    src = board_or_rows
    if hasattr(src, "board") and not hasattr(src, "tasks"):
        src = src.board
    if hasattr(src, "tasks") and callable(src.tasks):
        try:
            return list(src.tasks(state="done"))
        except TypeError:
            return list(src.tasks())
    return list(src or [])


def _finished_gst(board_or_rows: Any) -> list[tuple[str, dict, dict]]:
    """``(task id, payload, result)`` of every finished gst.reconcile task."""
    from polis.plugins.gst_agents import _is_payload, _unwrap, extract_result
    out = []
    for t in _task_rows(board_or_rows):
        if not isinstance(t, dict):
            continue
        if t.get("type", TASK_TYPE) != TASK_TYPE or t.get("state", "done") != "done":
            continue
        payload = _unwrap(t.get("payload"))
        if not _is_payload(payload):
            continue
        result = extract_result(t.get("result"))
        if result is None or result.get("gstin") != payload["gstin"] or result.get("period") != payload["period"]:
            continue
        tid = str(t.get("task_id") or t.get("id") or f"gst-{payload['gstin']}-{payload['period']}")
        out.append((tid, payload, result))
    return sorted(out, key=lambda x: (x[1]["gstin"], x[1]["period"], x[0]))


def _content(defn: Definition) -> dict:
    from .packs.gst import content
    return content(defn)


def gst_facts(board_or_rows: Any) -> list[Definition]:
    """The learned GST facts the finished tasks support (not yet written)."""
    stats: dict[str, dict] = defaultdict(lambda: {"formats": Counter(), "invoices": 0, "late": set(),
                                                  "tasks": [], "periods": set()})
    for tid, payload, result in _finished_gst(board_or_rows):
        s = stats[payload["gstin"]]
        s["tasks"].append(tid)
        s["periods"].add(payload["period"])
        for b in payload["gstr2b"]:
            s["formats"][invoice_format(b.get("inv", ""))] += 1
        s["invoices"] += len(payload["register"])
        s["late"].update(str(x) for x in result.get("late_cleared") or [])
    defs: list[Definition] = []
    for g in sorted(stats):
        s = stats[g]
        sources = [Source("task", t, "finished gst.reconcile task") for t in sorted(set(s["tasks"]))]
        sources.append(Source("discovery", "polis/lex/discovery.py", "discover_gst"))
        periods = sorted(s["periods"])
        span = f"{periods[0]}..{periods[-1]}" if periods else ""
        ranked = sorted(s["formats"].items(), key=lambda kv: (-kv[1], kv[0]))
        fmt_value = {"formats": [f for f, _ in ranked], "counts": dict(ranked),
                     "rows": sum(s["formats"].values())}
        defs.append(Definition(
            key=f"gst/supplier/{g}/invoice_formats", kind="fact",
            title=f"Invoice-number formats of supplier {g}",
            spec={"value": fmt_value, "subject": f"gst/supplier:{g}"},
            body=(f"Formats supplier {g} used for invoice numbers in its GSTR-2B rows ({span}, "
                  f"{fmt_value['rows']} rows, {len(sources) - 1} finished task(s)). `<n>` is a number, "
                  "`<n:04>` a number zero-padded to 4 digits. Most frequent first: "
                  + ", ".join(f"`{f}` x{n}" for f, n in ranked)
                  + ". Normalise with `gst/normalise_invoice` before matching. Learned from synthetic data."),
            synonyms=["invoice formats", "invoice number format", f"{g} invoice formats"],
            examples=[Example("the formats seen", {}, copy.deepcopy(fmt_value))],
            sources=sources, author=AUTHOR, depends_on=[],
            meta={"gstin": g, "periods": periods}))
        rate = round(len(s["late"]) / s["invoices"], 4) if s["invoices"] else 0.0
        defs.append(Definition(
            key=f"gst/supplier/{g}/late_rate", kind="fact",
            title=f"Late-filing rate of supplier {g}",
            spec={"value": rate, "subject": f"gst/supplier:{g}"},
            body=(f"Share of supplier {g}'s invoices that it filed late, so they showed in a later month's "
                  f"GSTR-2B and their credit was held until then: {len(s['late'])} late of "
                  f"{s['invoices']} register invoices ({span}, {len(sources) - 1} finished task(s)). "
                  "A high rate means `missing` invoices from this supplier will likely arrive next month. "
                  "Learned from synthetic data."),
            synonyms=["late filing rate", "late filer", f"{g} late rate"],
            examples=[Example("the rate", {}, rate)],
            sources=sources, author=AUTHOR, depends_on=[],
            meta={"gstin": g, "periods": periods, "late": len(s["late"]), "invoices": s["invoices"]}))
    return defs


def discover_gst(lex_store: Any, board_or_rows: Any, gov: Any = None) -> list[CheckReport]:
    """Mine finished ``gst.reconcile`` tasks (a Board, something with
    ``.board``, or a list of board task dicts) for learned supplier facts.

    Each new or changed fact is proposed through ``gov.propose`` (author
    ``discovery:gst``), or, without ``gov``, put as ``learned`` + ``active``.
    Facts whose latest version has the same content are skipped, so a second
    run over the same tasks writes nothing. Returns one report per fact
    written (``ok`` is the automatic check's verdict; direct puts are ok)."""
    from polis.memory import Conflict
    reports: list[CheckReport] = []
    for defn in gst_facts(board_or_rows):
        latest = lex_store.latest(defn.key)
        if latest is not None and _content(latest) == _content(defn):
            continue  # already known (or already proposed / rejected with this very content)
        expected = latest.version if latest is not None else 0
        try:
            if gov is not None:
                reports.append(gov.propose(defn, AUTHOR, expected_version=expected,
                                           rationale=f"mined from {len(defn.sources) - 1} finished task(s)"))
            else:
                d = copy.deepcopy(defn)
                d.status, d.tier = "active", "learned"
                saved = lex_store.put(d, expected, AUTHOR, note="discovered from finished tasks")
                reports.append(CheckReport(key=saved.key, version=saved.version, ok=True))
        except Conflict:
            continue  # another discoverer wrote first; the next run compares against it
    return reports


def discover(lex_store: Any, board_or_rows: Any, gov: Any = None,
             domains: Iterable[str] = ("gst",)) -> list[CheckReport]:
    """Run every discoverer for ``domains`` (only ``gst`` today)."""
    out: list[CheckReport] = []
    for dom in domains:
        if dom == "gst":
            out.extend(discover_gst(lex_store, board_or_rows, gov))
    return out
