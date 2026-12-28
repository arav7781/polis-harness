"""Synthetic GST input tax credit (GSTR-2B) reconciliation.

The business problem Polis is aimed at first. Each month a business matches
its purchase register against what its suppliers reported on the GST portal
(GSTR-2B). Rules match the easy cases; the leftovers are what agents handle:
invoice-number typos, amount mismatches, IGST filed as CGST+SGST, and
suppliers who file late, which moves the credit into a later month. That last
case is why memory has to persist across months.

Everything here is synthetic. Never put real taxpayer data in this harness.

One task = one supplier for one month. The worker reads the supplier's
pending (late) invoices from shared memory, reconciles, writes the new pending
set back, and submits. The verifier checks the result against the generator's
ground truth and that the totals tie out.
"""

from __future__ import annotations

import random
import re
import string
from typing import Any, Optional

LABELS = ("matched", "matched_fuzzy", "amount_mismatch", "tax_head_mismatch", "missing")


def period(month: int) -> str:
    return f"2026-{month:02d}"


def _gstin(rng: random.Random, i: int) -> str:
    state = rng.choice(["27", "29", "07", "33", "24", "09"])
    pan = "".join(rng.choice(string.ascii_uppercase) for _ in range(5)) + f"{i:04d}" + rng.choice(string.ascii_uppercase)
    return f"{state}{pan}1Z{rng.choice(string.digits)}"


def _typo(inv: str, rng: random.Random) -> str:
    n = int(inv.split("-")[1])
    return rng.choice([f"inv/{n}", f"INV {n:04d}", f"Inv-{n:05d}", f"INV{n}"])


def normalise(inv: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]", "", inv).upper()
    m = re.match(r"([A-Z]*)0*(\d+)$", s)
    return f"{m.group(1)}{int(m.group(2))}" if m else s


def generate(seed: int = 7, suppliers: int = 48, months: int = 2, start_month: int = 10,
             invoices: tuple = (3, 7)) -> dict:
    """Return ``{"tasks": {(gstin, period): payload}, "truth": {...}}``.

    Every supplier files at least one invoice late in its first month, so the
    credit moves into the next month and must be remembered."""
    rng = random.Random(seed)
    data: dict[str, Any] = {"tasks": {}, "truth": {}, "suppliers": [], "periods": []}
    gstins = [_gstin(rng, i) for i in range(suppliers)]
    data["suppliers"] = gstins
    late: dict[str, list] = {g: [] for g in gstins}  # filed late, shows in a later 2B
    counter = 0
    for mi in range(months):
        p = period(start_month + mi)
        data["periods"].append(p)
        for g in gstins:
            register, b2, labels = [], [], {}
            # late filings from earlier months show up now
            arrived = late[g]
            late[g] = []
            for row in arrived:
                b2.append(dict(row))
            n = rng.randint(*invoices)
            for k in range(n):
                counter += 1
                inv = f"INV-{counter:04d}"
                taxable = round(rng.uniform(5_000, 200_000), 2)
                rate = rng.choice([0.05, 0.12, 0.18, 0.28])
                tax = round(taxable * rate, 2)
                inter = rng.random() < 0.4
                row = {"inv": inv, "taxable": taxable, "igst": tax if inter else 0.0,
                       "cgst": 0.0 if inter else round(tax / 2, 2), "sgst": 0.0 if inter else round(tax - round(tax / 2, 2), 2)}
                register.append(row)
                if mi == 0 and k == 0 and mi < months - 1:
                    kind = "missing"
                else:
                    kind = rng.choices(LABELS, weights=[60, 12, 8, 8, 12])[0]
                    if kind == "missing" and mi == months - 1:
                        kind = "matched"  # keep the last month self-contained
                labels[inv] = kind
                r2 = dict(row)
                if kind == "matched":
                    b2.append(r2)
                elif kind == "matched_fuzzy":
                    r2["inv"] = _typo(inv, rng)
                    b2.append(r2)
                elif kind == "amount_mismatch":
                    r2["taxable"] = round(taxable * rng.choice([0.9, 1.1, 0.5]), 2)
                    b2.append(r2)
                elif kind == "tax_head_mismatch":
                    if inter:
                        r2.update(igst=0.0, cgst=round(tax / 2, 2), sgst=round(tax - round(tax / 2, 2), 2))
                    else:
                        r2.update(igst=tax, cgst=0.0, sgst=0.0)
                    b2.append(r2)
                else:  # missing now, filed next month
                    late[g].append(dict(row))
            rng.shuffle(b2)
            data["tasks"][(g, p)] = {"gstin": g, "period": p, "register": register, "gstr2b": b2}
            data["truth"][(g, p)] = {
                "labels": labels,
                "late_cleared": sorted(r["inv"] for r in arrived),
                "pending_after": sorted(r["inv"] for r in late[g]),
            }
    return data


def task_id(gstin: str, p: str) -> str:
    return f"gst-{gstin}-{p}"


def memory_key(gstin: str) -> str:
    return f"gst/{gstin}/pending"


def _tax(r: dict) -> float:
    return round(r["igst"] + r["cgst"] + r["sgst"], 2)


def reconcile(payload: dict, pending: Optional[dict], error_rate: float = 0.0,
              rng: Optional[random.Random] = None) -> tuple[dict, dict]:
    """The stub agent: a deterministic reconciler standing in for a model.

    ``pending`` is the supplier's pending map from shared memory
    (``{inv: {"period", "tax", "status"}}``). Returns ``(result, new_pending)``.
    ``error_rate`` makes a sloppy agent for CV experiments."""
    rng = rng or random.Random(0)
    # Make the write a pure function of (memory before this month, payload):
    # undo whatever an earlier attempt at this same month wrote, so a retry
    # after a failed or crashed attempt gives the same answer.
    p = payload["period"]
    before, pending = dict(pending or {}), {}
    for k, v in before.items():
        if v["period"] == p:
            continue
        if v.get("cleared_in") == p:
            v = {"period": v["period"], "tax": v["tax"], "status": "pending"}
        pending[k] = v
    by_norm = {}
    for r in payload["gstr2b"]:
        by_norm.setdefault(normalise(r["inv"]), []).append(r)
    labels: dict[str, str] = {}
    itc_now = itc_held = 0.0
    used = set()
    for r in payload["register"]:
        cands = by_norm.get(normalise(r["inv"]), [])
        if not cands:
            lab = "missing"
        else:
            m = cands[0]
            used.add(id(m))
            if abs(m["taxable"] - r["taxable"]) > 1.0:
                lab = "amount_mismatch"
            elif (m["igst"] > 0) != (r["igst"] > 0):
                lab = "tax_head_mismatch"
            else:
                lab = "matched" if m["inv"] == r["inv"] else "matched_fuzzy"
        if error_rate and rng.random() < error_rate:
            lab = rng.choice([x for x in LABELS if x != lab])
        labels[r["inv"]] = lab
        if lab in ("matched", "matched_fuzzy"):
            itc_now += _tax(r)
        else:
            itc_held += _tax(r)
        if lab == "missing":
            pending[r["inv"]] = {"period": payload["period"], "tax": _tax(r), "status": "pending"}
    late_cleared, itc_late = [], 0.0
    for r in payload["gstr2b"]:
        if id(r) in used:
            continue
        key = next((k for k, v in pending.items() if normalise(k) == normalise(r["inv"])
                    and v["status"] == "pending" and v["period"] < payload["period"]), None)
        if key is not None:
            pending[key] = {**pending[key], "status": "cleared", "cleared_in": payload["period"]}
            late_cleared.append(key)
            itc_late += _tax(r)
    result = {
        "gstin": payload["gstin"], "period": payload["period"], "labels": labels,
        "itc_now": round(itc_now, 2), "itc_held": round(itc_held, 2), "itc_late": round(itc_late, 2),
        "late_cleared": sorted(late_cleared),
    }
    return result, pending


def make_check(data: dict):
    """The verifier's check for ``gst.reconcile`` tasks."""
    def check(payload: dict, result: dict) -> tuple:
        truth = data["truth"][(payload["gstin"], payload["period"])]
        reg_total = round(sum(_tax(r) for r in payload["register"]), 2)
        if abs(result["itc_now"] + result["itc_held"] - reg_total) > 0.01:
            return False, "totals do not tie out"
        wrong = [k for k, v in truth["labels"].items() if result["labels"].get(k) != v]
        if wrong:
            return False, f"{len(wrong)} invoice(s) misclassified"
        if result["late_cleared"] != truth["late_cleared"]:
            return False, "late filings not carried over"
        return True, "ties out, every invoice justified"
    return check


def memory_errors(data: dict, facts: dict) -> list[str]:
    """Suppliers whose remembered pending set differs from the truth after the
    last month (what a corrupted memory looks like)."""
    last = data["periods"][-1]
    bad = []
    for g in data["suppliers"]:
        f = facts.get(memory_key(g))
        value = f.value if f is not None else {}
        pending_now = sorted(k for k, v in value.items() if v["status"] == "pending")
        cleared = sorted(k for k, v in value.items() if v["status"] == "cleared")
        want_cleared = sorted(i for (gg, p), t in data["truth"].items() if gg == g for i in t["late_cleared"])
        if pending_now != data["truth"][(g, last)]["pending_after"] or cleared != want_cleared:
            bad.append(g)
    return bad
