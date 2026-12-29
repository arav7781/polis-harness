"""The GST pack: GSTR-2B reconciliation rules as governed Lex definitions.

The reconciliation in :mod:`polis.gst` (synthetic data only) is written down
here as Lex definitions, so agents, the scripted workers and the verifier all
evaluate *the same* rules at a pinned version:

* terms ``gst/gstr_2b`` and ``gst/itc``; concepts ``gst/invoice``,
  ``gst/supplier`` and ``gst/reconciliation_result``; relation
  ``gst/supplier_invoices``;
* function ``gst/normalise_invoice`` (the invoice-number normaliser, exactly
  :func:`polis.gst.normalise`), fact ``gst/amount_tolerance`` (1.00 INR),
  function ``gst/tax``;
* rules ``gst/amount_match`` and ``gst/tax_head_match``; function
  ``gst/classify`` (the five labels of :func:`polis.gst.reconcile`);
* metrics ``gst/itc_now`` and ``gst/itc_held``; rule ``gst/totals_tie_out``.

Every evaluable definition carries examples computed from
:func:`polis.gst.generate` data, so a changed rule that no longer agrees with
the reference reconciler fails its own examples before review.

``seed(lex_store)`` puts them as ``active`` + ``governed`` (reviewed by
``pack:gst``), skipping keys whose active version has the same content.
:func:`labels_via_lex` labels a whole task with the active (or pinned)
definitions; the GST verifier check and the scripted worker both use it.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from typing import Any, Callable, Optional

from polis import gst as G

from ..model import Definition, Example, Source

ACTOR = "pack:gst"
DOMAIN = "gst"

# Lex expressions -----------------------------------------------------------

NORMALISE_EXPR = (r're_sub("^([A-Z]*)0*([0-9]+)$", "\\1\\2", '
                  r'upper(re_sub("[^A-Za-z0-9]", "", s)))')
TAX_EXPR = "round(r.igst + r.cgst + r.sgst, 2)"
AMOUNT_MATCH_EXPR = 'abs(b.taxable - row.taxable) <= use("gst/amount_tolerance")'
TAX_HEAD_MATCH_EXPR = "(b.igst > 0) == (row.igst > 0)"
CLASSIFY_EXPR = (
    '"missing" if b == None else ('
    '"missing" if use("gst/normalise_invoice", b.inv) != use("gst/normalise_invoice", row.inv) else ('
    '"amount_mismatch" if not use("gst/amount_match", row, b) else ('
    '"tax_head_mismatch" if not use("gst/tax_head_match", row, b) else ('
    '"matched" if b.inv == row.inv else "matched_fuzzy"))))'
)
ITC_NOW_EXPR = 'round(sum(use("gst/tax", r) for r in rows if startswith(get(labels, r.inv, ""), "matched")), 2)'
ITC_HELD_EXPR = ('round(sum(use("gst/tax", r) for r in rows '
                 'if not startswith(get(labels, r.inv, ""), "matched")), 2)')
TOTALS_EXPR = "abs(row.itc_now + row.itc_held - row.register_total) <= 0.01"

SRC_GST = Source("doc", "polis/gst.py", "synthetic GSTR-2B generator and reference reconciler")
SRC_SKILL = Source("doc", "polis/skills/gst-reconciliation/SKILL.md", "worker procedure")
SRC_LEX = Source("doc", "docs/LEX.md", "The GST pack")


# Sample data (synthetic) ---------------------------------------------------

@lru_cache(maxsize=4)
def _sample(seed: int = 7, suppliers: int = 12, months: int = 2) -> dict:
    return G.generate(seed=seed, suppliers=suppliers, months=months)


def first_match(row: dict, gstr2b: list, norm: Callable[[str], str] = G.normalise) -> Optional[dict]:
    """The GSTR-2B row :func:`polis.gst.reconcile` compares ``row`` with: the
    first one whose invoice number normalises to the same (None if none)."""
    target = norm(str(row["inv"]))
    return next((b for b in gstr2b if norm(str(b["inv"])) == target), None)


def _pairs() -> dict[str, list[tuple[dict, Optional[dict]]]]:
    """(register row, GSTR-2B row) pairs from the sample, by reference label."""
    data = _sample()
    out: dict[str, list] = {lab: [] for lab in G.LABELS}
    for key in sorted(data["tasks"]):
        payload = data["tasks"][key]
        result, _ = G.reconcile(payload, {})
        for r in payload["register"]:
            out[result["labels"][r["inv"]]].append((r, first_match(r, payload["gstr2b"])))
    return out


def _tasks(n: int = 2) -> list[tuple[dict, dict]]:
    """(payload, reference result) for the first ``n`` sample tasks with a
    mix of labels."""
    data = _sample()
    picked = []
    for key in sorted(data["tasks"]):
        payload = data["tasks"][key]
        result, _ = G.reconcile(payload, {})
        if len(set(result["labels"].values())) >= 2:
            picked.append((payload, result))
        if len(picked) >= n:
            break
    return picked


def _typos() -> list[str]:
    """Invoice numbers as suppliers typed them in GSTR-2B (one per style)."""
    seen: dict[str, str] = {}
    data = _sample()
    for key in sorted(data["tasks"]):
        for b in data["tasks"][key]["gstr2b"]:
            inv = b["inv"]
            if inv.startswith("INV-"):
                continue
            style = "".join("9" if c.isdigit() else c for c in inv).rstrip("9")
            seen.setdefault(style, inv)
    return [seen[k] for k in sorted(seen)]


def _row(r: Optional[dict]) -> Optional[dict]:
    return copy.deepcopy(r) if r is not None else None


# The definitions -----------------------------------------------------------

def definitions() -> list[Definition]:
    """The GST pack, dependencies before dependants."""
    pairs = _pairs()
    tasks = _tasks(2)
    data = _sample()
    g0 = data["suppliers"][0]
    p0 = data["periods"][0]
    pay0 = data["tasks"][(g0, p0)]
    inv0 = pay0["register"][0]
    defs: list[Definition] = []

    def add(**kw: Any) -> None:
        kw.setdefault("sources", [SRC_GST, SRC_LEX])
        defs.append(Definition(author=ACTOR, **kw))

    # -- vocabulary --------------------------------------------------------
    add(key="gst/gstr_2b", kind="term", title="GSTR-2B",
        spec={"meaning": "The monthly, auto-drafted statement on the GST portal listing the invoices a "
                         "business's suppliers reported for it; the basis for claiming input tax credit."},
        body=("GSTR-2B is a read-only statement the GST portal drafts each month for every buyer. It lists "
              "the invoices that suppliers reported against the buyer's GSTIN. A buyer may claim input tax "
              "credit only for invoices that appear in it, so each month the purchase register is matched "
              "against GSTR-2B. Suppliers who file late appear in a later month's GSTR-2B. In Polis every "
              "GSTR-2B row is synthetic: `{inv, taxable, igst, cgst, sgst}`."),
        synonyms=["GSTR 2B", "2B", "gstr2b", "auto-drafted ITC statement", "supplier filings"],
        examples=[Example("a 2B row from the sample", {"phrase": "GSTR-2B row", "row": _row(pay0["gstr2b"][0])},
                          "gst/gstr_2b"),
                  Example("the supplier-reported side", {"phrase": "what suppliers filed for " + p0},
                          "gst/gstr_2b")])
    add(key="gst/itc", kind="term", title="Input tax credit (ITC)",
        spec={"meaning": "GST paid on purchases that a business may set off against the GST it owes on "
                         "sales, once the supplier has reported the invoice (it shows in GSTR-2B)."},
        body=("Input tax credit is the tax (IGST, or CGST plus SGST) charged on a purchase invoice. It is "
              "claimable *now* when the invoice matches GSTR-2B (`gst/itc_now`), otherwise it is *held* "
              "(`gst/itc_held`) until the mismatch is fixed or the late filing arrives. The tax of one "
              "invoice is `gst/tax`."),
        synonyms=["input tax credit", "ITC", "input credit", "claimable GST", "eligible ITC"],
        examples=[Example("tax on a register invoice is its ITC", {"phrase": "ITC", "row": _row(inv0)},
                          "gst/itc"),
                  Example("credit claimable this month", {"phrase": "input tax credit for " + p0}, "gst/itc")])
    add(key="gst/invoice", kind="concept", title="Invoice (register or GSTR-2B row)",
        spec={"attributes": {"inv": "str", "taxable": "float (INR)", "igst": "float (INR)",
                             "cgst": "float (INR)", "sgst": "float (INR)"},
              "key": ["inv"]},
        body=("One purchase invoice as a row: `inv` the invoice number as written (suppliers' formats "
              "differ, see `gst/normalise_invoice`), `taxable` the taxable value, and the tax split into "
              "`igst` (inter-state) or `cgst` + `sgst` (intra-state). The same shape is used for the "
              "buyer's purchase register and for the supplier-reported GSTR-2B."),
        synonyms=["purchase invoice", "bill", "register row", "2B row", "tax invoice"],
        examples=[Example("register row", {"row": _row(inv0)}, True),
                  Example("GSTR-2B row", {"row": _row(pay0["gstr2b"][-1])}, True)])
    add(key="gst/supplier", kind="concept", title="Supplier (identified by GSTIN)",
        spec={"attributes": {"gstin": "str (15 chars)", "invoices": "list[gst/invoice]"}, "key": ["gstin"]},
        body=("A business that sells to us, identified by its 15-character GSTIN (state code, PAN, entity "
              "number, `Z`, check digit). Reconciliation runs one supplier for one month; what we learn "
              "about a supplier (its invoice-number formats, how often it files late) is kept under "
              "`gst/supplier/<GSTIN>/...`."),
        synonyms=["vendor", "seller", "GSTIN", "counterparty"],
        examples=[Example("a sample supplier", {"row": {"gstin": g0}}, True),
                  Example("another sample supplier", {"row": {"gstin": data["suppliers"][1]}}, True)])
    add(key="gst/reconciliation_result", kind="concept", title="Reconciliation result (one supplier, one month)",
        spec={"attributes": {"gstin": "str", "period": "YYYY-MM", "labels": "dict[inv -> label]",
                             "itc_now": "float", "itc_held": "float", "itc_late": "float",
                             "late_cleared": "list[str]", "register_total": "float (derived)"},
              "key": ["gstin", "period"]},
        body=("What a worker answers for one `gst.reconcile` task: a label per register invoice "
              "(`gst/classify`), the credit claimable now and held, late filings cleared this month and "
              "their tax. `register_total` is the register's total tax, used by `gst/totals_tie_out`."),
        synonyms=["reconcile result", "ITC reconciliation", "2B reconciliation result"],
        examples=[Example("reference result", {"row": copy.deepcopy(t[1])}, True) for t in tasks])
    add(key="gst/supplier_invoices", kind="relation", title="A supplier's invoices",
        spec={"from": "gst/supplier", "to": "gst/invoice", "cardinality": "1:n", "via": "gstin"},
        body=("Each supplier (GSTIN) issues many invoices; each invoice belongs to exactly one supplier. A "
              "reconciliation task holds one supplier's register rows and GSTR-2B rows for one month."),
        synonyms=["supplier invoices", "invoices of a supplier"],
        examples=[Example("sample supplier's register", {"gstin": g0, "invoices": [r["inv"] for r in pay0["register"]]},
                          len(pay0["register"])),
                  Example("sample supplier's GSTR-2B", {"gstin": g0, "invoices": [r["inv"] for r in pay0["gstr2b"]]},
                          len(pay0["gstr2b"]))])

    # -- functions, facts, rules -------------------------------------------
    norm_inputs = [inv0["inv"]] + _typos()
    add(key="gst/normalise_invoice", kind="function", title="Normalise an invoice number",
        spec={"params": ["s"], "expr": NORMALISE_EXPR},
        body=("Suppliers write the same invoice number in different ways (`INV-0012`, `inv/12`, `INV 0012`, "
              "`Inv-00012`, `INV12`). To compare them: drop every character that is not a letter or a "
              "digit, upper-case, then drop leading zeros of the trailing number. All five forms give "
              "`INV12`. Strings that do not end in digits are only stripped and upper-cased. Same as "
              "`polis.gst.normalise`."),
        synonyms=["invoice number normalisation", "normalize invoice", "canonical invoice number",
                  "fuzzy invoice match key"],
        examples=[Example(f"normalise {s!r}", {"s": s}, G.normalise(s)) for s in norm_inputs])
    add(key="gst/amount_tolerance", kind="fact", title="Taxable-value tolerance for a match (INR)",
        spec={"value": 1.0, "subject": "gst/amount_match"},
        body=("Two rows for the same invoice match on amount when their taxable values differ by at most "
              "1.00 INR (rounding on the supplier's side). A larger difference is an `amount_mismatch` and "
              "the credit is held."),
        synonyms=["amount tolerance", "rounding tolerance", "taxable value tolerance"],
        examples=[Example("the tolerance", {}, 1.0),
                  Example("the tolerance (independent of the row)", {"row": _row(inv0)}, 1.0)])
    add(key="gst/tax", kind="function", title="Tax on one invoice",
        spec={"params": ["r"], "expr": TAX_EXPR},
        body="The GST on one invoice row: IGST + CGST + SGST, rounded to 2 decimals (INR).",
        synonyms=["invoice tax", "GST amount", "tax amount", "ITC of an invoice"],
        examples=[Example(f"tax of {r['inv']}", {"r": _row(r)}, G._tax(r)) for r in pay0["register"][:3]])

    am, ah = pairs["matched"], pairs["amount_mismatch"]
    th = pairs["tax_head_mismatch"]
    add(key="gst/amount_match", kind="rule", title="Taxable values agree within the tolerance",
        spec={"applies_to": "gst/invoice", "params": ["b"], "expr": AMOUNT_MATCH_EXPR, "severity": "error",
              "message": "taxable value differs from GSTR-2B by more than the tolerance"},
        body=("`row` is the register invoice and `b` the GSTR-2B row for it. They agree on amount when "
              "`abs(b.taxable - row.taxable) <= gst/amount_tolerance`."),
        synonyms=["amount match", "taxable value match"],
        depends_on=["gst/amount_tolerance"],
        examples=[Example("matched pair", {"row": _row(am[0][0]), "b": _row(am[0][1])}, True),
                  Example("amount mismatch", {"row": _row(ah[0][0]), "b": _row(ah[0][1])}, False)]
        + ([Example("another amount mismatch", {"row": _row(ah[1][0]), "b": _row(ah[1][1])}, False)]
           if len(ah) > 1 else []))
    add(key="gst/tax_head_match", kind="rule", title="Same tax head (IGST vs CGST+SGST)",
        spec={"applies_to": "gst/invoice", "params": ["b"], "expr": TAX_HEAD_MATCH_EXPR, "severity": "error",
              "message": "IGST on one side, CGST+SGST on the other"},
        body=("Inter-state supplies carry IGST, intra-state supplies CGST + SGST. The register row and its "
              "GSTR-2B row must use the same head: both have IGST > 0, or neither does."),
        synonyms=["tax head match", "IGST vs CGST SGST", "place of supply check"],
        examples=[Example("matched pair", {"row": _row(am[0][0]), "b": _row(am[0][1])}, True),
                  Example("tax head mismatch", {"row": _row(th[0][0]), "b": _row(th[0][1])}, False)])

    cls_examples = []
    for lab in G.LABELS:
        for i, (r, b) in enumerate(pairs[lab][:2]):
            cls_examples.append(Example(f"{lab} #{i + 1} ({r['inv']})", {"row": _row(r), "b": _row(b)}, lab))
    add(key="gst/classify", kind="function", title="Label a register invoice against GSTR-2B",
        spec={"params": ["row", "b"], "expr": CLASSIFY_EXPR},
        body=("`row` is a register invoice, `b` the first GSTR-2B row whose number normalises to the same "
              "(`gst/normalise_invoice`), or None. The label is the first that applies:\n"
              "1. `missing`: no such GSTR-2B row (the supplier has not filed it, maybe late);\n"
              "2. `amount_mismatch`: `gst/amount_match` fails;\n"
              "3. `tax_head_mismatch`: `gst/tax_head_match` fails;\n"
              "4. `matched`: the invoice numbers are identical;\n"
              "5. `matched_fuzzy`: they are equal only after normalisation.\n"
              "`matched` and `matched_fuzzy` count towards `gst/itc_now`; the rest are `gst/itc_held`."),
        synonyms=["invoice label", "match status", "reconciliation label", "classify invoice"],
        depends_on=["gst/normalise_invoice", "gst/amount_match", "gst/tax_head_match"],
        examples=cls_examples)

    # -- metrics and the tie-out ---------------------------------------------
    def metric_examples(field: str) -> list[Example]:
        return [Example(f"{field} {p['gstin']} {p['period']}", {"rows": copy.deepcopy(p["register"]),
                                                                 "labels": dict(res["labels"])}, res[field])
                for p, res in tasks]
    add(key="gst/itc_now", kind="metric", title="ITC claimable now",
        spec={"over": "gst/invoice", "expr": ITC_NOW_EXPR, "unit": "INR", "params": ["labels"]},
        body=("Sum of `gst/tax` over register invoices labelled `matched` or `matched_fuzzy` "
              "(`labels` maps invoice number to its `gst/classify` label), rounded to 2 decimals."),
        synonyms=["claimable ITC", "eligible input tax credit", "ITC now", "credit available"],
        depends_on=["gst/tax"], examples=metric_examples("itc_now"))
    add(key="gst/itc_held", kind="metric", title="ITC held back",
        spec={"over": "gst/invoice", "expr": ITC_HELD_EXPR, "unit": "INR", "params": ["labels"]},
        body=("Sum of `gst/tax` over register invoices whose label is not `matched*` (missing, amount or "
              "tax-head mismatch): credit that cannot be claimed this month, rounded to 2 decimals."),
        synonyms=["held ITC", "blocked credit", "ITC on hold", "ineligible ITC this month"],
        depends_on=["gst/tax"], examples=metric_examples("itc_held"))

    tie = []
    for p, res in tasks:
        total = round(sum(G._tax(r) for r in p["register"]), 2)
        row = {"itc_now": res["itc_now"], "itc_held": res["itc_held"], "register_total": total}
        tie.append(Example(f"ties out {p['gstin']} {p['period']}", {"row": row}, True))
    tie.append(Example("does not tie out", {"row": dict(tie[0].input["row"],
                                                        itc_now=round(tie[0].input["row"]["itc_now"] + 5, 2))},
                       False))
    add(key="gst/totals_tie_out", kind="rule", title="ITC now + held equals the register's tax",
        spec={"applies_to": "gst/reconciliation_result", "params": [], "expr": TOTALS_EXPR, "severity": "error",
              "message": "itc_now + itc_held must equal the register's total tax"},
        body=("Every register invoice's tax is either claimable now or held, so "
              "`itc_now + itc_held` must equal the register's total tax within 0.01."),
        synonyms=["tie out", "totals reconcile", "ITC totals check"],
        examples=tie)
    for d in defs:
        if d.kind in ("function", "rule", "metric") and d.key not in ("gst/tax",):
            d.sources = list(d.sources) + [SRC_SKILL]
    return defs


# Seeding -------------------------------------------------------------------

CONTENT_FIELDS = ("kind", "title", "spec", "body", "synonyms", "examples", "sources", "depends_on")


def content(defn: Definition) -> dict:
    """The parts of a definition that make two versions "the same" (JSON-normalised)."""
    d = defn.to_dict()
    return json.loads(json.dumps({k: d.get(k) for k in CONTENT_FIELDS}, sort_keys=True, default=str))


def seed(lex_store: Any, actor: str = ACTOR) -> int:
    """Put every pack definition as ``active`` + ``governed`` (reviewed by
    ``pack:gst``). Keys whose active version has the same content (and is
    governed) are skipped. Returns how many versions were written."""
    n = 0
    for d in definitions():
        cur = lex_store.get(d.key)
        if cur is not None and cur.tier == "governed" and content(cur) == content(d):
            continue
        n += _put_active(lex_store, d, actor, tier="governed", reviewed_by=[ACTOR],
                         note="seeded by the GST pack")
    return n


def seeded(lex_store: Any) -> bool:
    """True when every pack key's active version is governed and has the pack's content."""
    for d in definitions():
        cur = lex_store.get(d.key)
        if cur is None or cur.tier != "governed" or content(cur) != content(d):
            return False
    return True


def _put_active(lex_store: Any, d: Definition, actor: str, tier: str, reviewed_by: list,
                note: str = "") -> int:
    """Write ``d`` as the key's new active version (compare-and-set on the
    latest version, retried if another writer wins)."""
    from polis.memory import Conflict
    for _ in range(5):
        latest = lex_store.latest(d.key)
        new = copy.deepcopy(d)
        new.status, new.tier, new.reviewed_by = "active", tier, list(reviewed_by)
        new.author = new.author or actor
        try:
            lex_store.put(new, latest.version if latest is not None else 0, actor, note=note)
        except Conflict:
            continue
        return 1
    raise RuntimeError(f"could not write {d.key}: concurrent writers kept winning")


# Evaluating the pack on a task ---------------------------------------------

def _runtime():
    from .. import runtime
    return runtime


class LexLabeler:
    """Labels a task with ``gst/classify`` and ``gst/normalise_invoice`` at
    fixed versions (the active ones, or ``pins``)."""

    KEYS = ("gst/classify", "gst/normalise_invoice")

    def __init__(self, lex_store: Any, pins: Optional[dict] = None):
        pins = dict(pins or {})
        self.store = lex_store
        self.defs: dict[str, Definition] = {}
        for k in self.KEYS:
            d = lex_store.get(k, version=pins[k]) if k in pins else lex_store.get(k)
            if d is None:
                raise KeyError(f"{k} is not active in Lex (seed the GST pack)")
            self.defs[k] = d
        try:
            self.resolver = lex_store.resolver(pins or None)
        except TypeError:
            self.resolver = lex_store.resolver()
        self._norm: dict[str, str] = {}

    @property
    def versions(self) -> dict[str, int]:
        return {k: d.version for k, d in self.defs.items()}

    def normalise(self, s: str) -> str:
        s = str(s)
        if s not in self._norm:
            self._norm[s] = _runtime().evaluate_definition(self.defs["gst/normalise_invoice"], {"s": s},
                                                           self.resolver)
        return self._norm[s]

    def classify(self, row: dict, b: Optional[dict]) -> str:
        return _runtime().evaluate_definition(self.defs["gst/classify"], {"row": row, "b": b}, self.resolver)

    def labels(self, payload: dict) -> dict[str, str]:
        b2 = payload["gstr2b"]
        return {r["inv"]: self.classify(r, first_match(r, b2, self.normalise)) for r in payload["register"]}


def labels_via_lex(payload: dict, lex_store: Any, pins: Optional[dict] = None) -> tuple[dict, dict]:
    """``(labels, {key: version used})`` for a task payload, by the Lex pack."""
    lab = LexLabeler(lex_store, pins)
    return lab.labels(payload), lab.versions


def samples(defn: Definition) -> list[dict]:
    """Sample environments from synthetic data for governance evidence
    (conflict detection, impact analysis) on the GST pack's evaluable keys."""
    pairs = _pairs()
    if defn.key in ("gst/classify", "gst/amount_match", "gst/tax_head_match"):
        return [{"row": _row(r), "b": _row(b)} for lab in G.LABELS for r, b in pairs[lab][:10]]
    if defn.key == "gst/normalise_invoice":
        return [{"s": r["inv"]} for lab in G.LABELS for r, b in pairs[lab][:5]] + \
               [{"s": b["inv"]} for r, b in pairs["matched_fuzzy"][:10] if b]
    if defn.key == "gst/tax":
        return [{"r": _row(r)} for lab in G.LABELS for r, _ in pairs[lab][:5]]
    if defn.key in ("gst/itc_now", "gst/itc_held"):
        return [{"rows": copy.deepcopy(p["register"]), "labels": dict(res["labels"])} for p, res in _tasks(10)]
    return []
