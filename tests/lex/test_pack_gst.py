"""The GST Lex pack: seeding, parity with polis.gst, examples (synthetic data only)."""

from __future__ import annotations

import copy
import random

import pytest

from polis import gst as G
from polis.lex.model import Definition

runtime = pytest.importorskip("polis.lex.runtime")
pytest.importorskip("polis.lex.expr")
store_mod = pytest.importorskip("polis.lex.store")

from polis.lex.packs import gst as P  # noqa: E402
from polis.store import Store  # noqa: E402

EVALUABLE = ("function", "metric", "rule", "fact")


@pytest.fixture
def lex(tmp_path):
    s = Store(str(tmp_path / "polis.db"))
    yield store_mod.LexStore(s)
    s.close()


@pytest.fixture(scope="module")
def data():
    return G.generate(suppliers=40, months=3)


def test_definitions_are_complete():
    defs = P.definitions()
    keys = [d.key for d in defs]
    assert len(keys) == len(set(keys))
    for k in ("gst/gstr_2b", "gst/itc", "gst/invoice", "gst/supplier", "gst/supplier_invoices",
              "gst/normalise_invoice", "gst/amount_tolerance", "gst/tax", "gst/amount_match",
              "gst/tax_head_match", "gst/classify", "gst/itc_now", "gst/itc_held", "gst/totals_tie_out"):
        assert k in keys
    seen = set()
    for d in defs:
        assert d.body and d.synonyms and d.sources and len(d.examples) >= 2, d.key
        assert any(s.ref == "polis/gst.py" for s in d.sources)
        assert all(dep in seen for dep in d.depends_on), f"{d.key} before its dependencies"
        seen.add(d.key)
    by = {d.key: d for d in defs}
    assert by["gst/invoice"].spec["attributes"].keys() == {"inv", "taxable", "igst", "cgst", "sgst"}
    assert by["gst/amount_tolerance"].spec["value"] == 1.0
    assert set(by["gst/classify"].depends_on) >= {"gst/amount_match", "gst/tax_head_match"}
    # the classify examples cover every label
    assert {e.expect for e in by["gst/classify"].examples} == set(G.LABELS)


def test_seed_is_idempotent_and_governed(lex):
    n = len(P.definitions())
    assert P.seed(lex) == n
    assert P.seeded(lex)
    assert P.seed(lex) == 0
    for d in P.definitions():
        cur = lex.get(d.key)
        assert cur is not None and cur.status == "active" and cur.tier == "governed", d.key
        assert cur.reviewed_by == ["pack:gst"] and cur.version == 1
    # someone changes one definition: seeding restores only that one
    tol = lex.get("gst/amount_tolerance")
    changed = copy.deepcopy(tol)
    changed.spec = dict(tol.spec, value=5.0)
    changed.status, changed.tier = "active", "learned"
    lex.put(changed, tol.version, "test")
    assert not P.seeded(lex)
    assert P.seed(lex) == 1
    cur = lex.get("gst/amount_tolerance")
    assert cur.version == 3 and cur.spec["value"] == 1.0 and cur.tier == "governed"
    assert [h.status for h in lex.history("gst/amount_tolerance")] == ["deprecated", "deprecated", "active"]


def test_examples_pass_via_runtime(lex):
    P.seed(lex)
    for d in P.definitions():
        if d.kind not in EVALUABLE:
            continue
        results = runtime.run_examples(lex.get(d.key), resolver=lex.resolver())
        assert len(results) >= 2
        bad = [r for r in results if not r.ok]
        assert not bad, (d.key, bad)


def test_governance_auto_check_passes(lex):
    gov_mod = pytest.importorskip("polis.lex.governance")
    P.seed(lex)
    gov = gov_mod.Governance(lex, samples=P.samples)
    for d in P.definitions():
        rep = gov.auto_check(d.key, 1)
        assert rep.ok, (d.key, rep.errors)


def test_normalise_parity(lex, data):
    P.seed(lex)
    norm = lex.get("gst/normalise_invoice")
    invs = set()
    for payload in data["tasks"].values():
        invs.update(r["inv"] for r in payload["register"])
        invs.update(r["inv"] for r in payload["gstr2b"])
    rng = random.Random(1)
    for inv in sorted(i for i in invs if i.startswith("INV-")):
        for _ in range(3):
            invs.add(G._typo(inv, rng))
        n = int(inv.split("-")[1])
        invs.update({f"inv/{n}", f"INV {n:04d}", f"Inv-{n:05d}", f"INV{n}"})
    invs.update({"", "INV", "INV-0000", "007", "x-0", "A1B2", "inv--00 12", "ÄINV-01", "INV-0012\n"})
    assert len(invs) > 2000
    for s in sorted(invs):
        assert runtime.evaluate_definition(norm, {"s": s}) == G.normalise(s), s


def test_classify_and_itc_parity(lex, data):
    """Labels and ITC totals by the Lex pack equal polis.gst.reconcile on every task."""
    P.seed(lex)
    lab = P.LexLabeler(lex)
    now_d, held_d, tie = lex.get("gst/itc_now"), lex.get("gst/itc_held"), lex.get("gst/totals_tie_out")
    r = lex.resolver()
    seen = set()
    for key in sorted(data["tasks"]):
        payload = data["tasks"][key]
        want, _ = G.reconcile(payload, {})
        labels = lab.labels(payload)
        assert labels == want["labels"], key
        seen.update(labels.values())
        env = {"rows": payload["register"], "labels": labels}
        now = runtime.evaluate_definition(now_d, env, r)
        held = runtime.evaluate_definition(held_d, env, r)
        assert now == want["itc_now"] and held == want["itc_held"], key
        total = round(sum(G._tax(x) for x in payload["register"]), 2)
        assert runtime.evaluate_definition(tie, {"row": {"itc_now": now, "itc_held": held,
                                                         "register_total": total}}, r) is True
    assert seen == set(G.LABELS)
    assert lab.versions == {"gst/classify": 1, "gst/normalise_invoice": 1}
    assert {"gst/amount_match", "gst/tax_head_match", "gst/amount_tolerance"} <= set(lab.resolver.used)
    # labels_via_lex is the same thing in one call
    payload = data["tasks"][sorted(data["tasks"])[0]]
    labels, used = P.labels_via_lex(payload, lex)
    assert labels == G.reconcile(payload, {})[0]["labels"] and used["gst/classify"] == 1


def test_classify_follows_the_active_tolerance(lex, data):
    """Change a fact the rule depends on: classify changes with it (one source of truth)."""
    P.seed(lex)
    tol = lex.get("gst/amount_tolerance")
    wide = copy.deepcopy(tol)
    wide.spec = dict(tol.spec, value=1e12)
    wide.status = "active"
    lex.put(wide, tol.version, "test")
    payload = next(p for k, p in sorted(data["tasks"].items())
                   if "amount_mismatch" in G.reconcile(p, {})[0]["labels"].values())
    labels = P.LexLabeler(lex).labels(payload)
    assert "amount_mismatch" not in labels.values()
    # an explicit pin still reads the version the task pinned
    old = P.LexLabeler(lex, pins={"gst/classify": 1}).labels(payload)
    assert old == labels  # classify@1 resolves its dependency at the active tolerance
    r = lex.resolver({"gst/amount_tolerance": 1})
    clsf = lex.get("gst/classify")
    row = next(x for x in payload["register"] if G.reconcile(payload, {})[0]["labels"][x["inv"]] == "amount_mismatch")
    b = P.first_match(row, payload["gstr2b"])
    assert runtime.evaluate_definition(clsf, {"row": row, "b": b}, r) == "amount_mismatch"


def test_classify_handles_none_and_non_matching(lex):
    P.seed(lex)
    clsf = lex.get("gst/classify")
    row = {"inv": "INV-0007", "taxable": 100.0, "igst": 18.0, "cgst": 0.0, "sgst": 0.0}
    r = lex.resolver()
    assert runtime.evaluate_definition(clsf, {"row": row, "b": None}, r) == "missing"
    other = dict(row, inv="INV-0008")
    assert runtime.evaluate_definition(clsf, {"row": row, "b": other}, r) == "missing"
    assert runtime.evaluate_definition(clsf, {"row": row, "b": dict(row, inv="inv/7")}, r) == "matched_fuzzy"
    assert runtime.evaluate_definition(clsf, {"row": row, "b": dict(row, taxable=100.9)}, r) == "matched"
    assert runtime.evaluate_definition(clsf, {"row": row, "b": dict(row, taxable=101.5)}, r) == "amount_mismatch"
    th = dict(row, igst=0.0, cgst=9.0, sgst=9.0)
    assert runtime.evaluate_definition(clsf, {"row": row, "b": th}, r) == "tax_head_mismatch"


def test_samples_feed_governance():
    by = {d.key: d for d in P.definitions()}
    for k in ("gst/classify", "gst/normalise_invoice", "gst/tax", "gst/itc_now", "gst/amount_match"):
        assert len(P.samples(by[k])) >= 5, k
    assert P.samples(Definition("gst/unknown", "term", "x")) == []
