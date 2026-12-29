"""Tests for running Lex definitions (polis/lex/runtime.py)."""

from __future__ import annotations

import pytest

from polis.lex.expr import ExprError
from polis.lex.model import Definition, Example
from polis.lex.runtime import (call_definition, compare, derive_depends_on, evaluate_definition,
                               run_examples, values_equal)

NORMALISE = r're_sub("^([A-Z]*)0*([0-9]+)$", "\\1\\2", upper(re_sub("[^A-Za-z0-9]", "", s)))'


def fn(key="gst/normalise_invoice", expr=NORMALISE, params=("s",), examples=(), version=1):
    return Definition(key=key, kind="function", title=key, version=version,
                      spec={"params": list(params), "expr": expr}, examples=list(examples))


def test_function_restricts_env_to_params():
    d = fn()
    assert evaluate_definition(d, {"s": "inv/42", "other": 1}) == "INV42"
    with pytest.raises(ExprError, match="missing param 's'"):
        evaluate_definition(d, {"x": "inv/42"})
    leaky = fn(key="a/leak", expr="s + secret", params=["s"])
    with pytest.raises(ExprError, match="unknown name 'secret'"):
        evaluate_definition(leaky, {"s": "a", "secret": "b"})


def test_metric_needs_rows():
    m = Definition(key="gst/itc_total", kind="metric", title="ITC total",
                   spec={"over": "gst/invoice", "unit": "INR", "params": ["head"],
                         "expr": "sum(r.tax for r in rows if r.head == head)"})
    rows = [{"tax": 18.0, "head": "IGST"}, {"tax": 9.5, "head": "CGST"}, {"tax": 2, "head": "IGST"}]
    assert evaluate_definition(m, {"rows": rows, "head": "IGST"}) == 20.0
    with pytest.raises(ExprError, match="missing input 'rows'"):
        evaluate_definition(m, {"head": "IGST"})
    with pytest.raises(ExprError, match="missing param 'head'"):
        evaluate_definition(m, {"rows": rows})


def test_rule_needs_row_and_returns_bool():
    r = Definition(key="gst/late_filing", kind="rule", title="late",
                   spec={"applies_to": "gst/invoice", "params": ["due"], "severity": "warn",
                         "expr": "days_between(due, row.filed) > 0 and row.amount"})
    assert evaluate_definition(r, {"row": {"filed": "2026-11-20", "amount": 5}, "due": "2026-11-11"}) is True
    assert evaluate_definition(r, {"row": {"filed": "2026-11-01", "amount": 5}, "due": "2026-11-11"}) is False
    with pytest.raises(ExprError, match="missing input 'row'"):
        evaluate_definition(r, {"due": "2026-11-11"})


def test_fact_and_non_evaluable_kinds():
    f = Definition(key="gst/igst_rate", kind="fact", title="rate", spec={"value": 0.18, "subject": "IGST"})
    assert evaluate_definition(f, {}) == 0.18
    with pytest.raises(ExprError, match="no spec.value"):
        evaluate_definition(Definition(key="a/f", kind="fact", title="x", spec={}), {})
    for kind in ("term", "concept", "relation"):
        with pytest.raises(ExprError, match="not evaluable"):
            evaluate_definition(Definition(key="a/t", kind=kind, title="t", spec={}), {})


def test_missing_or_bad_expr():
    with pytest.raises(ExprError, match="spec.expr is missing"):
        evaluate_definition(Definition(key="a/f", kind="function", title="f", spec={"params": []}), {})
    with pytest.raises(ExprError, match="unknown function"):
        evaluate_definition(fn(expr="open(s)"), {"s": "x"})


def test_use_resolves_through_call_definition():
    defs = {
        "gst/normalise_invoice": fn(),
        "gst/same_invoice": fn(key="gst/same_invoice", params=["a", "b"],
                               expr="use('gst/normalise_invoice', a) == use('gst/normalise_invoice', b)"),
        "gst/igst_rate": Definition(key="gst/igst_rate", kind="fact", title="r", spec={"value": 0.18}),
    }

    def resolver(key, args):
        return call_definition(defs[key], args, resolver)

    same = defs["gst/same_invoice"]
    assert evaluate_definition(same, {"a": "inv/42", "b": "INV-0042"}, resolver) is True
    assert evaluate_definition(same, {"a": "inv/42", "b": "INV-0043"}, resolver) is False
    assert evaluate_definition(fn(key="a/t", params=["x"], expr="x * use('gst/igst_rate')"),
                               {"x": 100}, resolver) == pytest.approx(18.0)
    with pytest.raises(ExprError, match="takes 1 arguments"):
        call_definition(defs["gst/normalise_invoice"], ["a", "b"])
    assert derive_depends_on(same) == ["gst/normalise_invoice"]


def test_values_equal():
    assert values_equal(1.0, 1.0000001)
    assert not values_equal(1.0, 1.001)
    assert values_equal([1, {"a": 2.0000000001}], (1, {"a": 2}))
    assert not values_equal({"a": 1}, {"a": 1, "b": 2})
    assert not values_equal(True, 1)
    assert values_equal(float("nan"), float("nan"))
    assert values_equal(1e12 + 0.001, 1e12)
    assert values_equal("x", "x") and not values_equal("x", "y")


def test_run_examples():
    d = fn(examples=[
        Example("slash", {"s": "inv/42"}, "INV42"),
        Example("zeros", {"s": "INV-0042"}, "INV42"),
        Example("wrong", {"s": "INV-7"}, "INV07"),
        Example("missing", {"x": "INV-7"}, "INV7"),
    ])
    res = run_examples(d)
    assert [r.ok for r in res] == [True, True, False, False]
    assert res[2].got == "INV7" and res[2].expected == "INV07" and res[2].error is None
    assert "missing param 's'" in res[3].error


def test_run_examples_numeric_tolerance_and_dict_examples():
    m = Definition(key="a/avg", kind="metric", title="avg", spec={"expr": "[avg(r.x for r in rows), {'n': count(rows)}]"},
                   examples=[{"name": "e", "input": {"rows": [{"x": 0.1}, {"x": 0.2}]}, "expect": [0.15, {"n": 2}]},
                             {"name": "off", "input": {"rows": [{"x": 1}]}, "expect": [1.01, {"n": 1}]}])
    res = run_examples(m)
    assert res[0].ok and not res[1].ok


def test_compare_finds_disagreement():
    strict = Definition(key="gst/match", kind="rule", title="strict", version=1,
                        spec={"expr": "row.a == row.b"})
    loose = Definition(key="gst/match", kind="rule", title="loose", version=2,
                       spec={"expr": "upper(re_sub('[^A-Za-z0-9]', '', row.a)) == upper(re_sub('[^A-Za-z0-9]', '', row.b))"})
    samples = [{"row": {"a": f"INV-{i}", "b": f"inv{i}" if i % 3 == 0 else f"INV-{i}"}} for i in range(12)]
    samples.append({"row": {"a": "x"}})            # neither can evaluate: skipped
    d = compare(strict, loose, samples)
    assert d.other == "gst/match@2"
    assert d.total == 12
    assert d.differ == 4                          # i = 0, 3, 6, 9
    assert len(d.examples) == 4
    assert d.examples[0] == {"input": repr(samples[0]), "ours": False, "theirs": True}
    assert d.rate == pytest.approx(4 / 12)
    same = compare(strict, strict, samples)
    assert same.differ == 0 and same.total == 12 and same.examples == []


def test_compare_caps_examples_and_truncates():
    a = fn(key="a/x", expr="s", params=["s"])
    b = fn(key="a/y", expr="s + '!'", params=["s"], version=3)
    samples = [{"s": "z" * 500} for _ in range(9)]
    d = compare(a, b, samples)
    assert d.total == 9 and d.differ == 9 and len(d.examples) == 5
    assert len(d.examples[0]["input"]) <= 200 and d.examples[0]["input"].endswith("...")
    assert d.examples[0]["ours"].endswith("...")


def test_derive_depends_on():
    d = fn(expr="use('b/two', s) + use('a/one', s) + use('b/two', s)")
    assert derive_depends_on(d) == ["a/one", "b/two"]
    assert derive_depends_on(Definition(key="a/t", kind="term", title="t", spec={"meaning": "x"})) == []
    bad = fn(expr="use(s)")
    with pytest.raises(ExprError):
        derive_depends_on(bad)
    assert derive_depends_on(bad, strict=False) == []


def test_gst_function_matches_reference_on_many_inputs():
    from polis.gst import normalise
    d = fn()
    for raw in ["inv/1", "INV 0001", "Inv-00001", "INV1", "INV-0420", "ab-0", "INV-000"]:
        assert evaluate_definition(d, {"s": raw}) == normalise(raw), raw
