"""Tests for the Lex expression language (polis/lex/expr.py)."""

from __future__ import annotations

import pytest

from polis.lex import expr as E
from polis.lex.expr import ExprError, evaluate, parse


# ---------------------------------------------------------------- basics
@pytest.mark.parametrize("src,env,want", [
    ("1 + 2 * 3", {}, 7),
    ("(1 + 2) * 3 - 4 / 2", {}, 7.0),
    ("7 // 2 + 7 % 2", {}, 4),
    ("2 ** 10", {}, 1024),
    ("-x + +y", {"x": 2, "y": 5}, 3),
    ("not a and b or c", {"a": False, "b": 0, "c": "z"}, "z"),
    ("1 < x <= 3", {"x": 3}, True),
    ("1 < x <= 3", {"x": 4}, False),
    ("'b' in xs and 'q' not in xs", {"xs": ["a", "b"]}, True),
    ("x is None", {"x": None}, True),
    ("'big' if amount > 100 else 'small'", {"amount": 250}, "big"),
    ("[1, 'a', None, True]", {}, [1, "a", None, True]),
    ("(1, 2)", {}, (1, 2)),
    ("{'a': 1, 'b': [2]}", {}, {"a": 1, "b": [2]}),
    ("{1, 2, 2}", {}, {1, 2}),
    ("row.amount * row.rate", {"row": {"amount": 100, "rate": 0.18}}, 18.0),
    ("row.supplier.gstin", {"row": {"supplier": {"gstin": "29AB"}}}, "29AB"),
    ("row['tax head']", {"row": {"tax head": "IGST"}}, "IGST"),
    ("xs[0] + xs[-1]", {"xs": [1, 2, 3]}, 4),
    ("s[1:3]", {"s": "abcd"}, "bc"),
    ("xs[::-1]", {"xs": [1, 2, 3]}, [3, 2, 1]),
    ("[r.amt for r in rows if r.ok]", {"rows": [{"amt": 1, "ok": True}, {"amt": 2, "ok": False}]}, [1]),
    ("sum(r.amt for r in rows)", {"rows": [{"amt": 1.5}, {"amt": 2}]}, 3.5),
    ("[x * y for x in [1, 2] for y in [10, 20] if x * y != 20]", {}, [10, 40]),
    ("{x % 2 for x in [1, 2, 3]}", {}, {0, 1}),
    ("{k: v * 2 for k, v in pairs}", {"pairs": [("a", 1), ("b", 2)]}, {"a": 2, "b": 4}),
    ("[k for k in d]", {"d": {"x": 1, "y": 2}}, ["x", "y"]),
])
def test_evaluate(src, env, want):
    assert evaluate(src, env) == want


def test_names_and_uses():
    e = parse("sum(r.amount for r in rows if r.gstin == gstin) + use('gst/fee', x)")
    assert e.names == {"rows", "gstin", "x"}
    assert e.uses == {"gst/fee"}
    assert "r" not in e.names
    # a name both bound by a comprehension and used outside it is free
    assert parse("[r for r in rows] + r").names == {"rows", "r"}


def test_comprehension_scope_does_not_leak():
    assert evaluate("[x for x in xs] + [x]", {"xs": [1], "x": 9}) == [1, 9]


# ---------------------------------------------------------------- functions
@pytest.mark.parametrize("src,want", [
    ("sum([1, 2, 3])", 6),
    ("sum([0.1, 0.2])", 0.3),
    ("count([1, 2, 3])", 3),
    ("count(x for x in [1, 2, 3] if x > 1)", 2),
    ("min([3, 1, 2])", 1),
    ("max(3, 9, 2)", 9),
    ("avg([1, 2, 3, 4])", 2.5),
    ("avg([])", None),
    ("abs(-4)", 4),
    ("round(2.675, 2)", 2.68),
    ("round(2.5)", 3),
    ("round(-2.5)", -3),
    ("round(1234, -2)", 1200),
    ("round(1.23456, n=3)", 1.235),
    ("len('abc') + len([1]) + len({'a': 1})", 5),
    ("int('42') + int(3.9)", 45),
    ("float('1.5')", 1.5),
    ("str(12)", "12"),
    ("lower('AbC') + upper('x')", "abcX"),
    ("strip('  a  ') + strip('--b--', '-')", "ab"),
    ("replace('a-b-c', '-', '')", "abc"),
    ("startswith('INV-1', 'INV') and endswith('INV-1', '-1')", True),
    ("contains([1, 2], 2) and contains('abc', 'b') and contains({'k': 1}, 'k')", True),
    ("contains(None, 1)", False),
    ("matches('INV-0042', '^INV-[0-9]+$')", True),
    ("matches(None, 'x')", False),
    ("re_sub('[^0-9]', '', 'a1b2')", "12"),
    ("coalesce(None, None, 3, 4)", 3),
    ("coalesce(row.discount, 0)", 0),
    ("coalesce(missing_name, 'd')", "d"),
    ("any([0, 1]) and not all([0, 1])", True),
    ("sorted([3, 1, 2])", [1, 2, 3]),
    ("sorted([3, 1, 2], reverse=True)", [3, 2, 1]),
    ("distinct([1, 2, 1, 3, 2])", [1, 2, 3]),
    ("distinct([{'a': 1}, {'a': 1}, {'a': 2}])", [{"a": 1}, {"a": 2}]),
    ("get({'a': 1}, 'a') + get({'a': 1}, 'b', 5) + get({}, 'b', default=7)", 13),
    ("get(None, 'x', 1)", 1),
    ("get([10, 20], 1) + get([10], 5, 0)", 20),
    ("days_between('2026-10-20', '2026-11-11')", 22),
    ("days_between('2026-11-11T10:00:00', '2026-11-01')", -10),
])
def test_functions(src, want):
    got = evaluate(src, {"row": {}})
    if isinstance(want, float):
        assert got == pytest.approx(want)
    else:
        assert got == want


def test_function_names_are_not_values_and_env_cannot_shadow_calls():
    # a variable called `sum` does not replace the function
    assert evaluate("sum([1, 2]) + sum_", {"sum": 100, "sum_": 0}) == 3
    with pytest.raises(ExprError, match="unknown name 'len'"):
        evaluate("len", {})


# ---------------------------------------------------------------- forbidden
@pytest.mark.parametrize("src,msg", [
    ("x.__class__", "not allowed"),
    ("x._private", "starts with '_'"),
    ("__import__('os')", "unknown function"),
    ("import os", "syntax error"),
    ("lambda: 1", "lambda"),
    ("(lambda x: x)(1)", "only calls to Lex functions"),
    ("f'{x}'", "f-strings"),
    ("s.upper()", "no methods"),
    ("open('/etc/passwd')", "unknown function 'open'"),
    ("eval('1')", "unknown function 'eval'"),
    ("getattr(x, 'y')", "unknown function"),
    ("(y := 1)", ":="),
    ("x = 1", "syntax error"),
    ("len(*xs)", "* arguments"),
    ("get(**d)", "** arguments"),
    ("[*xs]", "unpacking"),
    ("{**d}", "unpacking"),
    ("len(x=1)", "no keyword argument 'x'"),
    ("round(1.5, 2, 3)", "takes 1-2 arguments, got 3"),
    ("round(1.5, 1, n=2)", "twice"),
    ("sorted(xs, key=1)", "no keyword argument 'key'"),
    ("replace('a', 'b')", "takes 3 arguments, got 2"),
    ("use(k)", "literal definition key"),
    ("use('')", "literal definition key"),
    ("1 << 2", "LShift"),
    ("~1", "Invert"),
    ("a @ b", "MatMult"),
    ("b'x'", "bytes"),
    ("1j", "complex"),
    ("...", "ellipsis"),
    ("x if", "syntax error"),
    ("", "empty"),
])
def test_forbidden(src, msg):
    with pytest.raises(ExprError) as ei:
        parse(src)
    assert msg.lower() in str(ei.value).lower()


def test_parse_error_has_position_and_snippet():
    with pytest.raises(ExprError) as ei:
        parse("1 + row.__dict__")
    assert ei.value.col == 4
    assert ei.value.snippet == "row.__dict__"
    assert "at col 4" in str(ei.value)


def test_no_python_attribute_access_on_objects():
    class Obj:
        secret = 42
    with pytest.raises(ExprError, match="cannot read field 'secret' of Obj"):
        evaluate("o.secret", {"o": Obj()})
    with pytest.raises(ExprError, match="cannot read field 'upper' of str"):
        evaluate("s.upper", {"s": "x"})
    with pytest.raises(ExprError, match="cannot index Obj"):
        evaluate("o['secret']", {"o": Obj()})


def test_string_formatting_refused():
    with pytest.raises(ExprError, match="string formatting"):
        evaluate("'%s' % x", {"x": 1})


def test_deep_nesting_and_long_source_refused():
    with pytest.raises(ExprError, match="nested deeper"):
        parse("1" + " + 1" * 500)
    with pytest.raises(ExprError, match="longer than"):
        parse("1" * (E.MAX_SOURCE + 1))


# ---------------------------------------------------------------- limits
def test_step_limit():
    with pytest.raises(ExprError, match="step limit"):
        evaluate("[x * y for x in xs for y in xs]", {"xs": list(range(1000))})
    e = parse("sum(x for x in xs)")
    assert e.evaluate({"xs": list(range(100))}) == 4950
    with pytest.raises(ExprError, match="step limit exceeded \\(50\\)"):
        e.evaluate({"xs": list(range(100))}, max_steps=50)


def test_size_limits():
    with pytest.raises(ExprError, match="size limit"):
        evaluate("'a' * 2000000", {})
    with pytest.raises(ExprError, match="size limit"):
        evaluate("xs * 3", {"xs": [0] * 400_000})
    with pytest.raises(ExprError, match="size limit"):
        evaluate("xs + xs", {"xs": "a" * 600_000})
    with pytest.raises(ExprError, match="size limit"):
        evaluate("replace(s, 'a', 'aaaa')", {"s": "a" * 400_000})
    with pytest.raises(ExprError, match="size limit"):
        evaluate("re_sub('a', 'bbbbbbbbbbbbbbbbbbbb', s)", {"s": "a" * 99_999})
    with pytest.raises(ExprError, match="exponent"):
        evaluate("2 ** 5000", {})
    with pytest.raises(ExprError, match="size limit"):
        evaluate("(10 ** 999) ** 999", {})
    with pytest.raises(ExprError, match="not a real number"):
        evaluate("(-8) ** 0.5", {})


# ---------------------------------------------------------------- regex
def test_regex_safety():
    with pytest.raises(ExprError, match="nested quantifiers"):
        evaluate("matches(s, '(a+)+$')", {"s": "a" * 30 + "b"})
    with pytest.raises(ExprError, match="nested quantifiers"):
        evaluate("matches(s, '(?:x|(\\\\w*,?)*)z')", {"s": "x"})
    with pytest.raises(ExprError, match="longer than"):
        evaluate("matches('a', p)", {"p": "a" * 300})
    with pytest.raises(ExprError, match="bad regular expression"):
        evaluate("matches('a', '(')", {})
    with pytest.raises(ExprError, match="needs a string"):
        evaluate("re_sub('a', 'b', 5)", {})
    # bounded repeats inside a group are fine
    assert evaluate("matches('ab1cd2', '^(?:[a-z]{2}[0-9]?)+$')", {}) is True
    assert evaluate("matches('2026-10', '^([0-9]{4})-([0-9]{2})$')", {}) is True


def test_regex_groups_in_re_sub():
    assert evaluate(r"re_sub('(\\w+)@(\\w+)', '\\2 at \\1', 'me@host')", {}) == "host at me"


# ---------------------------------------------------------------- errors during evaluation
@pytest.mark.parametrize("src,env,msg", [
    ("row.amount", {"row": {"amt": 1}}, "no field 'amount'"),
    ("row['k']", {"row": {}}, "no field 'k'"),
    ("y + 1", {}, "unknown name 'y'"),
    ("1 / x", {"x": 0}, "division by zero"),
    ("'a' + 1", {}, "TypeError"),
    ("xs[5]", {"xs": [1]}, "index 5 out of range"),
    ("xs['a']", {"xs": [1]}, "index must be an integer"),
    ("min([])", {}, "empty list"),
    ("int('abc')", {}, "ValueError"),
    ("days_between('soon', '2026-01-01')", {}, "not an ISO date"),
    ("[a for a, b in [1]]", {}, "unpack"),
    ("[x for x in 5]", {}, "cannot iterate"),
    ("sum(['a'])", {}, "needs numbers"),
    ("use('gst/x')", {}, "needs a resolver"),
])
def test_eval_errors(src, env, msg):
    with pytest.raises(ExprError) as ei:
        evaluate(src, env)
    assert msg in str(ei.value)


def test_eval_error_carries_snippet():
    with pytest.raises(ExprError) as ei:
        evaluate("1 + row.amount * 2", {"row": {}})
    assert ei.value.snippet == "row.amount"
    assert ei.value.col == 4
    assert isinstance(ei.value, E.MissingField)


# ---------------------------------------------------------------- use()
def test_use_with_resolver():
    defs = {"gst/rate": "0.18", "gst/tax": "amount * use('gst/rate')"}
    calls = []

    def resolver(key, args):
        calls.append((key, args))
        if key == "gst/tax":
            return evaluate(defs[key], {"amount": args[0]}, resolver)
        return evaluate(defs[key], {}, resolver)

    assert evaluate("use('gst/tax', 200) + 1", {}, resolver) == pytest.approx(37.0)
    assert calls == [("gst/tax", [200]), ("gst/rate", [])]


def test_use_depth_guard_and_reset():
    def loop(key, args):        # a definition that uses itself
        return evaluate("use('a/loop', 1)", {}, loop)

    with pytest.raises(ExprError, match="nested deeper than 16"):
        evaluate("use('a/loop')", {}, loop)
    assert E._USE_DEPTH.get() == 0   # the guard is restored after the failure

    depth = []

    def counted(key, args):
        n = args[0]
        depth.append(n)
        return n if n >= 10 else evaluate("use('a/c', n + 1)", {"n": n}, counted)

    assert evaluate("use('a/c', 0)", {}, counted) == 10


def test_resolver_exceptions_become_expr_errors():
    def bad(key, args):
        raise LookupError("no such definition")
    with pytest.raises(ExprError, match="use\\('x/y'\\) failed: LookupError"):
        evaluate("use('x/y')", {}, bad)


def test_parse_cache_and_immutability():
    e1 = E.parse_cached("a + 1")
    e2 = E.parse_cached("a + 1")
    assert e1 is e2
    assert e1.evaluate({"a": 1}) == 2 and e1.evaluate({"a": 5}) == 6


# ---------------------------------------------------------------- GST normalisation
GST_NORMALISE = r're_sub("^([A-Z]*)0*([0-9]+)$", "\\1\\2", upper(re_sub("[^A-Za-z0-9]", "", s)))'


@pytest.mark.parametrize("raw,want", [
    ("inv/42", "INV42"), ("INV-0042", "INV42"), ("Inv-00042", "INV42"), ("INV 0042", "INV42"),
    ("INV42", "INV42"), ("42", "42"), ("A-B", "AB"),
])
def test_gst_like_normalisation(raw, want):
    assert evaluate(GST_NORMALISE, {"s": raw}) == want


def test_gst_normalisation_agrees_with_python_reference():
    from polis.gst import normalise
    for raw in ["inv/7", "INV 0007", "Inv-00007", "INV7", "INV-0100", "x-12"]:
        assert evaluate(GST_NORMALISE, {"s": raw}) == normalise(raw)
