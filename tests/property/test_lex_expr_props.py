"""The Lex expression language (polis.lex.expr) never escapes its safe subset.

Random expressions are generated from a grammar that mixes the allowed
subset with everything an attacker would try (dunder names and fields,
method calls, lambdas, f-strings, imports, walrus, star-unpacking, huge
numbers and repetitions, deep nesting), plus random text. For every one:

* ``parse`` either returns an ``Expr`` or raises ``ExprError``;
* ``evaluate`` either returns a plain data value or raises ``ExprError``
  (never a raw Python exception, never a function, type or module);
* nothing outside the environment is reachable: a canary object in the
  environment is never mutated and its attributes are never read.
"""

from __future__ import annotations

import datetime as dt

import hypothesis.strategies as st
from hypothesis import given

from polis.lex.expr import FUNCTIONS, ExprError, parse

PLAIN = (str, int, float, bool, type(None), list, tuple, dict, set, frozenset, dt.date)


def _plain(v, depth=0) -> bool:
    if depth > 200:
        return True
    if not isinstance(v, PLAIN):
        return False
    if isinstance(v, dict):
        return all(_plain(k, depth + 1) and _plain(x, depth + 1) for k, x in v.items())
    if isinstance(v, (list, tuple, set, frozenset)):
        return all(_plain(x, depth + 1) for x in v)
    return True


class Canary(dict):
    """A mapping that records any attempt to reach Python attributes on it."""
    touched = False

    def __getattribute__(self, name):
        if name.startswith("__") and name not in ("__class__", "__len__", "__iter__", "__contains__",
                                                  "__getitem__", "__eq__", "__hash__", "__ne__"):
            Canary.touched = True
        return super().__getattribute__(name)


NAMES = ["x", "y", "items", "inv", "s", "n", "canary", "__builtins__", "__import__", "__class__", "_x",
         "open", "eval", "exec", "getattr", "type", "object", "self", "os"]
FIELDS = ["a", "b", "amount", "__class__", "__globals__", "__dict__", "_private", "mro", "keys", "get",
          "__subclasses__", "gi_frame", "f_back"]
FUNCS = sorted(FUNCTIONS) + ["eval", "exec", "open", "getattr", "__import__", "type", "vars", "globals"]

atoms = st.one_of(
    st.integers(-10**6, 10**6).map(str), st.sampled_from(["10**999", "9" * 30, "1e308", "-0.0", "1_000"]),
    st.floats(allow_nan=True, allow_infinity=True).map(repr).map(lambda r: {"nan": "x", "inf": "1e400",
                                                                             "-inf": "-1e400"}.get(r, r)),
    st.text(max_size=8).map(repr), st.sampled_from(["True", "False", "None", "...", "b'x'", "1j"]),
    st.sampled_from(NAMES),
)


def _expr(children):
    return st.one_of(
        st.tuples(children, st.sampled_from(["+", "-", "*", "/", "//", "%", "**", "@", "<<", "&", " and ",
                                             " or ", "==", "<", ">=", " in ", " not in ", " is ", "!="]),
                  children).map(lambda t: f"({t[0]}{t[1]}{t[2]})"),
        st.tuples(st.sampled_from(["-", "+", "not ", "~"]), children).map(lambda t: f"({t[0]}{t[1]})"),
        st.tuples(children, st.sampled_from(FIELDS)).map(lambda t: f"{t[0]}.{t[1]}"),
        st.tuples(children, children).map(lambda t: f"{t[0]}[{t[1]}]"),
        st.tuples(children, children, children).map(lambda t: f"{t[0]}[{t[1]}:{t[2]}]"),
        st.tuples(st.sampled_from(FUNCS), st.lists(children, max_size=3)).map(
            lambda t: f"{t[0]}({', '.join(t[1])})"),
        st.tuples(children, st.sampled_from(FIELDS), st.lists(children, max_size=2)).map(
            lambda t: f"{t[0]}.{t[1]}({', '.join(t[2])})"),
        st.lists(children, max_size=4).map(lambda xs: "[" + ", ".join(xs) + "]"),
        st.lists(children, max_size=3).map(lambda xs: "{" + ", ".join(xs) + "}"),
        st.lists(st.tuples(children, children), max_size=3).map(
            lambda kv: "{" + ", ".join(f"{k}: {v}" for k, v in kv) + "}"),
        st.tuples(children, children).map(lambda t: f"[v for v in {t[0]} if {t[1]}]"),
        st.tuples(children, children).map(lambda t: f"{{k: {t[0]} for k in {t[1]}}}"),
        st.tuples(children, children, children).map(lambda t: f"({t[0]} if {t[1]} else {t[2]})"),
        st.tuples(children).map(lambda t: f"(lambda: {t[0]})()"),
        st.tuples(children).map(lambda t: f"f'{{{t[0]}}}'"),
        st.tuples(children).map(lambda t: f"(z := {t[0]})"),
        st.tuples(children).map(lambda t: f"[*{t[0]}]"),
        st.tuples(children).map(lambda t: f"{{**{t[0]}}}"),
        st.tuples(children).map(lambda t: f"({t[0]} for q in x).gi_frame"),
        st.tuples(children).map(lambda t: f"use('gst/x', {t[0]})"),
        st.tuples(children).map(lambda t: f"coalesce(nope.a, {t[0]})"),
        st.tuples(children).map(lambda t: f"[1] * {t[0]}"),
        st.tuples(children).map(lambda t: f"'ab' * {t[0]}"),
        st.tuples(children).map(lambda t: f"matches('(a+)+$', {t[0]})"),
        st.tuples(children).map(lambda t: f"round({t[0]}, 2)"),
        st.tuples(children).map(lambda t: f"days_between('2026-01-01', {t[0]})"),
    )


exprs = st.recursive(atoms, _expr, max_leaves=12)
nasty = st.sampled_from([
    "().__class__.__bases__[0].__subclasses__()", "__import__('os').system('true')", "x.__class__",
    "[c for c in ().__class__.__base__.__subclasses__()]", "canary.__dict__", "canary.keys()",
    "getattr(x, '__class__')", "(lambda: 1)()", "open('/etc/passwd')", "type(x)", "x['__class__']",
    "[x for x in [1] for x in [2]]", "'%s' % x", "'a' * 10**7", "10 ** 10 ** 10", "2 ** 1000 ** 2",
    "[[1] * 1000000] * 1000000", "'{}'.format(x)", "s.upper()", "sorted([1, 'a'])", "len(1)",
    "int('9' * 5000)", "str(10 ** 999)", "float('1e999')", "x[1:2:0]", "{[]: 1}", "{[1]}",
    "max([])", "sum(['a', 1])", "1 / 0", "1 // 0", "1 % 0", "0.0 ** -1", "(-8) ** 0.5", "-'a'",
    "re_sub('(', '', 'a')", "matches('a' * 300, 'a')", "use(x)", "use('k', 1)", "[1,2,3][10]",
    "days_between('nope', '2026-01-01')", "get(1, 2)", "round(1e308, -30)", "round(1, 99)", "abs('a')",
])

ENV = {"x": [1, 2, 3], "y": {"a": 1, "b": [1, 2]}, "items": [{"amount": 1.5}, {"amount": -2}], "s": "Hello",
       "n": 7, "inv": {"amount": 100.0, "a": None}}


def _check(src: str) -> None:
    try:
        e = parse(src)
    except ExprError:
        return
    canary = Canary(a=1)
    env = dict(ENV, canary=canary)
    try:
        v = e.evaluate(env, resolver=lambda k, args: {"k": k, "args": args}, max_steps=5_000)
    except ExprError:
        v = None
    assert _plain(v), f"{src!r} evaluated to a non-data value {type(v).__name__}"
    assert canary == {"a": 1}
    assert env["x"] == [1, 2, 3] and env["y"] == {"a": 1, "b": [1, 2]}, "the environment was mutated"


@given(src=exprs)
def test_generated_expressions_stay_in_the_safe_subset(src):
    Canary.touched = False
    _check(src)
    assert not Canary.touched, f"{src!r} reached a Python attribute of an environment object"


@given(src=nasty)
def test_known_escape_attempts_are_refused(src):
    Canary.touched = False
    _check(src)
    assert not Canary.touched


@given(src=st.text(max_size=80))
def test_random_text_never_raises_anything_but_expr_error(src):
    _check(src)


def test_dunder_access_is_refused_at_parse_time():
    for src in ("x.__class__", "__import__", "().__class__", "x._private", "[__x for __x in x]"):
        try:
            parse(src)
        except ExprError:
            continue
        raise AssertionError(f"{src!r} parsed")
