"""Running Lex definitions: evaluation by kind, test examples, evidence.

* :func:`evaluate_definition` evaluates a definition on an environment
  according to its kind (docs/LEX.md, "The expression language").
* :func:`call_definition` maps positional ``use("key", *args)`` arguments to
  that environment; a store's resolver can use it.
* :func:`run_examples` checks a definition's examples (numbers compare with a
  1e-6 tolerance, recursively inside lists and dicts).
* :func:`compare` runs two definitions on the same samples and reports where
  their answers differ: the evidence behind a Lex conflict.
* :func:`derive_depends_on` lists the keys a definition's expression uses.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional

from .expr import ExprError, Resolver, parse_cached
from .model import Definition, Disagreement, Example, ExampleResult

__all__ = ["evaluate_definition", "call_definition", "run_examples", "compare",
           "derive_depends_on", "values_equal", "EVALUABLE", "TOLERANCE"]

TOLERANCE = 1e-6
EVALUABLE = ("function", "metric", "rule", "fact")
_EXPR_KINDS = ("function", "metric", "rule")
_REQUIRED_INPUT = {"metric": "rows", "rule": "row"}
_REPR_CAP = 200


def _params(defn: Definition) -> list[str]:
    params = (defn.spec or {}).get("params") or []
    if not isinstance(params, (list, tuple)) or not all(isinstance(p, str) for p in params):
        raise ExprError(f"{defn.ref}: spec.params must be a list of names")
    return list(params)


def _expr_src(defn: Definition) -> str:
    src = (defn.spec or {}).get("expr")
    if not isinstance(src, str) or not src.strip():
        raise ExprError(f"{defn.ref}: spec.expr is missing")
    return src


def evaluate_definition(defn: Definition, env: Optional[Mapping[str, Any]] = None,
                        resolver: Optional[Resolver] = None) -> Any:
    """Evaluate ``defn`` on ``env``.

    function: env must hold every param; metric: env must hold ``rows`` (and
    the params); rule: env must hold ``row`` (and the params), the result is
    a bool; fact: ``spec["value"]``. term/concept/relation raise
    :class:`ExprError` ("not evaluable"). The expression only sees the names
    it is entitled to, not the rest of ``env``."""
    env = env or {}
    kind = defn.kind
    if kind == "fact":
        if "value" not in (defn.spec or {}):
            raise ExprError(f"{defn.ref}: fact has no spec.value")
        return defn.spec["value"]
    if kind not in _EXPR_KINDS:
        raise ExprError(f"{defn.ref}: a {kind} is not evaluable")
    names = _params(defn)
    if kind in _REQUIRED_INPUT:
        names = [_REQUIRED_INPUT[kind]] + [p for p in names if p != _REQUIRED_INPUT[kind]]
    scoped: dict[str, Any] = {}
    for p in names:
        if p not in env:
            what = "input" if p in _REQUIRED_INPUT.values() else "param"
            raise ExprError(f"{defn.ref}: missing {what} '{p}'")
        scoped[p] = env[p]
    result = parse_cached(_expr_src(defn)).evaluate(scoped, resolver)
    return bool(result) if kind == "rule" else result


def call_definition(defn: Definition, args: list, resolver: Optional[Resolver] = None) -> Any:
    """Evaluate ``defn`` for ``use(key, *args)``: positional args bind, in
    order, to ``rows``/``row`` (metric/rule) and then the params. A single
    dict argument is taken as the whole environment."""
    if defn.kind == "fact":
        return evaluate_definition(defn, {}, resolver)
    if defn.kind not in _EXPR_KINDS:
        raise ExprError(f"{defn.ref}: a {defn.kind} is not evaluable")
    names = _params(defn)
    if defn.kind in _REQUIRED_INPUT:
        names = [_REQUIRED_INPUT[defn.kind]] + [p for p in names if p != _REQUIRED_INPUT[defn.kind]]
    if len(args) == 1 and isinstance(args[0], Mapping) and len(names) != 1:
        return evaluate_definition(defn, args[0], resolver)
    if len(args) != len(names):
        raise ExprError(f"use({defn.key!r}) takes {len(names)} arguments ({', '.join(names)}), "
                        f"got {len(args)}")
    return evaluate_definition(defn, dict(zip(names, args)), resolver)


def values_equal(a: Any, b: Any, tol: float = TOLERANCE) -> bool:
    """Equality with a numeric tolerance, recursing into lists, tuples and
    dicts. Bools compare strictly; NaN equals NaN; lists equal tuples."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(values_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k], tol) for k in a)
    try:
        return bool(a == b)
    except Exception:
        return False


def _brief(v: Any) -> Any:
    """``v`` if small, else a truncated repr (for reports)."""
    try:
        r = repr(v)
    except Exception:
        return f"<{type(v).__name__}>"
    if len(r) <= _REPR_CAP:
        return v
    return r[:_REPR_CAP - 3] + "..."


def _as_example(e: Any) -> Example:
    return e if isinstance(e, Example) else Example(**e)


def run_examples(defn: Definition, resolver: Optional[Resolver] = None) -> list[ExampleResult]:
    """Run every example of ``defn``; failures and exceptions give
    ``ok=False`` (with ``error`` text for exceptions)."""
    out: list[ExampleResult] = []
    for i, raw in enumerate(defn.examples or []):
        try:
            ex = _as_example(raw)
        except Exception as e:
            out.append(ExampleResult(name=f"example {i}", ok=False, error=f"bad example: {e}"))
            continue
        try:
            got = evaluate_definition(defn, ex.input or {}, resolver)
        except Exception as e:
            out.append(ExampleResult(name=ex.name, ok=False, expected=ex.expect,
                                     error=str(e) if isinstance(e, ExprError)
                                     else f"{type(e).__name__}: {e}"))
            continue
        out.append(ExampleResult(name=ex.name, ok=values_equal(got, ex.expect),
                                 got=got, expected=ex.expect))
    return out


def compare(a: Definition, b: Definition, samples: Iterable[Mapping[str, Any]],
            resolver: Optional[Resolver] = None, max_examples: int = 5) -> Disagreement:
    """Evaluate ``a`` and ``b`` on each sample environment. ``total`` counts
    samples both could evaluate, ``differ`` those whose answers differ (with
    the example tolerance); up to ``max_examples`` differing samples are kept
    as ``{input, ours, theirs}``."""
    total = differ = 0
    examples: list[dict] = []
    for env in samples or []:
        try:
            ours = evaluate_definition(a, env, resolver)
            theirs = evaluate_definition(b, env, resolver)
        except Exception:
            continue
        total += 1
        if not values_equal(ours, theirs):
            differ += 1
            if len(examples) < max_examples:
                r = repr(dict(env)) if isinstance(env, Mapping) else repr(env)
                examples.append({"input": r if len(r) <= _REPR_CAP else r[:_REPR_CAP - 3] + "...",
                                 "ours": _brief(ours), "theirs": _brief(theirs)})
    return Disagreement(other=b.ref, total=total, differ=differ, examples=examples)


def derive_depends_on(defn: Definition, strict: bool = True) -> list[str]:
    """Sorted keys used via ``use(...)`` in the definition's expression.
    With ``strict=False`` an unparsable expression yields ``[]`` instead of
    raising :class:`ExprError`."""
    if defn.kind not in _EXPR_KINDS:
        return []
    src = (defn.spec or {}).get("expr")
    if not isinstance(src, str) or not src.strip():
        return []
    try:
        return sorted(parse_cached(src).uses)
    except ExprError:
        if strict:
            raise
        return []
