"""The Lex expression language: a safe, small subset of Python expressions.

Definitions in Lex carry executable specs (``spec["expr"]``). The same
expression runs inside agents, in the verifier and in governance checks, so
it must be safe to evaluate on untrusted input and deterministic. This module
parses with :mod:`ast` in ``"eval"`` mode, checks every node against a
whitelist and then interprets the tree directly (``eval``/``compile`` are
never used).

What is allowed (see docs/LEX.md, "The expression language"):

* literals: ``str``, ``int``, ``float``, ``bool``, ``None``; list, tuple,
  dict and set displays;
* names bound in the environment;
* ``a.b`` reads the key ``"b"`` of the dict ``a`` (attributes starting with
  ``_`` are refused; there is no Python attribute access at all);
* ``a[i]`` and ``a[i:j:k]`` on lists, tuples, strings and dicts;
* ``+ - * / // % **`` (``**`` has a capped exponent, ``%`` is not string
  formatting), unary ``- + not``, ``and``/``or``, comparisons including
  ``in``/``not in``/``is``/``is not``, ``x if c else y``;
* list, set and dict comprehensions and generator expressions with ``if``
  clauses (their variables are scoped to the comprehension);
* calls to the functions in :data:`FUNCTIONS` only.

Limits: a step budget per evaluation, a cap on the size of intermediate
strings and collections, a nesting-depth cap at parse time, a recursion cap
for chains of ``use(...)`` calls, and a pattern-length cap plus a nested
quantifier check for regular expressions.

``coalesce(a, b, ...)`` is lazy: it evaluates its arguments left to right,
treats a missing field or name as ``None``, and returns the first value that
is not ``None``.
"""

from __future__ import annotations

import ast
import contextvars
import datetime as _dt
import math
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Optional

__all__ = ["ExprError", "MissingField", "Expr", "parse", "evaluate", "FUNCTIONS",
           "MAX_SOURCE", "MAX_DEPTH", "MAX_SIZE", "MAX_EXPONENT", "MAX_USE_DEPTH",
           "MAX_PATTERN", "MAX_REGEX_INPUT"]

MAX_SOURCE = 20_000          # characters of source
MAX_DEPTH = 120              # AST nesting depth
MAX_SIZE = 1_000_000         # elements / characters of any intermediate value
MAX_EXPONENT = 1_000         # |exponent| for **
MAX_INT_BITS = 1_000_000     # bits of any intermediate int
MAX_USE_DEPTH = 16           # nested use(...) calls
MAX_PATTERN = 256            # characters of a regular expression
MAX_REGEX_INPUT = 100_000    # characters a regex is run on
DEFAULT_STEPS = 100_000

Resolver = Callable[[str, list], Any]


class ExprError(ValueError):
    """A Lex expression could not be parsed or evaluated.

    ``msg`` is the bare message, ``snippet`` the offending source text (may
    be empty) and ``col`` its 0-based column on line ``line``."""

    def __init__(self, msg: str, snippet: str = "", line: int = 0, col: int = -1):
        self.msg = msg
        self.snippet = snippet
        self.line = line
        self.col = col
        text = msg
        if col >= 0:
            text += f" at {line}:{col}" if line > 1 else f" at col {col}"
        if snippet:
            text += f": {snippet}"
        super().__init__(text)


class MissingField(ExprError):
    """A dict key or environment name that is not there (``coalesce`` treats
    it as ``None``)."""


_USE_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("lex_use_depth", default=0)


def _snippet(src: str, node: Optional[ast.AST]) -> tuple[str, int, int]:
    if node is None or not hasattr(node, "col_offset"):
        return "", 0, -1
    seg = ast.get_source_segment(src, node) or ""
    seg = " ".join(seg.split())
    if len(seg) > 80:
        seg = seg[:77] + "..."
    return seg, getattr(node, "lineno", 1), node.col_offset


def _err(src: str, node: Optional[ast.AST], msg: str, cls: type = ExprError) -> ExprError:
    seg, line, col = _snippet(src, node)
    return cls(msg, seg, line, col)


# --------------------------------------------------------------------------- functions
# name -> (min positional, max positional or None for variadic, allowed keywords
#          mapped to the positional slot they fill)
_SIGS: dict[str, tuple[int, Optional[int], dict[str, int]]] = {
    "sum": (1, 1, {}), "count": (1, 1, {}), "min": (1, None, {}), "max": (1, None, {}),
    "avg": (1, 1, {}), "abs": (1, 1, {}), "round": (1, 2, {"n": 1}), "len": (1, 1, {}),
    "int": (1, 1, {}), "float": (1, 1, {}), "str": (1, 1, {}), "lower": (1, 1, {}),
    "upper": (1, 1, {}), "strip": (1, 2, {}), "replace": (3, 3, {}),
    "startswith": (2, 2, {}), "endswith": (2, 2, {}), "contains": (2, 2, {}),
    "matches": (2, 2, {}), "re_sub": (3, 3, {}), "coalesce": (1, None, {}),
    "any": (1, 1, {}), "all": (1, 1, {}), "sorted": (1, 2, {"reverse": 1}),
    "distinct": (1, 1, {}), "get": (2, 3, {"default": 2}), "days_between": (2, 2, {}),
    "use": (1, None, {}),
}
FUNCTIONS = frozenset(_SIGS)

_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
           ast.Mod: "%", ast.Pow: "**"}
_UNOPS = (ast.USub, ast.UAdd, ast.Not)
_CMPOPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
           ast.Is, ast.IsNot)
_CONST_TYPES = (str, int, float, bool, type(None))
_SEQ = (str, list, tuple)


# --------------------------------------------------------------------------- regex safety
try:  # Python 3.11+
    from re import _constants as _sre_c  # type: ignore[attr-defined]
    from re import _parser as _sre_p  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - older layouts
    _sre_c = _sre_p = None  # type: ignore[assignment]

_NESTED_FALLBACK = re.compile(r"\([^()]*[+*}][^()]*\)\s*[+*{]")


def _nested_quantifier(pattern: str) -> bool:
    """True when a repeated group itself contains a repeat, as in ``(a+)+``
    or ``(\\w*,?)*``: the shape behind catastrophic backtracking."""
    if _sre_p is None:
        return bool(_NESTED_FALLBACK.search(pattern))
    repeats = {_sre_c.MAX_REPEAT, _sre_c.MIN_REPEAT}
    if hasattr(_sre_c, "POSSESSIVE_REPEAT"):
        repeats.add(_sre_c.POSSESSIVE_REPEAT)
    sub_type = _sre_p.SubPattern

    def subs(av: Any) -> Iterable[Any]:
        if isinstance(av, sub_type):
            yield av
        elif isinstance(av, (list, tuple)):
            for x in av:
                yield from subs(x)

    def walk(items: Any, inside: bool) -> bool:
        for op, av in items:
            if op in repeats:
                lo, hi, body = av
                multi = hi is _sre_c.MAXREPEAT or hi > 1
                if multi and inside and lo != hi:     # variable repeat inside a repeat
                    return True
                if walk(body, inside or multi):
                    return True
            else:
                for s in subs(av):
                    if walk(s, inside):
                        return True
        return False

    try:
        return walk(_sre_p.parse(pattern), False)
    except Exception:
        return False   # re.compile will report the syntax error


@lru_cache(maxsize=512)
def _compile(pattern: str) -> "re.Pattern[str]":
    if not isinstance(pattern, str):
        raise ExprError("regular expression must be a string")
    if len(pattern) > MAX_PATTERN:
        raise ExprError(f"regular expression longer than {MAX_PATTERN} characters")
    if _nested_quantifier(pattern):
        raise ExprError("regular expression has nested quantifiers (e.g. (a+)+), refused")
    try:
        return re.compile(pattern)
    except re.error as e:
        raise ExprError(f"bad regular expression: {e}") from None


def _regex_subject(s: Any, fname: str) -> str:
    if not isinstance(s, str):
        raise ExprError(f"{fname}() needs a string, got {type(s).__name__}")
    if len(s) > MAX_REGEX_INPUT:
        raise ExprError(f"{fname}() input longer than {MAX_REGEX_INPUT} characters")
    return s


# --------------------------------------------------------------------------- validation
def _depth(tree: ast.AST) -> int:
    """Maximum nesting depth, computed iteratively (no recursion)."""
    best = 0
    stack = [(tree, 1)]
    while stack:
        node, d = stack.pop()
        if d > best:
            best = d
            if best > MAX_DEPTH:
                return best
        for child in ast.iter_child_nodes(node):
            stack.append((child, d + 1))
    return best


class _Validator:
    def __init__(self, src: str):
        self.src = src
        self.names: set[str] = set()
        self.uses: set[str] = set()

    def fail(self, node: ast.AST, msg: str) -> ExprError:
        return _err(self.src, node, msg)

    def visit(self, node: ast.AST, scope: frozenset) -> None:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, _CONST_TYPES):
                raise self.fail(node, f"{type(node.value).__name__} literals are not allowed")
        elif isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise self.fail(node, "assignment is not allowed")
            if node.id.startswith("__"):
                raise self.fail(node, f"name '{node.id}' is not allowed")
            if node.id not in scope:
                self.names.add(node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise self.fail(node, f"field '{node.attr}' is not allowed (starts with '_')")
            self.visit(node.value, scope)
        elif isinstance(node, ast.Subscript):
            self.visit(node.value, scope)
            self.visit(node.slice, scope)
        elif isinstance(node, ast.Slice):
            for part in (node.lower, node.upper, node.step):
                if part is not None:
                    self.visit(part, scope)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise self.fail(node, f"operator {type(node.op).__name__} is not allowed")
            self.visit(node.left, scope)
            self.visit(node.right, scope)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _UNOPS):
                raise self.fail(node, f"operator {type(node.op).__name__} is not allowed")
            self.visit(node.operand, scope)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                self.visit(v, scope)
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                if not isinstance(op, _CMPOPS):
                    raise self.fail(node, f"comparison {type(op).__name__} is not allowed")
            self.visit(node.left, scope)
            for c in node.comparators:
                self.visit(c, scope)
        elif isinstance(node, ast.IfExp):
            self.visit(node.test, scope)
            self.visit(node.body, scope)
            self.visit(node.orelse, scope)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for e in node.elts:
                if isinstance(e, ast.Starred):
                    raise self.fail(e, "* unpacking is not allowed")
                self.visit(e, scope)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if k is None:
                    raise self.fail(v, "** unpacking is not allowed")
                self.visit(k, scope)
                self.visit(v, scope)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = scope
            for i, gen in enumerate(node.generators):
                if gen.is_async:
                    raise self.fail(node, "async comprehensions are not allowed")
                self.visit(gen.iter, inner)
                inner = inner | self.targets(gen.target)
                for cond in gen.ifs:
                    self.visit(cond, inner)
            if isinstance(node, ast.DictComp):
                self.visit(node.key, inner)
                self.visit(node.value, inner)
            else:
                self.visit(node.elt, inner)
        elif isinstance(node, ast.Call):
            self.call(node, scope)
        elif isinstance(node, ast.JoinedStr):
            raise self.fail(node, "f-strings are not allowed")
        elif isinstance(node, ast.Lambda):
            raise self.fail(node, "lambda is not allowed")
        elif isinstance(node, ast.NamedExpr):
            raise self.fail(node, "assignment expressions (:=) are not allowed")
        else:
            raise self.fail(node, f"{type(node).__name__} is not allowed")

    def targets(self, t: ast.AST) -> frozenset:
        if isinstance(t, ast.Name):
            if t.id.startswith("__"):
                raise self.fail(t, f"name '{t.id}' is not allowed")
            return frozenset((t.id,))
        if isinstance(t, (ast.Tuple, ast.List)):
            out: frozenset = frozenset()
            for e in t.elts:
                out |= self.targets(e)
            return out
        raise self.fail(t, "comprehension target must be a name or a tuple of names")

    def call(self, node: ast.Call, scope: frozenset) -> None:
        if not isinstance(node.func, ast.Name):
            raise self.fail(node, "only calls to Lex functions are allowed (no methods)")
        fname = node.func.id
        if fname not in _SIGS:
            raise self.fail(node, f"unknown function '{fname}'")
        lo, hi, kw = _SIGS[fname]
        for a in node.args:
            if isinstance(a, ast.Starred):
                raise self.fail(a, "* arguments are not allowed")
        n = len(node.args)
        for k in node.keywords:
            if k.arg is None:
                raise self.fail(node, "** arguments are not allowed")
            if k.arg not in kw:
                raise self.fail(node, f"{fname}() takes no keyword argument '{k.arg}'")
            if kw[k.arg] < n:
                raise self.fail(node, f"{fname}() got '{k.arg}' twice")
        total = n + len(node.keywords)
        if n < lo or (hi is not None and total > hi):
            want = f"{lo}" if hi == lo else (f"{lo}+" if hi is None else f"{lo}-{hi}")
            raise self.fail(node, f"{fname}() takes {want} arguments, got {total}")
        if fname == "use":
            first = node.args[0]
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)
                    and first.value.strip()):
                raise self.fail(node, "use() needs a literal definition key such as \"gst/normalise_invoice\"")
            self.uses.add(first.value)
        for a in node.args:
            self.visit(a, scope)
        for k in node.keywords:
            self.visit(k.value, scope)


# --------------------------------------------------------------------------- Expr
class Expr:
    """A parsed, validated expression. Immutable and safe to share/cache.

    ``names``: free variables it reads from the environment (comprehension
    variables excluded). ``uses``: literal keys of its ``use(...)`` calls."""

    __slots__ = ("src", "tree", "names", "uses")

    def __init__(self, src: str, tree: ast.Expression, names: frozenset, uses: frozenset):
        self.src = src
        self.tree = tree
        self.names = names
        self.uses = uses

    def __repr__(self) -> str:
        return f"Expr({self.src!r})"

    def evaluate(self, env: Optional[Mapping[str, Any]] = None,
                 resolver: Optional[Resolver] = None, max_steps: int = DEFAULT_STEPS) -> Any:
        """Evaluate against ``env``. ``resolver(key, args)`` answers
        ``use(key, *args)``. Every failure is an :class:`ExprError`."""
        if env is None:
            env = {}
        if not isinstance(env, Mapping):
            raise ExprError("environment must be a mapping")
        return _Interp(self.src, env, resolver, max_steps).run(self.tree.body)


def parse(src: str) -> Expr:
    """Parse and validate ``src``; raises :class:`ExprError`."""
    if not isinstance(src, str):
        raise ExprError(f"expression must be a string, got {type(src).__name__}")
    if not src.strip():
        raise ExprError("empty expression")
    if len(src) > MAX_SOURCE:
        raise ExprError(f"expression longer than {MAX_SOURCE} characters")
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except SyntaxError as e:
        raise ExprError(f"syntax error: {e.msg}", (e.text or "").strip()[:80],
                        e.lineno or 0, (e.offset or 1) - 1) from None
    except (ValueError, RecursionError, MemoryError) as e:
        raise ExprError(f"cannot parse: {type(e).__name__}") from None
    src = src.strip()
    if _depth(tree) > MAX_DEPTH:
        raise ExprError(f"expression nested deeper than {MAX_DEPTH} levels")
    v = _Validator(src)
    v.visit(tree.body, frozenset())
    return Expr(src, tree, frozenset(v.names), frozenset(v.uses))


@lru_cache(maxsize=1024)
def _parse_cached(src: str) -> Expr:
    return parse(src)


def evaluate(src: str, env: Optional[Mapping[str, Any]] = None,
             resolver: Optional[Resolver] = None, max_steps: int = DEFAULT_STEPS) -> Any:
    """Parse (with an LRU cache) and evaluate ``src`` against ``env``."""
    if not isinstance(src, str):
        raise ExprError(f"expression must be a string, got {type(src).__name__}")
    return _parse_cached(src).evaluate(env, resolver, max_steps)


parse_cached = _parse_cached


# --------------------------------------------------------------------------- interpreter
def _check_size(v: Any) -> Any:
    if isinstance(v, (str, list, tuple, dict, set, frozenset)) and len(v) > MAX_SIZE:
        raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
    if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > MAX_INT_BITS:
        raise ExprError("integer larger than the size limit")
    return v


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float))      # bool counts as a number, as in Python


def _to_date(x: Any, fname: str) -> _dt.date:
    if isinstance(x, _dt.datetime):
        return x.date()
    if isinstance(x, _dt.date):
        return x
    if isinstance(x, str):
        s = x.strip()
        try:
            if len(s) == 10:
                return _dt.date.fromisoformat(s)
            return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).date()
        except ValueError:
            raise ExprError(f"{fname}(): not an ISO date: {s[:40]!r}") from None
    raise ExprError(f"{fname}() needs ISO date strings, got {type(x).__name__}")


def _round(x: Any, n: Any = None) -> Any:
    """Round half away from zero on the decimal value people see (so
    ``round(2.675, 2) == 2.68``), not Python's banker's rounding."""
    if not _is_num(x):
        raise ExprError(f"round() needs a number, got {type(x).__name__}")
    nd = 0 if n is None else n
    if not isinstance(nd, int) or isinstance(nd, bool) or abs(nd) > 30:
        raise ExprError("round(): n must be an integer between -30 and 30")
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return x
    try:
        q = Decimal(1).scaleb(-nd)
        d = Decimal(repr(x) if isinstance(x, float) else int(x)).quantize(q, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ExprError("round(): value out of range") from None
    if n is None or not isinstance(x, float):
        return int(d)
    return float(d)


class _Interp:
    def __init__(self, src: str, env: Mapping[str, Any], resolver: Optional[Resolver],
                 max_steps: int):
        self.src = src
        self.env = env
        self.resolver = resolver
        self.max_steps = max_steps
        self.steps = 0

    # -- plumbing
    def charge(self, n: int = 1) -> None:
        self.steps += n
        if self.steps > self.max_steps:
            raise ExprError(f"step limit exceeded ({self.max_steps})")

    def run(self, node: ast.AST) -> Any:
        return self.ev(node, {})

    def ev(self, node: ast.AST, local: dict) -> Any:
        self.charge()
        try:
            return _check_size(_HANDLERS[type(node)](self, node, local))
        except ExprError as e:
            if e.col < 0 and not e.snippet:      # attach the innermost position
                seg, line, col = _snippet(self.src, node)
                raise type(e)(e.msg, seg, line, col) from None
            raise
        except RecursionError:
            raise _err(self.src, node, "expression too deeply nested") from None
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, IndexError,
                KeyError, AttributeError, re.error, MemoryError) as e:
            msg = "division by zero" if isinstance(e, ZeroDivisionError) else f"{type(e).__name__}: {e}"
            raise _err(self.src, node, msg) from None

    # -- nodes
    def constant(self, node: ast.Constant, local: dict) -> Any:
        return node.value

    def name(self, node: ast.Name, local: dict) -> Any:
        if node.id in local:
            return local[node.id]
        try:
            return self.env[node.id]
        except KeyError:
            raise _err(self.src, node, f"unknown name '{node.id}'", MissingField) from None

    def attribute(self, node: ast.Attribute, local: dict) -> Any:
        obj = self.ev(node.value, local)
        if not isinstance(obj, Mapping):
            raise _err(self.src, node, f"cannot read field '{node.attr}' of {type(obj).__name__}")
        try:
            return obj[node.attr]
        except KeyError:
            raise _err(self.src, node, f"no field '{node.attr}'", MissingField) from None

    def subscript(self, node: ast.Subscript, local: dict) -> Any:
        obj = self.ev(node.value, local)
        if isinstance(node.slice, ast.Slice):
            parts = [None if p is None else self.ev(p, local)
                     for p in (node.slice.lower, node.slice.upper, node.slice.step)]
            for p in parts:
                if p is not None and (not isinstance(p, int) or isinstance(p, bool)):
                    raise _err(self.src, node, "slice bounds must be integers")
            if not isinstance(obj, _SEQ):
                raise _err(self.src, node, f"cannot slice {type(obj).__name__}")
            self.charge(1 + len(obj) // 64)
            return obj[slice(*parts)]
        key = self.ev(node.slice, local)
        if isinstance(obj, Mapping):
            try:
                return obj[key]
            except KeyError:
                raise _err(self.src, node, f"no field {key!r}", MissingField) from None
            except TypeError:
                raise _err(self.src, node, f"unusable key {type(key).__name__}") from None
        if isinstance(obj, _SEQ):
            if not isinstance(key, int) or isinstance(key, bool):
                raise _err(self.src, node, f"index must be an integer, got {type(key).__name__}")
            if not -len(obj) <= key < len(obj):
                raise _err(self.src, node, f"index {key} out of range")
            return obj[key]
        raise _err(self.src, node, f"cannot index {type(obj).__name__}")

    def binop(self, node: ast.BinOp, local: dict) -> Any:
        a = self.ev(node.left, local)
        b = self.ev(node.right, local)
        op = type(node.op)
        if op is ast.Add:
            if isinstance(a, _SEQ) and isinstance(b, _SEQ) and len(a) + len(b) > MAX_SIZE:
                raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
            if isinstance(a, (list, tuple, str)):
                self.charge(1 + (len(a) + len(b)) // 64 if isinstance(b, _SEQ) else 1)
            return a + b
        if op is ast.Sub:
            return a - b
        if op is ast.Mult:
            for seq, n in ((a, b), (b, a)):
                if isinstance(seq, _SEQ) and isinstance(n, int):
                    if len(seq) * max(n, 0) > MAX_SIZE:
                        raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
                    self.charge(1 + len(seq) * max(n, 0) // 64)
            if (isinstance(a, int) and isinstance(b, int)
                    and a.bit_length() + b.bit_length() > MAX_INT_BITS):
                raise ExprError("integer larger than the size limit")
            return a * b
        if op is ast.Div:
            return a / b
        if op is ast.FloorDiv:
            return a // b
        if op is ast.Mod:
            if isinstance(a, str):
                raise ExprError("string formatting with % is not allowed")
            return a % b
        # Pow
        if not (_is_num(a) and _is_num(b)):
            raise ExprError(f"** needs numbers, got {type(a).__name__} and {type(b).__name__}")
        if abs(b) > MAX_EXPONENT:
            raise ExprError(f"exponent larger than {MAX_EXPONENT}")
        if isinstance(a, int) and isinstance(b, int) and b > 0 and a.bit_length() * b > MAX_INT_BITS:
            raise ExprError("integer larger than the size limit")
        r = a ** b
        if isinstance(r, complex):
            raise ExprError("result is not a real number")
        return r

    def unaryop(self, node: ast.UnaryOp, local: dict) -> Any:
        v = self.ev(node.operand, local)
        if isinstance(node.op, ast.Not):
            return not v
        if not _is_num(v):
            raise ExprError(f"unary minus/plus needs a number, got {type(v).__name__}")
        return -v if isinstance(node.op, ast.USub) else +v

    def boolop(self, node: ast.BoolOp, local: dict) -> Any:
        is_and = isinstance(node.op, ast.And)
        v: Any = None
        for sub in node.values:
            v = self.ev(sub, local)
            if is_and and not v:
                return v
            if not is_and and v:
                return v
        return v

    def compare(self, node: ast.Compare, local: dict) -> bool:
        left = self.ev(node.left, local)
        for op, comp in zip(node.ops, node.comparators):
            right = self.ev(comp, local)
            t = type(op)
            if t in (ast.In, ast.NotIn):
                if not isinstance(right, (str, list, tuple, dict, set, frozenset)):
                    raise ExprError(f"'in' needs a list, string or dict, got {type(right).__name__}")
                if isinstance(right, (list, tuple)):
                    self.charge(1 + len(right) // 64)
                ok = left in right
                ok = ok if t is ast.In else not ok
            elif t is ast.Eq:
                ok = left == right
            elif t is ast.NotEq:
                ok = left != right
            elif t is ast.Lt:
                ok = left < right
            elif t is ast.LtE:
                ok = left <= right
            elif t is ast.Gt:
                ok = left > right
            elif t is ast.GtE:
                ok = left >= right
            elif t is ast.Is:
                ok = left is right
            else:
                ok = left is not right
            if not ok:
                return False
            left = right
        return True

    def ifexp(self, node: ast.IfExp, local: dict) -> Any:
        return self.ev(node.body, local) if self.ev(node.test, local) else self.ev(node.orelse, local)

    def list_(self, node: ast.List, local: dict) -> list:
        return [self.ev(e, local) for e in node.elts]

    def tuple_(self, node: ast.Tuple, local: dict) -> tuple:
        return tuple(self.ev(e, local) for e in node.elts)

    def set_(self, node: ast.Set, local: dict) -> set:
        return {self.ev(e, local) for e in node.elts}

    def dict_(self, node: ast.Dict, local: dict) -> dict:
        return {self.ev(k, local): self.ev(v, local) for k, v in zip(node.keys, node.values)}

    # comprehensions
    def _bind(self, target: ast.AST, value: Any, local: dict) -> None:
        if isinstance(target, ast.Name):
            local[target.id] = value
            return
        elts = target.elts  # type: ignore[attr-defined]
        if not isinstance(value, (list, tuple)) or len(value) != len(elts):
            raise _err(self.src, target, "cannot unpack value into comprehension target")
        for t, v in zip(elts, value):
            self._bind(t, v, local)

    def _iterable(self, value: Any, node: ast.AST) -> Iterable:
        if isinstance(value, Mapping):
            return list(value.keys())
        if isinstance(value, (list, tuple, str, set, frozenset)):
            return value
        raise _err(self.src, node, f"cannot iterate over {type(value).__name__}")

    def _comp(self, node: Any, local: dict, emit: Callable[[dict], None]) -> None:
        gens = node.generators

        def loop(i: int, scope: dict) -> None:
            if i == len(gens):
                emit(scope)
                return
            gen = gens[i]
            it = self._iterable(self.ev(gen.iter, scope), gen.iter)
            for item in it:
                self.charge()
                inner = dict(scope)
                self._bind(gen.target, item, inner)
                if all(self.ev(c, inner) for c in gen.ifs):
                    loop(i + 1, inner)

        loop(0, local)

    def listcomp(self, node: Any, local: dict) -> list:
        out: list = []

        def emit(scope: dict) -> None:
            out.append(self.ev(node.elt, scope))
            if len(out) > MAX_SIZE:
                raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
        self._comp(node, local, emit)
        return out

    def setcomp(self, node: ast.SetComp, local: dict) -> set:
        return set(self.listcomp(node, local))

    def dictcomp(self, node: ast.DictComp, local: dict) -> dict:
        out: dict = {}

        def emit(scope: dict) -> None:
            out[self.ev(node.key, scope)] = self.ev(node.value, scope)
            if len(out) > MAX_SIZE:
                raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
        self._comp(node, local, emit)
        return out

    # calls
    def call(self, node: ast.Call, local: dict) -> Any:
        fname = node.func.id  # type: ignore[attr-defined]
        if fname == "coalesce":
            for a in node.args:
                try:
                    v = self.ev(a, local)
                except MissingField:
                    v = None
                if v is not None:
                    return v
            return None
        args = [self.ev(a, local) for a in node.args]
        kwargs = {k.arg: self.ev(k.value, local) for k in node.keywords}
        if fname == "use":
            return self.use(args)
        return getattr(self, "f_" + fname)(*args, **kwargs)

    def use(self, args: list) -> Any:
        key = args[0]
        if self.resolver is None:
            raise ExprError(f"use({key!r}) needs a resolver")
        depth = _USE_DEPTH.get()
        if depth >= MAX_USE_DEPTH:
            raise ExprError(f"use() nested deeper than {MAX_USE_DEPTH} (cycle?) at {key!r}")
        token = _USE_DEPTH.set(depth + 1)
        try:
            return self.resolver(key, list(args[1:]))
        except ExprError:
            raise
        except Exception as e:  # resolver failures become expression errors
            raise ExprError(f"use({key!r}) failed: {type(e).__name__}: {e}") from None
        finally:
            _USE_DEPTH.reset(token)

    # -- builtin functions
    def _items(self, x: Any, fname: str) -> list:
        if isinstance(x, Mapping):
            x = list(x.values())
        if not isinstance(x, (list, tuple, set, frozenset, str)):
            raise ExprError(f"{fname}() needs a list, got {type(x).__name__}")
        self.charge(1 + len(x) // 16)
        return list(x)

    def f_sum(self, xs: Any) -> Any:
        items = self._items(xs, "sum")
        for v in items:
            if not _is_num(v):
                raise ExprError(f"sum() needs numbers, got {type(v).__name__}")
        return math.fsum(items) if any(isinstance(v, float) for v in items) else sum(items)

    def f_count(self, xs: Any) -> int:
        return len(self._items(xs, "count"))

    def _minmax(self, fname: str, args: tuple) -> Any:
        items = self._items(args[0], fname) if len(args) == 1 else list(args)
        if not items:
            raise ExprError(f"{fname}() of an empty list")
        return min(items) if fname == "min" else max(items)

    def f_min(self, *args: Any) -> Any:
        return self._minmax("min", args)

    def f_max(self, *args: Any) -> Any:
        return self._minmax("max", args)

    def f_avg(self, xs: Any) -> Optional[float]:
        items = self._items(xs, "avg")
        if not items:
            return None
        return self.f_sum(items) / len(items)

    def f_abs(self, x: Any) -> Any:
        if not _is_num(x):
            raise ExprError(f"abs() needs a number, got {type(x).__name__}")
        return abs(x)

    def f_round(self, x: Any, n: Any = None) -> Any:
        return _round(x, n)

    def f_len(self, x: Any) -> int:
        if not isinstance(x, (str, list, tuple, dict, set, frozenset)) and not isinstance(x, Mapping):
            raise ExprError(f"len() of {type(x).__name__}")
        return len(x)

    def f_int(self, x: Any) -> int:
        if isinstance(x, str):
            x = x.strip()
            if len(x) > 100:
                raise ExprError("int(): string too long")
        if not isinstance(x, (int, float, str)):
            raise ExprError(f"int() of {type(x).__name__}")
        return int(x)

    def f_float(self, x: Any) -> float:
        if isinstance(x, str) and len(x) > 100:
            raise ExprError("float(): string too long")
        if not isinstance(x, (int, float, str)):
            raise ExprError(f"float() of {type(x).__name__}")
        return float(x)

    def f_str(self, x: Any) -> str:
        if isinstance(x, (list, tuple, dict, set)):
            self.charge(1 + len(x) // 16)
        return str(x)

    @staticmethod
    def _s(x: Any, fname: str) -> str:
        if not isinstance(x, str):
            raise ExprError(f"{fname}() needs a string, got {type(x).__name__}")
        return x

    def f_lower(self, s: Any) -> str:
        return self._s(s, "lower").lower()

    def f_upper(self, s: Any) -> str:
        return self._s(s, "upper").upper()

    def f_strip(self, s: Any, chars: Any = None) -> str:
        return self._s(s, "strip").strip(None if chars is None else self._s(chars, "strip"))

    def f_replace(self, s: Any, a: Any, b: Any) -> str:
        s, a, b = self._s(s, "replace"), self._s(a, "replace"), self._s(b, "replace")
        n = s.count(a) if a else len(s) + 1
        if len(s) + n * (len(b) - len(a)) > MAX_SIZE:
            raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
        self.charge(1 + len(s) // 64)
        return s.replace(a, b)

    def f_startswith(self, s: Any, p: Any) -> bool:
        return self._s(s, "startswith").startswith(self._s(p, "startswith"))

    def f_endswith(self, s: Any, p: Any) -> bool:
        return self._s(s, "endswith").endswith(self._s(p, "endswith"))

    def f_contains(self, container: Any, x: Any) -> bool:
        if container is None:
            return False
        if not isinstance(container, (str, list, tuple, dict, set, frozenset, Mapping)):
            raise ExprError(f"contains() needs a list, string or dict, got {type(container).__name__}")
        if isinstance(container, str) and not isinstance(x, str):
            raise ExprError("contains() on a string needs a string")
        if isinstance(container, (list, tuple)):
            self.charge(1 + len(container) // 64)
        return x in container

    def f_matches(self, s: Any, pattern: Any) -> bool:
        if s is None:
            return False
        rx = _compile(pattern)
        subject = _regex_subject(s, "matches")
        self.charge(1 + len(subject) // 16)
        return rx.search(subject) is not None

    def f_re_sub(self, pattern: Any, repl: Any, s: Any) -> str:
        rx = _compile(pattern)
        if not isinstance(repl, str):
            raise ExprError("re_sub() replacement must be a string")
        subject = _regex_subject(s, "re_sub")
        self.charge(1 + len(subject) // 16)
        total = [len(subject)]

        def expand(m: "re.Match[str]") -> str:
            out = m.expand(repl)
            total[0] += len(out) - (m.end() - m.start())
            if total[0] > MAX_SIZE:
                raise ExprError(f"value larger than the size limit ({MAX_SIZE})")
            return out

        return rx.sub(expand, subject)

    def f_any(self, xs: Any) -> bool:
        return any(self._items(xs, "any"))

    def f_all(self, xs: Any) -> bool:
        return all(self._items(xs, "all"))

    def f_sorted(self, xs: Any, reverse: Any = False) -> list:
        items = self._items(xs, "sorted")
        self.charge(len(items) // 4)
        return sorted(items, reverse=bool(reverse))

    def f_distinct(self, xs: Any) -> list:
        items = self._items(xs, "distinct")
        out: list = []
        seen: set = set()
        for v in items:
            try:
                if v in seen:
                    continue
                seen.add(v)
            except TypeError:           # unhashable (dict, list): linear check
                self.charge(1 + len(out) // 16)
                if v in out:
                    continue
            out.append(v)
        return out

    def f_get(self, d: Any, key: Any, default: Any = None) -> Any:
        if d is None:
            return default
        if isinstance(d, Mapping):
            try:
                return d.get(key, default)
            except TypeError:
                return default
        if isinstance(d, (list, tuple, str)):
            if isinstance(key, int) and not isinstance(key, bool) and -len(d) <= key < len(d):
                return d[key]
            return default
        raise ExprError(f"get() needs a dict or list, got {type(d).__name__}")

    def f_days_between(self, a: Any, b: Any) -> int:
        return (_to_date(b, "days_between") - _to_date(a, "days_between")).days

    def f_coalesce(self, *args: Any) -> Any:  # pragma: no cover - handled lazily in call()
        return next((a for a in args if a is not None), None)


_HANDLERS: dict[type, Callable[[_Interp, Any, dict], Any]] = {
    ast.Constant: _Interp.constant, ast.Name: _Interp.name, ast.Attribute: _Interp.attribute,
    ast.Subscript: _Interp.subscript, ast.BinOp: _Interp.binop, ast.UnaryOp: _Interp.unaryop,
    ast.BoolOp: _Interp.boolop, ast.Compare: _Interp.compare, ast.IfExp: _Interp.ifexp,
    ast.List: _Interp.list_, ast.Tuple: _Interp.tuple_, ast.Set: _Interp.set_,
    ast.Dict: _Interp.dict_, ast.ListComp: _Interp.listcomp, ast.GeneratorExp: _Interp.listcomp,
    ast.SetComp: _Interp.setcomp, ast.DictComp: _Interp.dictcomp, ast.Call: _Interp.call,
}
