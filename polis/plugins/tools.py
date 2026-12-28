"""The tool registry and its guarded execution pipeline (service ``tools``).

Every tool call an agent makes goes through :meth:`ToolRegistry.execute`,
which never raises (except for cancellation of the caller) and always
returns a :class:`ToolResult` the model can read. The stages, in order
(docs/ARCHITECTURE.md section 3):

1. **resolve**: ``inv.tool`` is filled from the registry when absent; the
   workspace is filled from the agent, then the root context, then the cwd.
2. ``waterfall("tools/pre-execute", inv)``: listeners may rewrite the
   invocation (``await next(new_inv)``), raise :class:`ToolDenied`, or
   short-circuit by returning a :class:`ToolResult` (a cache, a mock).
   The tool is resolved again afterwards, so a listener may also rename the
   call (aliases).
3. **checks**: unknown names get an error listing close names (difflib);
   tools outside the calling agent's ``spec.tools`` allow-list are refused
   (``Config.enforce_agent_allowlist``); arguments are validated against the
   tool's JSON Schema (required keys, types, enum, nested items/properties,
   ``additionalProperties: false``) so the model can retry with a precise
   error instead of crashing the handler.
4. **approval**: ``ctx.get("approval").check(ApprovalRequest(...))`` when that
   service exists (absent means allow). ``deny`` (or an unresolved ``ask``)
   gives ``"denied: <reason>"``.
5. ``waterfall("tools/execute", inv, final=<run handler>)`` under a timeout
   (``tool.timeout`` or ``default_timeout``). Sync handlers run in a worker
   thread (``asyncio.to_thread``) unless ``tool.meta["inline"]`` is true;
   async handlers are awaited. Exceptions become
   ``"ToolError: <Type>: <message>"``; :class:`ToolDenied` becomes
   ``"denied: ..."``; a timeout becomes ``"timed out after Ns"``.
6. ``waterfall("tools/post-execute", (inv, result))``: listeners return a
   ToolResult (pruning, spilling). It only runs when stage 5 ran.
7. **cap**: content longer than ``max_result_chars`` is cut to head + tail
   with a marker; ``meta["truncated"]`` and ``meta["original_chars"]`` say so.
8. ``emit("tools/called", inv, result, elapsed_seconds)`` for every call.

A note on timeouts: a timed-out async handler is cancelled; a sync handler
running in a thread cannot be killed, so it keeps running in the background
while the caller gets its timeout result. Tools that may block for long
should be async or use the ``sandbox`` service.

Defining tools from plain functions::

    @tool(permission="read")
    def read_file(path: str, limit: int = 2000, inv=None) -> str:
        '''Read a text file from the workspace.

        Args:
            path: File path relative to the workspace.
            limit: Maximum number of lines.
        '''

    unregister = ctx.tools.register(read_file)          # or register(read_file.tool)
    ctx.effect(unregister)                              # or register(..., ctx=ctx)

The schema is built from type hints (``str, int, float, bool, list[T],
dict, Optional[T], Literal[...]``, unions), defaults make a parameter
optional, a parameter named ``inv`` receives the :class:`ToolInvocation` and
is hidden from the model. The docstring's first paragraph is the
description; its ``Args:`` section documents each parameter.

Settings (``ctx.get("settings")``) ``tools.default_timeout`` and
``tools.max_result_chars`` override the plugin config when set.
"""

from __future__ import annotations

import asyncio
import dataclasses
import difflib
import enum
import inspect
import json
import logging
import os
import re
import time
import types
import typing
from typing import Any, Callable, Iterable, Literal, Optional, Union

from polis.kernel import Context
from polis.kernel import Plugin as _KernelPlugin
from polis.kernel.services import Tool, ToolDenied, ToolInvocation
from polis.kernel.types import ApprovalRequest, ToolCall, ToolResult, ToolSpec, new_id

log = logging.getLogger("polis.tools")

__all__ = ["Plugin", "Config", "ToolRegistry", "DuplicateTool", "tool", "tool_from_function",
           "schema_for_type", "validate_args", "to_result", "matches", "parse_docstring"]


class DuplicateTool(ValueError):
    """A tool with that name is already registered (pass ``replace=True``)."""


@dataclasses.dataclass
class Config:
    default_timeout: float = 120.0        # seconds; <= 0 disables the timeout
    max_result_chars: int = 200_000       # hard cap on ToolResult.content
    enforce_agent_allowlist: bool = True  # refuse tools outside agent.spec.tools


# ---------------------------------------------------------------------------
# results


def to_result(r: Any) -> ToolResult:
    """Convert a handler's return value: ToolResult as is, str as content,
    anything else as JSON with the original kept in ``data``."""
    if isinstance(r, ToolResult):
        return r
    if isinstance(r, str):
        return ToolResult(r)
    try:
        content = json.dumps(r, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        content = str(r)
    return ToolResult(content, data=r)


def _error(content: str, **meta: Any) -> ToolResult:
    return ToolResult(content, is_error=True, meta=dict(meta))


def _fmt_seconds(t: float) -> str:
    return f"{t:g}"


def _cap(result: ToolResult, limit: int) -> ToolResult:
    n = len(result.content)
    if limit <= 0 or n <= limit:
        return result
    marker = f"\n\n[... truncated {{cut}} of {n} characters ...]\n\n"
    room = max(0, limit - len(marker.format(cut=n)))
    head = (room * 2) // 3
    tail = room - head
    cut = n - head - tail
    text = result.content[:head] + marker.format(cut=cut) + (result.content[n - tail:] if tail else "")
    meta = dict(result.meta)
    meta.update(truncated=True, original_chars=n)
    return ToolResult(text[:limit] if len(text) > limit else text, result.is_error, result.data, meta)


# ---------------------------------------------------------------------------
# name matching


def matches(name: str, allowed: Optional[Iterable[str]]) -> bool:
    """True when ``name`` is allowed: ``allowed`` is None (all), contains the
    exact name, ``"*"``, or a ``"prefix*"`` wildcard matching it."""
    if allowed is None:
        return True
    if isinstance(allowed, str):
        allowed = [allowed]
    for a in allowed:
        if a == name or a == "*" or (a.endswith("*") and name.startswith(a[:-1])):
            return True
    return False


# ---------------------------------------------------------------------------
# JSON Schema validation (the subset tools use)

_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool)
    or (isinstance(v, float) and v.is_integer()),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, (list, tuple)),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, (list, tuple)):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _allows_null(schema: dict) -> bool:
    t = schema.get("type")
    if t == "null" or (isinstance(t, list) and "null" in t):
        return True
    if None in (schema.get("enum") or ()):
        return True
    return any(_allows_null(s) for s in schema.get("anyOf", []) + schema.get("oneOf", []))


def _validate(value: Any, schema: Any, path: str, errors: list[str]) -> None:
    if not isinstance(schema, dict) or not schema:
        return
    where = path or "arguments"
    for key in ("anyOf", "oneOf"):
        if key in schema:
            if not any(not _collect(value, s, path) for s in schema[key]):
                errors.append(f"{where}: does not match any allowed form")
                return
    t = schema.get("type")
    if t is not None:
        types_ = t if isinstance(t, list) else [t]
        if not any(_JSON_TYPES.get(tt, lambda v: True)(value) for tt in types_):
            errors.append(f"{where}: expected {' or '.join(types_)}, got {_type_name(value)}")
            return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: must be one of {json.dumps(schema['enum'], default=str)}, "
                      f"got {json.dumps(value, default=str)}")
        return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{where}: must be {json.dumps(schema['const'], default=str)}")
        return
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for req in schema.get("required") or ():
            if req not in value:
                errors.append(f"{path + '.' if path else ''}{req}: missing required argument")
        for k, v in value.items():
            sub = f"{path}.{k}" if path else k
            if k in props:
                _validate(v, props[k], sub, errors)
            else:
                extra = schema.get("additionalProperties", True)
                if extra is False:
                    known = ", ".join(sorted(props)) or "none"
                    errors.append(f"{sub}: unexpected argument (known: {known})")
                elif isinstance(extra, dict):
                    _validate(v, extra, sub, errors)
    elif isinstance(value, (list, tuple)):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, v in enumerate(value):
                _validate(v, items, f"{where}[{i}]", errors)
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{where}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{where}: allows at most {schema['maxItems']} items")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{where}: must be >= {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{where}: must be <= {schema['maximum']}")


def _collect(value: Any, schema: Any, path: str) -> list[str]:
    errs: list[str] = []
    _validate(value, schema, path, errs)
    return errs


def validate_args(args: Any, schema: Optional[dict]) -> list[str]:
    """Validate tool arguments against a JSON Schema; returns error strings
    (empty when valid)."""
    if not schema:
        return [] if isinstance(args, dict) else ["arguments: expected an object"]
    schema = dict(schema)
    schema.setdefault("type", "object")
    return _collect(args, schema, "")


def _normalize_args(args: dict, schema: Optional[dict]) -> dict:
    """Drop ``null`` values of optional properties whose schema does not
    allow null (models often send ``null`` for "not given"); defaults then
    apply. Whole-number floats for integer properties become ints."""
    if not schema or not isinstance(args, dict):
        return args
    props = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    out = {}
    for k, v in args.items():
        p = props.get(k)
        if v is None and k not in required and isinstance(p, dict) and not _allows_null(p):
            continue
        if (isinstance(p, dict) and p.get("type") == "integer" and isinstance(v, float)
                and v.is_integer()):
            v = int(v)
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# schema from type hints and docstrings

_NoneType = type(None)


def schema_for_type(tp: Any) -> dict:
    """A JSON Schema for a Python type hint."""
    if tp is inspect.Parameter.empty or tp is Any or tp is object:
        return {}
    if isinstance(tp, str):  # an unresolved forward reference
        return {}
    if tp is _NoneType or tp is None:
        return {"type": "null"}
    if tp is str:
        return {"type": "string"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    if tp in (list, tuple, set, frozenset):
        return {"type": "array"}
    if tp is dict:
        return {"type": "object"}
    if inspect.isclass(tp) and issubclass(tp, enum.Enum):
        return _enum_schema([m.value for m in tp])
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin is typing.Annotated:
        base = schema_for_type(args[0])
        for extra in args[1:]:
            if isinstance(extra, str):
                base = dict(base, description=extra)
        return base
    if origin is Literal:
        return _enum_schema(list(args))
    if origin is Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        non_none = [a for a in args if a is not _NoneType]
        if len(non_none) == 1:
            return schema_for_type(non_none[0])  # Optional[T]: optional, not nullable
        return {"anyOf": [schema_for_type(a) for a in non_none]}
    if origin in (list, set, frozenset):
        s: dict = {"type": "array"}
        if args:
            item = schema_for_type(args[0])
            if item:
                s["items"] = item
        return s
    if origin is tuple:
        s = {"type": "array"}
        if len(args) == 2 and args[1] is Ellipsis:
            item = schema_for_type(args[0])
            if item:
                s["items"] = item
        return s
    if origin is dict:
        s = {"type": "object"}
        if len(args) == 2:
            val = schema_for_type(args[1])
            if val:
                s["additionalProperties"] = val
        return s
    try:
        import collections.abc as cabc
        if origin in (cabc.Sequence, cabc.Iterable, cabc.MutableSequence):
            s = {"type": "array"}
            if args and schema_for_type(args[0]):
                s["items"] = schema_for_type(args[0])
            return s
        if origin in (cabc.Mapping, cabc.MutableMapping):
            return {"type": "object"}
    except Exception:  # pragma: no cover
        pass
    return {}


def _enum_schema(values: list) -> dict:
    s: dict = {"enum": values}
    kinds = {_type_name(v) for v in values}
    if len(kinds) == 1:
        s["type"] = kinds.pop()
    return s


_SECTION = re.compile(r"^(Args|Arguments|Parameters|Params|Returns?|Yields?|Raises|Examples?|Notes?|"
                      r"Attributes|See Also|Warnings?|Todo)\s*:\s*$", re.I)
_ARG_LINE = re.compile(r"^\*{0,2}(\w+)\s*(?:\(([^)]*)\))?\s*:\s*(.*)$")


def parse_docstring(doc: Optional[str]) -> tuple[str, dict[str, str]]:
    """``(description, {param: description})`` from a Google-style docstring."""
    if not doc:
        return "", {}
    text = inspect.cleandoc(doc)
    lines = text.splitlines()
    desc_lines: list[str] = []
    for line in lines:
        if not line.strip() or _SECTION.match(line.strip()):
            break
        desc_lines.append(line.strip())
    description = " ".join(desc_lines)
    params: dict[str, str] = {}
    in_args = False
    base_indent: Optional[int] = None
    current: Optional[str] = None
    for line in lines:
        stripped = line.strip()
        m = _SECTION.match(stripped)
        if m and len(line) - len(line.lstrip()) == 0:
            in_args = m.group(1).lower() in ("args", "arguments", "parameters", "params")
            base_indent, current = None, None
            continue
        if not in_args:
            continue
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:  # left the section
            in_args = False
            continue
        if base_indent is None:
            base_indent = indent
        am = _ARG_LINE.match(stripped)
        if indent <= base_indent and am:
            current = am.group(1)
            params[current] = am.group(3).strip()
        elif current is not None:
            params[current] = (params[current] + " " + stripped).strip()
    return description, params


def _is_async_callable(fn: Any) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    call = getattr(fn, "__call__", None)
    return call is not None and inspect.iscoroutinefunction(call)


def tool_from_function(fn: Callable[..., Any], name: Optional[str] = None, permission: str = "none",
                       timeout: Optional[float] = None, description: Optional[str] = None,
                       meta: Optional[dict] = None) -> Tool:
    """Build a :class:`Tool` from a function; the handler calls ``fn(**args)``
    and passes the invocation as ``inv`` when ``fn`` has such a parameter."""
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}
    doc_desc, doc_params = parse_docstring(inspect.getdoc(fn))
    properties: dict[str, dict] = {}
    required: list[str] = []
    wants_inv = False
    var_kw = False
    for pname, p in sig.parameters.items():
        if pname == "inv":
            wants_inv = True
            continue
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            var_kw = True
            continue
        if p.kind is inspect.Parameter.VAR_POSITIONAL or pname in ("self", "cls"):
            continue
        tp = hints.get(pname, p.annotation)
        s = dict(schema_for_type(tp))
        if pname in doc_params and doc_params[pname]:
            s.setdefault("description", doc_params[pname])
        optional_hint = _is_optional(tp)
        if p.default is not inspect.Parameter.empty:
            if p.default is not None and _jsonable(p.default):
                s["default"] = p.default
        elif not optional_hint:
            required.append(pname)
        properties[pname] = s
    params: dict = {"type": "object", "properties": properties}
    if required:
        params["required"] = required
    if not var_kw:
        params["additionalProperties"] = False

    if _is_async_callable(fn):
        async def handler(args: dict, inv: ToolInvocation) -> Any:
            kw = dict(args)
            if wants_inv:
                kw["inv"] = inv
            return await fn(**kw)
    else:
        def handler(args: dict, inv: ToolInvocation) -> Any:  # type: ignore[misc]
            kw = dict(args)
            if wants_inv:
                kw["inv"] = inv
            return fn(**kw)
    handler.__name__ = getattr(fn, "__name__", "handler")
    handler.__wrapped__ = fn  # type: ignore[attr-defined]
    tname = name or getattr(fn, "__name__", None) or "tool"
    return Tool(tname, description if description is not None else (doc_desc or tname),
                params, handler, permission, timeout, dict(meta or {}))


def _is_optional(tp: Any) -> bool:
    origin = typing.get_origin(tp)
    if origin is Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        return _NoneType in typing.get_args(tp)
    return False


def _jsonable(v: Any) -> bool:
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def tool(fn: Optional[Callable] = None, *, name: Optional[str] = None, permission: str = "none",
         timeout: Optional[float] = None, description: Optional[str] = None,
         meta: Optional[dict] = None) -> Any:
    """Decorator: ``@tool`` or ``@tool(permission="read")``. The function is
    returned unchanged with its :class:`Tool` attached as ``fn.tool``;
    ``ToolRegistry.register`` accepts either."""
    def wrap(f: Callable) -> Callable:
        f.tool = tool_from_function(f, name=name, permission=permission,  # type: ignore[attr-defined]
                                    timeout=timeout, description=description, meta=meta)
        return f
    if fn is not None and callable(fn):
        return wrap(fn)
    return wrap


# ---------------------------------------------------------------------------
# the registry


class ToolRegistry:
    """Implements ``polis.kernel.services.ToolRegistry``."""

    def __init__(self, ctx: Optional[Context] = None, config: Optional[Config] = None):
        self.ctx = ctx if ctx is not None else Context()
        self.config = config if config is not None else Config()
        self._tools: dict[str, Tool] = {}

    # -- registration -------------------------------------------------------
    def register(self, tool: Any, replace: bool = False,
                 ctx: Optional[Context] = None) -> Callable[[], None]:
        """Register a :class:`Tool` (or a ``@tool`` function, or a plain
        function). Returns an idempotent unregister function; when ``ctx`` is
        given it is also recorded as an effect of that context. With
        ``replace=True`` an existing tool is shadowed and restored on
        unregister."""
        if not isinstance(tool, Tool):
            if callable(tool):
                tool = getattr(tool, "tool", None) or tool_from_function(tool)
            else:
                raise TypeError(f"cannot register {tool!r} as a tool")
        assert isinstance(tool, Tool)
        if not tool.name or not isinstance(tool.name, str):
            raise ValueError("a tool needs a name")
        previous = self._tools.get(tool.name)
        if previous is not None and not replace:
            raise DuplicateTool(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        done = False

        def unregister() -> None:
            nonlocal done
            if done:
                return
            done = True
            if self._tools.get(tool.name) is tool:
                if previous is not None:
                    self._tools[tool.name] = previous
                else:
                    del self._tools[tool.name]
        if ctx is not None:
            return ctx.effect(unregister)  # type: ignore[return-value]
        return unregister

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self, allowed: Optional[Iterable[str]] = None) -> list[ToolSpec]:
        if isinstance(allowed, str):
            allowed = [allowed]
        allowed = list(allowed) if allowed is not None else None
        return [self._tools[n].spec for n in sorted(self._tools) if matches(n, allowed)]

    # -- settings -----------------------------------------------------------
    def _setting(self, key: str, default: Any) -> Any:
        settings = self.ctx.get("settings")
        if settings is not None:
            try:
                v = settings.get(f"tools.{key}", None)
            except Exception:
                v = None
            if v is not None:
                return v
        return default

    def _timeout_for(self, tool: Tool) -> Optional[float]:
        t = tool.timeout if tool.timeout is not None else self._setting(
            "default_timeout", self.config.default_timeout)
        try:
            t = float(t)
        except (TypeError, ValueError):
            return None
        return t if t > 0 else None

    # -- convenience ----------------------------------------------------------
    async def call(self, name: str, args: Optional[dict] = None, agent: Any = None,
                   session_id: str = "", workspace: Optional[str] = None) -> ToolResult:
        """Run one call through the full pipeline (for programs and tests)."""
        inv = ToolInvocation(ToolCall(new_id("call"), name, dict(args or {})), None, agent,
                             session_id, workspace)
        return await self.execute(inv)

    # -- the pipeline ---------------------------------------------------------
    async def execute(self, inv: ToolInvocation) -> ToolResult:
        start = time.monotonic()
        try:
            result = await self._pipeline(inv)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # defensive: the pipeline must never raise
            log.exception("tool pipeline failed")
            result = _error(f"ToolError: {type(e).__name__}: {e}", stage="pipeline")
        limit = self._setting("max_result_chars", self.config.max_result_chars)
        try:
            result = _cap(result, int(limit))
        except (TypeError, ValueError):
            pass
        elapsed = time.monotonic() - start
        inv.meta["elapsed"] = elapsed
        self.ctx.emit("tools/called", inv, result, elapsed)
        return result

    def _resolve(self, inv: ToolInvocation) -> None:
        # a caller may pass its own Tool; a renamed call is looked up again
        if inv.tool is None or inv.tool.name != inv.call.name:
            inv.tool = self._tools.get(inv.call.name)
        if not inv.workspace:
            ws = getattr(inv.agent, "workspace", None) if inv.agent is not None else None
            if not ws:
                ws = getattr(self.ctx.root(), "workspace", None)
            inv.workspace = ws or os.getcwd()
        if not inv.session_id and inv.agent is not None:
            session = getattr(inv.agent, "session", None)
            inv.session_id = getattr(session, "id", "") or ""

    def _agent_allowed(self, inv: ToolInvocation) -> Optional[list[str]]:
        if not self.config.enforce_agent_allowlist or inv.agent is None:
            return None
        spec = getattr(inv.agent, "spec", None)
        allowed = getattr(spec, "tools", None)
        if allowed is None:
            return None
        return [allowed] if isinstance(allowed, str) else list(allowed)

    async def _pipeline(self, inv: ToolInvocation) -> ToolResult:
        # arguments may arrive as a JSON string from lenient providers
        args = inv.call.arguments
        if args is None:
            inv.call.arguments = {}
        elif isinstance(args, str):
            try:
                inv.call.arguments = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as e:
                return _error(f"invalid arguments for tool {inv.call.name!r}: not valid JSON ({e.msg}). "
                              "Send the arguments as a JSON object.", stage="validation")
        self._resolve(inv)

        # 1. pre-execute: rewrite, deny or short-circuit
        try:
            out = await self.ctx.waterfall("tools/pre-execute", inv)
        except ToolDenied as e:
            return _error(f"denied: {e}", stage="pre-execute", denied=True)
        except Exception as e:
            return _error(f"ToolError: pre-execute hook failed: {type(e).__name__}: {e}",
                          stage="pre-execute")
        if isinstance(out, ToolResult):
            return out
        if isinstance(out, ToolInvocation):
            inv = out
        self._resolve(inv)
        tool = inv.tool

        # 2. checks: unknown, allow-list, arguments
        allowed = self._agent_allowed(inv)
        if tool is None:
            return self._unknown(inv.call.name, allowed)
        if allowed is not None and not matches(tool.name, allowed):
            return self._unknown(inv.call.name, allowed, not_allowed=True)
        if not isinstance(inv.call.arguments, dict):
            return _error(f"invalid arguments for tool {tool.name!r}: expected a JSON object, got "
                          f"{_type_name(inv.call.arguments)}", stage="validation")
        inv.call.arguments = _normalize_args(inv.call.arguments, tool.parameters)
        errors = validate_args(inv.call.arguments, tool.parameters)
        if errors:
            return self._invalid(tool, errors)

        # 3. approval
        approval = self.ctx.get("approval")
        if approval is not None:
            agent_id = getattr(inv.agent, "id", "") if inv.agent is not None else ""
            req = ApprovalRequest(tool.name, dict(inv.call.arguments), tool.permission,  # type: ignore[arg-type]
                                  inv.session_id or "", agent_id or "",
                                  str(tool.meta.get("reason", "")))
            try:
                decision = await approval.check(req)
            except ToolDenied as e:
                return _error(f"denied: {e}", stage="approval", denied=True)
            except Exception as e:
                return _error(f"denied: approval failed ({type(e).__name__}: {e})", stage="approval",
                              denied=True)
            verdict = getattr(decision, "verdict", "deny")
            if verdict != "allow":
                reason = getattr(decision, "reason", "") or (
                    "approval required" if verdict == "ask" else "not allowed")
                return _error(f"denied: {reason}", stage="approval", denied=True,
                              by=getattr(decision, "by", ""))
            inv.meta["approval"] = {"verdict": verdict, "by": getattr(decision, "by", ""),
                                    "reason": getattr(decision, "reason", "")}

        # 4. execute (under a timeout)
        timeout = self._timeout_for(tool)
        result = await self._run_with_timeout(inv, timeout)

        # 5. post-execute
        try:
            out2 = await self.ctx.waterfall("tools/post-execute", (inv, result),
                                            final=lambda pair: pair[1])
        except ToolDenied as e:
            return _error(f"denied: {e}", stage="post-execute", denied=True)
        except Exception as e:
            log.exception("tools/post-execute listener failed")
            meta = dict(result.meta)
            meta["post_execute_error"] = f"{type(e).__name__}: {e}"
            return ToolResult(result.content, result.is_error, result.data, meta)
        if isinstance(out2, tuple) and len(out2) == 2:
            out2 = out2[1]
        return to_result(out2) if out2 is not None else result

    async def _run_with_timeout(self, inv: ToolInvocation, timeout: Optional[float]) -> ToolResult:
        tool = inv.tool
        assert tool is not None

        async def run_handler(i: ToolInvocation) -> ToolResult:
            t = i.tool or tool
            h = t.handler
            if _is_async_callable(h):
                r = await h(i.call.arguments, i)
            elif t.meta.get("inline"):
                r = h(i.call.arguments, i)
            else:
                r = await asyncio.to_thread(h, i.call.arguments, i)
            if inspect.isawaitable(r):
                r = await r
            return to_result(r)

        async def stage() -> ToolResult:
            r = await self.ctx.waterfall("tools/execute", inv, final=run_handler)
            if isinstance(r, ToolInvocation):  # a listener returned the value unchanged
                r = await run_handler(r)
            return to_result(r)

        task = asyncio.ensure_future(stage())
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        except asyncio.CancelledError:
            task.cancel()
            raise
        if not done:
            task.cancel()
            task.add_done_callback(_swallow)
            return _error(f"timed out after {_fmt_seconds(timeout or 0)}s", stage="execute",
                          timed_out=True)
        try:
            return task.result()
        except ToolDenied as e:
            return _error(f"denied: {e}", stage="execute", denied=True)
        except asyncio.CancelledError:
            return _error("ToolError: CancelledError: the tool call was cancelled", stage="execute")
        except Exception as e:
            return _error(f"ToolError: {type(e).__name__}: {e}", stage="execute",
                          error_type=type(e).__name__)

    def _unknown(self, name: str, allowed: Optional[list[str]], not_allowed: bool = False) -> ToolResult:
        pool = [n for n in sorted(self._tools) if matches(n, allowed)]
        close = difflib.get_close_matches(name, pool, n=5, cutoff=0.5)
        if not_allowed:
            msg = f"tool {name!r} is not available to this agent."
        else:
            msg = f"unknown tool {name!r}."
        if close:
            msg += " Did you mean: " + ", ".join(close) + "?"
        elif pool:
            shown = pool[:30]
            msg += " Available tools: " + ", ".join(shown) + (" ..." if len(pool) > len(shown) else "")
        else:
            msg += " No tools are available."
        return _error(msg, stage="unknown", suggestions=close)

    def _invalid(self, tool: Tool, errors: list[str]) -> ToolResult:
        schema = json.dumps(tool.parameters, ensure_ascii=False, default=str)
        if len(schema) > 2000:
            schema = schema[:2000] + " ..."
        lines = "\n".join(f"- {e}" for e in errors)
        return _error(f"invalid arguments for tool {tool.name!r}:\n{lines}\n"
                      f"Expected parameters (JSON Schema): {schema}\nFix the arguments and call again.",
                      stage="validation", errors=errors)


def _swallow(t: "asyncio.Future") -> None:
    if not t.cancelled():
        t.exception()


class Plugin(_KernelPlugin):
    name = "tools"
    provides = ("tools",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.registry = ToolRegistry(self.ctx, cfg)
        self.ctx.provide("tools", self.registry)
