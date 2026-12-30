"""Flows: the graphs people draw in Polis Studio, their validation and templating.

A flow is a set of nodes (steps) and edges (connections); see
``polis.studio.types`` and the node configs in docs/STUDIO_API.md. This
module holds everything about a flow that does not need a running harness:

* :class:`Flows` implements ``FlowService``: create, read, update (with a
  version bump), delete, templates and instantiation, persisted in a
  :class:`~polis.studio.state.DocStore` (collection ``flows``).
* :func:`validate_flow` checks a flow the way a careful colleague would and
  explains every problem in plain words, pointing at the node and field so
  the builder can highlight it. It also returns the execution ``order``.
* :func:`render` fills ``{{...}}`` templates from the values of earlier
  steps; :func:`template_refs` lists what a config refers to.
* :func:`check_inputs` checks and converts a run's inputs against the flow's
  Input steps.

Templates
---------
``{{input.<field>}}`` (a run input), ``{{<node_id>.output}}`` (a step's
result), ``{{<node_id>.output.<path>}}`` (a key or list index inside it; a
result that is JSON text is parsed first) and ``{{item}}`` / ``{{item.<path>}}``
(the current item inside a Swarm). ``input`` and ``item`` are reserved, so no
node may have those ids. When a whole string is one template the value
passes through unchanged (a list stays a list); inside a longer string it is
written as text (JSON for lists and dicts). A step that was skipped renders
as empty text (``None`` when it is the whole string).
"""

from __future__ import annotations

import copy
import json
import re
import time
import uuid
from collections import deque
from typing import Any, Iterable, Optional

from .state import DocStore
from .types import NODE_TYPES, Edge, Flow, Issue, Node, Template, Validation

__all__ = ["Flows", "InvalidFlow", "InvalidInputs", "TemplateError", "render", "template_refs",
           "validate_flow", "check_inputs", "upstream", "as_flow", "FIELD_TYPES", "MEMORY_SCOPES",
           "RESERVED_IDS"]

COLLECTION = "flows"
RESERVED_IDS = ("input", "item")
FIELD_TYPES = ("text", "number", "json", "file")
MEMORY_SCOPES = ("agent", "task", "run", "team", "org")
REDUCERS = ("list", "concat", "agent")

# {{ root.path.to.value }}: root is "input", "item" or a node id
_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z_][\w-]*)((?:\.[\w-]+)*)\s*\}\}")
_ANY_BRACES = re.compile(r"\{\{(.*?)\}\}", re.S)


class InvalidFlow(ValueError):
    """A flow that cannot run. ``validation`` holds every issue."""

    def __init__(self, validation: Validation):
        self.validation = validation
        errors = [i for i in validation.issues if i.get("severity", "error") == "error"]
        first = errors[0]["message"] if errors else "the flow is not valid"
        more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
        super().__init__(f"This flow can't run yet: {first}{more}")

    @property
    def issues(self) -> list[dict]:
        return list(self.validation.issues)


class InvalidInputs(ValueError):
    """Run inputs that do not fit the flow's Input steps. ``issues`` lists them."""

    def __init__(self, issues: list[dict]):
        self.issues = issues
        first = issues[0]["message"] if issues else "invalid inputs"
        more = f" (and {len(issues) - 1} more)" if len(issues) > 1 else ""
        super().__init__(f"{first}{more}")


class TemplateError(ValueError):
    """A template refers to something that is not there."""


# -- helpers -------------------------------------------------------------------

def as_flow(flow: Any) -> Flow:
    """A :class:`Flow` from a Flow or a dict (missing id/name are tolerated)."""
    if isinstance(flow, Flow):
        return flow
    if isinstance(flow, dict):
        d = dict(flow)
        d.setdefault("id", "")
        d.setdefault("name", "")
        return Flow.from_dict(d)
    raise TypeError(f"expected a Flow or a dict, got {type(flow).__name__}")


def _nodes(flow: Flow) -> list[Node]:
    return [n if isinstance(n, Node) else Node.from_dict(n) for n in flow.nodes or []]


def _edges(flow: Flow) -> list[Edge]:
    return [e if isinstance(e, Edge) else Edge.from_dict(e) for e in flow.edges or []]


def _name(node: Node) -> str:
    return f"'{node.label or node.id}'"


def maybe_json(value: Any) -> Any:
    """Parse a string that holds a JSON object or array; anything else as is."""
    if isinstance(value, str):
        t = value.strip()
        if t[:1] in ("{", "[") and t[-1:] in ("}", "]"):
            try:
                return json.loads(t)
            except ValueError:
                return value
    return value


def as_text(value: Any) -> str:
    """How a value is written inside a longer string or a prompt."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


# -- templates -----------------------------------------------------------------

def _lookup(ctx: dict, root: str, path: list[str], raw: str) -> Any:
    if root not in ctx:
        if root == "item":
            raise TemplateError(f"{raw}: there is no current item (item only works inside a Swarm)")
        raise TemplateError(f"{raw}: there is no step called {root!r} (or it has not run yet)")
    value = ctx[root]
    if root == "input" and path and isinstance(value, dict) and path[0] not in value:
        return None  # an optional input left empty (validation warns about unknown fields)
    if root not in RESERVED_IDS:
        # a node: {"output": value}; a skipped node has output None
        if not path or path[0] != "output":
            raise TemplateError(f"{raw}: write {{{{{root}.output}}}} to use that step's result")
        value = value.get("output") if isinstance(value, dict) else None
        path = path[1:]
        if value is None:
            return None
    walked = root if root in RESERVED_IDS else f"{root}.output"
    for part in path:
        value = maybe_json(value)
        if isinstance(value, dict):
            if part not in value:
                keys = ", ".join(sorted(map(str, value))[:8])
                raise TemplateError(f"{raw}: {walked} has no {part!r}" + (f" (it has {keys})" if keys else ""))
            value = value[part]
        elif isinstance(value, (list, tuple)) and re.fullmatch(r"-?\d+", part):
            i = int(part)
            if not -len(value) <= i < len(value):
                raise TemplateError(f"{raw}: {walked} has {len(value)} items, there is no item {i}")
            value = value[i]
        else:
            raise TemplateError(f"{raw}: {walked} is {type(value).__name__}, it has no {part!r}")
        walked += f".{part}"
    return value


def render(template: Any, ctx: dict) -> Any:
    """Fill the templates in ``template`` from ``ctx``.

    ``ctx`` maps ``"input"`` to the run inputs, ``"item"`` to the current
    swarm item and each finished node id to ``{"output": value}``. Strings are
    rendered, dicts and lists recursively, anything else is returned as is.
    Raises :class:`TemplateError` for a reference that is not there."""
    if isinstance(template, dict):
        return {k: render(v, ctx) for k, v in template.items()}
    if isinstance(template, list):
        return [render(v, ctx) for v in template]
    if not isinstance(template, str) or "{{" not in template:
        return template
    whole = _TEMPLATE.fullmatch(template.strip())
    if whole:
        return _lookup(ctx, whole.group(1), [p for p in whole.group(2).split(".") if p], whole.group(0))

    def sub(m: "re.Match[str]") -> str:
        return as_text(_lookup(ctx, m.group(1), [p for p in m.group(2).split(".") if p], m.group(0)))
    return _TEMPLATE.sub(sub, template)


def template_refs(obj: Any) -> list[tuple[str, list[str], str]]:
    """Every template reference in ``obj`` (strings, dicts, lists), as
    ``(root, path, raw)``, e.g. ``("agent_1", ["output", "total"], "{{agent_1.output.total}}")``."""
    out: list[tuple[str, list[str], str]] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(template_refs(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(template_refs(v))
    elif isinstance(obj, str) and "{{" in obj:
        for m in _TEMPLATE.finditer(obj):
            out.append((m.group(1), [p for p in m.group(2).split(".") if p], m.group(0)))
    return out


def _bad_braces(obj: Any) -> list[str]:
    """``{{...}}`` texts that are not valid templates."""
    out: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_bad_braces(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_bad_braces(v))
    elif isinstance(obj, str) and "{{" in obj:
        for m in _ANY_BRACES.finditer(obj):
            if not _TEMPLATE.fullmatch(m.group(0)):
                out.append(m.group(0))
    return out


# -- graph helpers ------------------------------------------------------------------

def upstream(node_id: str, edges: Iterable[Edge]) -> set[str]:
    """Every node that runs before ``node_id`` (its ancestors)."""
    parents: dict[str, set[str]] = {}
    for e in edges:
        parents.setdefault(e.target, set()).add(e.source)
    seen: set[str] = set()
    todo = list(parents.get(node_id, ()))
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(parents.get(n, ()))
    seen.discard(node_id)
    return seen


def _topo(ids: list[str], edges: list[Edge]) -> tuple[list[str], set[str]]:
    """Kahn's algorithm, stable in node-list order. Returns (order, nodes on
    or behind a cycle)."""
    indeg = {i: 0 for i in ids}
    children: dict[str, list[str]] = {i: [] for i in ids}
    for e in edges:
        if e.source in indeg and e.target in indeg:
            indeg[e.target] += 1
            children[e.source].append(e.target)
    pos = {i: k for k, i in enumerate(ids)}
    ready = sorted((i for i in ids if indeg[i] == 0), key=pos.__getitem__)
    order: list[str] = []
    while ready:
        n = ready.pop(0)
        order.append(n)
        changed = False
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
                changed = True
        if changed:
            ready.sort(key=pos.__getitem__)
    return order, set(ids) - set(order)


def _find_cycle(ids: list[str], edges: list[Edge]) -> list[str]:
    """One cycle as a list of node ids (first repeated at the end), or []."""
    children: dict[str, list[str]] = {i: [] for i in ids}
    for e in edges:
        if e.source in children and e.target in children:
            children[e.source].append(e.target)
    color = {i: 0 for i in ids}  # 0 new, 1 on stack, 2 done
    # iterative DFS: a recursive one overflows the Python stack on long paths
    for start in ids:
        if color[start]:
            continue
        color[start] = 1
        path = [start]
        todo = {start: iter(children[start])}
        while path:
            n = path[-1]
            for c in todo[n]:
                if color[c] == 1:
                    return path[path.index(c):] + [c]
                if color[c] == 0:
                    color[c] = 1
                    path.append(c)
                    todo[c] = iter(children[c])
                    break
            else:
                color[n] = 2
                path.pop()
    return []


# -- validation -----------------------------------------------------------------------

def _is_pos_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_route(expr: str) -> Optional[str]:
    """Why a router condition is not valid, or None."""
    from polis.lex.expr import ExprError, parse
    try:
        parsed = parse(expr)
    except ExprError as e:
        return f"isn't a valid condition ({e})"
    unknown = sorted(set(parsed.names) - {"input"})
    if unknown:
        return (f"uses {', '.join(repr(u) for u in unknown)}; a condition can only look at `input` "
                "(the value coming into the router)")
    return None


def validate_flow(flow: Any) -> Validation:
    """Check a flow and explain every problem.

    Errors stop a run; warnings do not. ``order`` is the execution order
    (a topological order, stable in node-list order) when the flow is valid."""
    flow = as_flow(flow)
    issues: list[Issue] = []

    def err(msg: str, node: Optional[str] = None, fld: Optional[str] = None) -> None:
        issues.append(Issue(msg, node, fld, "error"))

    def warn(msg: str, node: Optional[str] = None, fld: Optional[str] = None) -> None:
        issues.append(Issue(msg, node, fld, "warning"))

    try:
        nodes = _nodes(flow)
        edges = _edges(flow)
    except TypeError as e:
        return Validation(False, [Issue(f"The flow is malformed: {e}").to_dict()], [])

    if not nodes:
        err("The flow is empty. Add an Input step, at least one Agent, and an Output step.")
        return Validation(False, [i.to_dict() for i in issues], [])

    by_id: dict[str, Node] = {}
    for n in nodes:
        if not n.id:
            err("A step has no id.")
            continue
        if n.id in by_id:
            err(f"Two steps share the id {n.id!r}; every step needs its own id.", n.id)
            continue
        if n.id in RESERVED_IDS:
            err(f"The id {n.id!r} is reserved for templates ({{{{{n.id}...}}}}); give this step another id.",
                n.id, "id")
        by_id[n.id] = n
        if n.type not in NODE_TYPES:
            err(f"{_name(n)} has an unknown step type {n.type!r}. Use one of: {', '.join(NODE_TYPES)}.",
                n.id, "type")
        if not isinstance(n.config, dict):
            err(f"{_name(n)} has settings that aren't an object.", n.id, "config")
            n.config = {}

    ids = list(by_id)
    good_edges: list[Edge] = []
    for e in edges:
        missing = [x for x in (e.source, e.target) if x not in by_id]
        if missing:
            err(f"A connection points to a step that doesn't exist ({', '.join(repr(m) for m in missing)}). "
                "Delete the connection or add the step.", e.source if e.source in by_id else None)
            continue
        if by_id[e.target].type == "input":
            err(f"{_name(by_id[e.target])} is an Input step; nothing can connect into it.", e.target)
        good_edges.append(e)

    # cycles and order
    order, cyclic = _topo(ids, good_edges)
    if cyclic:
        cycle = _find_cycle(ids, good_edges)
        names = " → ".join(by_id[i].label or i for i in cycle) if cycle else ", ".join(sorted(cyclic))
        err(f"These steps form a loop: {names}. A flow has to run in one direction; remove one of "
            "those connections.", cycle[0] if cycle else None)

    settings = flow.settings or {}
    default_model = settings.get("default_model") or ""
    if "budget_usd" in settings and settings["budget_usd"] is not None:
        if not _is_number(settings["budget_usd"]) or settings["budget_usd"] < 0:
            err("The budget must be a number of US dollars, 0 or more.", None, "settings.budget_usd")
    if settings.get("max_agents") is not None and not _is_pos_int(settings.get("max_agents")):
        err("The agent limit must be a whole number above 0.", None, "settings.max_agents")

    inputs = [n for n in by_id.values() if n.type == "input"]
    outputs = [n for n in by_id.values() if n.type == "output"]
    if not inputs:
        err("Add an Input step: it says what the flow starts with.")
    if not outputs:
        warn("There is no Output step, so the run won't hand back a result. Add one at the end.")

    input_fields: set[str] = set()
    for n in inputs:
        fields = n.config.get("fields", [])
        if not isinstance(fields, list):
            err(f"{_name(n)}: fields must be a list.", n.id, "fields")
            continue
        seen: set[str] = set()
        for k, f in enumerate(fields):
            if not isinstance(f, dict) or not f.get("name"):
                err(f"{_name(n)}: field {k + 1} needs a name.", n.id, f"fields.{k}.name")
                continue
            if f["name"] in seen:
                err(f"{_name(n)}: two fields are called {f['name']!r}.", n.id, f"fields.{k}.name")
            seen.add(f["name"])
            input_fields.add(f["name"])
            if f.get("type", "text") not in FIELD_TYPES:
                err(f"{_name(n)}: field {f['name']!r} has an unknown type {f.get('type')!r}; use "
                    f"{', '.join(FIELD_TYPES)}.", n.id, f"fields.{k}.type")
    open_inputs = any(not n.config.get("fields") for n in inputs)  # an Input without fields takes anything

    out_edges: dict[str, list[Edge]] = {}
    for e in good_edges:
        out_edges.setdefault(e.source, []).append(e)

    for n in by_id.values():
        cfg = n.config
        ups = upstream(n.id, good_edges)
        t = n.type

        # templates in every config field (router conditions are Lex, not templates)
        scan = {k: v for k, v in cfg.items() if not (t == "router" and k == "routes")}
        for raw in _bad_braces(scan):
            err(f"{_name(n)}: {raw} isn't a template this builder understands. Use {{{{input.name}}}} or "
                "{{step_id.output}}.", n.id)
        for key, value in scan.items():
            for root, path, raw in template_refs(value):
                if root == "input":
                    if not inputs:
                        continue  # already reported: no Input step
                    if path and path[0] not in input_fields and not open_inputs:
                        warn(f"{_name(n)} uses {raw}, but no Input step has a field {path[0]!r}.", n.id, key)
                elif root == "item":
                    if t != "swarm":
                        err(f"{_name(n)} uses {raw}, but {{{{item}}}} only works inside a Swarm.", n.id, key)
                    elif key == "over":
                        err(f"{_name(n)}: 'over' can't use {{{{item}}}}; point it at a list from an earlier "
                            "step, like {{input.items}}.", n.id, key)
                elif root not in by_id:
                    err(f"{_name(n)} uses {raw}, but there is no step with the id {root!r}.", n.id, key)
                elif root == n.id:
                    err(f"{_name(n)} uses its own result {raw}; it can only use earlier steps.", n.id, key)
                elif root not in ups:
                    err(f"{_name(n)} uses {raw}, but {_name(by_id[root])} doesn't run before it. Connect "
                        f"{_name(by_id[root])} to this step (directly or through other steps) first.", n.id, key)
                elif not path or path[0] != "output":
                    err(f"{_name(n)}: write {{{{{root}.output}}}} to use the result of {_name(by_id[root])}.",
                        n.id, key)

        if t in ("agent", "swarm"):
            if not (cfg.get("model") or default_model):
                err(f"Choose a model for {_name(n)}: connect a provider under Connections, then pick one "
                    "of its models here.", n.id, "model")
            if not str(cfg.get("instructions") or "").strip():
                err(f"Tell {_name(n)} what to do: its instructions are empty.", n.id, "instructions")
            if cfg.get("max_steps") is not None and not _is_pos_int(cfg.get("max_steps")):
                err(f"{_name(n)}: max steps must be a whole number above 0.", n.id, "max_steps")
            tools = cfg.get("tools", [])
            if tools is not None and (not isinstance(tools, list) or not all(isinstance(x, str) for x in tools)):
                err(f"{_name(n)}: tools must be a list of tool names.", n.id, "tools")
            mem = cfg.get("memory")
            if mem is not None:
                if not isinstance(mem, dict):
                    err(f"{_name(n)}: memory settings must be an object.", n.id, "memory")
                else:
                    reads = mem.get("read", [])
                    if not isinstance(reads, list) or any(r not in MEMORY_SCOPES for r in reads):
                        err(f"{_name(n)}: memory can be read from {', '.join(MEMORY_SCOPES)}.", n.id, "memory.read")
                    if mem.get("write") not in (None, "", *MEMORY_SCOPES):
                        err(f"{_name(n)}: memory can be written to {', '.join(MEMORY_SCOPES)}.", n.id,
                            "memory.write")
        if t == "swarm":
            over = cfg.get("over")
            if not over or not isinstance(over, str):
                err(f"Tell {_name(n)} what to work through: set 'over' to a list from an earlier step, "
                    "like {{input.items}}.", n.id, "over")
            else:
                refs = [r for r in template_refs(over) if r[0] != "item"]
                if not refs:
                    err(f"{_name(n)}: 'over' should point at a list from an earlier step, like "
                        "{{input.items}}; now it is fixed text.", n.id, "over")
            if cfg.get("reduce", "list") not in REDUCERS:
                err(f"{_name(n)}: reduce must be one of {', '.join(REDUCERS)}.", n.id, "reduce")
            for k in ("concurrency", "max_agents"):
                if cfg.get(k) is not None and not _is_pos_int(cfg.get(k)):
                    err(f"{_name(n)}: {k.replace('_', ' ')} must be a whole number above 0.", n.id, k)
        elif t == "router":
            routes = cfg.get("routes")
            handles: list[str] = []
            if not isinstance(routes, list) or not routes:
                err(f"{_name(n)} has no routes. Add a route with a condition, e.g. "
                    "contains(lower(input), \"refund\").", n.id, "routes")
                routes = []
            for k, r in enumerate(routes):
                if not isinstance(r, dict) or not r.get("handle"):
                    err(f"{_name(n)}: route {k + 1} needs a name.", n.id, f"routes.{k}.handle")
                    continue
                h = str(r["handle"])
                if h in handles:
                    err(f"{_name(n)}: two routes are called {h!r}.", n.id, f"routes.{k}.handle")
                handles.append(h)
                when = r.get("when")
                if not isinstance(when, str) or not when.strip():
                    err(f"{_name(n)}: route {h!r} needs a condition.", n.id, f"routes.{k}.when")
                    continue
                why = _check_route(when)
                if why:
                    err(f"{_name(n)}: the condition of route {h!r} {why}.", n.id, f"routes.{k}.when")
            default = str(cfg.get("default") or "else")
            known = set(handles) | {default}
            used = set()
            for e in out_edges.get(n.id, []):
                h = e.source_handle
                if h in (None, "", "out"):
                    err(f"The connection from {_name(n)} to {_name(by_id[e.target])} isn't on a branch; "
                        f"connect it from one of: {', '.join(handles + [default])}.", n.id, "routes")
                elif h not in known:
                    err(f"The connection from {_name(n)} to {_name(by_id[e.target])} uses the branch {h!r}, "
                        f"which the router doesn't have (it has {', '.join(handles + [default])}).", n.id, "routes")
                else:
                    used.add(h)
            for h in handles:
                if h not in used:
                    warn(f"{_name(n)}: route {h!r} isn't connected to anything, so matching work stops there.",
                         n.id, "routes")
        elif t == "tool":
            if not str(cfg.get("tool") or "").strip():
                err(f"Choose which tool {_name(n)} calls.", n.id, "tool")
            if cfg.get("args") is not None and not isinstance(cfg.get("args"), dict):
                err(f"{_name(n)}: tool arguments must be an object.", n.id, "args")
        elif t == "memory":
            op = cfg.get("op", "recall")
            if op not in ("recall", "remember"):
                err(f"{_name(n)}: choose recall or remember.", n.id, "op")
            if cfg.get("scope", "run") not in MEMORY_SCOPES:
                err(f"{_name(n)}: the memory scope must be one of {', '.join(MEMORY_SCOPES)}.", n.id, "scope")
        elif t == "rule":
            if not str(cfg.get("definition") or "").strip():
                err(f"Choose the business rule {_name(n)} checks (a Lex definition such as "
                    "gst/amount_match).", n.id, "definition")
        elif t == "approval":
            ts = cfg.get("timeout_s")
            if ts is not None and (not _is_number(ts) or ts <= 0):
                err(f"{_name(n)}: the timeout must be a number of seconds above 0.", n.id, "timeout_s")

    # unreachable from any Input step
    if inputs and not cyclic:
        children: dict[str, list[str]] = {}
        for e in good_edges:
            children.setdefault(e.source, []).append(e.target)
        seen = set()
        todo = deque(n.id for n in inputs)
        while todo:
            x = todo.popleft()
            if x in seen:
                continue
            seen.add(x)
            todo.extend(children.get(x, ()))
        for n in by_id.values():
            if n.id not in seen:
                warn(f"{_name(n)} isn't connected to an Input step, so it runs without any incoming data.", n.id)

    ok = not any(i.severity == "error" for i in issues)
    return Validation(ok, [i.to_dict() for i in issues], order if ok else [])


# -- run inputs ---------------------------------------------------------------------------

def check_inputs(flow: Any, inputs: Optional[dict]) -> tuple[dict, list[dict]]:
    """Check run ``inputs`` against the flow's Input fields and convert them.

    Returns ``(values, issues)``. Numbers given as text become numbers, JSON
    given as text is parsed, and missing optional fields are left out.
    Inputs no field names are passed through unchanged."""
    flow = as_flow(flow)
    if inputs is None:
        inputs = {}
    if not isinstance(inputs, dict):
        return {}, [Issue("Inputs must be an object of field names to values.").to_dict()]
    values = dict(inputs)
    issues: list[dict] = []
    for n in _nodes(flow):
        if n.type != "input":
            continue
        for f in n.config.get("fields") or []:
            if not isinstance(f, dict) or not f.get("name"):
                continue
            name, label = f["name"], f.get("label") or f["name"]
            kind = f.get("type", "text")
            present = name in values and values[name] not in (None, "")
            if not present:
                if f.get("required", True):
                    issues.append(Issue(f"{label!r} is required.", n.id, name).to_dict())
                values.pop(name, None)
                continue
            v = values[name]
            if kind == "number":
                if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                    issues.append(Issue(f"{label!r} must be a number.", n.id, name).to_dict())
                    continue
                if isinstance(v, str):
                    try:
                        num = float(v.strip().replace(",", ""))
                    except ValueError:
                        issues.append(Issue(f"{label!r} must be a number, got {v!r}.", n.id, name).to_dict())
                        continue
                    v = int(num) if num.is_integer() and "." not in v else num
                values[name] = v
            elif kind == "json":
                if isinstance(v, str):
                    try:
                        values[name] = json.loads(v)
                    except ValueError as e:
                        issues.append(Issue(f"{label!r} must be valid JSON ({e.msg} at character {e.pos}).",
                                            n.id, name).to_dict())
            elif kind == "text":
                if not isinstance(v, str):
                    values[name] = as_text(v)
    return values, issues


# -- the service -------------------------------------------------------------------------------

_EDITABLE = ("name", "description", "nodes", "edges", "settings", "template")


def _now() -> float:
    return time.time()


def _normalise(data: dict) -> dict:
    """Shape-check the editable fields of a flow dict; raises ValueError."""
    out: dict[str, Any] = {}
    for k in _EDITABLE:
        if k in data:
            out[k] = copy.deepcopy(data[k])
    if "name" in out:
        if not isinstance(out["name"], str):
            raise ValueError("name must be text")
        out["name"] = out["name"].strip()
    for k, cls in (("nodes", Node), ("edges", Edge)):
        if k not in out:
            continue
        if not isinstance(out[k], list):
            raise ValueError(f"{k} must be a list")
        items = []
        for i, item in enumerate(out[k]):
            if not isinstance(item, dict):
                raise ValueError(f"{k}[{i}] must be an object")
            if k == "nodes" and not (item.get("id") and item.get("type")):
                raise ValueError(f"nodes[{i}] needs an id and a type")
            if k == "edges" and not (item.get("source") and item.get("target")):
                raise ValueError(f"edges[{i}] needs a source and a target")
            if k == "edges" and not item.get("id"):
                item = dict(item, id=f"e_{item['source']}_{item.get('source_handle') or 'out'}_{item['target']}")
            items.append(cls.from_dict(item).to_dict())
        out[k] = items
    if "settings" in out and not isinstance(out["settings"], dict):
        raise ValueError("settings must be an object")
    return out


class Flows:
    """``FlowService`` over a :class:`DocStore` (collection ``flows``)."""

    def __init__(self, store: DocStore):
        self.store = store

    def list(self) -> list[Flow]:
        """Every flow, most recently changed first."""
        flows = [Flow.from_dict(d) for d in self.store.list(COLLECTION)]
        return sorted(flows, key=lambda f: f.updated_at, reverse=True)

    def get(self, flow_id: str) -> Flow:
        """The flow; ``KeyError`` when there is none."""
        try:
            return Flow.from_dict(self.store.get(COLLECTION, flow_id))
        except ValueError:  # an id with characters the store refuses
            raise KeyError(f"flow {flow_id!r} not found") from None
        except KeyError:
            raise KeyError(f"flow {flow_id!r} not found") from None

    def create(self, data: dict) -> Flow:
        """A new flow from ``data`` (a Flow dict; id, version and timestamps
        are assigned here). ``ValueError`` on malformed data."""
        if not isinstance(data, dict):
            raise ValueError("a flow must be an object")
        fields = _normalise(data)
        now = _now()
        flow = Flow(id=f"flow_{uuid.uuid4().hex[:8]}", name=fields.get("name") or "Untitled flow",
                    description=fields.get("description", ""), version=1,
                    nodes=fields.get("nodes", []), edges=fields.get("edges", []),
                    settings=fields.get("settings", {}), created_at=now, updated_at=now,
                    template=fields.get("template"))
        self.store.put(COLLECTION, flow.id, flow.to_dict())
        return flow

    def update(self, flow_id: str, data: dict) -> Flow:
        """Change the given fields, bump the version, touch ``updated_at``."""
        flow = self.get(flow_id)
        if not isinstance(data, dict):
            raise ValueError("a flow must be an object")
        fields = _normalise(data)
        for k, v in fields.items():
            setattr(flow, k, v)
        if not flow.name:
            flow.name = "Untitled flow"
        flow.version += 1
        flow.updated_at = max(_now(), flow.updated_at)
        self.store.put(COLLECTION, flow.id, flow.to_dict())
        return flow

    def delete(self, flow_id: str) -> None:
        self.get(flow_id)  # KeyError when missing
        self.store.delete(COLLECTION, flow_id)

    def validate(self, flow: Any) -> Validation:
        return validate_flow(flow)

    def templates(self) -> list[Template]:
        from .templates import templates
        return templates()

    def instantiate(self, template_id: str, name: Optional[str] = None) -> Flow:
        """A new flow copied from a starter template; ``KeyError`` for an unknown one."""
        from .templates import get_template
        t = get_template(template_id)
        data = copy.deepcopy(t.flow)
        data["name"] = name or data.get("name") or t.name
        data["template"] = t.id
        return self.create(data)
