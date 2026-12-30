"""Telemetry: JSONL traces of a harness run and a usage summary.

The plugin provides the ``telemetry`` service. It listens to the harness
events that matter for understanding a run of many agents and writes one
compact JSON line per event to a trace file::

    <workspace>/.polis/traces/<run-id>.jsonl      (default; Config.path overrides)

Each line is ``{"ts": float, "kind": str, "data": {...}}``. Traced kinds:

* ``session/event``     every session log append (``SessionEvent``)
* ``board/event``       board claims, commits, rejections (``dict``)
* ``agent/status``      an agent's status change
* ``tools/called``      ``(inv, result, elapsed)`` after each tool call
* ``cost/recorded``     a priced model call
* ``approval/decision`` an approval decision for a tool call

Data is compacted before it is written: long strings are cut to
``max_chars`` (default 2000) with a marker, values under secret-looking keys
(``api_key``, ``password``, ``authorization`` ...) are redacted and
``sk-...`` style keys inside strings are masked. Lines are buffered and
written when ``session/flush`` fires (a ``parallel`` event), when the buffer
is full, and when the plugin is disposed.

Event payload shapes from other plugins are read defensively: the plugin
accepts positional arguments, single dicts or objects, and never raises
into the emitter.

The service also keeps running aggregates for ``summary()`` (agents,
sessions, tool calls with error counts and p50/p95 latency, model usage,
board events by kind, errors) and ``print_summary()`` (a text table).
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.types import EV_ERROR, EV_META, EV_STATUS, EV_SUBAGENT, Usage

log = logging.getLogger("polis.telemetry")

TRACED = ("session/event", "board/event", "agent/status", "tools/called", "cost/recorded",
          "approval/decision")

_SECRET_KEY = re.compile(
    r"(api[_-]?key|apikey|secret|passw(or)?d|authorization|bearer|access[_-]?token|"
    r"refresh[_-]?token|session[_-]?token|^token$|^key$|credential|private[_-]?key)", re.I)
_SECRET_VALUE = re.compile(r"\b(sk-(?:ant-)?[A-Za-z0-9_\-]{12,}|Bearer\s+[A-Za-z0-9._\-]{12,})")
_LATENCY_SAMPLES = 10_000
_RECENT_ERRORS = 20


# -- compaction of payloads ------------------------------------------------------

def truncate(text: str, max_chars: int) -> str:
    """Cut ``text`` to ``max_chars`` characters, noting how much was cut."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...[truncated {len(text) - max_chars} chars]"


def _mask(text: str) -> str:
    # every match of _SECRET_VALUE contains "sk-" or "Bearer": a plain
    # substring test skips the regex for the (almost) every string that has neither
    if "sk-" not in text and "Bearer" not in text:
        return text
    return _SECRET_VALUE.sub(lambda m: m.group(0)[:3] + "***", text)


_SECRET_KEY_CACHE: dict[str, bool] = {}


def _secret_key(k: str) -> bool:
    """``_SECRET_KEY.search(k)``, memoised: payload keys come from a small set."""
    v = _SECRET_KEY_CACHE.get(k)
    if v is None:
        v = _SECRET_KEY.search(k) is not None
        if len(_SECRET_KEY_CACHE) < 4096:
            _SECRET_KEY_CACHE[k] = v
    return v


def compact(obj: Any, max_chars: int = 2000, _depth: int = 0) -> Any:
    """A JSON-safe, size-bounded, secret-free copy of ``obj``."""
    if _depth > 8:
        return "..."
    t = type(obj)
    if t is str:                       # the common case first, exact type
        return truncate(_mask(obj), max_chars)
    if obj is None or t is bool or t is int:
        return obj
    if isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, str):
        return truncate(_mask(obj), max_chars)
    if isinstance(obj, bytes):
        return f"<{len(obj)} bytes>"
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= 200:
                out["..."] = f"{len(obj) - 200} more keys"
                break
            ks = k if type(k) is str else str(k)
            out[ks] = "***" if _secret_key(ks) and v not in (None, "") else \
                compact(v, max_chars, _depth + 1)
        return out
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
        out_l = [compact(v, max_chars, _depth + 1) for v in items[:200]]
        if len(items) > 200:
            out_l.append(f"... {len(items) - 200} more")
        return out_l
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        try:
            return compact(to_dict(), max_chars, _depth + 1)
        except Exception:
            pass
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return compact({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)
                        if f.name != "raw"}, max_chars, _depth + 1)
    return truncate(_mask(repr(obj)), max_chars)


# Everything compact() could change in JSON text, as lower-case substrings: a
# secret-looking key (_SECRET_KEY's unanchored alternatives anywhere, "token"
# and "key" as a whole quoted string) and a value it masks ("sk-" and
# "bearer" are inside every _SECRET_VALUE match). Plain substring tests are
# several times faster than the case-insensitive regex.
_SECRET_LITERALS = tuple(
    a + sep + b for a, b in (("api", "key"), ("access", "token"), ("refresh", "token"), ("session", "token"),
                             ("private", "key")) for sep in ("_", "-", "")
) + ("secret", "password", "passwd", "authorization", "bearer", "credential", "sk-", '"token"', '"key"')


def _plain_text_ok(text: str, max_chars: int) -> bool:
    """True if compact() leaves JSON data whose encoding is ``text`` as it is."""
    if max_chars > 0 and len(text) > max_chars:
        return False
    if text.count(",") >= 199 or text.count("{") + text.count("[") > 8:
        return False
    low = text.lower()
    return not any(lit in low for lit in _SECRET_LITERALS)


def compact_json(obj: Any, max_chars: int = 2000, encoded: Optional[str] = None) -> str:
    """``json.dumps(compact(obj, max_chars), ensure_ascii=False, default=str)``,
    fast for the common case: plain JSON data that compact() would return
    unchanged (no secret-looking key or value, no string over ``max_chars``,
    no container over 200 items, at most 8 levels deep) is encoded once and
    checked on its text, without walking it in Python. Anything else takes
    the full compact() path, so the output is the same either way.

    ``encoded``: ``obj``'s JSON text when the caller knows ``obj`` is plain
    JSON with string keys (it came from ``json.loads``), to skip encoding."""
    if encoded is not None:
        if _plain_text_ok(encoded, max_chars):
            return encoded
    elif isinstance(obj, (dict, list)):
        try:
            text = json.dumps(obj, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            text = None
        if text is not None and _plain_text_ok(text, max_chars):
            try:
                same = json.loads(text) == obj       # only str keys, no tuples, nothing converted
            except ValueError:  # pragma: no cover - we just wrote it
                same = False
            if same:
                return text
    return json.dumps(compact(obj, max_chars), ensure_ascii=False, default=str)


def percentile(values: Iterable[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (``q`` in 0..100) or None for no values."""
    s = sorted(values)
    if not s:
        return None
    k = max(1, math.ceil(q / 100.0 * len(s)))
    return s[min(k, len(s)) - 1]


def _attr(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if obj is not None and not isinstance(obj, dict) and hasattr(obj, n):
            return getattr(obj, n)
    return default


def _usage_of(obj: Any) -> Optional[Usage]:
    if isinstance(obj, Usage):
        return obj
    if isinstance(obj, dict) and ("input_tokens" in obj or "output_tokens" in obj):
        return Usage(int(obj.get("input_tokens") or 0), int(obj.get("output_tokens") or 0),
                     int(obj.get("cached_tokens") or 0), float(obj.get("cost") or 0.0))
    return None


# -- the service ---------------------------------------------------------------

class Telemetry:
    """Trace writer and aggregates. One instance per harness."""

    def __init__(self, path: str, run_id: str, max_chars: int = 2000, buffer_size: int = 256,
                 enabled: bool = True, clock: Any = time.time):
        self.path = path
        self.run_id = run_id
        self.max_chars = max_chars
        self.buffer_size = max(1, buffer_size)
        self.enabled = enabled
        self.clock = clock
        self._buffer: list[str] = []
        self.lines_written = 0
        self.closed = False
        # aggregates
        self._agents: set[str] = set()
        self._sessions: set[str] = set()
        self._subsessions: set[str] = set()
        self._events_by_kind: collections.Counter = collections.Counter()
        self._session_types: collections.Counter = collections.Counter()
        self._tool_calls: dict[str, int] = collections.Counter()
        self._tool_errors: dict[str, int] = collections.Counter()
        self._tool_latency: dict[str, collections.deque] = {}
        self._models_cost: dict[str, dict] = {}
        self._models_resp: dict[str, dict] = {}
        self._board: collections.Counter = collections.Counter()
        self._status: collections.Counter = collections.Counter()
        self._approvals: collections.Counter = collections.Counter()
        self._errors = 0
        self._recent_errors: collections.deque = collections.deque(maxlen=_RECENT_ERRORS)

    # -- writing -----------------------------------------------------------
    def record(self, kind: str, data: Any, _encoded: Optional[str] = None) -> None:
        """Buffer one trace line (also usable by other plugins for custom kinds)."""
        if self.closed or not self.enabled:
            return
        self._events_by_kind[kind] += 1
        ts = round(float(self.clock()), 6)
        try:
            # the same text as json.dumps({"ts", "kind", "run", "data": compact(data)})
            body = compact_json(data, self.max_chars, _encoded)
            self._buffer.append(f'{{"ts": {json.dumps(ts)}, "kind": {json.dumps(kind, ensure_ascii=False)}, '
                                f'"run": {json.dumps(self.run_id, ensure_ascii=False, default=str)}, '
                                f'"data": {body}}}')
        except (TypeError, ValueError):  # pragma: no cover - compact() is JSON safe
            self._buffer.append(json.dumps({"ts": ts, "kind": kind, "data": repr(data)[:200]}))
        if len(self._buffer) >= self.buffer_size:
            self.flush()

    def flush(self) -> int:
        """Write buffered lines to the trace file; returns how many."""
        if not self._buffer:
            return 0
        lines, self._buffer = self._buffer, []
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            log.exception("telemetry: cannot write %s", self.path)
            self._buffer = lines + self._buffer  # keep them for the next try
            return 0
        self.lines_written += len(lines)
        return len(lines)

    def close(self) -> None:
        self.flush()
        self.closed = True

    @property
    def pending(self) -> int:
        return len(self._buffer)

    # -- listeners -----------------------------------------------------------
    def on_session_event(self, ev: Any, *_: Any) -> None:
        sid = _attr(ev, "session_id", default="") or ""
        etype = _attr(ev, "type", default="") or ""
        data = _attr(ev, "data", default={}) or {}
        if sid:
            self._sessions.add(sid)
        self._session_types[etype] += 1
        if etype == EV_META and isinstance(data, dict) and data.get("parent_session"):
            self._subsessions.add(sid)
        if etype == EV_SUBAGENT and isinstance(data, dict) and data.get("child_session"):
            self._subsessions.add(str(data["child_session"]))
        if etype == EV_ERROR:
            self._error("session", sid, data.get("error") if isinstance(data, dict) else data)
        if etype == EV_STATUS and isinstance(data, dict) and data.get("status"):
            self._status[str(data["status"])] += 1
        if isinstance(data, dict):
            aid = data.get("agent_id")
            meta = data.get("meta")
            if not aid and isinstance(meta, dict):
                aid = meta.get("agent_id")
            if aid:
                self._agents.add(str(aid))
        seq = _attr(ev, "seq", default=0)
        wrapped = {"session_id": sid, "seq": seq, "type": etype, "data": data}
        enc = getattr(ev, "_data_json", None)
        if (isinstance(enc, str) and type(sid) is str and type(etype) is str and type(seq) is int
                and getattr(ev, "data", None) is data):
            # the session log just encoded this data (plain JSON, read back with json.loads)
            enc = (f'{{"session_id": {json.dumps(sid, ensure_ascii=False)}, "seq": {seq}, '
                   f'"type": {json.dumps(etype, ensure_ascii=False)}, "data": {enc}}}')
        else:
            enc = None
        self.record("session/event", wrapped, enc)

    def on_board_event(self, ev: Any = None, *rest: Any) -> None:
        if isinstance(ev, dict):
            d = dict(ev)
        elif isinstance(ev, str):
            d = {"kind": ev}
            if rest:
                d["args"] = list(rest)
        else:
            c = compact(ev, self.max_chars)
            d = c if isinstance(c, dict) else {"value": c}
        kind = str(d.get("kind") or d.get("type") or d.get("event") or d.get("op") or "event")
        self._board[kind] += 1
        aid = d.get("agent_id") or d.get("agent")
        if isinstance(aid, str) and aid:
            self._agents.add(aid)
        self.record("board/event", d)

    def on_agent_status(self, *args: Any) -> None:
        agent = None
        status = None
        info: dict = {}
        if len(args) == 1 and isinstance(args[0], dict):
            info = dict(args[0])
            status = info.get("status")
        else:
            for a in args:
                if isinstance(a, str) and status is None:
                    status = a
                elif isinstance(a, dict):
                    info.update(a)
                elif agent is None and hasattr(a, "id"):
                    agent = a
            if agent is not None:
                status = status or getattr(agent, "status", None)
                spec = getattr(agent, "spec", None)
                session = getattr(agent, "session", None)
                info.update({"agent_id": getattr(agent, "id", None),
                             "agent": getattr(spec, "name", None),
                             "session_id": getattr(session, "id", None),
                             "depth": getattr(agent, "depth", None),
                             "steps": getattr(agent, "steps", None)})
                parent = getattr(agent, "parent", None)
                if parent is not None:
                    info["parent_id"] = getattr(parent, "id", None)
        aid = info.get("agent_id") or info.get("id")
        if aid:
            self._agents.add(str(aid))
        if info.get("session_id"):
            self._sessions.add(str(info["session_id"]))
        if status:
            self._status[str(status)] += 1
            info["status"] = status
            if status == "error":
                self._error("agent", aid, info.get("error") or info.get("reason") or "agent error")
        self.record("agent/status", info)

    def on_tool_called(self, inv: Any = None, result: Any = None, elapsed: Any = None, *_: Any) -> None:
        if isinstance(inv, dict) and result is None:
            d = inv
            name = str(d.get("name") or d.get("tool") or "?")
            is_error = bool(d.get("is_error"))
            elapsed = d.get("elapsed", elapsed)
            info = dict(d)
        else:
            call = getattr(inv, "call", None)
            name = str(getattr(call, "name", None) or getattr(getattr(inv, "tool", None), "name", "?"))
            is_error = bool(_attr(result, "is_error", default=False))
            agent = getattr(inv, "agent", None)
            aid = getattr(agent, "id", None)
            if aid:
                self._agents.add(str(aid))
            content = _attr(result, "content", default=result)
            info = {"tool": name, "call_id": getattr(call, "id", None),
                    "arguments": getattr(call, "arguments", None),
                    "session_id": getattr(inv, "session_id", None), "agent_id": aid,
                    "is_error": is_error,
                    "result": content if isinstance(content, str) else compact(content, self.max_chars),
                    "meta": _attr(result, "meta", default=None)}
        try:
            secs = float(elapsed) if elapsed is not None else None
        except (TypeError, ValueError):
            secs = None
        info["elapsed"] = secs
        self._tool_calls[name] += 1
        if is_error:
            self._tool_errors[name] += 1
            self._error("tool", name, info.get("result") or info.get("error"))
        if secs is not None:
            self._tool_latency.setdefault(name, collections.deque(maxlen=_LATENCY_SAMPLES)).append(secs)
        self.record("tools/called", info)

    def on_cost_recorded(self, *args: Any) -> None:
        scope = model = None
        usage: Optional[Usage] = None
        if len(args) == 1 and isinstance(args[0], dict) and _usage_of(args[0]) is None:
            d = args[0]
            scope, model, usage = d.get("scope"), d.get("model"), _usage_of(d.get("usage"))
        else:
            strings = [a for a in args if isinstance(a, str)]
            for a in args:
                usage = usage or _usage_of(a)
            if len(strings) >= 2:
                scope, model = strings[0], strings[1]
            elif strings:
                model = strings[0]
        model = model or "unknown"
        if usage is not None:
            self._add_usage(self._models_cost, model, usage)
        if scope:
            self._agents.add(str(scope))
        self.record("cost/recorded", {"scope": scope, "model": model,
                                      "usage": usage.to_dict() if usage else None})

    def on_agent_response(self, agent: Any = None, resp: Any = None, *_: Any) -> None:
        """Aggregate only (no line): fallback model usage when no cost meter runs."""
        aid = getattr(agent, "id", None)
        if aid:
            self._agents.add(str(aid))
        usage = _usage_of(_attr(resp, "usage"))
        if usage is not None:
            model = _attr(resp, "model", default="") or getattr(getattr(agent, "spec", None), "model", None) \
                or "unknown"
            self._add_usage(self._models_resp, str(model), usage)

    def on_approval(self, req: Any = None, decision: Any = None, *_: Any) -> None:
        if isinstance(req, dict) and decision is None:
            info = dict(req)
            verdict = str(info.get("verdict") or "?")
        else:
            verdict = str(_attr(decision, "verdict", default=decision if isinstance(decision, str) else "?"))
            info = {"tool": _attr(req, "tool"), "permission": _attr(req, "permission"),
                    "arguments": _attr(req, "arguments"), "agent_id": _attr(req, "agent_id"),
                    "session_id": _attr(req, "session_id"), "verdict": verdict,
                    "reason": _attr(decision, "reason"), "by": _attr(decision, "by")}
        self._approvals[verdict] += 1
        self.record("approval/decision", info)

    # -- aggregates ----------------------------------------------------------
    def _error(self, source: str, who: Any, what: Any) -> None:
        self._errors += 1
        self._recent_errors.append({"source": source, "who": who,
                                    "error": truncate(str(what), 300) if what is not None else ""})

    @staticmethod
    def _add_usage(table: dict, model: str, u: Usage) -> None:
        row = table.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                       "cached_tokens": 0, "cost": 0.0})
        row["calls"] += 1
        row["input_tokens"] += u.input_tokens
        row["output_tokens"] += u.output_tokens
        row["cached_tokens"] += u.cached_tokens
        row["cost"] += u.cost

    def summary(self) -> dict:
        tools = {}
        for name in sorted(self._tool_calls):
            lat = list(self._tool_latency.get(name, ()))
            tools[name] = {"calls": self._tool_calls[name], "errors": self._tool_errors.get(name, 0),
                           "p50": percentile(lat, 50), "p95": percentile(lat, 95)}
        models = self._models_cost or self._models_resp
        models = {m: dict(v, cost=round(v["cost"], 8)) for m, v in sorted(models.items())}
        total = {"input_tokens": sum(v["input_tokens"] for v in models.values()),
                 "output_tokens": sum(v["output_tokens"] for v in models.values()),
                 "cost": round(sum(v["cost"] for v in models.values()), 8)}
        return {"run_id": self.run_id, "path": self.path,
                "agents": len(self._agents), "sessions": len(self._sessions),
                "subagent_sessions": len(self._subsessions),
                "events": dict(self._events_by_kind),
                "session_events": dict(self._session_types),
                "tool_calls": tools, "models": models, "usage_total": total,
                "board": dict(self._board), "statuses": dict(self._status),
                "approvals": dict(self._approvals),
                "errors": self._errors, "recent_errors": list(self._recent_errors)}

    def print_summary(self) -> str:
        """A human-readable table of ``summary()`` (returned, not printed)."""
        s = self.summary()

        def fmt(v: Any) -> str:
            if v is None:
                return "-"
            if isinstance(v, float):
                return f"{v:.4f}" if v < 100 else f"{v:.1f}"
            return str(v)

        def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
            cells = [headers] + [[fmt(c) for c in r] for r in rows]
            widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
            out = ["  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)),
                   "  " + "  ".join("-" * w for w in widths)]
            out += ["  " + "  ".join(c.ljust(widths[i]) for i, c in enumerate(r)) for r in cells[1:]]
            return out

        lines = [f"Polis run {s['run_id']}",
                 f"  agents: {s['agents']}  sessions: {s['sessions']} "
                 f"(subagent: {s['subagent_sessions']})  errors: {s['errors']}",
                 f"  trace: {s['path']}", ""]
        if s["tool_calls"]:
            lines.append("Tools")
            lines += table(["tool", "calls", "errors", "p50 s", "p95 s"],
                           [[n, v["calls"], v["errors"], v["p50"], v["p95"]]
                            for n, v in s["tool_calls"].items()])
            lines.append("")
        if s["models"]:
            lines.append("Models")
            lines += table(["model", "calls", "in tok", "out tok", "cost $"],
                           [[m, v["calls"], v["input_tokens"], v["output_tokens"], v["cost"]]
                            for m, v in s["models"].items()])
            lines.append("")
        if s["board"]:
            lines.append("Board")
            lines += table(["event", "count"], [[k, v] for k, v in sorted(s["board"].items())])
            lines.append("")
        if s["statuses"]:
            lines.append("Agent statuses")
            lines += table(["status", "count"], [[k, v] for k, v in sorted(s["statuses"].items())])
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


# -- the plugin ----------------------------------------------------------------

def default_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


class Plugin(_BasePlugin):
    """Provides ``telemetry``: JSONL traces plus a usage summary."""

    name = "telemetry"
    requires = ()
    provides = ("telemetry",)

    @dataclass
    class Config:
        path: Optional[str] = None          # default <workspace>/.polis/traces/<run_id>.jsonl
        run_id: Optional[str] = None
        max_chars: int = 2000               # strings longer than this are truncated
        buffer_size: int = 256              # lines buffered before an automatic write
        enabled: bool = True
        kinds: Optional[list[str]] = None   # subset of TRACED to listen to (None = all)

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Plugin.Config) else \
            Plugin.Config(**(self.config or {}))
        settings = self.ctx.get("settings")

        def setting(key: str, default: Any) -> Any:
            if settings is None:
                return default
            try:
                return settings.get(f"telemetry.{key}", default)
            except Exception:
                return default

        run_id = cfg.run_id or setting("run_id", None) or default_run_id()
        path = cfg.path or setting("path", None)
        if not path:
            ws = getattr(self.ctx.root(), "workspace", None) or os.getcwd()
            path = os.path.join(ws, ".polis", "traces", f"{run_id}.jsonl")
        enabled = bool(setting("enabled", cfg.enabled)) and cfg.enabled
        self.telemetry = Telemetry(path, run_id, cfg.max_chars, cfg.buffer_size, enabled)
        t = self.telemetry
        self.ctx.provide("telemetry", t)
        kinds = set(cfg.kinds) if cfg.kinds is not None else set(TRACED)
        handlers = {"session/event": t.on_session_event, "board/event": t.on_board_event,
                    "agent/status": t.on_agent_status, "tools/called": t.on_tool_called,
                    "cost/recorded": t.on_cost_recorded, "approval/decision": t.on_approval}
        for kind, fn in handlers.items():
            if kind in kinds:
                self.ctx.on(kind, _safe(fn), priority=-100)
        self.ctx.on("agent/response", _safe(t.on_agent_response), priority=-100)

        async def on_flush(*_: Any) -> None:
            t.flush()
        self.ctx.on("session/flush", on_flush)
        self.ctx.effect(t.close)


def _safe(fn: Any) -> Any:
    def wrapper(*args: Any) -> None:
        try:
            fn(*args)
        except Exception:  # telemetry must never break the run
            log.exception("telemetry listener failed")
        return None
    return wrapper
