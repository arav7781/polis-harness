"""Model tools over the Polis shared memory, task journals and board.

This plugin gives agents six tools:

* ``memory_get``     read the latest (or a given) version of a fact
* ``memory_put``     compare-and-set write of a new version, fenced by the
                     agent's board lease
* ``memory_search``  latest facts under a key prefix, with short previews
* ``memory_history`` the versions of one key, newest first
* ``journal_note``   append a note/step/checkpoint to the current task's journal
* ``board_status``   board counts and the agent's own claims

The tools look up the ``polis`` service (``services.PolisCore``) at call
time, so the plugin loads even when the Polis core is absent; the tools then
answer "Polis core is not loaded".

Contract with the orchestrator: the calling agent is ``inv.agent``; its Polis
identity is ``inv.agent.identity`` (a ``polis.identity.Session`` or None) and,
while it works a board task, its lease is ``inv.agent.meta["polis.lease"]``
(a ``polis.board.Lease``). Writes pass that lease, so a write by an agent
whose lease was taken over is refused; the model is told to stop, and
``inv.agent.meta["polis.lease_lost"]`` is set to True so the orchestrator
can stop the run too.

Nothing here touches the store directly except reads the ``PolisCore``
protocol has no method for (a fact at a given version, a key's history, the
agent's own claims); those go through ``polis.memory`` / ``polis.board`` in a
worker thread.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..kernel import Plugin as _Plugin
from ..kernel.services import Tool, ToolInvocation
from ..kernel.types import ToolResult

NO_CORE = "Polis core is not loaded"
NO_LEASE_PUT = "memory_put needs a board task (lease) or memory:seed"
NO_LEASE_JOURNAL = "journal_note needs a board task (lease); this agent is not working one"
NO_IDENTITY = "this agent has no Polis identity"

# Journal kinds a model may write. Protocol kinds (claim, submit, verdict ...)
# are written by the board, the bus and the verifier, never by a model.
JOURNAL_KINDS = ("note", "step", "checkpoint", "finding", "decision", "blocker")

# Board rejection reasons that mean "this lease or this copy of you is dead".
LOST_REASONS = ("fenced", "not_holder", "expired", "stale_epoch")


@dataclass
class Config:
    preview_chars: int = 160      # value preview length in search/history
    max_search: int = 200         # upper bound for memory_search's limit
    max_history: int = 100        # upper bound for memory_history's limit
    max_value_chars: int = 200_000  # refuse larger memory_put values (pass by reference)


# -- helpers -----------------------------------------------------------------

async def _call(fn: Callable[..., Any], *args: Any, **kw: Any) -> Any:
    """Call a PolisCore method that should be async but may be sync."""
    r = fn(*args, **kw)
    if inspect.isawaitable(r):
        r = await r
    return r


def _jdump(obj: Any) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


def _ok(data: Any) -> ToolResult:
    return ToolResult(_jdump(data), data=data)


def _err(msg: str, **meta: Any) -> ToolResult:
    return ToolResult(msg, is_error=True, meta=meta)


def _preview(value: Any, n: int) -> str:
    s = value if isinstance(value, str) else _jdump(value)
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"


def _fact_dict(f: Any) -> dict:
    return {"key": f.key, "version": f.version, "value": f.value, "source": f.source,
            "writer": f.writer, "written_at": f.written_at}


def _lease(agent: Any) -> Any:
    meta = getattr(agent, "meta", None)
    return meta.get("polis.lease") if isinstance(meta, dict) else None


def _identity(agent: Any) -> Any:
    return getattr(agent, "identity", None) if agent is not None else None


def _int(v: Any, name: str, default: Optional[int] = None) -> int:
    if v is None:
        if default is None:
            raise ValueError(f"{name} is required")
        return default
    if isinstance(v, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        v = int(v)
    if not isinstance(v, int):
        raise ValueError(f"{name} must be an integer")
    return v


def _rejected(e: BaseException) -> Optional[str]:
    """The reason of a board ``Rejected`` (or anything shaped like one)."""
    reason = getattr(e, "reason", None)
    return reason if isinstance(reason, str) else None


def lost_message(e: BaseException, lease: Any) -> str:
    """The error the model sees when its lease or epoch is no longer current."""
    reason = _rejected(e) or ""
    ev = getattr(e, "event", None) or {}
    task = getattr(lease, "task_id", "?")
    fence = ev.get("current_fence") if isinstance(ev, dict) else None
    if reason == "stale_epoch":
        return (f"a newer copy of your identity is running, so your lease on {task} is dead "
                f"(fence {getattr(lease, 'fence', '?')}); stop and do not retry")
    if reason == "expired":
        return (f"your lease on {task} expired (fence {getattr(lease, 'fence', '?')}); "
                "stop and do not retry")
    return (f"your lease on {task} was taken over (fence {fence if fence is not None else '?'}); "
            "stop and do not retry")


def _rejection_result(e: BaseException, agent: Any, lease: Any) -> ToolResult:
    reason = _rejected(e) or "rejected"
    if lease is not None and reason in LOST_REASONS:
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict):
            meta["polis.lease_lost"] = True
        return _err(lost_message(e, lease), polis_rejected=reason, stop=True)
    if reason == "no_lease":
        return _err(NO_LEASE_PUT, polis_rejected=reason)
    return _err(f"refused by the board ({reason}): {e}", polis_rejected=reason)


def _is_conflict(e: BaseException) -> bool:
    return type(e).__name__ == "Conflict" and hasattr(e, "current")


# -- the tools ---------------------------------------------------------------

class MemoryTools:
    """The tool handlers. ``get_polis`` returns the PolisCore or None."""

    def __init__(self, get_polis: Callable[[], Any], config: Optional[Config] = None):
        self.get_polis = get_polis
        self.config = config or Config()

    # memory_get ------------------------------------------------------------
    async def memory_get(self, args: dict, inv: ToolInvocation) -> ToolResult:
        polis = self.get_polis()
        if polis is None:
            return _err(NO_CORE)
        key = str(args.get("key") or "")
        if not key:
            return _err("key is required")
        version = args.get("version")
        if version is None:
            fact = await _call(polis.memory_get, key)
        else:
            v = _int(version, "version")
            fact = await asyncio.to_thread(polis.memory.get, key, v)
        if fact is None:
            return ToolResult(f"not found: {key}" + (f" version {version}" if version is not None else ""),
                              data=None)
        return _ok(_fact_dict(fact))

    # memory_put ------------------------------------------------------------
    async def memory_put(self, args: dict, inv: ToolInvocation) -> ToolResult:
        polis = self.get_polis()
        if polis is None:
            return _err(NO_CORE)
        agent = inv.agent
        ident = _identity(agent)
        if ident is None:
            return _err(NO_IDENTITY + "; memory_put needs one")
        key = str(args.get("key") or "")
        if not key:
            return _err("key is required")
        if "value" not in args:
            return _err("value is required (any JSON)")
        value = args["value"]
        try:
            expected = _int(args.get("expected_version"), "expected_version")
        except ValueError as e:
            return _err(f"{e} (0 for a new key; else the version you read)")
        if len(_jdump(value)) > self.config.max_value_chars:
            return _err(f"value is larger than {self.config.max_value_chars} characters; "
                        "store it elsewhere and put a reference")
        lease = _lease(agent)
        if lease is None and not ident.can("memory:seed"):
            return _err(NO_LEASE_PUT)
        source = args.get("source")
        if source in (None, "", {}, []):
            session = getattr(agent, "session", None)
            source = {"agent": getattr(agent, "id", None),
                      "session": getattr(session, "id", None),
                      "task": getattr(lease, "task_id", None)}
        try:
            fact = await _call(polis.memory_put, ident, lease, key, value, expected, source)
        except Exception as e:  # noqa: BLE001 - every failure becomes a result the model reads
            if _is_conflict(e):
                cur = e.current  # type: ignore[attr-defined]
                if cur is None:
                    return _err(f"conflict on {key}: you expected version {expected} but the key "
                                "does not exist; retry with expected_version 0",
                                conflict=True, current_version=0)
                return ToolResult(
                    f"conflict on {key}: you expected version {expected} but the current version is "
                    f"{cur.version} (written by {cur.writer}). Current value: {_jdump(cur.value)}. "
                    f"Re-read, merge your change with it, and write again with expected_version "
                    f"{cur.version}, citing both in source.",
                    is_error=True, data=_fact_dict(cur),
                    meta={"conflict": True, "current_version": cur.version})
            if _rejected(e) is not None:
                return _rejection_result(e, agent, lease)
            if isinstance(e, ValueError):
                return _err(str(e))
            raise
        out = {"key": fact.key, "version": fact.version, "replaces": getattr(fact, "replaces", expected)}
        return _ok(out)

    # memory_search ---------------------------------------------------------
    async def memory_search(self, args: dict, inv: ToolInvocation) -> ToolResult:
        polis = self.get_polis()
        if polis is None:
            return _err(NO_CORE)
        prefix = str(args.get("prefix") or "")
        try:
            limit = _int(args.get("limit"), "limit", 20)
        except ValueError as e:
            return _err(str(e))
        limit = max(1, min(limit, self.config.max_search))
        latest = await _call(polis.memory_latest, prefix) or {}
        keys = sorted(latest)
        facts = [{"key": k, "version": latest[k].version,
                  "value": _preview(latest[k].value, self.config.preview_chars)}
                 for k in keys[:limit]]
        return _ok({"prefix": prefix, "total": len(keys), "facts": facts,
                    "truncated": len(keys) > limit})

    # memory_history --------------------------------------------------------
    async def memory_history(self, args: dict, inv: ToolInvocation) -> ToolResult:
        polis = self.get_polis()
        if polis is None:
            return _err(NO_CORE)
        key = str(args.get("key") or "")
        if not key:
            return _err("key is required")
        try:
            limit = _int(args.get("limit"), "limit", 10)
        except ValueError as e:
            return _err(str(e))
        limit = max(1, min(limit, self.config.max_history))
        hist = await asyncio.to_thread(polis.memory.history, key)
        if not hist:
            return ToolResult(f"not found: {key}", data=None)
        newest = list(reversed(hist))[:limit]
        versions = [{"version": f.version, "replaces": f.replaces, "writer": f.writer,
                     "task": f.task_id, "source": f.source, "written_at": f.written_at,
                     "value": _preview(f.value, self.config.preview_chars)} for f in newest]
        return _ok({"key": key, "total": len(hist), "versions": versions,
                    "truncated": len(hist) > limit})

    # journal_note ----------------------------------------------------------
    async def journal_note(self, args: dict, inv: ToolInvocation) -> ToolResult:
        polis = self.get_polis()
        if polis is None:
            return _err(NO_CORE)
        agent = inv.agent
        ident = _identity(agent)
        if ident is None:
            return _err(NO_IDENTITY + "; journal_note needs one")
        lease = _lease(agent)
        if lease is None:
            return _err(NO_LEASE_JOURNAL)
        kind = str(args.get("kind") or "note")
        if kind not in JOURNAL_KINDS:
            return _err(f"kind must be one of {', '.join(JOURNAL_KINDS)}")
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            return _err("text is required")
        body = {"text": text}
        try:
            entry = await self._journal_append(polis, ident, lease, kind, body)
        except Exception as e:  # noqa: BLE001
            if _rejected(e) is not None:
                return _rejection_result(e, agent, lease)
            raise
        seq = entry.get("seq") if isinstance(entry, dict) else None
        return _ok({"task": lease.task_id, "seq": seq, "kind": kind})

    @staticmethod
    async def _journal_append(polis: Any, ident: Any, lease: Any, kind: str, body: Any) -> Any:
        # PolisCore declares both an attribute ``journal`` (the Journal) and an
        # async method ``journal(identity, lease, kind, body)``; accept either.
        j = getattr(polis, "journal", None)
        if j is not None and hasattr(j, "append") and not inspect.ismethod(j):
            return await asyncio.to_thread(j.append, ident, lease, kind, body)
        if callable(j):
            return await _call(j, ident, lease, kind, body)
        raise RuntimeError("Polis core has no journal")

    # board_status ----------------------------------------------------------
    async def board_status(self, args: dict, inv: ToolInvocation) -> ToolResult:
        polis = self.get_polis()
        if polis is None:
            return _err(NO_CORE)
        counts = await _call(polis.counts)
        agent = inv.agent
        ident = _identity(agent)
        out: dict[str, Any] = {"counts": counts}
        if ident is None:
            out["agent"] = None
            out["my_claims"] = []
        else:
            board = polis.board
            claimed = await asyncio.to_thread(board.tasks, "claimed")
            now = board.store.now()
            out["agent"] = ident.agent_id
            out["my_claims"] = [
                {"task": t["task_id"], "type": t["type"], "fence": t["fence"],
                 "expires_in": None if t["lease_expires"] is None else round(t["lease_expires"] - now, 3),
                 "live": t["lease_expires"] is not None and t["lease_expires"] >= now
                         and t["holder_epoch"] == ident.epoch}
                for t in claimed if t["holder"] == ident.agent_id]
        lease = _lease(agent)
        out["current_task"] = None if lease is None else {
            "task": lease.task_id, "fence": lease.fence, "type": getattr(lease, "task_type", "")}
        return _ok(out)

    # -- specs ---------------------------------------------------------------
    def tools(self) -> list[Tool]:
        return [
            Tool("memory_get",
                 "Read a fact from the shared Polis memory. Returns {key, version, value, source, "
                 "writer, written_at}, or 'not found'. Pass version to read an older version.",
                 {"type": "object",
                  "properties": {"key": {"type": "string", "description": "fact key, e.g. gst/27AB.../2026-11/status"},
                                 "version": {"type": "integer", "minimum": 1,
                                             "description": "a specific version; omit for the latest"}},
                  "required": ["key"]},
                 self.memory_get, permission="memory"),
            Tool("memory_put",
                 "Write a new version of a fact (compare-and-set). expected_version is the version you "
                 "read (0 for a new key). On a conflict you get the current version and value: merge and "
                 "write again with that version. Writes are tied to your board task; if your task was "
                 "taken over the write is refused and you must stop.",
                 {"type": "object",
                  "properties": {"key": {"type": "string"},
                                 "value": {"description": "any JSON value"},
                                 "expected_version": {"type": "integer", "minimum": 0},
                                 "source": {"description": "where the value came from: a document, a task "
                                            "result, or other facts' keys and versions (string or object). "
                                            "Defaults to this agent, session and task."}},
                  "required": ["key", "value", "expected_version"]},
                 self.memory_put, permission="memory"),
            Tool("memory_search",
                 "List the latest facts whose key starts with prefix: key, version and a short value "
                 "preview. Use memory_get for the full value.",
                 {"type": "object",
                  "properties": {"prefix": {"type": "string"},
                                 "limit": {"type": "integer", "minimum": 1, "default": 20}},
                  "required": ["prefix"]},
                 self.memory_search, permission="memory"),
            Tool("memory_history",
                 "The versions of one fact, newest first, with writer, task, source and a value preview.",
                 {"type": "object",
                  "properties": {"key": {"type": "string"},
                                 "limit": {"type": "integer", "minimum": 1, "default": 10}},
                  "required": ["key"]},
                 self.memory_history, permission="memory"),
            Tool("journal_note",
                 "Append an entry to your current board task's journal, the hand-over note a successor "
                 "resumes from. Use kind 'checkpoint' when a successor could restart from this point.",
                 {"type": "object",
                  "properties": {"kind": {"type": "string", "enum": list(JOURNAL_KINDS), "default": "note"},
                                 "text": {"type": "string"}},
                  "required": ["text"]},
                 self.journal_note, permission="board"),
            Tool("board_status",
                 "Task board counts (open, claimed, submitted, done), your own claims and your current task.",
                 {"type": "object", "properties": {}},
                 self.board_status, permission="board"),
        ]


class Plugin(_Plugin):
    """Registers the memory, journal and board tools on the ``tools`` service."""

    name = "tool_memory"
    requires = ("tools",)
    provides = ()
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config()
        ctx = self.ctx
        self.handlers = MemoryTools(lambda: ctx.get("polis"), cfg)
        for tool in self.handlers.tools():
            ctx.effect(ctx.tools.register(tool))


__all__ = ["Plugin", "Config", "MemoryTools", "JOURNAL_KINDS", "NO_CORE", "NO_LEASE_PUT",
           "lost_message"]
