"""Todo tools: ``todo_write`` and ``todo_read``, plus a ``todo`` prompt section.

Design
------
Each agent keeps one short working plan, a list of items
``{content, status}`` where ``status`` is ``pending``, ``in_progress`` or
``completed``. ``todo_write(items)`` replaces the whole list (the model
always sends the full list, which keeps the tool idempotent and trivially
replayable); ``todo_read()`` shows it.

Rules enforced on write: every item needs non-empty ``content`` and a valid
``status``; at most one item may be ``in_progress`` (the model should be
doing one thing at a time); at most ``Config.max_items`` items.

Where the list lives:

* ``agent.meta["todo"]`` holds the live list (``Agent.meta`` is the
  namespaced scratch space of the agent protocol).
* Every write also appends a ``todo/update`` event (``{"items": [...]}``) to
  the agent's session when it has one, so the plan is part of the durable
  log. When an agent is rebuilt over an existing session (resume, crash
  recovery) and ``meta["todo"]`` is empty, the list is rebuilt from the
  latest ``todo/update`` event: what the agent saw can be reconstructed
  from the log.
* A call with no agent (direct use in programs/tests) uses a per-session
  fallback kept by the plugin.

If a ``system_prompt`` service exists, a section ``todo`` (order 70) shows
the current list in the agent's system prompt, so the plan survives
compaction. It is also added if the ``system_prompt`` plugin loads after this
one. Everything is registered through ``ctx.effect`` / ``ctx.on`` and
unwinds on dispose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from polis.kernel import Plugin as _Plugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import ToolResult

EV_TODO = "todo/update"
STATUSES = ("pending", "in_progress", "completed")
_MARK = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


class TodoError(ValueError):
    pass


def validate(items: Any, max_items: int = 50) -> list[dict]:
    """Return a clean copy of ``items`` or raise ``TodoError``."""
    if items is None:
        items = []
    if not isinstance(items, list):
        raise TodoError("items must be a list of {content, status} objects")
    if len(items) > max_items:
        raise TodoError(f"too many items ({len(items)}); at most {max_items}")
    out: list[dict] = []
    for i, it in enumerate(items, 1):
        if isinstance(it, str):
            it = {"content": it, "status": "pending"}
        if not isinstance(it, dict):
            raise TodoError(f"item {i} must be an object with content and status")
        content = str(it.get("content") or "").strip()
        status = str(it.get("status") or "pending").strip()
        if not content:
            raise TodoError(f"item {i} has no content")
        if status not in STATUSES:
            raise TodoError(f"item {i} has status {status!r}; use one of {', '.join(STATUSES)}")
        out.append({"content": content, "status": status})
    active = [i for i, it in enumerate(out, 1) if it["status"] == "in_progress"]
    if len(active) > 1:
        raise TodoError(f"at most one item may be in_progress (items {', '.join(map(str, active))} are)")
    return out


def render(items: list[dict]) -> str:
    if not items:
        return "Todo list is empty."
    done = sum(1 for it in items if it["status"] == "completed")
    lines = [f"Todo ({done}/{len(items)} completed):"]
    for i, it in enumerate(items, 1):
        suffix = "  <- in progress" if it["status"] == "in_progress" else ""
        lines.append(f"{_MARK.get(it['status'], '[?]')} {i}. {it['content']}{suffix}")
    return "\n".join(lines)


def from_session(session: Any) -> Optional[list[dict]]:
    """The latest list recorded in ``session``'s log, or None."""
    if session is None or not hasattr(session, "events"):
        return None
    try:
        events = session.events()
    except Exception:
        return None
    for ev in reversed(list(events)):
        if getattr(ev, "type", None) == EV_TODO:
            return [dict(x) for x in (ev.data or {}).get("items") or []]
    return None


SECTION_HELP = ("Keep this plan current with todo_write: mark an item in_progress before you start "
                "it (only one at a time) and completed as soon as it is done.")

WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "description": "The complete new todo list (it replaces the old one).",
            "items": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "What to do."},
                    "status": {"type": "string", "enum": list(STATUSES)},
                },
                "required": ["content", "status"],
            },
        },
    },
    "required": ["items"],
}


class Plugin(_Plugin):
    """Registers ``todo_write`` / ``todo_read`` and the ``todo`` prompt section."""

    name = "tool_todo"
    requires = ("tools",)
    provides = ()

    @dataclass
    class Config:
        max_items: int = 50
        section_order: int = 70

    def setup(self) -> None:
        self.cfg = self.config if isinstance(self.config, Plugin.Config) else Plugin.Config(
            **(self.config or {}))
        self._fallback: dict[str, list[dict]] = {}
        self._section_added = False
        tools = self.ctx.require("tools")
        self.ctx.effect(tools.register(Tool(
            "todo_write",
            "Replace your todo list (a short working plan). Send the complete list each time; "
            "statuses: pending, in_progress (at most one), completed.",
            WRITE_SCHEMA, self.todo_write, permission="none")))
        self.ctx.effect(tools.register(Tool(
            "todo_read", "Show your current todo list.",
            {"type": "object", "properties": {}}, self.todo_read, permission="none")))
        self._add_section()
        if not self._section_added:  # system_prompt may load after us
            self.ctx.on("plugin/loaded", lambda _name: self._add_section())

    # -- prompt section -------------------------------------------------------
    def _add_section(self) -> None:
        if self._section_added:
            return
        sp = self.ctx.get("system_prompt")
        if sp is None or not hasattr(sp, "add"):
            return
        try:
            undo = sp.add("todo", self.section, int(self.cfg.section_order))
        except Exception:
            return
        self._section_added = True
        if callable(undo):
            self.ctx.effect(undo)

    def section(self, agent: Any) -> str:
        items = self.current(agent)
        if not items:
            return ""
        return "## Current todo list\n" + render(items) + "\n" + SECTION_HELP

    # -- state ----------------------------------------------------------------
    def current(self, agent: Any, session_id: str = "") -> list[dict]:
        if agent is None:
            return list(self._fallback.get(session_id, []))
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict) and "todo" in meta:
            return list(meta["todo"])
        restored = from_session(getattr(agent, "session", None))
        if restored is not None and isinstance(meta, dict):
            meta["todo"] = restored
        return list(restored or [])

    def _store(self, inv: Optional[ToolInvocation], items: list[dict]) -> None:
        agent = getattr(inv, "agent", None)
        if agent is None:
            self._fallback[getattr(inv, "session_id", "") or ""] = items
            return
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict):
            meta["todo"] = items
        session = getattr(agent, "session", None)
        if session is not None and hasattr(session, "append"):
            try:
                session.append(EV_TODO, {"items": [dict(x) for x in items]})
            except Exception:  # logging the plan must never fail the tool
                pass

    # -- tools ----------------------------------------------------------------
    async def todo_write(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        try:
            items = validate(args.get("items"), int(self.cfg.max_items))
        except TodoError as e:
            return ToolResult(f"todo_write: {e}", is_error=True)
        self._store(inv, items)
        return ToolResult(render(items), data=items)

    async def todo_read(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        items = self.current(getattr(inv, "agent", None), getattr(inv, "session_id", "") or "")
        return ToolResult(render(items), data=items)
