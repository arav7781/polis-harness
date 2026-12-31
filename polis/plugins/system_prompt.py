"""System prompt assembly from ordered, keyed sections (service ``system_prompt``).

Design
------
The system prompt is not one string owned by the agent loop; it is a set of
*sections*, each with a ``key``, an ``order`` and a text source that is
either a plain string or a callable ``fn(agent) -> str`` (sync or async).
At every step the agent loop calls ``await system_prompt.assemble(agent)``:

1. every active section is rendered for that agent (a failing callable is
   logged and skipped; it never breaks a run),
2. rendered sections become dicts ``{key, order, text}``, sorted by
   ``order`` (ties keep insertion order), empty texts dropped,
3. the list goes through ``waterfall("system-prompt/assemble", sections)``
   so any plugin may add, drop, rewrite or reorder sections for this agent,
4. the result is sorted again by ``order`` (stable) and joined with blank
   lines.

Keys are *stacked*: ``add`` with a key that already exists overrides it, and
the returned remover pops only that entry, so the previous text (for
example a built-in) comes back when the overriding plugin unloads. Passing
``ctx=`` to ``add`` registers the remover as an effect of the caller's
context, so the section disappears with the plugin that added it.
``remove(key)`` drops every entry for a key (a hard removal).

Built-in sections (all overridable and removable by key):

==============  =====  ======================================================
key             order  content
==============  =====  ======================================================
identity        0      "You are {name}, an agent in the Polis harness." + role
instructions    10     ``agent.spec.instructions``
environment     20     workspace, OS, ISO date; depth and parent for subagents
project         30     POLIS.md, else AGENTS.md, else CLAUDE.md (capped, cached
                       by mtime)
tools           40     short tool-use rules
subagents       45     only when the ``subagents`` service exists
board           60     only when ``agent.identity`` is not None
memory          65     only when the ``polis`` service exists
==============  =====  ======================================================

Service presence is checked at assembly time, not at load time, because the
default bundle loads this plugin before ``subagents`` and ``polis_core``.

Config (``[[plugins]] id = "system_prompt"`` row config, or the
``system_prompt`` settings section as a fallback):

* ``max_project_chars`` (20000): cap on the project file text.
* ``project_files``: candidate file names, first existing wins.
* ``extra_sections``: list of ``{key, order, text}`` added at load.
* ``disable``: built-in keys not to install.
"""

from __future__ import annotations

import datetime as _dt
import inspect
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union

from polis.kernel import Context, Plugin as _BasePlugin


def tool_allowed(name: str, allowed: Any) -> bool:
    return any(name == a or (a.endswith("*") and name.startswith(a[:-1])) for a in allowed)


log = logging.getLogger("polis.plugins.system_prompt")

TextSource = Union[str, Callable[[Any], Union[str, Awaitable[str], None]]]
Section = dict  # {"key": str, "order": int|float, "text": str}

ASSEMBLE_EVENT = "system-prompt/assemble"
DEFAULT_PROJECT_FILES = ("POLIS.md", "AGENTS.md", "CLAUDE.md")


@dataclass
class Config:
    max_project_chars: int = 20000
    project_files: list = field(default_factory=lambda: list(DEFAULT_PROJECT_FILES))
    extra_sections: list = field(default_factory=list)   # [{key, order, text}]
    disable: list = field(default_factory=list)          # built-in keys to skip


@dataclass
class _Entry:
    key: str
    source: TextSource
    order: float
    seq: int


TOOLS_TEXT = (
    "Tool use:\n"
    "- Prefer calling a tool over guessing: read files, run commands and look things up "
    "instead of assuming their contents.\n"
    "- You may make several independent tool calls in one turn; they run in parallel.\n"
    "- Only rely on what a tool result actually says. If a tool fails or is denied, say so "
    "plainly and adapt; do not pretend it succeeded."
)

SUBAGENTS_TEXT = (
    "Subagents:\n"
    "- Use the `task` tool to hand one self-contained piece of work to a subagent with its "
    "own context; give it everything it needs, since it cannot see your conversation.\n"
    "- Use `fan_out` to run many independent jobs in parallel (research, per-file edits, "
    "checks). Do small or tightly coupled work yourself.\n"
    "- A subagent's final message is its result: check it before you build on it."
)

BOARD_TEXT = (
    "Polis board:\n"
    "- You hold a Polis identity. Work taken from the board is held under a lease; "
    "heartbeats that keep the lease alive are sent automatically while you work.\n"
    "- If a lease is lost, stop work on that task: another agent may now own it.\n"
    "- Results you submit go through a verifier before they count, and verified outcomes "
    "are recorded on your CV.\n"
    "- Never claim to have done something that a tool result did not confirm."
)

MEMORY_TEXT = (
    "Shared memory:\n"
    "- Memory facts are versioned and shared with other agents.\n"
    "- Call `memory_get` before `memory_put`, and pass the version you read as "
    "`expected_version`; if the write is rejected, read again and reconcile instead of "
    "overwriting."
)


async def _maybe_await(v: Any) -> Any:
    if inspect.isawaitable(v):
        return await v
    return v


def _spec(agent: Any) -> Any:
    return getattr(agent, "spec", None)


class SystemPromptService:
    """Implements ``polis.kernel.services.SystemPrompt``."""

    def __init__(self, ctx: Context, config: Optional[Config] = None):
        self.ctx = ctx
        self.config = config or Config()
        self._entries: dict[str, list[_Entry]] = {}
        self._seq = 0
        # path -> (mtime_ns, size, text)
        self._project_cache: dict[str, tuple[int, int, str]] = {}
        # workspace -> (dir mtime_ns, dir inode, names): no project file was there
        self._project_absent: dict[str, tuple[int, int, tuple]] = {}
        self.project_reads = 0  # how many times a project file was actually read
        self.today: Callable[[], _dt.date] = _dt.date.today

    # -- registry -------------------------------------------------------------
    def add(self, key: str, text: TextSource, order: float = 50,
            ctx: Optional[Context] = None) -> Callable[[], Any]:
        """Add (or override) section ``key``. Returns a remover; with ``ctx``
        the remover is also an effect of that context."""
        self._seq += 1
        entry = _Entry(key, text, order, self._seq)
        self._entries.setdefault(key, []).append(entry)

        def remover() -> None:
            stack = self._entries.get(key)
            if stack and entry in stack:
                stack.remove(entry)
                if not stack:
                    del self._entries[key]
        if ctx is not None:
            return ctx.effect(remover)
        return remover

    def remove(self, key: str) -> bool:
        """Drop every entry for ``key`` (built-in or not)."""
        return self._entries.pop(key, None) is not None

    def keys(self) -> list[str]:
        return [e.key for e in self._active()]

    def _active(self) -> list[_Entry]:
        tops = [stack[-1] for stack in self._entries.values() if stack]
        return sorted(tops, key=lambda e: (e.order, e.seq))

    # -- rendering ------------------------------------------------------------
    async def sections(self, agent: Any) -> list[Section]:
        out: list[Section] = []
        for e in self._active():
            try:
                text = e.source(agent) if callable(e.source) else e.source
                text = await _maybe_await(text)
            except Exception:
                log.exception("system prompt section %r failed", e.key)
                continue
            text = (str(text) if text is not None else "").strip()
            if text:
                out.append({"key": e.key, "order": e.order, "text": text})
        return out

    async def assemble(self, agent: Any) -> str:
        secs = await self.sections(agent)
        result = await self.ctx.waterfall(ASSEMBLE_EVENT, secs)
        if isinstance(result, str):  # a listener may hand back finished text
            return result
        items = [s for s in (result or []) if isinstance(s, dict)]
        items = sorted(items, key=lambda s: s.get("order", 50))  # stable
        texts = [str(s.get("text") or "").strip() for s in items]
        return "\n\n".join(t for t in texts if t)

    # -- helpers for built-ins -----------------------------------------------
    def workspace_of(self, agent: Any) -> str:
        ws = getattr(agent, "workspace", None)
        if not ws:
            ws = getattr(self.ctx.root(), "workspace", None)
        return os.path.abspath(ws or os.getcwd())

    def read_project(self, workspace: str) -> tuple[Optional[str], str]:
        """(file name, text) of the first project file found, cached by mtime.

        A workspace with none of the project files costs one ``stat`` of the
        directory per turn instead of one per candidate name: a file can only
        appear by being created or renamed into the directory, which changes
        the directory's mtime. A directory changed within the last two
        seconds is not trusted to that (coarse timestamps, the same rule git
        uses for racy index entries) and is looked through again."""
        names = tuple(self.config.project_files)
        try:
            dst = os.stat(workspace)
        except OSError:
            dst = None
        if dst is not None:
            neg = self._project_absent.get(workspace)
            if neg is not None and neg == (dst.st_mtime_ns, dst.st_ino, names):
                return None, ""
        found = self._read_project(workspace)
        if found[0] is None and dst is not None:
            if time.time() - dst.st_mtime > 2.0:
                if len(self._project_absent) > 10_000:
                    self._project_absent.clear()
                self._project_absent[workspace] = (dst.st_mtime_ns, dst.st_ino, names)
            else:
                self._project_absent.pop(workspace, None)
        return found

    def _read_project(self, workspace: str) -> tuple[Optional[str], str]:
        for name in self.config.project_files:
            path = os.path.join(workspace, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            if not os.path.isfile(path):
                continue
            cached = self._project_cache.get(path)
            if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                return name, cached[2]
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read(self.config.max_project_chars + 1)
            except OSError:
                continue
            self.project_reads += 1
            cap = self.config.max_project_chars
            if len(text) > cap:
                text = text[:cap] + f"\n[... {name} truncated at {cap} characters]"
            self._project_cache[path] = (st.st_mtime_ns, st.st_size, text)
            return name, text
        return None, ""


# -- built-in section renderers ----------------------------------------------

def identity_section(agent: Any) -> str:
    spec = _spec(agent)
    name = getattr(spec, "name", None) or "agent"
    text = f"You are {name}, an agent in the Polis harness."
    meta = getattr(spec, "meta", None) or {}
    role = meta.get("role") or meta.get("description")
    if role:
        text += f" Your role: {role}"
    return text


def instructions_section(agent: Any) -> str:
    return getattr(_spec(agent), "instructions", "") or ""


def can_use(agent: Any, *names: str) -> bool:
    """May this agent call any of these tools (any tool at all, without names)? A section about a tool
    is noise to an agent that has not got it, and a small model takes such noise for instructions."""
    allow = getattr(_spec(agent), "tools", None)
    if allow is None:
        return True
    if not names:
        return bool(allow)
    return any(tool_allowed(n, allow) for n in names)


def make_environment(svc: SystemPromptService) -> Callable[[Any], str]:
    def environment(agent: Any) -> str:
        lines = ["Environment:"]
        if can_use(agent):                    # where files and commands live: only for an agent with tools
            lines += [f"- Workspace: {svc.workspace_of(agent)}",
                      f"- OS: {platform.system() or 'unknown'} {platform.release()}".rstrip()]
        lines.append(f"- Date: {svc.today().isoformat()}")
        depth = getattr(agent, "depth", 0) or 0
        if depth > 0:
            parent = getattr(agent, "parent", None)
            pname = getattr(_spec(parent), "name", None) or "another agent"
            pid = getattr(parent, "id", None)
            who = f"{pname} ({pid})" if pid else pname
            lines.append(f"- You are a subagent at depth {depth}, started by {who}. Your final "
                         "message is returned to it as your result, so make it complete and "
                         "self-contained.")
        return "\n".join(lines)
    return environment


def make_project(svc: SystemPromptService) -> Callable[[Any], str]:
    def project(agent: Any) -> str:
        name, text = svc.read_project(svc.workspace_of(agent))
        if not name or not text.strip():
            return ""
        return f"Project instructions (from {name}):\n{text.strip()}"
    return project


def make_conditional(svc: SystemPromptService, service: str, text: str, *tools: str) -> Callable[[Any], str]:
    """``text`` when ``service`` runs and the agent may call one of ``tools``."""
    def section(agent: Any) -> str:
        return text if svc.ctx.has(service) and can_use(agent, *tools) else ""
    return section


def tools_section(agent: Any) -> str:
    return TOOLS_TEXT if can_use(agent) else ""


def board_section(agent: Any) -> str:
    return BOARD_TEXT if getattr(agent, "identity", None) is not None else ""


class Plugin(_BasePlugin):
    name = "system_prompt"
    provides = ("system_prompt",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = Config()
        elif isinstance(cfg, dict):
            cfg = Config(**cfg)
        settings = self.ctx.get("settings")
        extra: list = list(cfg.extra_sections or [])
        if settings is not None:
            try:
                defaults = Config()
                if cfg.max_project_chars == defaults.max_project_chars:
                    cfg.max_project_chars = int(settings.get("system_prompt.max_project_chars",
                                                             cfg.max_project_chars))
                extra.extend(settings.get("system_prompt.extra_sections", None) or [])
            except Exception:
                log.exception("could not read system_prompt settings")
        svc = SystemPromptService(self.ctx, cfg)
        self.service = svc

        builtins: list[tuple[str, TextSource, int]] = [
            ("identity", identity_section, 0),
            ("instructions", instructions_section, 10),
            ("environment", make_environment(svc), 20),
            ("project", make_project(svc), 30),
            ("tools", tools_section, 40),
            ("subagents", make_conditional(svc, "subagents", SUBAGENTS_TEXT, "task", "fan_out"), 45),
            ("board", board_section, 60),
            ("memory", make_conditional(svc, "polis", MEMORY_TEXT, "memory_get", "memory_put"), 65),
        ]
        disabled = set(cfg.disable or [])
        for key, src, order in builtins:
            if key not in disabled:
                svc.add(key, src, order)
        for s in extra:
            if isinstance(s, dict) and s.get("key"):
                svc.add(str(s["key"]), str(s.get("text") or ""), s.get("order", 50))
        self.ctx.provide("system_prompt", svc)
