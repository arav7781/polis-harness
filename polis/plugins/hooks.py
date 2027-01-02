"""Claude-Code-compatible shell hooks for the Polis harness.

Users attach shell commands to points of the agent lifecycle, exactly as in
Claude Code's ``settings.json``. A hook gets a JSON payload on stdin and
answers through its exit code and stdout:

* exit 0      continue. If stdout is a JSON object it may say
              ``{"decision": "block", "reason": "..."}``,
              ``{"continue": false, "stopReason": "..."}`` (end the run),
              ``{"additionalContext": "..."}`` (PostToolUse, UserPromptSubmit,
              SessionStart; also accepted under ``hookSpecificOutput``),
              and for PreToolUse ``hookSpecificOutput.permissionDecision ==
              "deny"`` (block) or ``hookSpecificOutput.updatedInput`` (rewrite
              the tool arguments). Plain, non-JSON stdout of UserPromptSubmit
              and SessionStart hooks is added as context, as in Claude Code.
* exit 2      block; stderr is the reason the model (or user) reads.
* other       non-blocking error: logged and emitted as ``hooks/error``.
* timeout     the process group is killed; treated as a non-blocking error.

Configuration (both are merged; config rows first)::

    [plugins.hooks.config.hooks]   # or settings: [hooks]
    PreToolUse = [{matcher = "shell|write_file", command = "./check.sh", timeout = 60}]

Accepted shapes per event: a flat list of ``{matcher, command, timeout}``
rows, or Claude Code's nested form ``[{matcher, hooks: [{type: "command",
command, timeout}]}]``. ``matcher`` is a regex that must match the whole tool
name (``re.fullmatch``); empty, missing or ``"*"`` matches every tool. It is
only consulted for PreToolUse/PostToolUse.

Wiring onto kernel events:

=================  ===========================================  =====================================
hook               event                                        effect of a block
=================  ===========================================  =====================================
PreToolUse         waterfall ``tools/pre-execute`` (inv)        raise ``ToolDenied(reason)``
PostToolUse        waterfall ``tools/post-execute`` (inv, res)  append ``\\n[hook] reason`` to result
SessionStart       serial ``agent/start``, depth 0, once/session  (context only)
UserPromptSubmit   serial ``agent/start``, depth 0              raise ``AgentStop("cancelled", reason)``
Stop/SubagentStop  bail ``agent/turn-stopping``                 return ``Message("user", reason)``
=================  ===========================================  =====================================

Stop continuations are capped at ``Config.max_stop_continuations`` per run
(counted in ``agent.meta["hooks.stop_continuations"]``, reset on every
``agent/start``); the payload carries ``stop_hook_active`` like Claude Code.
``SubagentStop`` replaces ``Stop`` for agents with ``depth > 0``.
``{"continue": false}`` from a tool hook marks the agent and the run ends
with ``AgentStop("cancelled", stopReason)`` at the next ``agent/pre-step``.

Context added by SessionStart/UserPromptSubmit hooks is kept per session and
shown through a ``system_prompt`` section (when that service exists), so the
session log is not edited behind the agent loop's back.

Hooks are trusted user configuration (like Claude Code): they run through the
shell with the caller's environment plus ``POLIS_SESSION_ID``,
``POLIS_AGENT``, ``POLIS_HOOK_EVENT`` and ``POLIS_PROJECT_DIR`` /
``CLAUDE_PROJECT_DIR``, in the workspace directory. Hooks of one event that
match run concurrently; a block from any of them wins.

Events emitted: ``hooks/ran`` (event_name, outcome dict) after every hook,
``hooks/error`` (event_name, outcome dict) on a non-blocking failure. Blocks
and errors are also appended to the agent's session as ``hooks/outcome``.

The plugin provides the ``hooks`` service (``HookRunner``) so other plugins
and tests can run hooks directly: ``await ctx.hooks.run(event, payload,
tool_name=None)``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import sys
from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Optional

from polis.kernel import AgentStop, Plugin as _BasePlugin, ToolDenied
from polis.kernel.types import Message, ToolResult
from polis.plugins._proc import exited

log = logging.getLogger("polis.plugins.hooks")

HOOK_EVENTS = ("PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop", "SubagentStop", "SessionStart")
TOOL_EVENTS = ("PreToolUse", "PostToolUse")
OUTPUT_CAP = 64 * 1024          # chars kept of a hook's stdout / stderr
PAYLOAD_RESULT_CAP = 100_000    # chars of tool_response content sent to a hook
META_STOPS = "hooks.stop_continuations"
META_STOP_REQUEST = "hooks.stop_requested"


# ---------------------------------------------------------------------------
# configuration


@dataclass
class HookSpec:
    event: str
    command: str
    matcher: str = ""
    timeout: float = 60.0

    def matches(self, tool_name: Optional[str]) -> bool:
        if self.event not in TOOL_EVENTS:
            return True
        m = (self.matcher or "").strip()
        if m in ("", "*"):
            return True
        if tool_name is None:
            return False
        try:
            return re.fullmatch(m, tool_name) is not None
        except re.error:
            return m == tool_name


def parse_hooks(table: Any, default_timeout: float = 60.0) -> list[HookSpec]:
    """Turn a ``{event: [rows]}`` table (flat or Claude Code nested) into specs.

    Unknown events and malformed rows are skipped with a warning."""
    out: list[HookSpec] = []
    if not isinstance(table, Mapping):
        return out
    for event, rows in table.items():
        if event not in HOOK_EVENTS:
            if event not in ("max_stop_continuations", "default_timeout", "enabled"):
                log.warning("hooks: unknown hook event %r ignored", event)
            continue
        if isinstance(rows, Mapping):
            rows = [rows]
        if not isinstance(rows, (list, tuple)):
            log.warning("hooks: %s must be a list", event)
            continue
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            matcher = str(row.get("matcher") or "")
            inner = row.get("hooks")
            entries = inner if isinstance(inner, (list, tuple)) else [row]
            for h in entries:
                if not isinstance(h, Mapping):
                    continue
                if h.get("type", "command") != "command":
                    log.warning("hooks: only type=command hooks are supported (got %r)", h.get("type"))
                    continue
                cmd = h.get("command")
                if not cmd or not isinstance(cmd, str):
                    continue
                try:
                    timeout = float(h.get("timeout") or row.get("timeout") or default_timeout)
                except (TypeError, ValueError):
                    timeout = default_timeout
                out.append(HookSpec(event, cmd, matcher, timeout))
    return out


# ---------------------------------------------------------------------------
# running one hook


@dataclass
class HookOutcome:
    """The result of one hook process."""
    event: str
    command: str
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: Optional[str] = None          # spawn failure, timeout, non-zero exit
    block: bool = False
    reason: str = ""
    stop: bool = False                   # {"continue": false}
    stop_reason: str = ""
    additional_context: str = ""
    updated_input: Optional[dict] = None
    output: Optional[dict] = None        # parsed stdout JSON

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("stdout", "stderr", "output")}
        d["stdout"] = self.stdout[:2000]
        d["stderr"] = self.stderr[:2000]
        return d


@dataclass
class Combined:
    """All matching hooks of one event folded together."""
    outcomes: list[HookOutcome] = field(default_factory=list)

    @property
    def block(self) -> bool:
        return any(o.block for o in self.outcomes)

    @property
    def reason(self) -> str:
        return "\n".join(o.reason for o in self.outcomes if o.block and o.reason)

    @property
    def stop(self) -> bool:
        return any(o.stop for o in self.outcomes)

    @property
    def stop_reason(self) -> str:
        return "\n".join(o.stop_reason for o in self.outcomes if o.stop and o.stop_reason)

    @property
    def additional_context(self) -> str:
        return "\n".join(o.additional_context for o in self.outcomes if o.additional_context)

    @property
    def updated_input(self) -> Optional[dict]:
        for o in self.outcomes:
            if o.updated_input is not None:
                return o.updated_input
        return None


def _interpret(o: HookOutcome) -> None:
    """Fill the decision fields of an outcome from exit code and stdout."""
    if o.timed_out or o.exit_code is None:
        return
    if o.exit_code == 2:
        o.block = True
        o.reason = o.stderr.strip() or f"blocked by hook: {o.command}"
        return
    if o.exit_code != 0:
        o.error = f"hook exited with code {o.exit_code}: {o.stderr.strip()[:500]}"
        return
    text = o.stdout.strip()
    data: Any = None
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    if not isinstance(data, dict):
        if text and o.event in ("UserPromptSubmit", "SessionStart"):
            o.additional_context = text
        return
    o.output = data
    spec = data.get("hookSpecificOutput") if isinstance(data.get("hookSpecificOutput"), dict) else {}
    if str(data.get("decision", "")).lower() == "block":
        o.block = True
        o.reason = str(data.get("reason") or f"blocked by hook: {o.command}")
    if str(spec.get("permissionDecision", "")).lower() == "deny":
        o.block = True
        o.reason = str(spec.get("permissionDecisionReason") or data.get("reason")
                       or f"denied by hook: {o.command}")
    if data.get("continue") is False:
        o.stop = True
        o.stop_reason = str(data.get("stopReason") or data.get("reason") or "stopped by hook")
    ctx_text = data.get("additionalContext") or spec.get("additionalContext")
    if ctx_text:
        o.additional_context = str(ctx_text)
    upd = spec.get("updatedInput", data.get("updatedInput"))
    if isinstance(upd, dict):
        o.updated_input = upd


def _kill(proc: asyncio.subprocess.Process) -> None:
    try:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def run_hook(spec: HookSpec, payload: dict, cwd: str, env: dict) -> HookOutcome:
    """Run one hook command with ``payload`` as JSON on stdin."""
    o = HookOutcome(spec.event, spec.command)
    data = json.dumps(payload, default=str, ensure_ascii=False).encode()
    kwargs: dict = {}
    if sys.platform != "win32":
        kwargs["start_new_session"] = True  # own process group, so a timeout kills children too
    try:
        proc = await asyncio.create_subprocess_shell(
            spec.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=cwd, env=env, **kwargs)
    except Exception as e:  # bad cwd, no shell ...
        o.error = f"could not start hook: {type(e).__name__}: {e}"
        return o
    try:
        out, err = await asyncio.wait_for(proc.communicate(data), timeout=spec.timeout)
    except asyncio.TimeoutError:
        _kill(proc)
        try:
            await asyncio.wait_for(exited(proc), timeout=5)
        except asyncio.TimeoutError:  # pragma: no cover
            pass
        o.timed_out = True
        o.error = f"hook timed out after {spec.timeout:g}s"
        return o
    except asyncio.CancelledError:
        _kill(proc)
        raise
    o.exit_code = proc.returncode
    o.stdout = out.decode(errors="replace")[:OUTPUT_CAP]
    o.stderr = err.decode(errors="replace")[:OUTPUT_CAP]
    _interpret(o)
    return o


# ---------------------------------------------------------------------------
# the service


class HookRunner:
    """Holds the configured hooks and runs the matching ones for an event."""

    def __init__(self, ctx: Any, specs: list[HookSpec]):
        self.ctx = ctx
        self.specs = specs

    def matching(self, event: str, tool_name: Optional[str] = None) -> list[HookSpec]:
        return [s for s in self.specs if s.event == event and s.matches(tool_name)]

    def has(self, event: str) -> bool:
        return any(s.event == event for s in self.specs)

    def _workspace(self, agent: Any = None, inv: Any = None) -> str:
        for cand in (getattr(inv, "workspace", None), getattr(agent, "workspace", None),
                     getattr(self.ctx.root(), "workspace", None)):
            if cand and os.path.isdir(cand):
                return os.path.abspath(cand)
        return os.getcwd()

    async def run(self, event: str, payload: dict, tool_name: Optional[str] = None,
                  agent: Any = None, inv: Any = None) -> Combined:
        specs = self.matching(event, tool_name)
        combined = Combined()
        if not specs:
            return combined
        cwd = self._workspace(agent, inv)
        session_id = str(payload.get("session_id") or "")
        agent_name = str(payload.get("agent") or "")
        full = {"cwd": cwd, **payload, "hook_event_name": event}
        env = dict(os.environ)
        env.update({"POLIS_SESSION_ID": session_id, "POLIS_AGENT": agent_name,
                    "POLIS_HOOK_EVENT": event, "POLIS_PROJECT_DIR": cwd, "CLAUDE_PROJECT_DIR": cwd})
        outcomes = await asyncio.gather(*(run_hook(s, full, cwd, env) for s in specs))
        session = getattr(agent, "session", None)
        for o in outcomes:
            combined.outcomes.append(o)
            self.ctx.emit("hooks/ran", event, o.to_dict())
            if o.error:
                log.warning("hook %s (%s) failed: %s", event, o.command, o.error)
                self.ctx.emit("hooks/error", event, o.to_dict())
            if (o.error or o.block or o.stop) and session is not None:
                try:
                    session.append("hooks/outcome", o.to_dict())
                except Exception:  # the log is best effort here
                    log.debug("could not log hook outcome", exc_info=True)
        return combined


def _agent_name(agent: Any) -> str:
    spec = getattr(agent, "spec", None)
    return str(getattr(spec, "name", "") or "")


def _session_id(agent: Any, inv: Any = None) -> str:
    sid = getattr(inv, "session_id", "") if inv is not None else ""
    if not sid:
        sid = getattr(getattr(agent, "session", None), "id", "") or ""
    return str(sid)


def _text(value: Any) -> str:
    if isinstance(value, Message):
        return value.content
    return "" if value is None else str(value)


# ---------------------------------------------------------------------------
# the plugin


class Plugin(_BasePlugin):
    name = "hooks"
    provides = ("hooks",)

    @dataclass
    class Config:
        hooks: dict = field(default_factory=dict)
        max_stop_continuations: int = 3
        default_timeout: float = 60.0
        use_settings: bool = True     # also read the settings section "hooks"

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Plugin.Config) else Plugin.Config(
            **(self.config if isinstance(self.config, dict) else {}))
        self.cfg = cfg
        specs = parse_hooks(cfg.hooks, cfg.default_timeout)
        settings = self.ctx.get("settings")
        if cfg.use_settings and settings is not None:
            try:
                table = settings.get("hooks", None)
            except Exception:
                table = None
            specs += parse_hooks(table, cfg.default_timeout)
        self.runner = HookRunner(self.ctx, specs)
        self._started_sessions: set[str] = set()
        self._session_context: dict[str, list[str]] = {}
        self.ctx.provide("hooks", self.runner)

        self.ctx.on("tools/pre-execute", self._pre_tool)
        self.ctx.on("tools/post-execute", self._post_tool)
        self.ctx.on("agent/start", self._agent_start)
        self.ctx.on("agent/pre-step", self._pre_step)
        self.ctx.on("agent/turn-stopping", self._turn_stopping)

        sp = self.ctx.get("system_prompt")
        if sp is not None and (self.runner.has("SessionStart") or self.runner.has("UserPromptSubmit")):
            try:
                self.ctx.effect(sp.add("hooks", self._prompt_section, 90))
            except Exception:
                log.debug("system_prompt.add failed; hook context will not be shown", exc_info=True)

    # -- helpers --------------------------------------------------------------
    def _prompt_section(self, agent: Any) -> str:
        notes = self._session_context.get(_session_id(agent))
        if not notes:
            return ""
        return "Context from hooks:\n" + "\n".join(notes)

    def _remember_context(self, agent: Any, text: str) -> None:
        if text:
            self._session_context.setdefault(_session_id(agent), []).append(text)

    def _base_payload(self, agent: Any, inv: Any = None) -> dict:
        return {"session_id": _session_id(agent, inv), "agent": _agent_name(agent),
                "agent_id": getattr(agent, "id", None), "depth": getattr(agent, "depth", 0) or 0}

    # -- tools ----------------------------------------------------------------
    async def _pre_tool(self, inv: Any, next: Any) -> Any:
        tool_name = inv.call.name
        if self.runner.matching("PreToolUse", tool_name):
            agent = inv.agent
            payload = self._base_payload(agent, inv)
            payload.update({"tool_name": tool_name, "tool_input": dict(inv.call.arguments or {}),
                            "tool_use_id": inv.call.id})
            res = await self.runner.run("PreToolUse", payload, tool_name, agent, inv)
            if res.stop:
                self._request_stop(agent, res.stop_reason)
                raise ToolDenied(res.stop_reason or "stopped by hook")
            if res.block:
                raise ToolDenied(res.reason or "blocked by PreToolUse hook")
            if res.updated_input is not None:
                inv.call.arguments = res.updated_input
        return await next(inv)

    async def _post_tool(self, value: Any, next: Any) -> Any:
        try:
            inv, result = value
        except (TypeError, ValueError):
            return await next(value)
        tool_name = inv.call.name
        if isinstance(result, ToolResult) and self.runner.matching("PostToolUse", tool_name):
            agent = inv.agent
            payload = self._base_payload(agent, inv)
            payload.update({
                "tool_name": tool_name, "tool_input": dict(inv.call.arguments or {}),
                "tool_use_id": inv.call.id,
                "tool_response": {"content": result.content[:PAYLOAD_RESULT_CAP],
                                  "is_error": result.is_error},
            })
            res = await self.runner.run("PostToolUse", payload, tool_name, agent, inv)
            notes = []
            if res.block:
                notes.append(res.reason or "blocked by PostToolUse hook")
            if res.additional_context:
                notes.append(res.additional_context)
            if res.stop:
                self._request_stop(agent, res.stop_reason)
                notes.append(res.stop_reason or "stopped by hook")
            if notes:
                meta = dict(result.meta)
                meta["hooks"] = {"blocked": res.block, "context": bool(res.additional_context)}
                result = ToolResult(result.content + "".join(f"\n[hook] {n}" for n in notes),
                                    result.is_error, result.data, meta)
        return await next((inv, result))

    def _request_stop(self, agent: Any, reason: str) -> None:
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict):
            meta[META_STOP_REQUEST] = reason or "stopped by hook"

    async def _pre_step(self, agent: Any, step: Any = None) -> None:
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict) and meta.get(META_STOP_REQUEST):
            raise AgentStop("cancelled", str(meta.pop(META_STOP_REQUEST)))

    # -- agent lifecycle --------------------------------------------------------
    async def _agent_start(self, agent: Any, input: Any = None) -> None:
        meta = getattr(agent, "meta", None)
        if isinstance(meta, dict):
            meta[META_STOPS] = 0
            meta.pop(META_STOP_REQUEST, None)
        if (getattr(agent, "depth", 0) or 0) > 0:
            return
        sid = _session_id(agent)
        if sid not in self._started_sessions:
            self._started_sessions.add(sid)
            if self.runner.has("SessionStart"):
                payload = self._base_payload(agent)
                payload["source"] = "startup"
                res = await self.runner.run("SessionStart", payload, agent=agent)
                self._remember_context(agent, res.additional_context)
                if res.stop:
                    raise AgentStop("cancelled", res.stop_reason or "stopped by SessionStart hook")
        if self.runner.has("UserPromptSubmit"):
            payload = self._base_payload(agent)
            payload["prompt"] = _text(input)
            res = await self.runner.run("UserPromptSubmit", payload, agent=agent)
            if res.stop:
                raise AgentStop("cancelled", res.stop_reason or "stopped by UserPromptSubmit hook")
            if res.block:
                raise AgentStop("cancelled", res.reason or "prompt blocked by hook")
            self._remember_context(agent, res.additional_context)

    async def _turn_stopping(self, agent: Any, response: Any = None) -> Optional[Message]:
        event = "SubagentStop" if (getattr(agent, "depth", 0) or 0) > 0 else "Stop"
        if not self.runner.has(event):
            return None
        meta = getattr(agent, "meta", None)
        if not isinstance(meta, dict):
            meta = {}
        count = int(meta.get(META_STOPS, 0) or 0)
        payload = self._base_payload(agent)
        msg = getattr(response, "message", None)
        payload["last_message"] = getattr(msg, "content", "") if msg is not None else _text(response)
        payload["stop_hook_active"] = count > 0
        res = await self.runner.run(event, payload, agent=agent)
        if res.stop or not res.block:
            return None
        if count >= max(0, int(self.cfg.max_stop_continuations)):
            log.info("hooks: %s continuation cap (%d) reached; letting the agent stop",
                     event, self.cfg.max_stop_continuations)
            self.ctx.emit("hooks/error", event, {"error": "max_stop_continuations reached",
                                                 "reason": res.reason})
            return None
        meta[META_STOPS] = count + 1
        return Message("user", res.reason or f"A {event} hook asked you to continue.")
