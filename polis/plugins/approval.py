"""Approval policy: decides whether a tool call may run (service ``approval``).

The tool pipeline asks ``await approval.check(ApprovalRequest)`` before every
handler runs. ``check`` always returns a final ``Decision`` (``allow`` or
``deny``); an intermediate ``ask`` is *resolved* here, never returned.

Decision order (first step that decides wins):

1. **Deny rules.** Every rule whose verdict is ``deny`` is tried first, so a
   deny can never be shadowed by an earlier allow. The built-in deny list
   (``Config.deny_rules``) blocks catastrophic shell commands such as
   ``rm -rf /``, fork bombs and ``mkfs``.
2. **Other rules** (``Config.rules`` then settings ``approval.rules``, then
   rules added with ``add_rule``), first match wins.
3. **Preset** of the requesting agent: ``read-only``, ``workspace-write``
   (default) or ``full-auto``, or any preset registered with
   ``register_preset``. Unknown preset names fall back to ``read-only``.

A rule is a dict ``{tool: glob, permission: glob, verdict: allow|deny|ask,
args_match: {key: regex}}``; missing fields match anything. ``args_match``
uses ``re.search`` on the argument (non-strings as JSON); every key must
match; the key ``"*"`` matches if *any* argument matches.

If the result is ``ask``: an "always allow" answer cached earlier for
``(tool, permission)`` allows; otherwise the asker set with
``set_asker(async fn(req) -> Decision)`` is awaited (asks are serialized so
prompts do not interleave). An asker answering ``Decision("allow",
by="always")`` is cached. With no asker (unattended runs) the call is denied
with ``"needs approval; run with --yes or approve in the UI"``, unless
``Config.assume_yes`` / settings ``approval.yes`` is set.

Which preset applies: ``set_preset_resolver(fn(req) -> str | None)`` wins;
otherwise the plugin remembers ``agent.id -> agent.spec.permission_preset``
from a pass-through ``tools/pre-execute`` listener (so it links requests to
agents without depending on the ``agents`` service); otherwise
``agents.get(agent_id)`` is tried if such a method exists; otherwise the
default preset (``Config.default_preset`` / settings
``approval.default_preset``).

Every final decision is emitted as ``emit("approval/decision", req, decision)``.
"""

from __future__ import annotations

import asyncio
import fnmatch
import inspect
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from polis.kernel import Context, KernelError, Plugin as BasePlugin
from polis.kernel.types import ApprovalRequest, Decision

log = logging.getLogger("polis.plugins.approval")

PERMISSIONS = ("read", "write", "exec", "network", "spawn", "memory", "board", "none")
VERDICTS = ("allow", "deny", "ask")
UNATTENDED_REASON = "needs approval; run with --yes or approve in the UI"

PRESETS: dict[str, dict[str, str]] = {
    "read-only": {"read": "allow", "none": "allow", "memory": "allow", "board": "allow",
                  "write": "deny", "exec": "deny", "network": "deny", "spawn": "deny"},
    "workspace-write": {"read": "allow", "write": "allow", "memory": "allow", "board": "allow",
                        "spawn": "allow", "none": "allow", "exec": "ask", "network": "ask"},
    "full-auto": {p: "allow" for p in PERMISSIONS},
}

# Commands no preset or rule may run. Matched against any argument of an
# exec tool (the shell tool's argument may be called command, cmd, argv ...).
_RM_ROOT = r"\brm\s+(?:-[^\s]+\s+|--[a-z-]+\s+)*-[^\s]*[rR][^\s]*\s+(?:--[a-z-]+\s+)*(?:/|/\*|~/?|\$HOME/?)(?:\s|$|;|&|\|)"
DEFAULT_DENY_RULES: list[dict] = [
    {"tool": "*", "permission": "exec", "verdict": "deny", "args_match": {"*": _RM_ROOT},
     "reason": "refusing to delete the filesystem root or home directory"},
    {"tool": "*", "permission": "exec", "verdict": "deny", "args_match": {"*": r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}"},
     "reason": "fork bomb"},
    {"tool": "*", "permission": "exec", "verdict": "deny", "args_match": {"*": r"\bmkfs(\.\w+)?\b"},
     "reason": "refusing to format a filesystem"},
    {"tool": "*", "permission": "exec", "verdict": "deny",
     "args_match": {"*": r"\bdd\b[^\n]*\bof=/dev/(sd|nvme|hd|xvd|vd|disk)"},
     "reason": "refusing to overwrite a block device"},
]

Asker = Callable[[ApprovalRequest], Awaitable[Decision]]
PresetResolver = Callable[[ApprovalRequest], Optional[str]]


@dataclass
class Rule:
    tool: str = "*"
    permission: str = "*"
    verdict: str = "ask"
    args_match: dict[str, "re.Pattern[str]"] = field(default_factory=dict)
    reason: str = ""
    source: str = ""

    @staticmethod
    def parse(d: dict, source: str) -> "Rule":
        if not isinstance(d, dict):
            raise KernelError(f"approval rule {source} must be a table, got {d!r}")
        verdict = d.get("verdict", "ask")
        if verdict not in VERDICTS:
            raise KernelError(f"approval rule {source}: verdict must be one of {VERDICTS}, got {verdict!r}")
        unknown = set(d) - {"tool", "permission", "verdict", "args_match", "reason"}
        if unknown:
            raise KernelError(f"approval rule {source}: unknown keys {sorted(unknown)}")
        try:
            args = {str(k): re.compile(str(v)) for k, v in (d.get("args_match") or {}).items()}
        except re.error as e:
            raise KernelError(f"approval rule {source}: bad regex: {e}") from None
        return Rule(str(d.get("tool", "*")), str(d.get("permission", "*")), verdict, args,
                    str(d.get("reason", "")), source)

    def matches(self, req: ApprovalRequest) -> bool:
        if not fnmatch.fnmatchcase(req.tool, self.tool):
            return False
        if not fnmatch.fnmatchcase(req.permission or "none", self.permission):
            return False
        args = req.arguments or {}
        for key, rx in self.args_match.items():
            if key == "*":
                if not any(rx.search(_as_text(v)) for v in args.values()):
                    return False
            elif key not in args or not rx.search(_as_text(args[key])):
                return False
        return True


def _as_text(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return " ".join(v)  # argv lists read like a command line
    try:
        return json.dumps(v, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(v)


class ApprovalService:
    """The ``approval`` service. Use the helpers directly in tests."""

    def __init__(self, default_preset: str = "workspace-write", rules: Optional[list[dict]] = None,
                 deny_rules: Optional[list[dict]] = None, assume_yes: bool = False,
                 ctx: Optional[Context] = None, max_remembered_agents: int = 10_000):
        self.ctx = ctx
        self.default_preset = default_preset
        self.assume_yes = assume_yes
        self.presets: dict[str, dict[str, str]] = {k: dict(v) for k, v in PRESETS.items()}
        self.rules: list[Rule] = []
        for i, r in enumerate(DEFAULT_DENY_RULES if deny_rules is None else deny_rules):
            self.rules.append(Rule.parse(r, f"deny_rules[{i}]"))
        for i, r in enumerate(rules or []):
            self.rules.append(Rule.parse(r, f"rules[{i}]"))
        self.always: set[tuple[str, str]] = set()
        self._asker: Optional[Asker] = None
        self._resolver: Optional[PresetResolver] = None
        self._agent_presets: "OrderedDict[str, str]" = OrderedDict()
        self._max_agents = max_remembered_agents
        self._ask_lock: Optional[asyncio.Lock] = None

    # -- configuration --------------------------------------------------------
    def set_asker(self, fn: Optional[Asker]) -> Callable[[], None]:
        """Install the callback that resolves "ask"; returns an undo function."""
        prev, self._asker = self._asker, fn

        def undo() -> None:
            if self._asker is fn:
                self._asker = prev
        return undo

    def set_preset_resolver(self, fn: Optional[PresetResolver]) -> Callable[[], None]:
        prev, self._resolver = self._resolver, fn

        def undo() -> None:
            if self._resolver is fn:
                self._resolver = prev
        return undo

    def add_rule(self, rule: dict, first: bool = False) -> Callable[[], None]:
        r = Rule.parse(rule, f"added[{len(self.rules)}]")
        if first:
            self.rules.insert(0, r)
        else:
            self.rules.append(r)

        def undo() -> None:
            if r in self.rules:
                self.rules.remove(r)
        return undo

    def register_preset(self, name: str, verdicts: dict[str, str]) -> Callable[[], None]:
        bad = {p: v for p, v in verdicts.items() if v not in VERDICTS}
        if bad:
            raise KernelError(f"preset {name!r}: bad verdicts {bad}")
        prev = self.presets.get(name)
        table = {p: "deny" for p in PERMISSIONS}
        table.update(verdicts)
        self.presets[name] = table

        def undo() -> None:
            if self.presets.get(name) is table:
                if prev is None:
                    del self.presets[name]
                else:
                    self.presets[name] = prev
        return undo

    def remember_agent(self, agent_id: str, preset: str) -> None:
        if not agent_id or not preset:
            return
        self._agent_presets[agent_id] = preset
        self._agent_presets.move_to_end(agent_id)
        while len(self._agent_presets) > self._max_agents:
            self._agent_presets.popitem(last=False)

    def forget_always(self) -> None:
        self.always.clear()

    # -- deciding -------------------------------------------------------------
    def preset_for(self, req: ApprovalRequest) -> str:
        if self._resolver is not None:
            try:
                name = self._resolver(req)
            except Exception:
                log.exception("approval preset resolver failed")
                name = None
            if name:
                return name
        if req.agent_id in self._agent_presets:
            return self._agent_presets[req.agent_id]
        agents = self.ctx.get("agents") if self.ctx is not None else None
        getter = getattr(agents, "get", None)
        if req.agent_id and callable(getter):
            try:
                agent = getter(req.agent_id)
                preset = getattr(getattr(agent, "spec", None), "permission_preset", None)
                if isinstance(preset, str) and preset:
                    return preset
            except Exception:  # an optional lookup must never break approval
                pass
        return self.default_preset

    def evaluate(self, req: ApprovalRequest) -> Decision:
        """The static verdict (may be "ask"), before the asker is consulted."""
        for r in self.rules:
            if r.verdict == "deny" and r.matches(req):
                return Decision("deny", r.reason or f"denied by rule {r.source}", f"rule:{r.source}")
        for r in self.rules:
            if r.verdict != "deny" and r.matches(req):
                return Decision(r.verdict, r.reason or f"rule {r.source}", f"rule:{r.source}")
        name = self.preset_for(req)
        table = self.presets.get(name)
        if table is None:
            log.warning("unknown permission preset %r; using read-only", name)
            name, table = "read-only", self.presets["read-only"]
        perm = req.permission or "none"
        verdict = table.get(perm, "deny")
        return Decision(verdict, f"preset {name}: {perm} is {verdict}", f"preset:{name}")

    async def check(self, req: ApprovalRequest) -> Decision:
        d = self.evaluate(req)
        if d.verdict == "ask":
            d = await self._resolve_ask(req, d)
        if self.ctx is not None:
            self.ctx.emit("approval/decision", req, d)
        return d

    async def _resolve_ask(self, req: ApprovalRequest, pending: Decision) -> Decision:
        key = (req.tool, req.permission or "none")
        if key in self.always:
            return Decision("allow", "always allowed earlier", "always")
        if self._asker is None:
            if self.assume_yes:
                return Decision("allow", "--yes", "yes")
            return Decision("deny", UNATTENDED_REASON, "unattended")
        if self._ask_lock is None:
            self._ask_lock = asyncio.Lock()
        async with self._ask_lock:
            if key in self.always:  # answered while we waited for the lock
                return Decision("allow", "always allowed earlier", "always")
            try:
                ans = self._asker(req)
                if inspect.isawaitable(ans):
                    ans = await ans
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.exception("approval asker failed")
                return Decision("deny", f"asker failed: {type(e).__name__}: {e}", "asker")
            if isinstance(ans, bool):
                ans = Decision("allow" if ans else "deny", "", "asker")
            if not isinstance(ans, Decision) or ans.verdict not in ("allow", "deny"):
                return Decision("deny", "asker gave no answer", "asker")
            if ans.verdict == "allow" and ans.by == "always":
                self.always.add(key)
            return Decision(ans.verdict, ans.reason or pending.reason, ans.by or "asker")


class Plugin(BasePlugin):
    name = "approval"
    provides = ("approval",)

    @dataclass
    class Config:
        default_preset: str = "workspace-write"
        rules: list = field(default_factory=list)
        deny_rules: Optional[list] = None   # None = the built-in deny list
        assume_yes: bool = False

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = self.Config()
        elif isinstance(cfg, dict):
            cfg = self.Config(**cfg)
        settings = self.ctx.get("settings")

        def setting(key: str, default: Any) -> Any:
            if settings is None:
                return default
            try:
                return settings.get(key, default)
            except Exception:
                return default

        rules = list(cfg.rules or []) + list(setting("approval.rules", None) or [])
        self.service = ApprovalService(
            default_preset=setting("approval.default_preset", None) or cfg.default_preset,
            rules=rules, deny_rules=cfg.deny_rules,
            assume_yes=bool(cfg.assume_yes or setting("approval.yes", False)), ctx=self.ctx)
        self.ctx.provide("approval", self.service)
        # Pass-through listener linking agent ids to their presets; runs first
        # so the mapping exists before the pipeline calls check().
        self.ctx.on("tools/pre-execute", self._remember, priority=1000)

    async def _remember(self, inv: Any, next: Callable[[Any], Awaitable[Any]]) -> Any:
        agent = getattr(inv, "agent", None)
        spec = getattr(agent, "spec", None)
        aid = getattr(agent, "id", None)
        preset = getattr(spec, "permission_preset", None)
        if isinstance(aid, str) and isinstance(preset, str):
            self.service.remember_agent(aid, preset)
        return await next(inv)
