"""Context management: a token meter, log-based compaction and tool-output spill.

Service ``compaction`` (``polis.kernel.services.Compaction``).

Design
------
Long agent runs die in two ways: the conversation outgrows the model's
context window, or one tool result (a log, a big file, a test run) floods it
at once. This plugin handles both without breaking the harness invariant
that *what the model sees can be rebuilt from the session log*.

1. **Token meter.** ``count_tokens(messages, system)`` estimates tokens as
   ``ceil(chars / 4)`` over each message's content, its tool calls rendered
   as JSON, and a small per-message overhead. ``Config.tokenizer`` may name
   a callable (``"package.module:func"``, ``text -> int``) to replace the
   heuristic; if it cannot be imported or fails, the heuristic is used.

2. **Compaction is an event, not an edit.** The agent loop calls
   ``maybe_compact(agent, messages, system)`` before every model request.
   When the projection is above ``max_context_tokens * threshold`` the
   plugin reads the session's own event log, keeps the last ``keep_recent``
   messages, and summarises everything older (including any earlier
   summary) with ``ctx.llm.complete``. The cut is moved earlier so that an
   assistant message with tool calls is never separated from its tool
   results (providers reject orphan tool results). The summary is appended
   as a ``context/compaction`` event with ``{"summary", "through_seq",
   "tokens_before", "tokens_after"}``; the session projection
   (``polis.testing.project_messages``) then shows one summary message in
   place of every message with ``seq <= through_seq``. Nothing is deleted:
   the full history stays in the log for replay, audit and the UI.

   If the model call fails (or no ``llm`` is loaded, or it returns nothing)
   a mechanical summary is written instead: the earlier summary, the first
   line of every message, the files named in tool calls. Compaction never
   raises into the agent loop; at worst it returns the messages unchanged.

3. **Spill, not truncate.** A ``tools/post-execute`` waterfall listener
   writes any result longer than ``spill_chars`` to
   ``<workspace>/.polis/spill/<session>/<call_id>.txt`` and gives the model
   the head, the tail and the relative path, so it can page through the
   rest with ``read_file`` (offset/limit). ``data`` and ``is_error`` are
   kept; ``meta`` gains ``spilled_to`` (absolute path) and
   ``original_chars``. A large read of a spill file itself is clipped
   rather than spilled again.

Configuration (``Config``; for each numeric/limit field a global setting
``compaction.<field>`` applies when the row config leaves the default):
``max_context_tokens``, ``threshold``, ``keep_recent``, ``model_context``
(per-model limits, exact name or ``prefix*``; also read from setting
``compaction.model_context``), ``summary_model``, ``summary_max_tokens``,
``tokenizer``, ``spill_chars``, ``spill_head``, ``spill_tail``.

Events: listens to ``tools/post-execute``; emits ``context/compacted`` with
``(agent, info)`` where ``info`` has ``session_id, agent_id, through_seq,
tokens_before, tokens_after, fallback``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.services import ToolInvocation
from polis.kernel.types import (EV_ASSISTANT, EV_COMPACTION, EV_TOOL_RESULT, EV_USER, LLMRequest,
                                Message, ToolResult, Usage)

log = logging.getLogger("polis.plugins.compaction")

MESSAGE_EVENTS = (EV_USER, EV_ASSISTANT, EV_TOOL_RESULT)
PER_MESSAGE_OVERHEAD = 4  # role markers and separators, in tokens

SUMMARY_SYSTEM = (
    "You compress an AI agent's working conversation into a handoff summary. "
    "Another agent will continue the work from your summary alone."
)

SUMMARY_PROMPT = """Summarise the conversation below so the agent can continue the work with no other context.
This summary replaces the earlier conversation: anything you leave out is lost.

Write these sections as short bullet lists (leave a section out only if it would be empty):
## Goal - the user's request and the current objective
## Decisions - choices made, and why
## Files touched - every file path read, created or changed, and what changed
## Open TODOs - what is still to be done, in order
## Facts learned - results, errors, constraints and values discovered
## Current state - what was happening at the point the conversation was cut

Keep identifiers exactly as written (verbatim): file paths, task/lease/call/session ids, URLs,
commands, names, numbers and versions. Do not invent anything that is not in the conversation.
{previous}
<conversation>
{transcript}
</conversation>"""

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass
class Config:
    enabled: bool = True
    max_context_tokens: int = 128000
    threshold: float = 0.8
    keep_recent: int = 8
    model_context: dict = field(default_factory=dict)   # {"deepseek-chat": 64000, "gpt-4o*": 128000}
    summary_model: Optional[str] = None                 # None = the agent's model
    summary_max_tokens: int = 2000
    summary_message_chars: int = 4000                   # per-message cap inside the summary request
    tokenizer: Optional[str] = None                     # "pkg.module:func", text -> int
    spill: bool = True
    spill_chars: int = 20000
    spill_head: int = 4000
    spill_tail: int = 2000
    fallback_line_chars: int = 200
    fallback_max_chars: int = 12000


_DEFAULTS = {f.name: (f.default if f.default is not dataclasses.MISSING else f.default_factory())  # type: ignore[misc]
             for f in dataclasses.fields(Config)}


def _clip(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    half = max(n // 2, 1)
    return f"{text[:half]}\n...[{len(text) - 2 * half} chars omitted]...\n{text[-half:]}"


def _render(m: Message) -> str:
    """Text the token meter counts for one message (content + tool calls as JSON)."""
    parts = [m.content or ""]
    if m.tool_calls:
        parts.append(json.dumps([c.to_dict() for c in m.tool_calls], ensure_ascii=False, default=str))
    if m.tool_call_id:
        parts.append(m.tool_call_id)
    if m.name:
        parts.append(m.name)
    return "\n".join(p for p in parts if p)


class Compaction:
    """The ``compaction`` service."""

    def __init__(self, ctx: Any, config: Config):
        self.ctx = ctx
        self.config = config
        self._tokenizer: Optional[Callable[[str], int]] = None
        self._tokenizer_loaded = False
        self._locks: dict[str, list] = {}  # session id -> [lock, users]

    # -- settings -------------------------------------------------------------
    def _opt(self, name: str) -> Any:
        """Row config wins; a global setting applies where the row kept the default."""
        value = getattr(self.config, name)
        settings = self.ctx.get("settings")
        if settings is not None and value == _DEFAULTS.get(name):
            try:
                s = settings.get(f"compaction.{name}", None)
            except Exception:  # a broken settings service must not break compaction
                s = None
            if s is not None:
                return s
        return value

    def model_for(self, agent: Any) -> Optional[str]:
        spec = getattr(agent, "spec", None)
        model = getattr(spec, "model", None)
        if model:
            return model
        llm = self.ctx.get("llm")
        try:
            return getattr(llm, "default_model", None) if llm is not None else None
        except Exception:
            return None

    def context_limit(self, model: Optional[str] = None) -> int:
        """Max context tokens for ``model``: per-model map, then config/settings."""
        table: dict = {}
        settings = self.ctx.get("settings")
        if settings is not None:
            try:
                table.update(settings.get("compaction.model_context", None) or {})
            except Exception:
                pass
        table.update(self.config.model_context or {})
        if model:
            if model in table:
                return int(table[model])
            best = None
            for key, val in table.items():
                if key.endswith("*") and model.startswith(key[:-1]):
                    if best is None or len(key) > len(best[0]):
                        best = (key, val)
            if best is not None:
                return int(best[1])
        return int(self._opt("max_context_tokens"))

    def budget(self, agent: Any = None) -> int:
        return int(self.context_limit(self.model_for(agent)) * float(self._opt("threshold")))

    # -- token meter ------------------------------------------------------------
    def _load_tokenizer(self) -> Optional[Callable[[str], int]]:
        if not self._tokenizer_loaded:
            self._tokenizer_loaded = True
            path = self._opt("tokenizer")
            if path:
                try:
                    mod, _, attr = str(path).partition(":")
                    if not attr:
                        mod, _, attr = mod.rpartition(".")
                    self._tokenizer = getattr(importlib.import_module(mod), attr)
                except Exception:
                    log.warning("compaction: cannot load tokenizer %r; using chars/4", path)
        return self._tokenizer

    def count_text(self, text: str) -> int:
        tok = self._load_tokenizer()
        if tok is not None:
            try:
                return int(tok(text))
            except Exception:
                log.warning("compaction: tokenizer failed; using chars/4")
        return math.ceil(len(text) / 4)

    def count_tokens(self, messages: list[Message], system: str = "") -> int:
        total = self.count_text(system) if system else 0
        for m in messages:
            total += self.count_text(_render(m)) + PER_MESSAGE_OVERHEAD
        return total

    # -- compaction -------------------------------------------------------------
    async def maybe_compact(self, agent: Any, messages: list[Message], system: str = "") -> list[Message]:
        """Compact when ``messages`` exceed the budget; never raises."""
        try:
            if not self._opt("enabled"):
                return messages
            tokens = self.count_tokens(messages, system)
            if tokens <= self.budget(agent):
                return messages
            return await self.compact(agent, messages, system, tokens_before=tokens)
        except Exception:
            log.exception("compaction failed; continuing uncompacted")
            return messages

    async def compact(self, agent: Any, messages: Optional[list[Message]] = None, system: str = "",
                      keep_recent: Optional[int] = None, tokens_before: Optional[int] = None) -> list[Message]:
        """Compact now (also usable for a manual ``/compact``)."""
        session = getattr(agent, "session", None)
        if session is None or not hasattr(session, "events") or not hasattr(session, "append"):
            return await self._compact_list(agent, list(messages or []), system, keep_recent, tokens_before)
        sid = getattr(session, "id", "")
        entry = self._locks.setdefault(sid, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:  # one compaction per session at a time
                return await self._compact_session(agent, session, messages, system, keep_recent, tokens_before)
        finally:
            entry[1] -= 1
            if entry[1] == 0:
                self._locks.pop(sid, None)

    def _split(self, items: list[tuple[Any, Message]], keep: int) -> int:
        """Index of the first kept item; 0 means nothing can be summarised."""
        n = len(items)
        if n == 0:
            return 0
        keep = max(1, keep)
        if n <= keep:
            keep = max(1, n // 2)  # still over budget: keep fewer rather than overflow
        k = n - keep
        # never start the kept part with tool results whose call is being summarised
        while 0 < k < n and items[k][1].role == "tool":
            k -= 1
        return k

    async def _compact_session(self, agent: Any, session: Any, messages: Optional[list[Message]],
                               system: str, keep_recent: Optional[int],
                               tokens_before: Optional[int]) -> list[Message]:
        events = session.events()
        prev = None
        for e in events:
            if e.type == EV_COMPACTION:
                prev = e
        cut = int(prev.data.get("through_seq", 0)) if prev is not None else 0
        live = [(e.seq, Message.from_dict(e.data)) for e in events
                if e.type in MESSAGE_EVENTS and e.seq > cut]
        if tokens_before is None:
            tokens_before = self.count_tokens(messages if messages is not None else session.messages(), system)
        k = self._split(live, int(keep_recent if keep_recent is not None else self._opt("keep_recent")))
        if k <= 0:
            return session.messages() if messages is None else messages
        old = [m for _, m in live[:k]]
        previous = prev.data.get("summary") if prev is not None else None
        summary, fallback = await self._summarise(agent, old, previous)
        through = live[k - 1][0]
        kept = [m for _, m in live[k:]]
        projected = [Message("user", f"[Summary of the earlier conversation]\n{summary}")] + kept
        tokens_after = self.count_tokens(projected, system)
        session.append(EV_COMPACTION, {"summary": summary, "through_seq": through,
                                       "tokens_before": tokens_before, "tokens_after": tokens_after,
                                       "fallback": fallback, "summarised": len(old)})
        self.ctx.emit("context/compacted", agent, {
            "session_id": getattr(session, "id", ""), "agent_id": getattr(agent, "id", ""),
            "through_seq": through, "tokens_before": tokens_before, "tokens_after": tokens_after,
            "fallback": fallback})
        return session.messages()

    async def _compact_list(self, agent: Any, messages: list[Message], system: str,
                            keep_recent: Optional[int], tokens_before: Optional[int]) -> list[Message]:
        """No session log to write to: compact in memory only."""
        previous = None
        if messages and messages[0].meta.get("compaction"):
            previous, messages = messages[0].content, messages[1:]
        items = [(None, m) for m in messages]
        k = self._split(items, int(keep_recent if keep_recent is not None else self._opt("keep_recent")))
        if k <= 0:
            return messages if previous is None else [Message("user", previous, meta={"compaction": True})] + messages
        summary, fallback = await self._summarise(agent, messages[:k], previous)
        out = [Message("user", f"[Summary of the earlier conversation]\n{summary}",
                       meta={"compaction": True})] + messages[k:]
        self.ctx.emit("context/compacted", agent, {
            "session_id": "", "agent_id": getattr(agent, "id", ""), "through_seq": None,
            "tokens_before": tokens_before if tokens_before is not None else self.count_tokens(messages, system),
            "tokens_after": self.count_tokens(out, system), "fallback": fallback})
        return out

    def transcript(self, messages: list[Message]) -> str:
        cap = int(self._opt("summary_message_chars"))
        lines = []
        for m in messages:
            head = m.role if m.role != "tool" else f"tool {m.name or ''} ({m.tool_call_id or ''})".replace("  ", " ")
            body = _clip(m.content or "", cap)
            if m.tool_calls:
                calls = "; ".join(f"{c.name}({json.dumps(c.arguments, ensure_ascii=False, default=str)}) id={c.id}"
                                  for c in m.tool_calls)
                body = (body + "\n" if body else "") + f"[tool calls] {_clip(calls, cap)}"
            lines.append(f"[{head}]\n{body}")
        return "\n\n".join(lines)

    async def _summarise(self, agent: Any, old: list[Message], previous: Optional[str]) -> tuple[str, bool]:
        llm = self.ctx.get("llm")
        if llm is not None:
            prev_block = (f"\nThe conversation already began with this earlier summary; merge it in:\n"
                          f"<earlier-summary>\n{previous}\n</earlier-summary>\n") if previous else ""
            prompt = SUMMARY_PROMPT.format(previous=prev_block, transcript=self.transcript(old))
            model = self._opt("summary_model") or getattr(getattr(agent, "spec", None), "model", None)
            session = getattr(agent, "session", None)
            req = LLMRequest([Message("user", prompt)], [], model, SUMMARY_SYSTEM,
                             max_tokens=int(self._opt("summary_max_tokens")),
                             meta={"purpose": "compaction", "agent_id": getattr(agent, "id", ""),
                                   "session_id": getattr(session, "id", "")})
            try:
                resp = await llm.complete(req)
                text = (resp.message.content or "").strip()
                self._account(agent, resp)
                if text:
                    return text, False
                log.warning("compaction: empty summary from the model; using the mechanical summary")
            except Exception as exc:
                log.warning("compaction: summary call failed (%s); using the mechanical summary", exc)
        return self.mechanical_summary(old, previous), True

    def _account(self, agent: Any, resp: Any) -> None:
        usage = getattr(resp, "usage", None)
        if not isinstance(usage, Usage):
            return
        cost = self.ctx.get("cost")
        if cost is not None:
            try:
                usage = cost.record(getattr(agent, "id", "compaction"), resp.model or "", usage) or usage
            except Exception:
                log.debug("compaction: cost.record failed", exc_info=True)
        if isinstance(getattr(agent, "usage", None), Usage):
            try:
                agent.usage = agent.usage + usage
            except Exception:
                pass

    def mechanical_summary(self, old: list[Message], previous: Optional[str] = None) -> str:
        """A summary built without a model: first lines and the paths touched."""
        width = int(self._opt("fallback_line_chars"))
        limit = int(self._opt("fallback_max_chars"))
        lines: list[str] = []
        paths: list[str] = []
        for m in old:
            first = next((ln.strip() for ln in (m.content or "").splitlines() if ln.strip()), "")
            first = first[:width] + ("..." if len(first) > width else "")
            if m.tool_calls:
                calls = ", ".join(f"{c.name}({json.dumps(c.arguments, ensure_ascii=False, default=str)[:width]})"
                                  for c in m.tool_calls)
                first = (first + " " if first else "") + f"-> calls {calls}"
                for c in m.tool_calls:
                    for key in ("path", "file", "file_path", "filename", "target"):
                        v = c.arguments.get(key) if isinstance(c.arguments, dict) else None
                        if isinstance(v, str) and v not in paths:
                            paths.append(v)
            tag = m.role if m.role != "tool" else f"tool {m.name or ''}".strip()
            if first:
                lines.append(f"- {tag}: {first}")
        body = "\n".join(lines)
        if len(body) > limit:  # keep the most recent lines
            body = "...(older lines omitted)\n" + body[-limit:].split("\n", 1)[-1]
        out = ["This summary replaces the earlier conversation (mechanical summary; the model "
               "summary was unavailable)."]
        if previous:
            out.append(f"## Earlier summary\n{previous}")
        if paths:
            out.append("## Files touched\n" + "\n".join(f"- {p}" for p in paths))
        out.append("## Conversation (first line of each message)\n" + body)
        return "\n\n".join(out)

    # -- spill ------------------------------------------------------------------
    def _workspace(self, inv: ToolInvocation) -> str:
        ws = getattr(inv, "workspace", None) or getattr(getattr(inv, "agent", None), "workspace", None)
        if not ws:
            try:
                ws = getattr(self.ctx.root(), "workspace", None)
            except Exception:
                ws = None
        return os.path.abspath(ws or os.getcwd())

    def _is_spill_read(self, inv: ToolInvocation) -> bool:
        args = getattr(getattr(inv, "call", None), "arguments", None) or {}
        for v in args.values() if isinstance(args, dict) else ():
            if isinstance(v, str) and ".polis/spill/" in v.replace(os.sep, "/"):
                return True
        return False

    async def spill(self, inv: ToolInvocation, result: ToolResult) -> ToolResult:
        """Return ``result``, or a shortened copy pointing at the full output on disk."""
        if not isinstance(result, ToolResult) or not isinstance(result.content, str):
            return result
        limit = int(self._opt("spill_chars"))
        content = result.content
        if not self._opt("spill") or len(content) <= limit:
            return result
        head_n = max(0, int(self._opt("spill_head")))
        tail_n = max(0, int(self._opt("spill_tail")))
        if head_n + tail_n >= len(content):
            head_n, tail_n = limit // 2, limit // 4
        head, tail = content[:head_n], (content[-tail_n:] if tail_n else "")
        omitted = len(content) - len(head) - len(tail)
        meta = dict(result.meta or {})
        meta["original_chars"] = len(content)
        if self._is_spill_read(inv):  # paging a spill file: clip, never spill again
            note = (f"\n...[{omitted} chars omitted; read this file in smaller pieces with "
                    f"read_file using offset/limit]...\n")
            meta["truncated"] = True
            return ToolResult(head + note + tail, result.is_error, result.data, meta)
        ws = self._workspace(inv)
        agent = getattr(inv, "agent", None)
        sid = getattr(inv, "session_id", "") or getattr(getattr(agent, "session", None), "id", "") or "nosession"
        call_id = getattr(getattr(inv, "call", None), "id", "") or "call"
        rel = os.path.join(".polis", "spill", _SAFE.sub("_", str(sid)), _SAFE.sub("_", str(call_id)) + ".txt")
        path = os.path.join(ws, rel)
        try:
            await asyncio.to_thread(_write, path, content)
        except Exception as exc:
            log.warning("compaction: cannot spill to %s (%s); truncating", path, exc)
            note = f"\n...[{omitted} chars omitted; the full output could not be saved]...\n"
            meta["truncated"] = True
            return ToolResult(head + note + tail, result.is_error, result.data, meta)
        rel_display = rel.replace(os.sep, "/")
        note = (f"\n...[{omitted} chars omitted; full output saved to {rel_display}; "
                f"read it with read_file using offset/limit]...\n")
        meta["spilled_to"] = path
        return ToolResult(head + note + tail, result.is_error, result.data, meta)

    async def on_post_execute(self, pair: Any, nxt: Callable[[Any], Any]) -> Any:
        """``tools/post-execute`` waterfall listener: ``(inv, result)`` -> next."""
        try:
            inv, result = pair
        except (TypeError, ValueError):
            return await nxt(pair)
        try:
            new = await self.spill(inv, result)
        except Exception:
            log.exception("compaction: spill failed; passing the result through")
            new = result
        return await nxt((inv, new))


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", errors="replace") as f:
        f.write(content)
    os.replace(tmp, path)


class Plugin(_BasePlugin):
    name = "compaction"
    requires: tuple[str, ...] = ()
    provides = ("compaction",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.service = Compaction(self.ctx, cfg)
        self.ctx.provide("compaction", self.service)
        self.ctx.on("tools/post-execute", self.service.on_post_execute)
