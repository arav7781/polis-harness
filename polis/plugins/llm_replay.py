"""Record and replay model calls (wraps the existing ``llm`` service).

Loaded after a real provider, this plugin takes ``inner = ctx.llm`` and
provides its own ``llm`` with ``replace=True``; disposing it restores the
inner model. Modes (``Config.mode``):

* ``record``  call the inner model and append every exchange to the JSONL file
* ``replay``  answer only from the file; a request that was never recorded
              raises ``ReplayMiss`` naming the 3 closest recorded requests
* ``auto``    replay when recorded, otherwise call the inner model and record

The key of a request is the sha256 of the canonical JSON (sorted keys, no
whitespace) of ``model``, ``system``, the messages without their ``meta``
(meta is never sent to a model), and the tools' names and parameter schemas
(sorted by name; descriptions are left out so rewording a tool's help does
not invalidate a recording). ``meta`` of the request (agent ids, session
ids) is left out too, so a run with fresh random ids still replays.

Each JSONL line is ``{"key", "request": summary, "response": {"message",
"usage", "stop_reason", "model"}}``. When one key was recorded several times
(a nondeterministic model asked the same thing twice) the responses are
replayed in recorded order, the last one repeating.

Writes are serialised by a ``threading.Lock`` and each line is written with
one ``O_APPEND`` write, so concurrent agents (tasks or threads) never
interleave lines. Streaming is supported: a replayed response is re-chunked
into words; a recorded stream is passed through and its final response
recorded.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from polis.kernel import Plugin as _Plugin
from polis.kernel.types import LLMRequest, LLMResponse, Message, StreamChunk, Usage

__all__ = ["ReplayLLM", "ReplayMiss", "Plugin", "Config", "request_key", "request_summary"]

MODES = ("record", "replay", "auto")


class ReplayMiss(KeyError):
    """A request has no recording (replay mode)."""

    def __init__(self, key: str, summary: dict, closest: list[tuple[str, dict]], path: str):
        self.key = key
        self.summary = summary
        self.closest = closest
        self.path = path
        lines = [f"no recording for request {key[:16]} in {path}: {_summary_text(summary)}"]
        if closest:
            lines.append("closest recorded requests:")
            lines += [f"  {k[:16]}  {_summary_text(s)}" for k, s in closest]
        else:
            lines.append("the recording is empty")
        lines.append("re-record with mode='record' or mode='auto'")
        self.message = "\n".join(lines)
        super().__init__(self.message)

    def __str__(self) -> str:  # KeyError would repr() the message
        return self.message


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _message_for_key(m: Message) -> dict:
    d = m.to_dict()
    d.pop("meta", None)
    return d


def request_key(req: LLMRequest) -> str:
    payload = {
        "model": req.model,
        "system": req.system,
        "messages": [_message_for_key(m) for m in req.messages],
        "tools": sorted(({"name": t.name, "parameters": t.parameters} for t in req.tools),
                        key=lambda t: t["name"]),
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def request_summary(req: LLMRequest) -> dict:
    last = req.messages[-1] if req.messages else None
    last_text = ""
    if last is not None:
        last_text = last.content or " ".join(f"{c.name}({_canonical(c.arguments)})" for c in last.tool_calls)
    return {
        "model": req.model,
        "agent": req.meta.get("agent"),
        "n_messages": len(req.messages),
        "last_role": last.role if last else None,
        "last": " ".join(last_text.split())[:200],
        "first_user": next((" ".join(m.content.split())[:120] for m in req.messages if m.role == "user"), ""),
        "system": " ".join(req.system.split())[:120],
        "tools": sorted(t.name for t in req.tools),
    }


def _summary_text(s: dict) -> str:
    return (f"agent={s.get('agent')} model={s.get('model')} n={s.get('n_messages')} "
            f"tools={','.join(s.get('tools') or [])} first_user={s.get('first_user')!r} "
            f"last[{s.get('last_role')}]={s.get('last')!r}")


def _response_dict(resp: LLMResponse) -> dict:
    return {"message": resp.message.to_dict(), "usage": resp.usage.to_dict(),
            "stop_reason": resp.stop_reason, "model": resp.model}


def _response_from(d: dict) -> LLMResponse:
    u = d.get("usage") or {}
    usage = Usage(int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0)),
                  int(u.get("cached_tokens", 0)), float(u.get("cost", 0.0)))
    return LLMResponse(Message.from_dict(d["message"]), usage, d.get("stop_reason", "end_turn"),
                       d.get("model", ""))


class ReplayLLM:
    """``LLM`` that records to / replays from a JSONL file."""

    def __init__(self, inner: Any, path: str, mode: str = "auto"):
        if mode not in MODES:
            raise ValueError(f"llm_replay mode must be one of {MODES}, not {mode!r}")
        if inner is None and mode != "replay":
            raise ValueError(f"llm_replay mode {mode!r} needs an inner llm")
        self.inner = inner
        self.path = path
        self.mode = mode
        self._lock = threading.Lock()
        self._entries: dict[str, list[dict]] = {}   # key -> responses in recorded order
        self._summaries: dict[str, dict] = {}
        self._cursor: dict[str, int] = {}
        self.hits = 0
        self.misses = 0
        self.recorded = 0
        if mode != "record":
            self._load()

    @property
    def default_model(self) -> str:
        if self.inner is not None:
            return self.inner.default_model
        return "replay"

    # file -------------------------------------------------------------------
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    self._index(row["key"], row.get("request") or {}, row["response"])
                except (ValueError, KeyError) as e:  # a torn last line after a crash
                    raise ValueError(f"{self.path}:{n}: bad replay line: {e}") from None

    def _index(self, key: str, summary: dict, response: dict) -> None:
        self._entries.setdefault(key, []).append(response)
        self._summaries.setdefault(key, summary)

    def _append(self, key: str, summary: dict, resp: LLMResponse) -> None:
        row = {"key": key, "request": summary, "response": _response_dict(resp)}
        data = (_canonical(row) + "\n").encode("utf-8")
        with self._lock:
            d = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(d, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
            self._index(key, summary, row["response"])
            # the response just recorded is the one already returned for it
            self._cursor[key] = len(self._entries[key])
            self.recorded += 1

    # lookup -------------------------------------------------------------------
    def lookup(self, req: LLMRequest) -> Optional[LLMResponse]:
        key = request_key(req)
        with self._lock:
            entries = self._entries.get(key)
            if not entries:
                return None
            i = self._cursor.get(key, 0)
            self._cursor[key] = i + 1
            return _response_from(entries[min(i, len(entries) - 1)])

    def closest(self, req: LLMRequest, n: int = 3) -> list[tuple[str, dict]]:
        target = _summary_text(request_summary(req))
        with self._lock:
            items = list(self._summaries.items())
        scored = sorted(items, key=lambda kv: -difflib.SequenceMatcher(
            None, target, _summary_text(kv[1]), autojunk=False).ratio())
        return scored[:n]

    def _miss(self, req: LLMRequest) -> ReplayMiss:
        return ReplayMiss(request_key(req), request_summary(req), self.closest(req), self.path)

    # LLM protocol -----------------------------------------------------------
    async def complete(self, req: LLMRequest) -> LLMResponse:
        if self.mode != "record":
            hit = self.lookup(req)
            if hit is not None:
                self.hits += 1
                return hit
            self.misses += 1
            if self.mode == "replay":
                raise self._miss(req)
        key, summary = request_key(req), request_summary(req)
        resp = await self.inner.complete(req)
        self._append(key, summary, resp)
        return resp

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        if self.mode != "record":
            hit = self.lookup(req)
            if hit is not None:
                self.hits += 1
                for piece in re.findall(r"\s*\S+\s*", hit.message.content):
                    yield StreamChunk(text=piece)
                for c in hit.message.tool_calls:
                    yield StreamChunk(tool_call=c)
                yield StreamChunk(done=True, response=hit)
                return
            self.misses += 1
            if self.mode == "replay":
                raise self._miss(req)
        key, summary = request_key(req), request_summary(req)
        async for chunk in self.inner.stream(req):
            if chunk.done and chunk.response is not None:
                self._append(key, summary, chunk.response)
            yield chunk

    def stats(self) -> dict:
        return {"mode": self.mode, "path": self.path, "hits": self.hits, "misses": self.misses,
                "recorded": self.recorded, "keys": len(self._entries)}


@dataclass
class Config:
    mode: str = "auto"                     # record | replay | auto
    path: str = ".polis/replay/llm.jsonl"  # relative paths are under the workspace


class Plugin(_Plugin):
    name = "llm_replay"
    requires = ("llm",)
    provides = ("llm",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = Config()
        elif isinstance(cfg, dict):
            cfg = Config(**cfg)
        path = cfg.path
        if not os.path.isabs(path):
            base = getattr(self.ctx.root(), "workspace", None) or os.getcwd()
            path = os.path.join(base, path)
        self.inner = self.ctx.llm
        self.llm = ReplayLLM(self.inner, path, cfg.mode)
        self.ctx.provide("llm", self.llm, replace=True)
