"""Anthropic Messages API adapter: the ``llm`` service for Claude models.

Design
------
The harness speaks one neutral message shape (``polis.kernel.types``): a
system string, user/assistant/tool ``Message`` objects with ``ToolCall``s,
and ``ToolSpec`` JSON Schemas. This plugin is the translation layer to the
Anthropic Messages API (``POST /v1/messages``) and back, plus the transport
(retries, streaming). It is stdlib only: ``urllib`` run in a worker thread via
``asyncio.to_thread`` so the event loop never blocks.

Request mapping (``build_payload``):

* the system prompt (and any stray ``role="system"`` messages) becomes the
  top-level ``system`` list of text blocks;
* user / assistant messages become content blocks; an assistant's tool calls
  become ``tool_use`` blocks ``{id, name, input}``; empty assistant text is
  omitted;
* consecutive ``role="tool"`` messages are merged into ONE user message of
  ``tool_result`` blocks ``{tool_use_id, content, is_error}`` (the API wants
  all results of one assistant turn together); adjacent same-role turns are
  merged so roles alternate;
* the log is repaired so it is always valid for the API, which matters for
  a crash-safe harness that replays sessions after a crash or a compaction:
  a ``tool_use`` with no recorded result gets a synthetic error result, and a
  ``tool_result`` whose ``tool_use`` was compacted away becomes plain text;
* tools become ``{name, description, input_schema}``;
* prompt caching (``prompt_caching = true``): ``cache_control: ephemeral`` on
  the last system block and on the last tool definition, so the stable
  prefix (tools + system) is cached across the many steps and many agents
  that share it.

Response mapping (``parse_response`` / the streaming accumulator): text blocks
joined, ``tool_use`` -> ``ToolCall``, ``stop_reason`` mapped (``stop_sequence``
-> ``stop``), usage with cache reads and cache writes counted as input
(``cached_tokens`` = cache reads), thinking blocks kept in
``message.meta["thinking"]`` (``meta`` is never sent back to the model).

Transport: retries with exponential backoff on 429/500/502/503/504/529 and
connection errors, honouring ``retry-after``; failures raise ``LLMError``
(``status``, ``body``, ``retryable``). The API key comes from the
``credentials`` service, else the environment, and is looked up at call time:
a missing key is a clear ``LLMError`` at the first call, never a load error.
The key is never logged nor put into an exception.

Streaming (``stream``): parses the SSE events ``message_start``,
``content_block_start/delta/stop`` (``text_delta``, ``input_json_delta``
accumulated per block, thinking deltas), ``message_delta`` (stop reason,
usage), ``message_stop``; yields text ``StreamChunk``s, a chunk per tool call
once its input JSON is complete, and one final ``done`` chunk carrying the
full ``LLMResponse``. Every chunk is also emitted on ``llm/stream``.

Config (plugin row ``config`` or settings section ``[llm]``, settings win;
``[llm.anthropic]`` is more specific still): ``base_url``, ``model``,
``api_key_env``, ``anthropic_version``, ``max_tokens``, ``timeout``,
``max_retries``, ``backoff_base``, ``backoff_max``, ``extra_headers``,
``prompt_caching``, ``temperature``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import email.utils
import http.client
import json
import logging
import os
import random
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.types import (LLMRequest, LLMResponse, Message, StreamChunk, ToolCall, ToolSpec,
                                Usage)

log = logging.getLogger("polis.llm.anthropic")

RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_STOP_REASONS = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop",
    "pause_turn": "end_turn",
    "refusal": "stop",
}
_EMPTY_SCHEMA = {"type": "object", "properties": {}}


class LLMError(Exception):
    """A failed model call. ``status`` is the HTTP status (0 = no response,
    e.g. a connection error or a missing key); ``body`` the (truncated)
    response body; ``retryable`` whether trying again may help."""

    def __init__(self, status: int, body: str = "", retryable: bool = False,
                 message: Optional[str] = None):
        self.status = status
        self.body = body
        self.retryable = retryable
        super().__init__(message or _describe(status, body))


class MissingAPIKey(LLMError):
    pass


def _describe(status: int, body: str) -> str:
    detail = body
    try:
        err = json.loads(body).get("error") or {}
        detail = f"{err.get('type', 'error')}: {err.get('message', '')}"
    except Exception:
        pass
    return f"anthropic API error {status}: {detail[:500]}"


@dataclass
class Config:
    base_url: str = "https://api.anthropic.com"
    model: str = "claude-sonnet-5-6"
    api_key_env: str = "ANTHROPIC_API_KEY"
    anthropic_version: str = "2023-06-01"
    max_tokens: int = 8192
    timeout: float = 600.0
    max_retries: int = 4
    backoff_base: float = 0.5
    backoff_max: float = 30.0
    extra_headers: dict = field(default_factory=dict)
    prompt_caching: bool = True
    temperature: Optional[float] = None
    # Recent Claude models choose their own sampling and reject a temperature;
    # for model ids starting with one of these, temperature is never sent.
    no_temperature_prefixes: tuple = ("claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-fable-5")
    effort: Optional[str] = None   # "low" | "medium" | "high": sent as output_config.effort when set


# --------------------------------------------------------------------------
# request mapping
# --------------------------------------------------------------------------

def _text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def _tool_result_block(m: Message) -> dict:
    # the session log stores is_error next to the message; it reaches us in
    # meta (or as an attribute a session backend may set)
    is_error = bool((m.meta or {}).get("is_error") or getattr(m, "is_error", False))
    block: dict = {"type": "tool_result", "tool_use_id": m.tool_call_id or "",
                   "content": m.content if m.content else "(no output)"}
    if is_error:
        block["is_error"] = True
    return block


def map_messages(messages: list[Message]) -> tuple[list[str], list[dict]]:
    """Return (extra system texts, Anthropic messages)."""
    system_extra: list[str] = []
    turns: list[dict] = []   # {"role", "content": [blocks]}

    def push(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:
            prev = turns[-1]["content"]
            # tool_result blocks must come first in a user turn
            if role == "user" and any(b["type"] == "tool_result" for b in blocks):
                results = [b for b in blocks if b["type"] == "tool_result"]
                others = [b for b in blocks if b["type"] != "tool_result"]
                head = [b for b in prev if b["type"] == "tool_result"]
                tail = [b for b in prev if b["type"] != "tool_result"]
                turns[-1]["content"] = head + results + tail + others
            else:
                prev.extend(blocks)
        else:
            turns.append({"role": role, "content": list(blocks)})

    for m in messages:
        if m.role == "system":
            if m.content:
                system_extra.append(m.content)
        elif m.role == "user":
            push("user", [_text_block(m.content if m.content else "(empty)")])
        elif m.role == "assistant":
            blocks: list[dict] = []
            if m.content and m.content.strip():
                blocks.append(_text_block(m.content))
            for c in m.tool_calls:
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name,
                               "input": c.arguments if isinstance(c.arguments, dict) else {}})
            if not blocks:
                blocks.append(_text_block("(no content)"))
            push("assistant", blocks)
        elif m.role == "tool":
            push("user", [_tool_result_block(m)])
    return system_extra, _repair(turns)


def _repair(turns: list[dict]) -> list[dict]:
    """Make the turn list valid for the API: results pair with uses, first
    turn is a user turn."""
    out: list[dict] = []
    for i, t in enumerate(turns):
        if t["role"] == "user":
            prev_uses = set()
            if out and out[-1]["role"] == "assistant":
                prev_uses = {b["id"] for b in out[-1]["content"] if b["type"] == "tool_use"}
            content = []
            for b in t["content"]:
                if b["type"] == "tool_result" and b["tool_use_id"] not in prev_uses:
                    # its tool_use was compacted away or never logged
                    content.append(_text_block(f"[result of tool call {b['tool_use_id']}"
                                               f"{' (error)' if b.get('is_error') else ''}]\n"
                                               f"{_result_text(b)}"))
                else:
                    content.append(b)
            # keep tool_results first
            content = ([b for b in content if b["type"] == "tool_result"]
                       + [b for b in content if b["type"] != "tool_result"])
            t = {"role": "user", "content": content}
        out.append(t)
        # an assistant turn with tool uses must be followed by their results
        if t["role"] == "assistant":
            uses = [b["id"] for b in t["content"] if b["type"] == "tool_use"]
            nxt = turns[i + 1] if i + 1 < len(turns) else None
            if uses and nxt is not None:
                have = ({b.get("tool_use_id") for b in nxt["content"] if b["type"] == "tool_result"}
                        if nxt["role"] == "user" else set())
                missing = [u for u in uses if u not in have]
                if missing:
                    filler = [{"type": "tool_result", "tool_use_id": u, "is_error": True,
                               "content": "no result was recorded for this tool call"}
                              for u in missing]
                    if nxt["role"] == "user":
                        nxt["content"] = filler + nxt["content"]
                    else:
                        out.append({"role": "user", "content": filler})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [_text_block("(continue)")]})
    return out


def _result_text(block: dict) -> str:
    c = block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
    return str(c)


def map_tools(tools: list[ToolSpec]) -> list[dict]:
    out = []
    for t in tools:
        schema = t.parameters if isinstance(t.parameters, dict) and t.parameters else dict(_EMPTY_SCHEMA)
        if "type" not in schema:
            schema = {"type": "object", **schema}
        out.append({"name": t.name, "description": t.description or "", "input_schema": schema})
    return out


def build_payload(req: LLMRequest, cfg: Config, stream: bool = False) -> dict:
    """The JSON body for ``POST /v1/messages``."""
    system_extra, messages = map_messages(req.messages)
    texts = [s for s in [req.system, *system_extra] if s]
    payload: dict[str, Any] = {
        "model": req.model or cfg.model,
        "max_tokens": int(req.max_tokens or cfg.max_tokens),
        "messages": messages,
    }
    if texts:
        system = [_text_block(s) for s in texts]
        if cfg.prompt_caching:
            system[-1]["cache_control"] = {"type": "ephemeral"}
        payload["system"] = system
    if req.tools:
        tools = map_tools(req.tools)
        if cfg.prompt_caching and tools:
            tools[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = tools
    temperature = req.temperature if req.temperature is not None else cfg.temperature
    model_id = str(payload.get("model") or "")
    if temperature is not None and not model_id.startswith(tuple(cfg.no_temperature_prefixes)):
        payload["temperature"] = temperature
    if cfg.effort:
        payload["output_config"] = {"effort": cfg.effort}
    if req.stop:
        payload["stop_sequences"] = list(req.stop)
    if stream:
        payload["stream"] = True
    return payload


# --------------------------------------------------------------------------
# response mapping
# --------------------------------------------------------------------------

def map_usage(u: Optional[dict]) -> Usage:
    u = u or {}
    cache_read = int(u.get("cache_read_input_tokens") or 0)
    cache_write = int(u.get("cache_creation_input_tokens") or 0)
    return Usage(input_tokens=int(u.get("input_tokens") or 0) + cache_read + cache_write,
                 output_tokens=int(u.get("output_tokens") or 0),
                 cached_tokens=cache_read)


def map_stop_reason(reason: Optional[str], has_tools: bool) -> str:
    if reason is None:
        return "tool_use" if has_tools else "end_turn"
    return _STOP_REASONS.get(reason, "end_turn")


def _thinking_entry(block: dict) -> Optional[dict]:
    if block.get("type") == "thinking":
        return {"type": "thinking", "thinking": block.get("thinking", ""),
                "signature": block.get("signature", "")}
    if block.get("type") == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.get("data", "")}
    return None


def message_from_blocks(blocks: list[dict]) -> Message:
    texts: list[str] = []
    calls: list[ToolCall] = []
    thinking: list[dict] = []
    for b in blocks:
        t = b.get("type")
        if t == "text":
            texts.append(b.get("text", ""))
        elif t == "tool_use":
            inp = b.get("input")
            calls.append(ToolCall(b.get("id", ""), b.get("name", ""), inp if isinstance(inp, dict) else {}))
        else:
            th = _thinking_entry(b)
            if th is not None:
                thinking.append(th)
    meta: dict = {}
    if thinking:
        meta["thinking"] = thinking
    return Message("assistant", "".join(texts), calls, meta=meta)


def parse_response(data: dict, fallback_model: str = "") -> LLMResponse:
    msg = message_from_blocks(data.get("content") or [])
    if data.get("id"):
        msg.meta["provider_id"] = data["id"]
    return LLMResponse(msg, map_usage(data.get("usage")),
                       map_stop_reason(data.get("stop_reason"), bool(msg.tool_calls)),  # type: ignore[arg-type]
                       data.get("model") or fallback_model, raw=data)


# --------------------------------------------------------------------------
# transport
# --------------------------------------------------------------------------

def _is_loopback(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    return host in ("localhost", "::1") or host.startswith("127.")


def _retry_after(headers: Any) -> Optional[float]:
    if headers is None:
        return None
    for name in ("retry-after-ms", "retry-after"):
        v = headers.get(name)
        if v is None:
            continue
        try:
            secs = float(v)
            return secs / 1000.0 if name == "retry-after-ms" else secs
        except ValueError:
            try:
                when = email.utils.parsedate_to_datetime(v).timestamp()
                return max(0.0, when - time.time())
            except Exception:
                continue
    return None


class _Stream:
    """A blocking SSE reader over an open HTTP response."""

    def __init__(self, resp: Any):
        self.resp = resp

    def next_event(self) -> Optional[tuple[str, str]]:
        """Read one SSE event: (event name, data). None at end of stream."""
        event, data = "", []
        while True:
            raw = self.resp.readline()
            if not raw:
                return (event, "\n".join(data)) if data else None
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line:
                if data or event:
                    return event, "\n".join(data)
                continue
            if line.startswith(":"):
                continue
            k, _, v = line.partition(":")
            v = v[1:] if v.startswith(" ") else v
            if k == "event":
                event = v
            elif k == "data":
                data.append(v)

    def close(self) -> None:
        try:
            self.resp.close()
        except Exception:
            pass


class AnthropicLLM:
    """The ``llm`` service. Usable directly: ``AnthropicLLM(Config(...))``."""

    def __init__(self, config: Optional[Config] = None, credentials: Any = None,
                 ctx: Any = None, sleep: Any = None):
        self.config = config or Config()
        self.credentials = credentials
        self.ctx = ctx
        self._sleep = sleep or asyncio.sleep

    @property
    def default_model(self) -> str:
        return self.config.model

    # -- key and request ----------------------------------------------------
    def _api_key(self) -> str:
        name = self.config.api_key_env
        key: Optional[str] = None
        if self.credentials is not None:
            try:
                key = self.credentials.get(name)
            except Exception:
                key = None
        if not key:
            key = os.environ.get(name)
        if not key:
            raise MissingAPIKey(0, "", False,
                                f"Anthropic API key not found: set {name} in the environment or "
                                f"credentials (or point llm.api_key_env at another variable)")
        return key

    @property
    def endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        return base + ("/messages" if base.endswith("/v1") else "/v1/messages")

    def _headers(self, stream: bool) -> dict:
        h = {"content-type": "application/json",
             "anthropic-version": self.config.anthropic_version,
             "accept": "text/event-stream" if stream else "application/json",
             "user-agent": "polis-harness"}
        for k, v in (self.config.extra_headers or {}).items():
            h[str(k).lower()] = str(v)
        h["x-api-key"] = self._api_key()
        return h

    def _open(self, body: bytes, headers: dict) -> Any:
        """Blocking: open the POST. Returns the response or raises LLMError."""
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        handlers = [urllib.request.ProxyHandler({})] if _is_loopback(self.endpoint) else []
        opener = urllib.request.build_opener(*handlers)
        try:
            return opener.open(req, timeout=self.config.timeout)
        except urllib.error.HTTPError as e:
            try:
                text = e.read().decode("utf-8", "replace")
            except Exception:
                text = ""
            err = LLMError(e.code, text[:4000], e.code in RETRY_STATUSES)
            err.retry_after = _retry_after(e.headers)  # type: ignore[attr-defined]
            raise err from None
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError,
                socket.timeout, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise LLMError(0, "", True, f"anthropic API connection error: {type(e).__name__}: {reason}") from None

    async def _backoff(self, attempt: int, err: LLMError) -> None:
        ra = getattr(err, "retry_after", None)
        if ra is not None:
            delay = min(float(ra), self.config.backoff_max)
        else:
            delay = min(self.config.backoff_base * (2 ** attempt), self.config.backoff_max)
            delay *= 0.5 + random.random() / 2
        log.warning("anthropic call failed (%s); retry %d/%d in %.2fs",
                    err.status or "connection", attempt + 1, self.config.max_retries, delay)
        await self._sleep(delay)

    async def _post(self, payload: dict, stream: bool) -> Any:
        headers = self._headers(stream)  # raises MissingAPIKey before any I/O
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempt = 0
        while True:
            try:
                return await asyncio.to_thread(self._open, body, headers)
            except LLMError as e:
                if not e.retryable or attempt >= self.config.max_retries:
                    raise
                await self._backoff(attempt, e)
                attempt += 1

    # -- complete -----------------------------------------------------------
    async def complete(self, req: LLMRequest) -> LLMResponse:
        payload = build_payload(req, self.config)
        attempt = 0
        while True:
            resp = await self._post(payload, stream=False)
            try:
                raw = await asyncio.to_thread(resp.read)
            except (OSError, http.client.HTTPException) as e:
                err = LLMError(0, "", True, f"anthropic API read error: {e}")
                if attempt >= self.config.max_retries:
                    raise err from None
                await self._backoff(attempt, err)
                attempt += 1
                continue
            finally:
                resp.close()
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                raise LLMError(getattr(resp, "status", 200), raw[:4000].decode("utf-8", "replace"),
                               False, "anthropic API returned invalid JSON") from None
            if data.get("type") == "error":
                raise LLMError(getattr(resp, "status", 200), raw[:4000].decode("utf-8", "replace"), False)
            return parse_response(data, payload["model"])

    # -- stream -------------------------------------------------------------
    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        payload = build_payload(req, self.config, stream=True)
        attempt = 0
        while True:
            resp = await self._post(payload, stream=True)
            acc = _Accumulator(payload["model"])
            yielded = False
            sse = _Stream(resp)
            try:
                while True:
                    try:
                        ev = await asyncio.to_thread(sse.next_event)
                    except (OSError, http.client.HTTPException) as e:
                        raise LLMError(0, "", True, f"anthropic stream broken: {e}") from None
                    if ev is None:
                        break
                    for chunk in acc.feed(*ev):
                        yielded = True
                        self._emit(chunk, req)
                        yield chunk
                    if acc.finished:
                        break
                if not acc.finished and not acc.started:
                    raise LLMError(0, "", True, "anthropic stream ended before message_start")
                final = StreamChunk(done=True, response=acc.response())
                self._emit(final, req)
                yield final
                return
            except LLMError as e:
                if yielded or not e.retryable or attempt >= self.config.max_retries:
                    raise
                await self._backoff(attempt, e)
                attempt += 1
            finally:
                sse.close()

    def _emit(self, chunk: StreamChunk, req: LLMRequest) -> None:
        if self.ctx is not None:
            self.ctx.emit("llm/stream", chunk, req.meta)


class _Accumulator:
    """Folds Anthropic SSE events into chunks and a final LLMResponse."""

    def __init__(self, model: str):
        self.model = model
        self.started = False
        self.finished = False
        self.blocks: dict[int, dict] = {}
        self.json_parts: dict[int, list[str]] = {}
        self.usage: dict = {}
        self.stop_reason: Optional[str] = None
        self.message_id = ""

    def feed(self, event: str, data: str) -> list[StreamChunk]:
        if not data:
            return []
        try:
            ev = json.loads(data)
        except ValueError:
            return []
        kind = ev.get("type") or event
        out: list[StreamChunk] = []
        if kind == "message_start":
            self.started = True
            m = ev.get("message") or {}
            self.model = m.get("model") or self.model
            self.message_id = m.get("id", "")
            self.usage.update({k: v for k, v in (m.get("usage") or {}).items() if v is not None})
        elif kind == "content_block_start":
            i = int(ev.get("index", len(self.blocks)))
            block = dict(ev.get("content_block") or {})
            if block.get("type") == "tool_use":
                self.json_parts[i] = []
            self.blocks[i] = block
        elif kind == "content_block_delta":
            i = int(ev.get("index", 0))
            d = ev.get("delta") or {}
            block = self.blocks.setdefault(i, {"type": "text", "text": ""})
            dt = d.get("type")
            if dt == "text_delta":
                text = d.get("text", "")
                block["text"] = block.get("text", "") + text
                if text:
                    out.append(StreamChunk(text=text))
            elif dt == "input_json_delta":
                self.json_parts.setdefault(i, []).append(d.get("partial_json", ""))
            elif dt == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + d.get("thinking", "")
            elif dt == "signature_delta":
                block["signature"] = block.get("signature", "") + d.get("signature", "")
        elif kind == "content_block_stop":
            i = int(ev.get("index", 0))
            block = self.blocks.get(i)
            if block is not None and block.get("type") == "tool_use":
                text = "".join(self.json_parts.pop(i, []))
                if text.strip():
                    try:
                        block["input"] = json.loads(text)
                    except ValueError:
                        block["input"] = {"_raw": text}
                elif not isinstance(block.get("input"), dict):
                    block["input"] = {}
                inp = block["input"] if isinstance(block.get("input"), dict) else {}
                out.append(StreamChunk(tool_call=ToolCall(block.get("id", ""), block.get("name", ""), inp)))
        elif kind == "message_delta":
            d = ev.get("delta") or {}
            if d.get("stop_reason"):
                self.stop_reason = d["stop_reason"]
            self.usage.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
        elif kind == "message_stop":
            self.finished = True
        elif kind == "error":
            err = ev.get("error") or {}
            etype = err.get("type", "")
            status = {"overloaded_error": 529, "rate_limit_error": 429, "api_error": 500}.get(etype, 0)
            raise LLMError(status, data[:4000], etype in ("overloaded_error", "rate_limit_error", "api_error"))
        return out

    def response(self) -> LLMResponse:
        blocks = [self.blocks[i] for i in sorted(self.blocks)]
        raw = {"id": self.message_id, "type": "message", "role": "assistant", "model": self.model,
               "content": blocks, "stop_reason": self.stop_reason, "usage": dict(self.usage)}
        return parse_response(raw, self.model)


# --------------------------------------------------------------------------
# plugin
# --------------------------------------------------------------------------

def resolve_config(config: Any, settings: Any) -> Config:
    """Plugin config, overridden by settings ``[llm]`` then ``[llm.anthropic]``."""
    if isinstance(config, Config):
        base = dataclasses.asdict(config)
    elif isinstance(config, dict):
        base = dataclasses.asdict(Config())
        base.update({k: v for k, v in config.items() if k in base})
    else:
        base = dataclasses.asdict(Config())
    if settings is not None:
        try:
            section = dict(settings.section("llm") or {})
        except Exception:
            section = {}
        nested = section.get("anthropic") if isinstance(section.get("anthropic"), dict) else {}
        for src in (section, nested):
            for k, v in src.items():
                if k not in base:
                    continue
                if k == "extra_headers":
                    if isinstance(v, dict):
                        base[k] = {**base[k], **v}
                elif not isinstance(v, dict):
                    base[k] = v
    return Config(**base)


class Plugin(_BasePlugin):
    name = "llm_anthropic"
    provides = ("llm",)
    Config = Config

    def setup(self) -> None:
        cfg = resolve_config(self.config, self.ctx.get("settings"))
        impl = AnthropicLLM(cfg, credentials=_LazyCredentials(self.ctx), ctx=self.ctx)
        self.ctx.provide("llm", impl, replace=True)
        self.llm = impl


class _LazyCredentials:
    """Look the credentials service up at call time (it may load later)."""

    def __init__(self, ctx: Any):
        self.ctx = ctx

    def get(self, name: str) -> Optional[str]:
        creds = self.ctx.get("credentials")
        return creds.get(name) if creds is not None else None


__all__ = ["AnthropicLLM", "Config", "LLMError", "MissingAPIKey", "Plugin", "build_payload",
           "map_messages", "map_tools", "map_usage", "parse_response", "resolve_config"]
