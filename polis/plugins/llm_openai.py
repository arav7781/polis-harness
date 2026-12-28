"""OpenAI-compatible Chat Completions adapter (service ``llm``); DeepSeek by default.

Design
------
One small client, :class:`OpenAIChat`, speaks the ``/chat/completions``
wire format that DeepSeek, OpenAI, Ollama, vLLM, OpenRouter, LM Studio and
most gateways share. It depends on nothing but the standard library: the
blocking ``urllib`` calls run on a dedicated thread pool (``max_concurrency``
threads, so a swarm of agents does not starve ``asyncio.to_thread``'s small
default pool), behind an ``asyncio.Semaphore`` of the same size, so excess
requests wait in the event loop rather than piling up in the pool.

*Mapping.* An :class:`~polis.kernel.types.LLMRequest` becomes one JSON body:
the assembled system prompt first (``role: system``), then every message;
assistant tool calls become ``tool_calls`` entries whose ``arguments`` are a
JSON string, tool results become ``role: tool`` with ``tool_call_id``. The
response maps back to an :class:`~polis.kernel.types.LLMResponse`; tool call
arguments are parsed, and an argument string that is not a JSON object is
kept as ``{"_raw": text}`` so the tool pipeline reports the problem to the
model instead of the adapter crashing. DeepSeek's ``reasoning_content`` is
kept in ``message.meta["reasoning"]``; ``meta`` is never sent to a model, so
reasoning is never echoed back (DeepSeek rejects requests that include it).
Usage: ``input_tokens`` is ``prompt_tokens`` (cache hits *included*),
``cached_tokens`` is DeepSeek's ``prompt_cache_hit_tokens`` or OpenAI's
``prompt_tokens_details.cached_tokens``.

*Streaming.* ``stream(req)`` posts with ``"stream": true``; a pool thread
reads the response line by line and hands lines to the event loop through an
``asyncio.Queue``. Server-sent events are parsed (``data:`` lines, comments,
``[DONE]``); text deltas are yielded at once, tool call deltas are merged by
``index`` and yielded whole at the end, followed by exactly one ``done``
chunk carrying the full response. Every chunk is also announced with
``ctx.emit("llm/stream", chunk, req.meta)`` for UIs. With ``stream = true``
in config, ``complete()`` itself streams (so a UI sees tokens live) and
returns the final response.

*Failures.* :class:`LLMError` carries ``status``, ``body`` and
``retryable``. 429, 500, 502, 503, 504 and connection errors are retried
``max_retries`` times with exponential backoff and full jitter, honouring
``Retry-After``; 400/401/403/404 and other client errors are not. After our
own retries are exhausted the error is raised with ``retryable=False`` so an
outer loop does not multiply the retries. A stream that breaks after it has
started is not retried here (text was already delivered); it raises with
``retryable=True`` so the agent loop may decide.

*Secrets.* The key is resolved at the first call, not at load, so a harness
loads offline: the ``credentials`` service (when present) is asked for
``api_key_env``, then the process environment; for an ``api.openai.com``
base URL ``OPENAI_API_KEY`` is tried as a fallback. A missing key raises a
clear ``LLMError`` at call time. Loopback endpoints (Ollama on
``http://localhost:11434/v1``) need no key and bypass any HTTP proxy. The key
never appears in logs or errors: messages pass through a redactor (and the
``credentials`` service's own ``redact`` when it has one).

Config (plugin row ``config``; each key may also come from the settings
section ``[llm]``; the plugin row wins, then settings, then the default):

``base_url`` ("https://api.deepseek.com"), ``model`` ("deepseek-chat"),
``api_key_env`` ("DEEPSEEK_API_KEY"), ``api_key`` (literal; discouraged),
``require_key`` (None = auto: not required for loopback hosts), ``timeout``
(120 s, per socket operation), ``max_retries`` (4), ``retry_base_delay``
(0.5 s), ``retry_max_delay`` (30 s), ``extra_headers`` ({}), ``extra_body``
({} merged into every request body; ``req.meta["extra_body"]`` adds per
request), ``stream_usage`` (False: add ``stream_options.include_usage``),
``stream`` (False: make ``complete()`` stream), ``max_concurrency`` (64).
"""

from __future__ import annotations

import asyncio
import email.utils
import http.client
import ipaddress
import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from polis.kernel import Context, Plugin as _BasePlugin
from polis.kernel.types import (LLMRequest, LLMResponse, Message, StreamChunk, ToolCall, ToolSpec,
                                Usage, new_id)

log = logging.getLogger("polis.llm_openai")

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
DEFAULTS: dict[str, Any] = {
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-chat",
    "api_key_env": "DEEPSEEK_API_KEY",
    "api_key": None,
    "require_key": None,
    "timeout": 120.0,
    "max_retries": 4,
    "retry_base_delay": 0.5,
    "retry_max_delay": 30.0,
    "extra_headers": {},
    "extra_body": {},
    "stream_usage": False,
    "stream": False,
    "max_concurrency": 64,
}
_FINISH = {"stop": "end_turn", "tool_calls": "tool_use", "function_call": "tool_use",
           "length": "max_tokens", "content_filter": "stop"}
_MAX_BODY = 4000


class LLMError(Exception):
    """A model call failed. ``status`` is the HTTP status (None for
    connection or protocol errors), ``body`` the (redacted, truncated)
    response body, ``retryable`` whether a caller may usefully try again."""

    def __init__(self, message: str, status: Optional[int] = None, body: str = "",
                 retryable: bool = False, retry_after: Optional[float] = None):
        super().__init__(message)
        self.status = status
        self.body = body
        self.retryable = retryable
        self.retry_after = retry_after


# -- helpers -----------------------------------------------------------------

def _is_loopback(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint_url(base_url: str) -> str:
    """``{base_url}/chat/completions``, adding ``/v1`` to a bare host
    (DeepSeek serves both forms; OpenAI, Ollama and vLLM need ``/v1``)."""
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    parts = urllib.parse.urlsplit(base)
    host = (parts.hostname or "").lower()
    if parts.path in ("", "/") and not host.endswith("deepseek.com"):
        base += "/v1"
    return base + "/chat/completions"


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def parse_arguments(raw: Any) -> dict:
    """Tool call arguments from the wire: a JSON object string. Anything
    else is kept as ``{"_raw": text}`` for the tool pipeline to report."""
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    text = str(raw)
    if not text.strip():
        return {}
    try:
        val = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {"_raw": text}
    return val if isinstance(val, dict) else {"_raw": text}


def to_openai_messages(messages: list[Message], system: str = "") -> list[dict]:
    """Map kernel messages to Chat Completions messages. ``meta`` (and so
    DeepSeek reasoning) is never sent."""
    out: list[dict] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        if m.role == "assistant":
            d: dict[str, Any] = {"role": "assistant", "content": m.content}
            if m.tool_calls:
                d["content"] = m.content or None
                d["tool_calls"] = [{
                    "id": c.id, "type": "function",
                    "function": {"name": c.name,
                                 "arguments": json.dumps(c.arguments if isinstance(c.arguments, dict)
                                                         else {}, ensure_ascii=False)},
                } for c in m.tool_calls]
            out.append(d)
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content or ""})
        else:
            out.append({"role": m.role, "content": m.content or ""})
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict]:
    return [{"type": "function",
             "function": {"name": t.name, "description": t.description or "",
                          "parameters": t.parameters or {"type": "object", "properties": {}}}}
            for t in tools]


def parse_usage(u: Optional[dict]) -> Usage:
    if not isinstance(u, dict):
        return Usage()
    cached = u.get("prompt_cache_hit_tokens")
    if cached is None:
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return Usage(int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), int(cached or 0))


def _stop_reason(finish: Optional[str], has_tools: bool) -> str:
    if has_tools and finish in (None, "stop", "tool_calls", "function_call"):
        return "tool_use"  # some servers say "stop" with tool calls
    return _FINISH.get(finish or "stop", "end_turn")


def _tool_call(tc: dict) -> ToolCall:
    fn = tc.get("function") or {}
    return ToolCall(tc.get("id") or new_id("call"), fn.get("name") or "", parse_arguments(fn.get("arguments")))


def parse_response(data: dict, default_model: str = "") -> LLMResponse:
    """A Chat Completions JSON body -> LLMResponse."""
    if isinstance(data.get("error"), (dict, str)):
        err = data["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else err
        raise LLMError(f"model endpoint returned an error: {msg}", body=json.dumps(data)[:_MAX_BODY])
    choices = data.get("choices") or []
    if not choices:
        raise LLMError("model response has no choices", body=json.dumps(data)[:_MAX_BODY])
    choice = choices[0]
    m = choice.get("message") or {}
    calls = [_tool_call(tc) for tc in m.get("tool_calls") or []]
    meta: dict[str, Any] = {}
    if m.get("reasoning_content"):
        meta["reasoning"] = m["reasoning_content"]
    msg = Message("assistant", m.get("content") or "", calls, meta=meta)
    return LLMResponse(msg, parse_usage(data.get("usage")), _stop_reason(choice.get("finish_reason"), bool(calls)),
                       data.get("model") or default_model, raw=data)


class _StreamState:
    """Accumulates streamed chunks into one response."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict] = {}
        self.finish: Optional[str] = None
        self.usage: Optional[dict] = None
        self.model = ""

    def feed(self, data: dict) -> str:
        """Merge one chunk; return its text delta."""
        if isinstance(data.get("error"), (dict, str)):
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else err
            code = err.get("code") if isinstance(err, dict) else None
            raise LLMError(f"model stream returned an error: {msg}",
                           status=code if isinstance(code, int) else None,
                           body=json.dumps(data)[:_MAX_BODY])
        if data.get("usage"):
            self.usage = data["usage"]
        self.model = data.get("model") or self.model
        delta_text = ""
        for choice in data.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            if delta.get("content"):
                delta_text += delta["content"]
            if delta.get("reasoning_content"):
                self.reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                self._merge_call(tc)
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]
        if delta_text:
            self.text.append(delta_text)
        return delta_text

    def _merge_call(self, tc: dict) -> None:
        idx = tc.get("index")
        if not isinstance(idx, int):
            idx = next((i for i, c in self.calls.items() if tc.get("id") and c["id"] == tc.get("id")),
                       len(self.calls))
        slot = self.calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
        fn = tc.get("function") or {}
        repeat = bool(tc.get("id")) and tc.get("id") == slot["id"] and fn.get("name") == slot["name"]
        if tc.get("id"):
            slot["id"] = tc["id"]
        if fn.get("name") and not repeat:
            slot["name"] += fn["name"]
        args = fn.get("arguments")
        if args:
            slot["arguments"] += args if isinstance(args, str) else json.dumps(args)

    def tool_calls(self) -> list[ToolCall]:
        return [ToolCall(c["id"] or new_id("call"), c["name"], parse_arguments(c["arguments"]))
                for _, c in sorted(self.calls.items())]

    def response(self, default_model: str) -> LLMResponse:
        calls = self.tool_calls()
        meta = {"reasoning": "".join(self.reasoning)} if self.reasoning else {}
        msg = Message("assistant", "".join(self.text), calls, meta=meta)
        return LLMResponse(msg, parse_usage(self.usage), _stop_reason(self.finish, bool(calls)),
                           self.model or default_model,
                           raw={"streamed": True, "usage": self.usage, "finish_reason": self.finish})


# -- the client ----------------------------------------------------------------

@dataclass
class ClientOptions:
    base_url: str = DEFAULTS["base_url"]
    model: str = DEFAULTS["model"]
    api_key_env: str = DEFAULTS["api_key_env"]
    api_key: Optional[str] = None
    require_key: Optional[bool] = None
    timeout: float = DEFAULTS["timeout"]
    max_retries: int = DEFAULTS["max_retries"]
    retry_base_delay: float = DEFAULTS["retry_base_delay"]
    retry_max_delay: float = DEFAULTS["retry_max_delay"]
    extra_headers: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)
    stream_usage: bool = False
    stream: bool = False
    max_concurrency: int = DEFAULTS["max_concurrency"]


class OpenAIChat:
    """The ``llm`` service. Usable directly: ``OpenAIChat(ClientOptions(...))``."""

    def __init__(self, options: Optional[ClientOptions] = None, *,
                 credentials: Any = None, emit: Optional[Callable[..., None]] = None):
        self.options = options or ClientOptions()
        self.credentials = credentials
        self._emit = emit
        self._pool: Optional[ThreadPoolExecutor] = None
        self._sem: Optional[asyncio.Semaphore] = None
        self._sem_loop: Any = None
        self._lock = threading.Lock()
        self._known_secrets: set[str] = set()
        self.sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep  # tests replace this
        self.configure(self.options)

    # -- configuration ------------------------------------------------------
    def configure(self, options: ClientOptions) -> None:
        self.options = options
        self.url = endpoint_url(options.base_url)
        handlers: list[Any] = [urllib.request.ProxyHandler({})] if _is_loopback(self.url) else []
        self._opener = urllib.request.build_opener(*handlers)
        if options.api_key:
            self._known_secrets.add(options.api_key)

    @property
    def default_model(self) -> str:
        return self.options.model

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    # -- secrets ------------------------------------------------------------
    def _key_names(self) -> list[str]:
        names = [self.options.api_key_env] if self.options.api_key_env else []
        host = (urllib.parse.urlsplit(self.url).hostname or "").lower()
        if host.endswith("openai.com") and "OPENAI_API_KEY" not in names:
            names.append("OPENAI_API_KEY")
        return names

    def api_key(self) -> Optional[str]:
        key = self.options.api_key
        names = self._key_names()
        for name in names:
            if key:
                break
            if self.credentials is not None:
                try:
                    key = self.credentials.get(name)
                except Exception:  # a broken credentials store must not leak or crash
                    key = None
            if not key:
                key = os.environ.get(name)
        if key:
            self._known_secrets.add(key)
            return key
        required = self.options.require_key
        if required is None:
            required = not _is_loopback(self.url)
        if required:
            raise LLMError(
                f"no API key for {urllib.parse.urlsplit(self.url).netloc}: set "
                + " or ".join(names or ["llm.api_key_env"])
                + " in the environment or the credentials file (~/.polis/credentials.toml)",
                retryable=False)
        return None

    def redact(self, text: str) -> str:
        text = re.sub(r"(?i)(authorization\s*[:=]\s*)(bearer\s+)?\S+", r"\1\2***", text)
        text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}", "Bearer ***", text)
        for s in self._known_secrets:
            if s and len(s) >= 4:
                text = text.replace(s, "***")
        red = getattr(self.credentials, "redact", None)
        if callable(red):
            try:
                text = red(text)
            except Exception:
                pass
        return text

    # -- request building ---------------------------------------------------
    def build_body(self, req: LLMRequest, stream: bool = False) -> dict:
        body: dict[str, Any] = {"model": req.model or self.options.model,
                                "messages": to_openai_messages(req.messages, req.system)}
        if req.tools:
            body["tools"] = to_openai_tools(req.tools)
        if req.temperature is not None:
            body["temperature"] = req.temperature
        if req.max_tokens is not None:
            body["max_tokens"] = req.max_tokens
        if req.stop:
            body["stop"] = list(req.stop)
        if stream:
            body["stream"] = True
            if self.options.stream_usage:
                body["stream_options"] = {"include_usage": True}
        body.update(self.options.extra_body or {})
        extra = (req.meta or {}).get("extra_body")
        if isinstance(extra, dict):
            body.update(extra)
        return body

    def _headers(self, stream: bool) -> dict:
        h = {"Content-Type": "application/json",
             "Accept": "text/event-stream" if stream else "application/json",
             "User-Agent": "polis-harness"}
        key = self.api_key()
        if key:
            h["Authorization"] = f"Bearer {key}"
        h.update({str(k): str(v) for k, v in (self.options.extra_headers or {}).items()})
        return h

    # -- concurrency --------------------------------------------------------
    def _executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=max(1, int(self.options.max_concurrency)),
                                                thread_name_prefix="polis-llm")
            return self._pool

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(max(1, int(self.options.max_concurrency)))
            self._sem_loop = loop
        return self._sem

    async def _in_thread(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._executor(), fn, *args)

    # -- HTTP ---------------------------------------------------------------
    def _open(self, body: bytes, headers: dict) -> Any:
        """Blocking: POST and return the open response, or raise LLMError."""
        request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            return self._opener.open(request, timeout=self.options.timeout)
        except urllib.error.HTTPError as e:
            try:
                raw = e.read().decode("utf-8", "replace")
            except Exception:
                raw = ""
            finally:
                try:
                    e.close()
                except Exception:
                    pass
            detail = raw
            try:
                j = json.loads(raw)
                err = j.get("error") if isinstance(j, dict) else None
                if isinstance(err, dict) and err.get("message"):
                    detail = err["message"]
                elif isinstance(err, str):
                    detail = err
            except (json.JSONDecodeError, ValueError):
                pass
            retry_after = _parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
            raise LLMError(self.redact(f"HTTP {e.code} from {self.url}: {detail[:500]}"), status=e.code,
                           body=self.redact(raw[:_MAX_BODY]), retryable=e.code in RETRY_STATUS,
                           retry_after=retry_after) from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            reason = getattr(e, "reason", e)
            raise LLMError(self.redact(f"cannot reach {self.url}: {type(e).__name__}: {reason}"),
                           retryable=True) from None

    def _post_json(self, body: bytes, headers: dict) -> dict:
        resp = self._open(body, headers)
        try:
            raw = resp.read()
        except (http.client.HTTPException, OSError) as e:
            raise LLMError(self.redact(f"connection to {self.url} broke: {type(e).__name__}: {e}"),
                           retryable=True) from None
        finally:
            resp.close()
        text = raw.decode("utf-8", "replace")
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            raise LLMError(self.redact(f"{self.url} did not return JSON (is base_url right?)"),
                           status=getattr(resp, "status", None), body=self.redact(text[:_MAX_BODY])) from None
        if not isinstance(data, dict):
            raise LLMError(f"{self.url} returned a non-object JSON body", body=self.redact(text[:_MAX_BODY]))
        return data

    def _delay(self, attempt: int, err: LLMError) -> float:
        cap = float(self.options.retry_max_delay)
        if err.retry_after is not None:
            return min(err.retry_after, max(cap, 60.0))
        expo = min(cap, float(self.options.retry_base_delay) * (2 ** attempt))
        return random.uniform(expo / 2, expo)  # jittered: never all at once

    async def _with_retries(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        attempt = 0
        while True:
            try:
                return await fn()
            except LLMError as e:
                if not e.retryable or attempt >= int(self.options.max_retries):
                    if e.retryable:
                        e.retryable = False  # we already retried; do not multiply retries upstream
                        e.args = (f"{e.args[0]} (after {attempt + 1} attempts)",)
                    raise
                delay = self._delay(attempt, e)
                log.warning("llm request failed (%s); retry %d/%d in %.2fs", e.status or "connection",
                            attempt + 1, self.options.max_retries, delay)
                attempt += 1
                await self.sleep(delay)

    # -- LLM protocol -------------------------------------------------------
    async def complete(self, req: LLMRequest) -> LLMResponse:
        if self.options.stream:
            final: Optional[LLMResponse] = None
            async for chunk in self.stream(req):
                if chunk.done:
                    final = chunk.response
            assert final is not None
            return final
        headers = self._headers(stream=False)  # raises on a missing key, before any I/O
        payload = json.dumps(self.build_body(req), ensure_ascii=False).encode("utf-8")
        log.debug("POST %s model=%s messages=%d", self.url, req.model or self.options.model, len(req.messages))
        async with self._semaphore():
            data = await self._with_retries(lambda: self._in_thread(self._post_json, payload, headers))
        return parse_response(data, req.model or self.options.model)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        headers = self._headers(stream=True)
        payload = json.dumps(self.build_body(req, stream=True), ensure_ascii=False).encode("utf-8")
        model = req.model or self.options.model
        async with self._semaphore():
            resp = await self._with_retries(lambda: self._in_thread(self._open, payload, headers))
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            stop = threading.Event()

            def put(item: tuple) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:  # loop closed
                    stop.set()

            def pump() -> None:
                try:
                    for raw in resp:
                        if stop.is_set():
                            break
                        put(("line", raw.decode("utf-8", "replace").rstrip("\r\n")))
                    put(("end", None))
                except BaseException as e:  # noqa: BLE001 - forwarded to the loop
                    put(("error", e))
                finally:
                    try:
                        resp.close()
                    except Exception:
                        pass

            fut = loop.run_in_executor(self._executor(), pump)
            state = _StreamState()
            buf: list[str] = []
            try:
                done = False
                while not done:
                    kind, val = await queue.get()
                    if kind == "error":
                        if isinstance(val, LLMError):
                            raise val
                        raise LLMError(self.redact(f"stream from {self.url} broke: {type(val).__name__}: {val}"),
                                       retryable=True)
                    if kind == "end":
                        events = ["\n".join(buf)] if buf else []
                        buf = []
                        done = True
                    else:
                        events = self._sse_line(val, buf)
                    for ev in events:
                        if ev.strip() == "[DONE]":
                            done = True
                            break
                        try:
                            data = json.loads(ev)
                        except (json.JSONDecodeError, ValueError):
                            log.debug("ignoring a non-JSON stream event")
                            continue
                        if not isinstance(data, dict):
                            continue
                        text = state.feed(data)
                        if text:
                            chunk = StreamChunk(text=text)
                            self._announce(chunk, req)
                            yield chunk
            finally:
                stop.set()
                if not fut.done():
                    try:
                        resp.close()  # unblocks the reader on most platforms
                    except Exception:
                        pass
        response = state.response(model)
        for call in response.message.tool_calls:
            chunk = StreamChunk(tool_call=call)
            self._announce(chunk, req)
            yield chunk
        final = StreamChunk(done=True, response=response)
        self._announce(final, req)
        yield final

    @staticmethod
    def _sse_line(line: str, buf: list[str]) -> list[str]:
        """Feed one SSE line; return complete event payloads."""
        if line == "":
            if buf:
                ev = "\n".join(buf)
                buf.clear()
                return [ev]
            return []
        if line.startswith(":"):
            return []  # comment / keep-alive
        if line.startswith("data:"):
            payload = line[5:]
            buf.append(payload[1:] if payload.startswith(" ") else payload)
            joined = "\n".join(buf)
            if joined.strip() == "[DONE]":
                buf.clear()
                return [joined]
            try:  # servers that omit the blank separator still work
                json.loads(joined)
            except (json.JSONDecodeError, ValueError):
                return []
            buf.clear()
            return [joined]
        return []  # event:, id:, retry: lines are not used by chat completions

    def _announce(self, chunk: StreamChunk, req: LLMRequest) -> None:
        if self._emit is not None:
            try:
                self._emit("llm/stream", chunk, req.meta)
            except Exception:
                log.exception("llm/stream listener failed")


# -- the plugin ------------------------------------------------------------------

@dataclass
class Config:
    """Unset (None) keys fall back to settings ``[llm]``, then the defaults."""
    base_url: Optional[str] = None
    model: Optional[str] = None
    api_key_env: Optional[str] = None
    api_key: Optional[str] = None
    require_key: Optional[bool] = None
    timeout: Optional[float] = None
    max_retries: Optional[int] = None
    retry_base_delay: Optional[float] = None
    retry_max_delay: Optional[float] = None
    extra_headers: Optional[dict] = None
    extra_body: Optional[dict] = None
    stream_usage: Optional[bool] = None
    stream: Optional[bool] = None
    max_concurrency: Optional[int] = None


def resolve_options(config: Any, settings_section: Optional[dict] = None) -> ClientOptions:
    """Plugin config wins, then the settings section, then the defaults."""
    if isinstance(config, dict):
        cfg = dict(config)
    elif config is not None:
        cfg = {f.name: getattr(config, f.name) for f in fields(config)}
    else:
        cfg = {}
    section = settings_section if isinstance(settings_section, dict) else {}
    values: dict[str, Any] = {}
    for f in fields(ClientOptions):
        v = cfg.get(f.name)
        if v is None:
            v = section.get(f.name)
        if v is None:
            v = DEFAULTS.get(f.name)
            if isinstance(v, dict):
                v = dict(v)
        values[f.name] = v
    return ClientOptions(**values)


class Plugin(_BasePlugin):
    name = "llm_openai"
    provides = ("llm",)
    Config = Config

    def _section(self) -> dict:
        settings = self.ctx.get("settings")
        if settings is None:
            return {}
        try:
            sec = settings.section("llm")
        except Exception:
            return {}
        return sec if isinstance(sec, dict) else {}

    def setup(self) -> None:
        ctx: Context = self.ctx
        self.client = OpenAIChat(resolve_options(self.config, self._section()),
                                 credentials=ctx.get("credentials"), emit=ctx.emit)
        ctx.provide("llm", self.client)
        ctx.effect(self.client.close)

        def on_settings(key: Any, value: Any = None) -> None:
            if isinstance(key, str) and (key == "llm" or key.startswith("llm.")):
                self.client.configure(resolve_options(self.config, self._section()))
        ctx.on("settings/changed", on_settings)
