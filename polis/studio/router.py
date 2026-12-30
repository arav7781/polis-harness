"""The routing LLM: one ``llm`` service over every connection a person made.

Design
------
An agent node in a Studio flow names its model as a *ref*,
``"<connection_id>/<model_id>"`` (``"conn_1a2b3c4d/gpt-4.1-mini"``,
``"conn_9f8e7d6c/anthropic.claude-sonnet-5-6"``). :class:`RouterLLM`
implements the kernel :class:`~polis.kernel.services.LLM` protocol: it looks
the connection up (:class:`~polis.studio.connections.Connections`), takes its
secrets from the vault, and speaks that provider's wire protocol. So one
harness can run a swarm where each agent uses a different provider, and the
agent loop never knows.

A bare model id (``"gpt-4.1-mini"``) goes to the connection of
``default_model`` when that is a ref, or to the only connection there is.
Model ids may themselves contain ``/`` (OpenRouter's ``openai/gpt-4o``): the
part before the first ``/`` is a connection only if it looks like one.

Wire protocols, by the provider's ``style``:

* ``openai``: ``POST {base}/chat/completions`` with ``Authorization: Bearer``
  (also every OpenAI-compatible provider, Ollama and LM Studio);
* ``gemini``: the same, on Gemini's OpenAI-compatible endpoint;
* ``azure``: ``POST {endpoint}/openai/deployments/{deployment}/chat/completions
  ?api-version=...`` with an ``api-key`` header (the model id is the deployment);
* ``anthropic``: ``POST {base}/v1/messages`` (Messages API);
* ``bedrock``: ``POST https://bedrock-runtime.{region}.amazonaws.com/model/
  {modelId}/converse`` (Converse API), SigV4 signed.

Request and response translation reuses the provider plugins:
``polis.plugins.llm_openai`` (messages, tools, response, stream state) and
``polis.plugins.llm_anthropic`` (payload, response, stream accumulator).
Bedrock's Converse shapes are close to Anthropic's, so its messages are
built from ``llm_anthropic.map_messages`` (which also repairs tool-use /
tool-result pairing) with each block renamed.

``stream()`` parses server-sent events for the openai, gemini, azure and
anthropic styles; Bedrock (whose stream is a binary event stream) falls
back to one ``complete()`` delivered as chunks. Every chunk is also passed
to ``emit("llm/stream", chunk, req.meta)`` when an ``emit`` is given.

Failures: 408/409/429/5xx/529 and connection errors are retried up to
``max_retries`` (3) times with jittered exponential backoff, honouring
``Retry-After``; a stream is only retried before its first byte. Other
errors raise :class:`RouterError` at once with a plain-language message
(the same wording as the connection test). Errors never contain a key.
"""

from __future__ import annotations

import dataclasses

import asyncio
import contextlib
import email.utils
import json
import logging
import random
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from polis.kernel.types import LLMRequest, LLMResponse, Message, StreamChunk, ToolCall, Usage
from polis.plugins import llm_anthropic as _anth
from polis.plugins import llm_openai as _oai

from .connections import (ANTHROPIC_VERSION, Connections, TransportError, explain_status, explain_transport,
                          sigv4_headers)
from .types import Connection, Provider
from .vault import Secrets

log = logging.getLogger("polis.studio.router")

RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_CONN_RE = re.compile(r"^conn_[0-9a-f]{8}$")
# providers whose OpenAI-compatible stream accepts stream_options.include_usage
_STREAM_USAGE = {"openai", "azure", "deepseek", "openrouter", "groq", "together", "fireworks", "xai"}
# providers that want max_completion_tokens (o-series models refuse max_tokens)
_MAX_COMPLETION = {"openai", "azure"}
_BEDROCK_STOP = {"end_turn": "end_turn", "tool_use": "tool_use", "max_tokens": "max_tokens",
                 "stop_sequence": "stop", "guardrail_intervened": "stop", "content_filtered": "stop"}


class RouterError(Exception):
    """A routed model call failed. ``status`` is the HTTP status (None when
    no answer came), ``retryable`` whether an outer loop may try again."""

    def __init__(self, message: str, status: Optional[int] = None, retryable: bool = False,
                 retry_after: Optional[float] = None, connection_id: str = "", provider: str = ""):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.connection_id = connection_id
        self.provider = provider


def parse_ref(ref: str) -> tuple[Optional[str], str]:
    """``"conn_1a2b3c4d/gpt-4.1"`` -> ``("conn_1a2b3c4d", "gpt-4.1")``;
    a bare id -> ``(None, id)``."""
    head, sep, tail = (ref or "").partition("/")
    if sep and _CONN_RE.match(head) and tail:
        return head, tail
    return None, ref or ""


def _retry_after(headers: dict) -> Optional[float]:
    value = (headers or {}).get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _redact(text: str, secrets: Secrets) -> str:
    for v in secrets.values():
        if v and len(v) >= 4:
            text = text.replace(v, "***")
    return text


async def iter_sse(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str, str]]:
    """Server-sent events from text lines: ``(event, data)`` pairs. Comments
    are skipped; an event without ``event:`` is ``"message"``."""
    event, data = "", []
    async for line in lines:
        line = line.rstrip("\r\n")
        if line == "":
            if data:
                yield event or "message", "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    if data:
        yield event or "message", "\n".join(data)


# ---------------------------------------------------------------------------
# Bedrock Converse translation
# ---------------------------------------------------------------------------

def _bedrock_block(b: dict) -> dict:
    t = b.get("type")
    if t == "tool_use":
        return {"toolUse": {"toolUseId": b.get("id", ""), "name": b.get("name", ""),
                            "input": b.get("input") if isinstance(b.get("input"), dict) else {}}}
    if t == "tool_result":
        text = _anth._result_text(b) or "(no output)"
        return {"toolResult": {"toolUseId": b.get("tool_use_id", ""), "content": [{"text": text}],
                               "status": "error" if b.get("is_error") else "success"}}
    return {"text": b.get("text") or "(empty)"}


def bedrock_body(req: LLMRequest, max_tokens: Optional[int] = None) -> dict:
    """The JSON body for Bedrock's Converse API."""
    system_extra, turns = _anth.map_messages(req.messages)
    body: dict[str, Any] = {"messages": [{"role": t["role"], "content": [_bedrock_block(b) for b in t["content"]]}
                                         for t in turns]}
    system = [s for s in [req.system, *system_extra] if s]
    if system:
        body["system"] = [{"text": s} for s in system]
    inference: dict[str, Any] = {}
    if req.max_tokens or max_tokens:
        inference["maxTokens"] = int(req.max_tokens or max_tokens or 0)
    if req.temperature is not None:
        inference["temperature"] = req.temperature
    if req.stop:
        inference["stopSequences"] = list(req.stop)
    if inference:
        body["inferenceConfig"] = inference
    if req.tools:
        body["toolConfig"] = {"tools": [{"toolSpec": {"name": t["name"], "description": t["description"] or t["name"],
                                                      "inputSchema": {"json": t["input_schema"]}}}
                                        for t in _anth.map_tools(req.tools)]}
    return body


def bedrock_response(data: dict, model: str) -> LLMResponse:
    """A Converse JSON answer -> LLMResponse."""
    msg = ((data.get("output") or {}).get("message") or {})
    texts: list[str] = []
    calls: list[ToolCall] = []
    for b in msg.get("content") or []:
        if "text" in b:
            texts.append(b.get("text") or "")
        elif "toolUse" in b:
            tu = b["toolUse"] or {}
            inp = tu.get("input")
            calls.append(ToolCall(tu.get("toolUseId", ""), tu.get("name", ""), inp if isinstance(inp, dict) else {}))
    u = data.get("usage") or {}
    read = int(u.get("cacheReadInputTokens") or 0)
    write = int(u.get("cacheWriteInputTokens") or 0)
    usage = Usage(int(u.get("inputTokens") or 0) + read + write, int(u.get("outputTokens") or 0), read)
    reason = data.get("stopReason")
    stop = _BEDROCK_STOP.get(reason or "", "tool_use" if calls else "end_turn")
    return LLMResponse(Message("assistant", "".join(texts), calls), usage, stop, model, raw=data)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# the router
# ---------------------------------------------------------------------------

@dataclass
class _Call:
    """One prepared request: where, what, and how to read the answer."""
    conn: Connection
    provider: Provider
    secrets: Secrets
    model: str
    url: str
    headers: dict
    body: dict
    kind: str                                  # "openai" | "anthropic" | "bedrock"
    meta: dict = field(default_factory=dict)

    def label(self) -> str:
        return f"{self.provider.name} ({self.conn.name})"


class RouterLLM:
    """The kernel ``llm`` service routed over Studio connections."""

    def __init__(self, connections: Connections, vault: Any = None, *, transport: Any = None,
                 default_model: str = "", max_retries: int = 3, retry_base_delay: float = 0.5,
                 retry_max_delay: float = 30.0, timeout: float = 300.0,
                 emit: Optional[Callable[..., Any]] = None):
        self.connections = connections
        self.vault = vault if vault is not None else connections.vault
        self.transport = transport if transport is not None else connections.transport
        self._default_model = default_model or ""
        self.max_retries = int(max_retries)
        self.retry_base_delay = float(retry_base_delay)
        self.retry_max_delay = float(retry_max_delay)
        self.timeout = float(timeout)
        self._emit = emit
        self.sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep   # tests replace this

    def __repr__(self) -> str:
        return f"RouterLLM(default_model={self._default_model!r})"

    @property
    def default_model(self) -> str:
        return self._default_model

    # -- resolution ---------------------------------------------------------
    def _secrets(self, conn: Connection) -> Secrets:
        if self.vault is self.connections.vault:
            return self.connections.secrets_for(conn)
        try:
            out = Secrets(self.vault.get(conn.id))
        except KeyError:
            out = Secrets()
        for k, v in self.connections.secrets_for(conn).items():
            out.setdefault(k, v)
        return out

    def resolve(self, model: Optional[str]) -> tuple[Connection, Provider, Secrets, str]:
        """(connection, provider, secrets, provider model id) for a ref."""
        ref = model or self._default_model
        if not ref:
            raise RouterError("No model chosen. Pick a model for this agent.")
        conn_id, model_id = parse_ref(ref)
        if conn_id is None:
            default_conn, _ = parse_ref(self._default_model)
            if default_conn is None:
                conns = self.connections.list_connections()
                if len(conns) == 1:
                    default_conn = conns[0].id
                else:
                    raise RouterError(f"'{ref}' doesn't say which connection to use. Pick the model again "
                                      "from the model list (it looks like conn_xxxxxxxx/model).")
            conn_id = default_conn
        try:
            conn, prov, _ = self.connections.resolve(conn_id)
        except KeyError:
            raise RouterError(f"The connection {conn_id} no longer exists. Pick another model.",
                              connection_id=conn_id) from None
        return conn, prov, self._secrets(conn), model_id

    # -- request building ---------------------------------------------------
    def prepare(self, req: LLMRequest, stream: bool = False) -> _Call:
        conn, prov, secrets, model = self.resolve(req.model)
        style = prov.style
        base = self.connections.runtime_url(conn, prov)

        def need(name: str, label: str) -> str:
            v = secrets.get(name, "")
            if not v:
                raise RouterError(f"{prov.name} ({conn.name}) has no {label} saved. Add it in Connections.",
                                  connection_id=conn.id, provider=prov.id)
            return v

        if style in ("openai", "gemini", "azure"):
            body: dict[str, Any] = {"messages": _oai.to_openai_messages(req.messages, req.system)}
            headers = {"Content-Type": "application/json",
                       "Accept": "text/event-stream" if stream else "application/json"}
            if style == "azure":
                version = conn.extra.get("api_version") or "2024-10-21"
                url = (f"{base}/openai/deployments/{urllib.parse.quote(model, safe='')}/chat/completions"
                       f"?api-version={urllib.parse.quote(str(version))}")
                headers["api-key"] = need("api_key", "API key")
            else:
                url = base + "/chat/completions"
                body["model"] = model
                key = secrets.get("api_key")
                if key:
                    headers["Authorization"] = f"Bearer {key}"
                elif any(f.get("name") == "api_key" and f.get("required", True) for f in prov.fields):
                    need("api_key", "API key")
            if req.tools:
                body["tools"] = _oai.to_openai_tools(req.tools)
            if req.temperature is not None:
                body["temperature"] = req.temperature
            if req.max_tokens is not None:
                body["max_completion_tokens" if prov.id in _MAX_COMPLETION else "max_tokens"] = req.max_tokens
            if req.stop:
                body["stop"] = list(req.stop)
            if stream:
                body["stream"] = True
                if conn.extra.get("stream_usage", prov.id in _STREAM_USAGE):
                    body["stream_options"] = {"include_usage": True}
            return _Call(conn, prov, secrets, model, url, headers, body, "openai")

        if style == "anthropic":
            cfg = _anth.Config(model=model, max_tokens=int(conn.extra.get("max_tokens") or 8192),
                               prompt_caching=bool(conn.extra.get("prompt_caching", True)),
                               effort=conn.extra.get("effort") or None)
            # the request carries "<connection id>/<model id>"; the API wants the bare model id
            body = _anth.build_payload(dataclasses.replace(req, model=model), cfg, stream=stream)
            url = base + ("/messages" if base.endswith("/v1") else "/v1/messages")
            headers = {"Content-Type": "application/json", "x-api-key": need("api_key", "API key"),
                       "anthropic-version": ANTHROPIC_VERSION,
                       "Accept": "text/event-stream" if stream else "application/json"}
            return _Call(conn, prov, secrets, model, url, headers, body, "anthropic")

        if style == "bedrock":
            body = bedrock_body(req, conn.extra.get("max_tokens"))
            url = f"{base}/model/{urllib.parse.quote(model, safe='')}/converse"
            return _Call(conn, prov, secrets, model, url, {}, body, "bedrock")

        raise RouterError(f"Provider style '{style}' is not supported.", provider=prov.id)

    def _sign(self, call: _Call, payload: bytes) -> dict:
        """Final headers; Bedrock requests are signed per attempt (fresh date)."""
        if call.kind != "bedrock":
            return call.headers
        s = call.secrets
        return sigv4_headers("POST", call.url, region=call.conn.extra.get("region") or "us-east-1",
                             service="bedrock",
                             access_key=s.get("access_key_id") or self._missing(call, "access key ID"),
                             secret_key=s.get("secret_access_key") or self._missing(call, "secret access key"),
                             session_token=s.get("session_token") or None, body=payload,
                             headers={"Content-Type": "application/json", "Accept": "application/json"})

    @staticmethod
    def _missing(call: _Call, label: str) -> str:
        raise RouterError(f"{call.label()} has no {label} saved. Add it in Connections.",
                          connection_id=call.conn.id, provider=call.provider.id)

    # -- errors and retries -------------------------------------------------
    def _http_error(self, call: _Call, status: int, headers: dict, body: bytes) -> RouterError:
        text = _redact(explain_status(status, call.provider, call.url, body), call.secrets)
        return RouterError(f"{call.label()}: {text}", status=status, retryable=status in RETRY_STATUS,
                           retry_after=_retry_after(headers), connection_id=call.conn.id,
                           provider=call.provider.id)

    def _transport_error(self, call: _Call, err: TransportError) -> RouterError:
        text = explain_transport(err, call.provider, call.url, self.timeout)
        return RouterError(f"{call.label()}: {text}", retryable=True, connection_id=call.conn.id,
                           provider=call.provider.id)

    def _wrap_parse(self, call: _Call, err: Exception) -> RouterError:
        status = getattr(err, "status", None)
        status = status if isinstance(status, int) and status > 0 else None
        retryable = bool(getattr(err, "retryable", False))
        return RouterError(_redact(f"{call.label()}: {err}", call.secrets), status=status, retryable=retryable,
                           connection_id=call.conn.id, provider=call.provider.id)

    def _delay(self, attempt: int, err: RouterError) -> float:
        if err.retry_after is not None:
            return min(err.retry_after, max(self.retry_max_delay, 60.0))
        expo = min(self.retry_max_delay, self.retry_base_delay * (2 ** attempt))
        return random.uniform(expo / 2, expo)

    async def _retrying(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        attempt = 0
        while True:
            try:
                return await fn()
            except RouterError as e:
                if not e.retryable or attempt >= self.max_retries:
                    if e.retryable and attempt:
                        e.retryable = False           # retried already: don't multiply upstream
                        e.args = (f"{e.args[0]} (tried {attempt + 1} times)",)
                    raise
                delay = self._delay(attempt, e)
                log.warning("model call failed (%s); retry %d/%d in %.2fs", e.status or "connection",
                            attempt + 1, self.max_retries, delay)
                attempt += 1
                await self.sleep(delay)

    # -- LLM protocol ---------------------------------------------------------
    def _parse(self, call: _Call, data: Any) -> LLMResponse:
        if not isinstance(data, dict):
            raise RouterError(f"{call.label()} answered in an unexpected way.", connection_id=call.conn.id)
        try:
            if call.kind == "openai":
                resp = _oai.parse_response(data, call.model)
            elif call.kind == "anthropic":
                if data.get("type") == "error":
                    err = data.get("error") or {}
                    raise RouterError(f"{call.label()}: {err.get('message') or 'the model returned an error'}",
                                      connection_id=call.conn.id, provider=call.provider.id)
                resp = _anth.parse_response(data, call.model)
            else:
                resp = bedrock_response(data, call.model)
        except RouterError:
            raise
        except Exception as e:  # the plugins' LLMError and malformed bodies
            raise self._wrap_parse(call, e) from None
        return self._tag(call, resp)

    @staticmethod
    def _tag(call: _Call, resp: LLMResponse) -> LLMResponse:
        resp.model = resp.model or call.model
        resp.message.meta["connection_id"] = call.conn.id
        resp.message.meta["model_ref"] = f"{call.conn.id}/{call.model}"
        return resp

    async def complete(self, req: LLMRequest) -> LLMResponse:
        call = self.prepare(req)
        payload = json.dumps(call.body, ensure_ascii=False).encode("utf-8")

        async def once() -> Any:
            headers = self._sign(call, payload)
            try:
                r = await self.transport.request("POST", call.url, headers=headers, body=payload,
                                                 timeout=self.timeout)
            except TransportError as e:
                raise self._transport_error(call, e) from None
            if r.status >= 400:
                raise self._http_error(call, r.status, r.headers, r.body)
            try:
                return r.json()
            except ValueError:
                raise RouterError(f"{call.label()} did not answer with JSON. Check the connection's address.",
                                  status=r.status, connection_id=call.conn.id) from None

        data = await self._retrying(once)
        return self._parse(call, data)

    def _announce(self, chunk: StreamChunk, req: LLMRequest) -> None:
        if self._emit is not None:
            try:
                self._emit("llm/stream", chunk, req.meta)
            except Exception:  # a UI listener must not break the call
                log.debug("llm/stream listener failed", exc_info=True)

    async def stream(self, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        call = self.prepare(req, stream=True)
        if call.kind == "bedrock":
            # Bedrock's ConverseStream is a binary event stream; deliver one
            # complete answer as chunks instead.
            resp = await self.complete(req)
            chunks = ([StreamChunk(text=resp.message.content)] if resp.message.content else [])
            chunks += [StreamChunk(tool_call=c) for c in resp.message.tool_calls]
            chunks.append(StreamChunk(done=True, response=resp))
            for c in chunks:
                self._announce(c, req)
                yield c
            return

        payload = json.dumps(call.body, ensure_ascii=False).encode("utf-8")
        stack = contextlib.AsyncExitStack()

        async def open_once() -> Any:
            inner = contextlib.AsyncExitStack()
            try:
                resp = await inner.enter_async_context(
                    self.transport.stream("POST", call.url, headers=self._sign(call, payload), body=payload,
                                          timeout=self.timeout))
                if resp.status >= 400:
                    body = await resp.read()
                    raise self._http_error(call, resp.status, resp.headers, body)
            except TransportError as e:
                await inner.aclose()
                raise self._transport_error(call, e) from None
            except BaseException:
                await inner.aclose()
                raise
            stack.push_async_exit(inner)
            return resp

        async with stack:
            resp = await self._retrying(open_once)
            try:
                if call.kind == "openai":
                    async for c in self._openai_stream(call, resp, req):
                        yield c
                else:
                    async for c in self._anthropic_stream(call, resp, req):
                        yield c
            except TransportError as e:
                raise self._transport_error(call, e) from None

    async def _openai_stream(self, call: _Call, resp: Any, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        state = _oai._StreamState()
        async for _event, data in iter_sse(resp.lines()):
            if data.strip() == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            try:
                text = state.feed(obj)
            except Exception as e:
                raise self._wrap_parse(call, e) from None
            if text:
                chunk = StreamChunk(text=text)
                self._announce(chunk, req)
                yield chunk
        final = self._tag(call, state.response(call.model))
        for tc in final.message.tool_calls:
            chunk = StreamChunk(tool_call=tc)
            self._announce(chunk, req)
            yield chunk
        done = StreamChunk(done=True, response=final)
        self._announce(done, req)
        yield done

    async def _anthropic_stream(self, call: _Call, resp: Any, req: LLMRequest) -> AsyncIterator[StreamChunk]:
        acc = _anth._Accumulator(call.model)
        async for event, data in iter_sse(resp.lines()):
            try:
                chunks = acc.feed(event, data)
            except Exception as e:
                raise self._wrap_parse(call, e) from None
            for chunk in chunks:
                self._announce(chunk, req)
                yield chunk
            if acc.finished:
                break
        if not acc.started:
            raise RouterError(f"{call.label()}: the answer stream ended before it began. Try again.",
                              retryable=True, connection_id=call.conn.id, provider=call.provider.id)
        final = self._tag(call, acc.response())
        done = StreamChunk(done=True, response=final)
        self._announce(done, req)
        yield done


__all__ = ["RouterLLM", "RouterError", "parse_ref", "iter_sse", "bedrock_body", "bedrock_response"]
