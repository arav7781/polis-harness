"""Connections: a person's own model accounts, ready for agents to use.

Design
------
A *connection* is one account at one provider ("My OpenAI key", "Bedrock in
eu-west-1", "Ollama on my laptop"). It is a small JSON document under
``<state_dir>/connections/<id>.json`` (one file per connection, written
atomically with a temp file and ``os.replace``, so a crash never leaves half
a document). Its secrets (API key; Bedrock's access key pair) live in the
:mod:`polis.studio.vault`; the document keeps only ``key_hint``
(``"sk-...a1b2"``). Nothing this module returns or raises contains a secret.

Validation follows the provider's catalog ``fields``: required fields must be
filled (a field's ``default`` counts), ``base_url`` must be an ``http(s)``
address, and a local provider such as Ollama needs no key. Values sent in the
wrong bag are moved where they belong (a secret field in ``extra`` goes to
the vault, a non-secret field in ``secrets`` goes to ``extra``), so a simple
form can post everything together. When a key is left out but the
provider's environment variable is set (``OPENAI_API_KEY`` ...), the
connection uses the environment (``extra.key_source = "env:<NAME>"``).

``test_connection`` makes one cheap, free request that proves the key and
address work and lists the models the account can use:

=========  ==============================================================
openai     ``GET {base}/models`` with ``Authorization: Bearer``
gemini     same, on Gemini's OpenAI-compatible base (``models/`` prefix dropped)
anthropic  ``GET {base}/v1/models`` with ``x-api-key`` + ``anthropic-version``
azure      ``GET {endpoint}/openai/models?api-version=...`` with ``api-key``;
           the connection's models are its deployment(s)
bedrock    ``GET https://bedrock.{region}.amazonaws.com/foundation-models``,
           SigV4 signed (:func:`sigv4_headers`)
=========  ==============================================================

Discovered models are merged with the catalog's curated ones (curated entries
keep their prices and context sizes and come first). Failures are explained
for a non-technical person ("The key was rejected (401). Check that you
copied the whole key.").

HTTP goes through a small injectable async :class:`Transport`
(``request`` and ``stream``); the default :class:`HttpxTransport` uses
``httpx.AsyncClient`` with timeouts and bypasses proxies for loopback
addresses. Tests pass a fake, or point the default at a local server.
:mod:`polis.studio.router` uses the same transport and helpers.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as _dt
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets as _secrets
import tempfile
import threading
import time
import urllib.parse
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncContextManager, AsyncIterator, Callable, Mapping, Optional, Protocol

from .providers import curated_models, get_provider, load_catalog, provider_fields
from .types import Connection, ModelInfo, Provider, TestResult
from .vault import EnvVault, Secrets, Vault, mask

ANTHROPIC_VERSION = "2023-06-01"
# secret fields a provider accepts beyond its catalog form
_EXTRA_SECRETS = {"bedrock": ("session_token",)}
# the secret whose masked form is the connection's key_hint
_HINT_FIELDS = ("api_key", "access_key_id")
# model ids an OpenAI-style /models call returns that cannot chat
_NOT_CHAT = re.compile(r"embed|tts|whisper|dall-e|moderation|transcribe|rerank|realtime|davinci|"
                       r"babbage|imagen|veo|(^|[-_/])image([-_]|$)|^aqa$", re.I)
_ID_RE = re.compile(r"^conn_[0-9a-f]{8}$")


# ---------------------------------------------------------------------------
# HTTP transport
# ---------------------------------------------------------------------------

class TransportError(Exception):
    """The request never got an HTTP answer. ``kind`` is ``"timeout"``,
    ``"connect"`` or ``"protocol"``. The message never holds headers."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class HTTPResponse:
    status: int
    headers: dict = field(default_factory=dict)     # lower-case names
    body: bytes = b""

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8", "replace"))


class StreamResponse(Protocol):
    status: int
    headers: dict

    async def read(self) -> bytes: ...
    def lines(self) -> AsyncIterator[str]: ...


class Transport(Protocol):
    async def request(self, method: str, url: str, headers: Optional[dict] = None,
                      body: Optional[bytes] = None, timeout: Optional[float] = None) -> HTTPResponse: ...
    def stream(self, method: str, url: str, headers: Optional[dict] = None, body: Optional[bytes] = None,
               timeout: Optional[float] = None) -> AsyncContextManager[StreamResponse]: ...


def is_loopback(url: str) -> bool:
    """True for localhost / 127.x / ::1 addresses (no proxy, no key needed)."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _HttpxStream:
    def __init__(self, resp: Any):
        self._resp = resp
        self.status = resp.status_code
        self.headers = {k.lower(): v for k, v in resp.headers.items()}

    async def read(self) -> bytes:
        import httpx
        try:
            return await self._resp.aread()
        except httpx.TimeoutException:
            raise TransportError("timeout", "the server stopped answering") from None
        except httpx.HTTPError as e:
            raise TransportError("protocol", f"the connection broke: {type(e).__name__}") from None

    async def lines(self) -> AsyncIterator[str]:
        import httpx
        try:
            async for line in self._resp.aiter_lines():
                yield line
        except httpx.TimeoutException:
            raise TransportError("timeout", "the server stopped answering mid-stream") from None
        except httpx.HTTPError as e:
            raise TransportError("protocol", f"the stream broke: {type(e).__name__}") from None


class HttpxTransport:
    """The default transport: one ``httpx.AsyncClient`` per event loop (and
    one more, ignoring proxy settings, for loopback addresses)."""

    def __init__(self, timeout: float = 120.0, connect_timeout: float = 10.0, max_connections: int = 512):
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.max_connections = max_connections
        self._clients: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def _client(self, url: str) -> Any:
        import httpx
        loop = asyncio.get_running_loop()
        direct = is_loopback(url)
        with self._lock:
            per_loop = self._clients.setdefault(loop, {})
            client = per_loop.get(direct)
            if client is None or client.is_closed:
                client = httpx.AsyncClient(
                    trust_env=not direct, follow_redirects=False,
                    limits=httpx.Limits(max_connections=self.max_connections,
                                        max_keepalive_connections=min(64, self.max_connections)))
                per_loop[direct] = client
            return client

    def _timeout(self, timeout: Optional[float]) -> Any:
        import httpx
        t = float(timeout if timeout is not None else self.timeout)
        return httpx.Timeout(t, connect=min(t, self.connect_timeout))

    @staticmethod
    def _wrap(e: Exception, url: str) -> TransportError:
        import httpx
        host = urllib.parse.urlsplit(url).netloc
        if isinstance(e, httpx.TimeoutException):
            return TransportError("timeout", f"{host} did not answer in time")
        if isinstance(e, (httpx.ConnectError, httpx.UnsupportedProtocol, httpx.InvalidURL)):
            return TransportError("connect", f"cannot connect to {host}")
        return TransportError("protocol", f"the connection to {host} broke: {type(e).__name__}")

    async def request(self, method: str, url: str, headers: Optional[dict] = None,
                      body: Optional[bytes] = None, timeout: Optional[float] = None) -> HTTPResponse:
        import httpx
        try:
            r = await self._client(url).request(method, url, headers=headers, content=body,
                                                timeout=self._timeout(timeout))
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise self._wrap(e, url) from None
        return HTTPResponse(r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content)

    @contextlib.asynccontextmanager
    async def stream(self, method: str, url: str, headers: Optional[dict] = None,
                     body: Optional[bytes] = None, timeout: Optional[float] = None) -> AsyncIterator[_HttpxStream]:
        import httpx
        cm = self._client(url).stream(method, url, headers=headers, content=body, timeout=self._timeout(timeout))
        try:
            resp = await cm.__aenter__()
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise self._wrap(e, url) from None
        try:
            yield _HttpxStream(resp)
        finally:
            with contextlib.suppress(Exception):
                await cm.__aexit__(None, None, None)

    async def aclose(self) -> None:
        with self._lock:
            clients = [c for d in list(self._clients.values()) for c in d.values()]
        for c in clients:
            with contextlib.suppress(Exception):
                await c.aclose()


# ---------------------------------------------------------------------------
# AWS Signature Version 4 (Bedrock)
# ---------------------------------------------------------------------------

def _q(s: str, safe: str = "-_.~") -> str:
    return urllib.parse.quote(s, safe=safe)


def sigv4_headers(method: str, url: str, *, region: str, service: str, access_key: str, secret_key: str,
                  body: bytes = b"", session_token: Optional[str] = None, headers: Optional[dict] = None,
                  now: Optional[_dt.datetime] = None, content_sha256_header: bool = True) -> dict:
    """Headers that sign one request with AWS SigV4 (stdlib only).

    ``url`` is the URL exactly as it will be sent (path segments already
    percent-encoded). As botocore does for every service but S3, the
    canonical path encodes that path once more. Returns the headers to send:
    the given ``headers`` plus ``X-Amz-Date``, ``Authorization`` and, when
    set, ``X-Amz-Security-Token`` and ``X-Amz-Content-Sha256``."""
    now = now or _dt.datetime.now(_dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    day = amz_date[:8]
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.port and not ((parts.scheme == "https" and parts.port == 443)
                           or (parts.scheme == "http" and parts.port == 80)):
        host = f"{host}:{parts.port}"
    payload_hash = hashlib.sha256(body or b"").hexdigest()
    out = dict(headers or {})
    out["X-Amz-Date"] = amz_date
    if content_sha256_header:
        out["X-Amz-Content-Sha256"] = payload_hash
    if session_token:
        out["X-Amz-Security-Token"] = session_token
    signed = {"host": host}
    for k, v in out.items():
        signed[k.lower()] = " ".join(str(v).strip().split())
    names = sorted(signed)
    canonical_headers = "".join(f"{n}:{signed[n]}\n" for n in names)
    signed_names = ";".join(names)
    query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    canonical_query = "&".join(sorted(f"{_q(k)}={_q(v)}" for k, v in query))
    canonical_uri = _q(parts.path or "/", safe="/-_.~")
    canonical = "\n".join([method.upper(), canonical_uri, canonical_query, canonical_headers,
                           signed_names, payload_hash])
    scope = f"{day}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope,
                         hashlib.sha256(canonical.encode("utf-8")).hexdigest()])

    def _hmac(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    k = _hmac(("AWS4" + secret_key).encode("utf-8"), day)
    k = _hmac(k, region)
    k = _hmac(k, service)
    k = _hmac(k, "aws4_request")
    signature = hmac.new(k, to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    out["Authorization"] = (f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
                            f"SignedHeaders={signed_names}, Signature={signature}")
    return out


# ---------------------------------------------------------------------------
# plain-language errors
# ---------------------------------------------------------------------------

def _server_message(body: bytes | str) -> str:
    """The provider's own error message from a JSON error body, if any."""
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body or "")
    try:
        data = json.loads(text)
    except ValueError:
        return ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or "")[:300]
        if isinstance(err, str):
            return err[:300]
        for k in ("message", "Message", "detail"):
            if isinstance(data.get(k), str):
                return data[k][:300]
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return _server_message(json.dumps(data[0]))
    return ""


def explain_status(status: int, provider: Optional[Provider] = None, url: str = "",
                   body: bytes | str = b"") -> str:
    """A sentence a non-technical person can act on, for an HTTP error."""
    name = provider.name if provider else "The provider"
    style = provider.style if provider else ""
    said = _server_message(body)
    tail = f' {name} said: "{said}"' if said else ""
    if status == 401:
        if style == "bedrock":
            return f"AWS rejected the access key (401). Check the access key ID and secret.{tail}"
        return f"The key was rejected (401). Check that you copied the whole key.{tail}"
    if status == 403:
        if style == "bedrock":
            return ("AWS refused the request (403). Check the access key ID and secret, and that this "
                    f"user is allowed to use Bedrock in this region.{tail}")
        return (f"The key was recognised but isn't allowed to do this (403). Check the key's "
                f"permissions or your plan.{tail}")
    if status == 404:
        where = urllib.parse.urlsplit(url).netloc or "that address"
        return f"Nothing answered at this address on {where} (404). Check the address or the name.{tail}"
    if status == 429:
        return (f"{name} is limiting requests from this key (429). Wait a minute and try again, "
                f"or check your plan's limits.{tail}")
    if status in (402,):
        return f"{name} says payment is needed (402). Check the billing on your account.{tail}"
    if status == 400:
        return f"{name} didn't accept the request (400). Check the settings of this connection.{tail}"
    if status >= 500:
        return f"{name} had a problem on its side ({status}). Try again in a minute.{tail}"
    return f"{name} answered with an unexpected error ({status}).{tail}"


def explain_transport(err: TransportError, provider: Optional[Provider], url: str, timeout: float) -> str:
    host = urllib.parse.urlsplit(url).netloc or url
    local = bool(provider and provider.local) or is_loopback(url)
    if err.kind == "timeout":
        return (f"{host} didn't answer within {timeout:g} seconds. Check the address and your network"
                + (", and that the server is running." if local else "."))
    if err.kind == "connect":
        if local:
            return f"Couldn't reach {host}. Check that the server is running and the address is right."
        return f"Couldn't reach {host}. Check the address and your internet connection."
    return f"The connection to {host} broke off. Try again."


class _Fail(Exception):
    """A test failed with a plain-language message."""


def _redact(text: str, secrets: Mapping[str, str]) -> str:
    for v in secrets.values():
        if v and len(v) >= 4:
            text = text.replace(v, "***")
    return text


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def check_url(value: str, label: str = "Address") -> str:
    """Normalise an ``http(s)://host[:port][/path]`` address or raise ValueError."""
    v = (value or "").strip()
    parts = urllib.parse.urlsplit(v)
    if parts.scheme not in ("http", "https") or not parts.hostname or any(c.isspace() for c in v):
        raise ValueError(f"{label} must be a web address like https://example.com/v1")
    if parts.query or parts.fragment:
        raise ValueError(f"{label} must not contain '?' or '#'")
    return v.rstrip("/")


# ---------------------------------------------------------------------------
# the service
# ---------------------------------------------------------------------------

class Connections:
    """Studio's :class:`~polis.studio.types.ProviderService`.

    ``Connections(state_dir, vault, transport=None)``. ``env_vault`` (default
    an :class:`EnvVault` over ``os.environ``; ``False`` to disable) supplies
    keys from environment variables when a connection has none saved."""

    def __init__(self, state_dir: str | os.PathLike, vault: Vault, transport: Optional[Transport] = None,
                 *, env_vault: Any = None, timeout: float = 15.0, clock: Callable[[], float] = time.time):
        self.state_dir = Path(state_dir)
        self.dir = self.state_dir / "connections"
        self.vault = vault
        self.transport: Transport = transport if transport is not None else HttpxTransport()
        self.env_vault = EnvVault() if env_vault is None else (env_vault or None)
        self.timeout = float(timeout)
        self.clock = clock
        self._lock = threading.RLock()
        self._cache: dict[str, tuple[int, Connection]] = {}

    def __repr__(self) -> str:
        return f"Connections({str(self.state_dir)!r})"

    @classmethod
    def open(cls, state_dir: str | os.PathLike, transport: Optional[Transport] = None, **kw: Any) -> "Connections":
        """Connections with a :class:`~polis.studio.vault.LocalVault` at
        ``<state_dir>/vault.json`` (key from ``POLIS_VAULT_KEY`` or a key file)."""
        from .vault import LocalVault
        return cls(state_dir, LocalVault(Path(state_dir) / "vault.json"), transport, **kw)

    # -- catalog ----------------------------------------------------------
    def catalog(self) -> list[Provider]:
        return load_catalog()

    # -- documents --------------------------------------------------------
    def _path(self, conn_id: str) -> Path:
        if not _ID_RE.match(conn_id or ""):
            raise KeyError(conn_id)
        return self.dir / f"{conn_id}.json"

    def _save(self, conn: Connection) -> None:
        with self._lock:
            path = self._path(conn.id)
            _atomic_write_json(path, conn.to_dict())
            self._cache.pop(conn.id, None)

    def list_connections(self) -> list[Connection]:
        if not self.dir.is_dir():
            return []
        out = []
        for p in self.dir.glob("conn_*.json"):
            try:
                out.append(self.get_connection(p.stem))
            except (KeyError, ValueError):
                continue
        return sorted(out, key=lambda c: (c.created_at, c.id))

    def get_connection(self, conn_id: str) -> Connection:
        """The connection document; ``KeyError`` if there is none."""
        path = self._path(conn_id)
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            raise KeyError(conn_id) from None
        with self._lock:
            hit = self._cache.get(conn_id)
            if hit and hit[0] == mtime:
                return Connection.from_dict(hit[1].to_dict())
            try:
                conn = Connection.from_dict(json.loads(path.read_text("utf-8")))
            except FileNotFoundError:
                raise KeyError(conn_id) from None
            self._cache[conn_id] = (mtime, conn)
            return Connection.from_dict(conn.to_dict())

    # -- validation -------------------------------------------------------
    def _provider(self, provider_id: str) -> Provider:
        try:
            return get_provider(provider_id)
        except KeyError:
            raise ValueError(f"Unknown provider '{provider_id}'.") from None

    def _env_secrets(self, provider: Provider) -> tuple[Secrets, str]:
        if self.env_vault is None:
            return Secrets(), ""
        try:
            found = self.env_vault.get(provider.id)
        except KeyError:
            return Secrets(), ""
        names = getattr(self.env_vault, "variables", lambda _p: {})(provider.id)
        primary = next((names[f] for f in _HINT_FIELDS if f in names and f in found), "")
        return Secrets(found), primary

    def _normalize(self, provider: Provider, secrets: dict, base_url: str, extra: dict,
                   have: Mapping[str, str]) -> tuple[dict, str, dict, str]:
        """Sort, check and fill the inputs. Returns (secrets, base_url, extra,
        env_source). ``have`` are secrets already saved (on update)."""
        fields_ = provider_fields(provider)
        secret_names = {f.name for f in fields_ if f.secret} | set(_EXTRA_SECRETS.get(provider.id, ()))
        plain_names = {f.name for f in fields_ if not f.secret}
        secrets = {str(k): ("" if v is None else str(v).strip()) for k, v in dict(secrets or {}).items()}
        extra = dict(extra or {})
        for k in list(extra):
            if k in secret_names:
                v = extra.pop(k)
                secrets[k] = "" if v is None else str(v).strip()
        for k in list(secrets):
            if k not in secret_names:
                v = secrets.pop(k)
                if k == "base_url":
                    base_url = base_url or v
                elif k in plain_names:
                    extra.setdefault(k, v)
                else:
                    raise ValueError(f"{provider.name} has no setting called '{k}'.")
        if "base_url" in extra:
            base_url = base_url or str(extra.pop("base_url") or "")
        for k, v in list(extra.items()):
            if isinstance(v, str):
                extra[k] = v.strip()
        merged = {**{k: v for k, v in have.items()}, **secrets}
        merged = {k: v for k, v in merged.items() if v}
        env, env_source = Secrets(), ""
        for f in fields_:
            if f.name == "base_url":
                value = (base_url or "").strip() or f.default
                if f.required and not value:
                    raise ValueError(f"{f.label} is required.")
                if value:
                    base_url = check_url(value, f.label)
                continue
            if f.secret:
                if f.required and not merged.get(f.name):
                    if not env:
                        env, env_source = self._env_secrets(provider)
                    if not env.get(f.name):
                        raise ValueError(f"{f.label} is required.")
                continue
            value = str(extra.get(f.name) or "").strip() or f.default
            if f.required and not value:
                raise ValueError(f"{f.label} is required.")
            if value:
                extra[f.name] = value
        if base_url and "base_url" not in plain_names:
            base_url = check_url(base_url, "Address")
        if provider.id == "bedrock" and not re.fullmatch(r"[a-z]{2}(-gov)?-[a-z]+-\d", extra.get("region", "")):
            raise ValueError("Region must look like us-east-1.")
        return merged, base_url or "", extra, env_source

    @staticmethod
    def _hint(secrets: Mapping[str, str]) -> str:
        for f in _HINT_FIELDS:
            if secrets.get(f):
                return mask(secrets[f])
        return ""

    # -- CRUD -------------------------------------------------------------
    def create_connection(self, provider: str, name: str, secrets: dict, base_url: str = "",
                          extra: Optional[dict] = None) -> Connection:
        """Validate, store the secrets in the vault and the document on disk.
        ``ValueError`` with a plain-language message on bad input."""
        prov = self._provider(provider)
        stored, base_url, extra, env_source = self._normalize(prov, secrets, base_url, extra or {}, {})
        name = (name or "").strip() or prov.name
        if len(name) > 80:
            raise ValueError("Name must be 80 characters or fewer.")
        with self._lock:
            while True:
                conn_id = "conn_" + _secrets.token_hex(4)
                if not self._path(conn_id).exists():
                    break
            hint = self._hint(stored)
            if env_source and not hint:
                extra["key_source"] = f"env:{env_source}"
                hint = self._hint(self._env_secrets(prov)[0])
            conn = Connection(id=conn_id, provider=prov.id, name=name, base_url=base_url, extra=extra,
                              key_hint=hint, created_at=self.clock())
            if stored:
                self.vault.put(conn_id, stored)
            try:
                self._save(conn)
            except BaseException:
                if stored:
                    with contextlib.suppress(Exception):
                        self.vault.delete(conn_id)
                raise
        return self.get_connection(conn_id)

    def update_connection(self, conn_id: str, name: Optional[str] = None, secrets: Optional[dict] = None,
                          base_url: Optional[str] = None, extra: Optional[dict] = None) -> Connection:
        """Change any of name, secrets, base_url, extra. ``secrets`` and
        ``extra`` merge into what is there; a value of ``""``/``None``
        removes that entry. Changing anything but the name marks the
        connection untested."""
        with self._lock:
            conn = self.get_connection(conn_id)
            prov = self._provider(conn.provider)
            have = self._saved_secrets(conn_id)
            changed = False
            if name is not None:
                name = name.strip()
                if not name:
                    raise ValueError("Name can't be empty.")
                if len(name) > 80:
                    raise ValueError("Name must be 80 characters or fewer.")
                conn.name = name
            if secrets is not None or base_url is not None or extra is not None:
                new_extra = {k: v for k, v in conn.extra.items() if k != "key_source"}
                for k, v in (extra or {}).items():
                    if v is None or v == "":
                        new_extra.pop(k, None)
                    else:
                        new_extra[k] = v
                url = conn.base_url if base_url is None else base_url
                incoming = dict(secrets or {})
                removed = {k for k, v in incoming.items() if v is None or str(v).strip() == ""}
                keep = {k: v for k, v in have.items() if k not in removed}
                stored, url, new_extra, env_source = self._normalize(
                    prov, {k: v for k, v in incoming.items() if k not in removed}, url, new_extra, keep)
                if env_source and not self._hint(stored):
                    new_extra["key_source"] = f"env:{env_source}"
                if stored != dict(have):
                    if stored:
                        self.vault.put(conn_id, stored)
                    else:
                        self.vault.delete(conn_id)
                hint = self._hint(stored) or (self._hint(self._env_secrets(prov)[0]) if env_source else "")
                conn.base_url, conn.extra, conn.key_hint = url, new_extra, hint
                changed = True
            if changed:
                conn.status, conn.error = "untested", ""
            self._save(conn)
        return self.get_connection(conn_id)

    def delete_connection(self, conn_id: str) -> None:
        """Remove the document and its vault entry. ``KeyError`` if missing."""
        with self._lock:
            path = self._path(conn_id)
            if not path.exists():
                raise KeyError(conn_id)
            self.vault.delete(conn_id)
            path.unlink()
            self._cache.pop(conn_id, None)

    # -- secrets (internal: for test_connection and the router) ----------
    def _saved_secrets(self, conn_id: str) -> Secrets:
        try:
            return Secrets(self.vault.get(conn_id))
        except KeyError:
            return Secrets()

    def secrets_for(self, conn: Connection | str) -> Secrets:
        """Saved secrets of a connection, topped up from the environment
        for fields it has none for. Never returned by the API."""
        if isinstance(conn, str):
            conn = self.get_connection(conn)
        out = self._saved_secrets(conn.id)
        prov = self._provider(conn.provider)
        env, _ = self._env_secrets(prov)
        for k, v in env.items():
            out.setdefault(k, v)
        return out

    def resolve(self, conn_id: str) -> tuple[Connection, Provider, Secrets]:
        conn = self.get_connection(conn_id)
        prov = self._provider(conn.provider)
        return conn, prov, self.secrets_for(conn)

    # -- endpoints ----------------------------------------------------------
    @staticmethod
    def base_url(conn: Connection, provider: Provider) -> str:
        base = (conn.base_url or provider.base_url or "").rstrip("/")
        if provider.style == "anthropic":
            base = base or "https://api.anthropic.com"
        if provider.style == "bedrock" and not base:
            base = f"https://bedrock.{conn.extra.get('region') or 'us-east-1'}.amazonaws.com"
        return base

    @staticmethod
    def runtime_url(conn: Connection, provider: Provider) -> str:
        """Where model calls go (differs from ``base_url`` only for Bedrock)."""
        if provider.style == "bedrock":
            explicit = conn.extra.get("runtime_url") or conn.base_url
            if explicit:
                return str(explicit).rstrip("/")
            return f"https://bedrock-runtime.{conn.extra.get('region') or 'us-east-1'}.amazonaws.com"
        return Connections.base_url(conn, provider)

    # -- test -----------------------------------------------------------------
    async def test_connection(self, conn_id: str) -> TestResult:
        """One free request that proves the connection works and lists its
        models. Updates the document's status, error, models, last_checked."""
        conn, prov, secrets = self.resolve(conn_id)
        t0 = time.perf_counter()
        models: list[ModelInfo] = []
        error = ""
        try:
            needs_key = [f for f in provider_fields(prov) if f.secret and f.required]
            missing = [f.label for f in needs_key if not secrets.get(f.name)]
            if missing:
                raise _Fail(f"This connection has no {missing[0].lower()} saved. Add it and test again.")
            discovered = await self._discover(conn, prov, secrets)
            models = self._merge(prov, conn, discovered)
        except _Fail as e:
            error = _redact(str(e), secrets)
        latency = round((time.perf_counter() - t0) * 1000.0, 1)
        result = TestResult(ok=not error, latency_ms=latency, models=[m.to_dict() for m in models], error=error)
        with self._lock:
            try:
                doc = self.get_connection(conn_id)
            except KeyError:
                return result  # deleted while testing
            doc.status = "ok" if result.ok else "error"
            doc.error = error
            doc.last_checked = self.clock()
            if result.ok:
                doc.models = result.models
            self._save(doc)
        return result

    async def _get(self, url: str, headers: dict, prov: Provider, secrets: Mapping[str, str]) -> Any:
        try:
            resp = await self.transport.request("GET", url, headers=headers, timeout=self.timeout)
        except TransportError as e:
            raise _Fail(explain_transport(e, prov, url, self.timeout)) from None
        if resp.status >= 400:
            raise _Fail(_redact(explain_status(resp.status, prov, url, resp.body), secrets))
        try:
            return resp.json()
        except ValueError:
            raise _Fail(f"Something answered at {urllib.parse.urlsplit(url).netloc}, but it doesn't look "
                        f"like the {prov.name} API. Check the address.") from None

    async def _discover(self, conn: Connection, prov: Provider, secrets: Mapping[str, str]) -> list[ModelInfo]:
        base = self.base_url(conn, prov)
        style = prov.style
        if style in ("openai", "gemini"):
            if not base:
                raise _Fail("This connection needs an address.")
            headers = {"Accept": "application/json"}
            if secrets.get("api_key"):
                headers["Authorization"] = f"Bearer {secrets['api_key']}"
            data = await self._get(base + "/models", headers, prov, secrets)
            items = data.get("data") if isinstance(data, dict) else data
            if not isinstance(items, list) and isinstance(data, dict):
                items = data.get("models")
            return [m for m in (_model_from(x) for x in (items or [])) if m and not _NOT_CHAT.search(m.id)]
        if style == "anthropic":
            url = base + ("/models" if base.endswith("/v1") else "/v1/models") + "?limit=1000"
            headers = {"x-api-key": secrets.get("api_key", ""), "anthropic-version": ANTHROPIC_VERSION,
                       "Accept": "application/json"}
            data = await self._get(url, headers, prov, secrets)
            return [m for m in (_model_from(x) for x in (data.get("data") or [])) if m]
        if style == "azure":
            version = conn.extra.get("api_version") or "2024-10-21"
            url = f"{base}/openai/models?api-version={urllib.parse.quote(str(version))}"
            data = await self._get(url, {"api-key": secrets.get("api_key", ""), "Accept": "application/json"},
                                   prov, secrets)
            if not isinstance(data, dict):
                raise _Fail("The Azure endpoint answered in an unexpected way. Check the endpoint address.")
            names = [conn.extra.get("deployment", "")] + [
                d.strip() for d in str(conn.extra.get("deployments") or "").split(",")]
            seen: list[str] = []
            for n in names:
                if n and n not in seen:
                    seen.append(n)
            return [ModelInfo(id=n, name=f"{n} (deployment)") for n in seen]
        if style == "bedrock":
            region = conn.extra.get("region") or "us-east-1"
            url = base + "/foundation-models"
            headers = sigv4_headers("GET", url, region=region, service="bedrock",
                                    access_key=secrets.get("access_key_id", ""),
                                    secret_key=secrets.get("secret_access_key", ""),
                                    session_token=secrets.get("session_token") or None,
                                    headers={"Accept": "application/json"})
            data = await self._get(url, headers, prov, secrets)
            out = []
            for s in (data.get("modelSummaries") or []) if isinstance(data, dict) else []:
                if "TEXT" not in (s.get("outputModalities") or ["TEXT"]):
                    continue
                if s.get("modelLifecycle", {}).get("status") == "LEGACY":
                    continue
                out.append(ModelInfo(id=s.get("modelId", ""), name=s.get("modelName") or s.get("modelId", ""),
                                     vision="IMAGE" in (s.get("inputModalities") or [])))
            return [m for m in out if m.id]
        raise _Fail(f"Provider style '{style}' is not supported.")

    @staticmethod
    def _merge(prov: Provider, conn: Connection, discovered: list[ModelInfo]) -> list[ModelInfo]:
        """Curated models the account has (with their prices) first, then
        every other discovered model by id. No discovery: the curated list."""
        curated = curated_models(prov)
        if prov.style == "azure":
            return discovered
        if not discovered:
            return curated
        found = {m.id: m for m in discovered}
        out = [m for m in curated if m.id in found]
        have = {m.id for m in out}
        for m in sorted(discovered, key=lambda m: m.id):
            if m.id not in have:
                out.append(m)
                have.add(m.id)
        return out

    # -- models -------------------------------------------------------------
    def models(self) -> list[dict]:
        """Every model of every connection as ``{ref, connection_id,
        provider, model}``; ``ref`` is what an agent node's ``model`` takes."""
        out = []
        for conn in self.list_connections():
            try:
                prov = get_provider(conn.provider)
            except KeyError:
                continue
            ms = conn.models
            if not ms:
                if prov.style == "azure" and conn.extra.get("deployment"):
                    ms = [ModelInfo(id=conn.extra["deployment"], name=f"{conn.extra['deployment']} (deployment)").to_dict()]
                else:
                    ms = [m.to_dict() for m in curated_models(prov)]
            for m in ms:
                out.append({"ref": f"{conn.id}/{m['id']}", "connection_id": conn.id,
                            "provider": conn.provider, "model": dict(m)})
        return out


def _model_from(item: Any) -> Optional[ModelInfo]:
    """A ModelInfo from one entry of a provider's model list."""
    if isinstance(item, str):
        item = {"id": item}
    if not isinstance(item, dict):
        return None
    mid = str(item.get("id") or item.get("name") or "")
    if mid.startswith("models/"):
        mid = mid[len("models/"):]
    if not mid:
        return None
    name = item.get("display_name") or item.get("displayName") or item.get("name") or mid
    if str(name).startswith("models/"):
        name = mid
    ctx = item.get("context_length") or item.get("context_window") or item.get("inputTokenLimit") or 0
    try:
        ctx = int(ctx)
    except (TypeError, ValueError):
        ctx = 0
    return ModelInfo(id=mid, name=str(name), context=ctx)


__all__ = ["Connections", "Transport", "HttpxTransport", "HTTPResponse", "StreamResponse", "TransportError",
           "sigv4_headers", "explain_status", "explain_transport", "check_url", "is_loopback",
           "ANTHROPIC_VERSION"]
