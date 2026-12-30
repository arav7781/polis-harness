"""A tiny S3-compatible object client on the standard library.

Engram ships immutable segments and each shard's MANIFEST to object storage
(see :class:`.backends.ObjectBackend`). It needs only four calls, the
:class:`ObjectClient` protocol: ``put_object``, ``get_object`` (optionally a
byte range), ``list_objects`` and ``delete_object``.

:class:`S3Client` implements them with ``urllib`` and AWS Signature Version 4
(:class:`SigV4`). It uses path-style URLs (``<endpoint>/<bucket>/<key>``) and
a configurable endpoint, so it works with AWS S3, MinIO, Ceph RGW, Cloudflare
R2, Google Cloud Storage's XML interoperability API and other S3-compatible
stores. Payloads are signed (``x-amz-content-sha256`` is the real SHA-256 of
the body), never ``UNSIGNED-PAYLOAD``.

:class:`FakeObjectClient` is an in-memory stand-in for tests. Nothing in the
test suite calls :class:`S3Client` over the network; its signer is checked
against the published AWS example vectors.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Callable, Optional, Protocol, runtime_checkable

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class NoSuchKey(FileNotFoundError):
    """The object does not exist."""


@runtime_checkable
class ObjectClient(Protocol):
    """The four object-store calls Engram uses. Keys are plain strings
    (``"engram/shard-00/seg-...eng"``). ``byte_range`` is ``(offset, length)``."""

    def put_object(self, key: str, data: bytes) -> None: ...
    def get_object(self, key: str, byte_range: Optional[tuple[int, int]] = None) -> bytes: ...
    def list_objects(self, prefix: str = "") -> list[str]: ...
    def delete_object(self, key: str) -> None: ...


# -- in-memory fake ------------------------------------------------------------

class FakeObjectClient:
    """Dict-backed object store with call counters, for tests. Thread-safe.
    PUT replaces an object whole, like the real thing."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.calls = {"put": 0, "get": 0, "list": 0, "delete": 0}
        self._lock = threading.Lock()

    def put_object(self, key: str, data: bytes) -> None:
        with self._lock:
            self.calls["put"] += 1
            self.objects[key] = bytes(data)

    def get_object(self, key: str, byte_range: Optional[tuple[int, int]] = None) -> bytes:
        with self._lock:
            self.calls["get"] += 1
            if key not in self.objects:
                raise NoSuchKey(key)
            data = self.objects[key]
        if byte_range is None:
            return data
        off, n = byte_range
        return data[off:off + n]

    def list_objects(self, prefix: str = "") -> list[str]:
        with self._lock:
            self.calls["list"] += 1
            return sorted(k for k in self.objects if k.startswith(prefix))

    def delete_object(self, key: str) -> None:
        with self._lock:
            self.calls["delete"] += 1
            self.objects.pop(key, None)


# -- AWS Signature Version 4 ---------------------------------------------------

def _quote(s: str, safe: str = "-_.~") -> str:
    return urllib.parse.quote(s, safe=safe)


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


class SigV4:
    """AWS Signature Version 4 for header-based auth.

    Each step is a separate method so tests can check the intermediate
    strings against AWS's published examples. ``amz_date`` is the
    ``YYYYMMDDTHHMMSSZ`` timestamp; :meth:`sign` takes it from ``clock``
    (unix seconds) unless given."""

    ALGORITHM = "AWS4-HMAC-SHA256"

    def __init__(self, access_key: str, secret_key: str, region: str = "us-east-1", service: str = "s3",
                 session_token: Optional[str] = None, clock: Callable[[], float] = None):
        import time
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self.service = service
        self.session_token = session_token
        self.clock = clock or time.time

    # ---- pieces ----
    @staticmethod
    def canonical_uri(path: str) -> str:
        # S3 encodes each path segment once ("/" kept); other services double-encode.
        return "/".join(_quote(urllib.parse.unquote(p)) for p in (path or "/").split("/")) or "/"

    @staticmethod
    def canonical_query(query: str) -> str:
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
        enc = sorted((_quote(k), _quote(v)) for k, v in pairs)
        return "&".join(f"{k}={v}" for k, v in enc)

    @staticmethod
    def canonical_headers(headers: dict[str, str]) -> tuple[str, str]:
        """Returns ``(canonical_headers_block, signed_headers)``."""
        norm = {}
        for k, v in headers.items():
            norm[k.strip().lower()] = " ".join(str(v).strip().split())
        names = sorted(norm)
        block = "".join(f"{n}:{norm[n]}\n" for n in names)
        return block, ";".join(names)

    def canonical_request(self, method: str, path: str, query: str, headers: dict[str, str],
                          payload_sha256: str) -> tuple[str, str]:
        """Returns ``(canonical_request, signed_headers)``."""
        block, signed = self.canonical_headers(headers)
        creq = "\n".join([method.upper(), self.canonical_uri(path), self.canonical_query(query), block,
                          signed, payload_sha256])
        return creq, signed

    def scope(self, amz_date: str) -> str:
        return f"{amz_date[:8]}/{self.region}/{self.service}/aws4_request"

    def string_to_sign(self, amz_date: str, canonical_request: str) -> str:
        return "\n".join([self.ALGORITHM, amz_date, self.scope(amz_date),
                          hashlib.sha256(canonical_request.encode()).hexdigest()])

    def signing_key(self, date: str) -> bytes:
        k = _hmac(("AWS4" + self.secret_key).encode(), date)
        k = _hmac(k, self.region)
        k = _hmac(k, self.service)
        return _hmac(k, "aws4_request")

    def signature(self, amz_date: str, string_to_sign: str) -> str:
        return hmac.new(self.signing_key(amz_date[:8]), string_to_sign.encode(), hashlib.sha256).hexdigest()

    # ---- whole ----
    def sign(self, method: str, url: str, headers: Optional[dict[str, str]] = None,
             payload_sha256: str = EMPTY_SHA256, amz_date: Optional[str] = None) -> dict:
        """Sign a request. Returns a dict with ``headers`` (to send, including
        ``Authorization``) and the intermediate ``canonical_request``,
        ``string_to_sign`` and ``signature``."""
        u = urllib.parse.urlsplit(url)
        if amz_date is None:
            amz_date = _dt.datetime.fromtimestamp(self.clock(), _dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        h = dict(headers or {})
        lower = {k.lower() for k in h}
        if "host" not in lower:
            h["host"] = u.netloc
        if "x-amz-date" not in lower:
            h["x-amz-date"] = amz_date
        if "x-amz-content-sha256" not in lower:
            h["x-amz-content-sha256"] = payload_sha256
        if self.session_token and "x-amz-security-token" not in lower:
            h["x-amz-security-token"] = self.session_token
        creq, signed = self.canonical_request(method, u.path, u.query, h, payload_sha256)
        sts = self.string_to_sign(amz_date, creq)
        sig = self.signature(amz_date, sts)
        h["Authorization"] = (f"{self.ALGORITHM} Credential={self.access_key}/{self.scope(amz_date)}, "
                              f"SignedHeaders={signed}, Signature={sig}")
        return {"headers": h, "canonical_request": creq, "string_to_sign": sts, "signature": sig}


# -- the real client -------------------------------------------------------------

class S3Client:
    """Path-style S3 client: ``<endpoint>/<bucket>/<key>``.

    ``endpoint`` is e.g. ``https://s3.eu-west-1.amazonaws.com``,
    ``http://localhost:9000`` (MinIO) or ``https://storage.googleapis.com``
    (GCS interoperability with HMAC keys). ``opener`` defaults to
    ``urllib.request.urlopen`` and can be replaced in tests."""

    def __init__(self, endpoint: str, bucket: str, access_key: str, secret_key: str, region: str = "us-east-1",
                 session_token: Optional[str] = None, timeout: float = 30.0, opener=None,
                 clock: Callable[[], float] = None):
        self.endpoint = endpoint.rstrip("/")
        self.bucket = bucket
        self.signer = SigV4(access_key, secret_key, region, "s3", session_token, clock)
        self.timeout = timeout
        self._open = opener or urllib.request.urlopen

    def _url(self, key: str = "", query: str = "") -> str:
        path = f"/{_quote(self.bucket)}"
        if key:
            path += "/" + _quote(key, safe="-_.~/")
        return self.endpoint + path + (f"?{query}" if query else "")

    def _request(self, method: str, url: str, body: bytes = b"", headers: Optional[dict] = None) -> bytes:
        h = dict(headers or {})
        if method in ("PUT", "POST"):
            h["content-length"] = str(len(body))
        signed = self.signer.sign(method, url, h, hashlib.sha256(body).hexdigest())
        req = urllib.request.Request(url, data=body if method in ("PUT", "POST") else None, method=method,
                                     headers=signed["headers"])
        try:
            with self._open(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NoSuchKey(url) from None
            detail = e.read()[:500].decode("utf-8", "replace")
            raise OSError(f"S3 {method} {url} failed: HTTP {e.code} {detail}") from None

    def put_object(self, key: str, data: bytes) -> None:
        self._request("PUT", self._url(key), bytes(data))

    def get_object(self, key: str, byte_range: Optional[tuple[int, int]] = None) -> bytes:
        headers = {}
        if byte_range is not None:
            off, n = byte_range
            if n <= 0:
                return b""
            headers["range"] = f"bytes={off}-{off + n - 1}"
        return self._request("GET", self._url(key), headers=headers)

    def list_objects(self, prefix: str = "") -> list[str]:
        keys: list[str] = []
        token = None
        while True:
            q = {"list-type": "2", "prefix": prefix}
            if token:
                q["continuation-token"] = token
            body = self._request("GET", self._url(query=urllib.parse.urlencode(q, quote_via=urllib.parse.quote)))
            root = ET.fromstring(body)
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
            for c in root.findall(f"{ns}Contents"):
                k = c.find(f"{ns}Key")
                if k is not None and k.text:
                    keys.append(k.text)
            trunc = root.find(f"{ns}IsTruncated")
            nxt = root.find(f"{ns}NextContinuationToken")
            if trunc is not None and trunc.text == "true" and nxt is not None and nxt.text:
                token = nxt.text
            else:
                return keys

    def delete_object(self, key: str) -> None:
        try:
            self._request("DELETE", self._url(key))
        except NoSuchKey:
            pass
