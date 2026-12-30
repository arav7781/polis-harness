"""Connections: CRUD, validation, secrets handling and connection tests
against a fake local provider server (no network)."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import pytest

from polis.studio.connections import Connections, sigv4_headers
from polis.studio.providers import get_provider, load_catalog
from polis.studio.vault import EnvVault, KEY_ENV, LocalVault, generate_key

KEY = "sk-test-SECRETKEY-0123456789abcdef"


# ---------------------------------------------------------------------------
# a fake provider server (stdlib, 127.0.0.1, its own thread)
# ---------------------------------------------------------------------------

@dataclass
class Reply:
    status: int = 200
    body: Any = None                      # dict/list -> JSON, str/bytes as is
    headers: dict = field(default_factory=dict)
    chunks: Optional[list] = None         # streamed body parts (SSE)
    delay: float = 0.0


@dataclass
class Seen:
    method: str
    path: str
    query: dict
    headers: dict
    body: Any
    raw: bytes


class FakeServer:
    """``route(method, path, reply_or_fn)``; a list of replies is served in
    order (the last one repeats). ``requests`` records what arrived."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}
        self.requests: list[Seen] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _serve(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                parts = urllib.parse.urlsplit(self.path)
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw
                seen = Seen(self.command, parts.path, dict(urllib.parse.parse_qsl(parts.query)),
                            {k.lower(): v for k, v in self.headers.items()}, body, raw)
                server.requests.append(seen)
                handler = server.routes.get((self.command, parts.path))
                if handler is None:
                    reply = Reply(404, {"error": {"message": "no such route"}})
                elif isinstance(handler, list):
                    reply = handler.pop(0) if len(handler) > 1 else handler[0]
                elif callable(handler):
                    reply = handler(seen)
                else:
                    reply = handler
                if reply.delay:
                    time.sleep(reply.delay)
                try:
                    self.send_response(reply.status)
                    for k, v in reply.headers.items():
                        self.send_header(k, v)
                    if reply.chunks is not None:
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        for c in reply.chunks:
                            self.wfile.write(c.encode() if isinstance(c, str) else c)
                            self.wfile.flush()
                        return
                    data = reply.body
                    if isinstance(data, (dict, list)):
                        data = json.dumps(data).encode()
                        self.send_header("Content-Type", "application/json")
                    elif isinstance(data, str):
                        data = data.encode()
                    data = data or b""
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            do_GET = _serve
            do_POST = _serve

        class Server(ThreadingHTTPServer):
            request_queue_size = 1024          # a swarm connects all at once

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02},
                                       daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def route(self, method: str, path: str, reply: Any) -> None:
        self.routes[(method, path)] = reply

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


@pytest.fixture
def conns(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    vault = LocalVault(tmp_path / "vault.json", key=generate_key())
    return Connections(tmp_path / "state", vault, env_vault=False, timeout=5.0)


def run(coro):
    return asyncio.run(coro)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------

def test_catalog():
    cat = load_catalog()
    assert len(cat) == 22
    assert {p.style for p in cat} <= {"openai", "anthropic", "gemini", "azure", "bedrock"}
    assert get_provider("anthropic").style == "anthropic"
    with pytest.raises(KeyError):
        get_provider("nope")
    cat[0].name = "changed"                                  # copies, not the cache
    assert load_catalog()[0].name != "changed"


# ---------------------------------------------------------------------------
# CRUD and validation
# ---------------------------------------------------------------------------

def test_create_stores_key_only_in_vault(conns, tmp_path):
    c = conns.create_connection("openai", "My OpenAI", {"api_key": KEY})
    assert c.id.startswith("conn_") and len(c.id) == 13
    assert c.key_hint == "sk-...cdef" and c.status == "untested"
    doc = (tmp_path / "state" / "connections" / f"{c.id}.json").read_text()
    assert KEY not in doc and "SECRETKEY" not in doc
    assert KEY not in json.dumps(c.to_dict()) and KEY not in repr(c)
    assert KEY not in json.dumps([x.to_dict() for x in conns.list_connections()])
    assert conns.vault.get(c.id)["api_key"] == KEY
    assert conns.get_connection(c.id).name == "My OpenAI"
    # a new service over the same directory sees it
    again = Connections(tmp_path / "state", conns.vault, env_vault=False)
    assert [x.id for x in again.list_connections()] == [c.id]


def test_validation_errors(conns):
    with pytest.raises(ValueError, match="Unknown provider"):
        conns.create_connection("nope", "x", {"api_key": KEY})
    with pytest.raises(ValueError, match="API key is required"):
        conns.create_connection("openai", "x", {})
    with pytest.raises(ValueError, match="web address"):
        conns.create_connection("custom", "x", {}, base_url="ftp://example.com")
    with pytest.raises(ValueError, match="Base URL is required"):
        conns.create_connection("custom", "x", {})
    with pytest.raises(ValueError, match="Deployment name is required"):
        conns.create_connection("azure", "x", {"api_key": KEY}, base_url="https://r.openai.azure.com")
    with pytest.raises(ValueError, match="no setting called 'colour'"):
        conns.create_connection("openai", "x", {"api_key": KEY, "colour": "red"})
    with pytest.raises(ValueError, match="Region"):
        conns.create_connection("bedrock", "x", {"access_key_id": "AKIA", "secret_access_key": "s"},
                                extra={"region": "mars"})
    with pytest.raises(ValueError, match="80 characters"):
        conns.create_connection("openai", "n" * 81, {"api_key": KEY})
    assert conns.list_connections() == []                   # nothing half-made


def test_local_provider_needs_no_key_and_fields_are_sorted(conns, tmp_path):
    o = conns.create_connection("ollama", "", {})
    assert o.name == "Ollama" and o.base_url == "http://localhost:11434/v1" and o.key_hint == ""
    assert not conns.vault.has(o.id)
    # everything posted in one bag lands where it belongs
    a = conns.create_connection("azure", "Azure", {"api_key": KEY, "deployment": "gpt41",
                                                   "base_url": "https://r.openai.azure.com/"},
                                extra={})
    assert a.base_url == "https://r.openai.azure.com"
    assert a.extra == {"deployment": "gpt41", "api_version": "2024-10-21"}
    b = conns.create_connection("bedrock", "AWS", {},
                                extra={"access_key_id": "AKIAIOSFODNN7EXAMPLE",
                                       "secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"})
    assert b.extra == {"region": "us-east-1"} and b.key_hint == "AKI...MPLE"
    doc = (tmp_path / "state" / "connections" / f"{b.id}.json").read_text()
    assert "wJalr" not in doc


def test_env_key_fallback(tmp_path):
    vault = LocalVault(tmp_path / "vault.json", key=generate_key())
    conns = Connections(tmp_path / "state", vault,
                        env_vault=EnvVault({"OPENAI_API_KEY": "sk-from-env-0123456789wxyz"}))
    c = conns.create_connection("openai", "env", {})
    assert c.extra["key_source"] == "env:OPENAI_API_KEY" and c.key_hint == "sk-...wxyz"
    assert not vault.has(c.id)
    assert conns.secrets_for(c)["api_key"] == "sk-from-env-0123456789wxyz"


def test_update_and_delete(conns):
    c = conns.create_connection("openai", "One", {"api_key": KEY})
    c2 = conns.update_connection(c.id, name="Two")
    assert c2.name == "Two" and conns.vault.get(c.id)["api_key"] == KEY
    new_key = "sk-new-0000000000000000zz99"
    c3 = conns.update_connection(c.id, secrets={"api_key": new_key})
    assert c3.key_hint == "sk-...zz99" and conns.vault.get(c.id)["api_key"] == new_key
    with pytest.raises(ValueError, match="API key is required"):
        conns.update_connection(c.id, secrets={"api_key": ""})   # removing a required key
    with pytest.raises(ValueError, match="empty"):
        conns.update_connection(c.id, name="  ")
    cu = conns.create_connection("custom", "gw", {"api_key": KEY}, base_url="https://llm.internal/v1")
    cu2 = conns.update_connection(cu.id, secrets={"api_key": None}, base_url="http://10.0.0.5:8000/v1")
    assert cu2.key_hint == "" and not conns.vault.has(cu.id) and cu2.base_url == "http://10.0.0.5:8000/v1"
    conns.delete_connection(c.id)
    assert not conns.vault.has(c.id)
    with pytest.raises(KeyError):
        conns.get_connection(c.id)
    with pytest.raises(KeyError):
        conns.delete_connection(c.id)
    with pytest.raises(KeyError):
        conns.get_connection("../../etc/passwd")


# ---------------------------------------------------------------------------
# test_connection against the fake server
# ---------------------------------------------------------------------------

def test_openai_style_test_lists_models(conns, server):
    server.route("GET", "/v1/models", Reply(200, {"object": "list", "data": [
        {"id": "gpt-4.1-mini"}, {"id": "text-embedding-3-small"}, {"id": "zeta-model"}, {"id": "gpt-4.1"},
        {"id": "whisper-1"}]}))
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    r = run(conns.test_connection(c.id))
    assert r.ok, r.error
    ids = [m["id"] for m in r.models]
    assert ids == ["gpt-4.1", "gpt-4.1-mini", "zeta-model"]          # curated first, no embeddings
    assert r.models[0]["context"] == 1047576 and r.latency_ms >= 0
    assert server.requests[-1].headers["authorization"] == f"Bearer {KEY}"
    doc = conns.get_connection(c.id)
    assert doc.status == "ok" and doc.last_checked and [m["id"] for m in doc.models] == ids
    refs = [m["ref"] for m in conns.models()]
    assert refs == [f"{c.id}/gpt-4.1", f"{c.id}/gpt-4.1-mini", f"{c.id}/zeta-model"]
    assert conns.models()[0]["provider"] == "openai" and conns.models()[0]["connection_id"] == c.id


def test_rejected_key_is_explained_and_not_echoed(conns, server):
    server.route("GET", "/v1/models", Reply(401, {"error": {"message": f"Incorrect API key provided: {KEY}"}}))
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    r = run(conns.test_connection(c.id))
    assert not r.ok
    assert r.error.startswith("The key was rejected (401). Check that you copied the whole key.")
    assert KEY not in r.error
    doc = conns.get_connection(c.id)
    assert doc.status == "error" and doc.error == r.error and doc.models == []


def test_timeout_and_unreachable(tmp_path, server):
    vault = LocalVault(tmp_path / "vault.json", key=generate_key())
    conns = Connections(tmp_path / "state", vault, env_vault=False, timeout=0.3)
    server.route("GET", "/v1/models", Reply(200, {"data": []}, delay=1.5))
    c = conns.create_connection("openai", "slow", {"api_key": KEY}, base_url=server.url + "/v1")
    t0 = time.time()
    r = run(conns.test_connection(c.id))
    assert not r.ok and "didn't answer within 0.3 seconds" in r.error
    assert time.time() - t0 < 1.4
    dead = conns.create_connection("lmstudio", "dead", {}, base_url=f"http://127.0.0.1:{free_port()}/v1")
    r2 = run(conns.test_connection(dead.id))
    assert not r2.ok and r2.error.startswith("Couldn't reach 127.0.0.1") and "running" in r2.error


def test_not_json_and_404(conns, server):
    server.route("GET", "/v1/models", Reply(200, "<html>hello</html>"))
    c = conns.create_connection("custom", "x", {}, base_url=server.url + "/v1")
    r = run(conns.test_connection(c.id))
    assert not r.ok and "doesn't look like" in r.error
    c2 = conns.create_connection("custom", "y", {}, base_url=server.url + "/nothing")
    r2 = run(conns.test_connection(c2.id))
    assert not r2.ok and "(404)" in r2.error


def test_anthropic_style(conns, server):
    server.route("GET", "/v1/models", Reply(200, {"data": [
        {"id": "claude-sonnet-5-6", "display_name": "Claude Sonnet 5.6", "type": "model"}], "has_more": False}))
    c = conns.create_connection("anthropic", "a", {"api_key": KEY}, base_url=server.url)
    r = run(conns.test_connection(c.id))
    assert r.ok, r.error
    seen = server.requests[-1]
    assert seen.headers["x-api-key"] == KEY and seen.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in seen.headers
    assert "claude-sonnet-5-6" in [m["id"] for m in r.models]


def test_gemini_strips_model_prefix(conns, server):
    server.route("GET", "/v1beta/openai/models", Reply(200, {"data": [
        {"id": "models/gemini-2.5-flash"}, {"id": "models/text-embedding-004"}]}))
    c = conns.create_connection("gemini", "g", {"api_key": KEY}, base_url=server.url + "/v1beta/openai")
    r = run(conns.test_connection(c.id))
    assert r.ok and [m["id"] for m in r.models] == ["gemini-2.5-flash"]


def test_azure_style(conns, server):
    server.route("GET", "/openai/models", Reply(200, {"data": [{"id": "gpt-4.1"}]}))
    c = conns.create_connection("azure", "az", {"api_key": KEY}, base_url=server.url,
                                extra={"deployment": "prod-gpt41", "deployments": "mini, prod-gpt41"})
    r = run(conns.test_connection(c.id))
    assert r.ok, r.error
    seen = server.requests[-1]
    assert seen.headers["api-key"] == KEY and seen.query == {"api-version": "2024-10-21"}
    assert [m["id"] for m in r.models] == ["prod-gpt41", "mini"]


def test_bedrock_style_is_sigv4_signed(conns, server):
    server.route("GET", "/foundation-models", Reply(200, {"modelSummaries": [
        {"modelId": "meta.llama3-3-70b-instruct-v1:0", "modelName": "Llama 3.3 70B",
         "inputModalities": ["TEXT"], "outputModalities": ["TEXT"]},
        {"modelId": "amazon.titan-embed-text-v2:0", "outputModalities": ["EMBEDDING"]},
        {"modelId": "amazon.nova-pro-v1:0", "modelName": "Nova Pro",
         "inputModalities": ["TEXT", "IMAGE"], "outputModalities": ["TEXT"]}]}))
    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    c = conns.create_connection("bedrock", "aws", {"access_key_id": "AKIAIOSFODNN7EXAMPLE",
                                                   "secret_access_key": secret}, base_url=server.url,
                                extra={"region": "eu-west-1"})
    r = run(conns.test_connection(c.id))
    assert r.ok, r.error
    assert [m["id"] for m in r.models] == ["meta.llama3-3-70b-instruct-v1:0", "amazon.nova-pro-v1:0"]
    assert r.models[1]["vision"] is True
    seen = server.requests[-1]
    auth = seen.headers["authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/")
    assert "/eu-west-1/bedrock/aws4_request" in auth and secret not in auth
    when = dt.datetime.strptime(seen.headers["x-amz-date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)
    expect = sigv4_headers("GET", server.url + "/foundation-models", region="eu-west-1", service="bedrock",
                           access_key="AKIAIOSFODNN7EXAMPLE", secret_key=secret, now=when,
                           headers={"Accept": "application/json"})
    assert expect["Authorization"] == auth


def test_bedrock_forbidden(conns, server):
    server.route("GET", "/foundation-models", Reply(403, {"message": "The security token included in the "
                                                                     "request is invalid."}))
    c = conns.create_connection("bedrock", "aws", {"access_key_id": "AKIA0000000000000000",
                                                   "secret_access_key": "x" * 40}, base_url=server.url)
    r = run(conns.test_connection(c.id))
    assert not r.ok and r.error.startswith("AWS refused the request (403).")
    assert "security token" in r.error


def test_missing_saved_key(conns, server):
    c = conns.create_connection("openai", "o", {"api_key": KEY}, base_url=server.url + "/v1")
    conns.vault.delete(c.id)
    r = run(conns.test_connection(c.id))
    assert not r.ok and "no api key saved" in r.error
    assert server.requests == []


def test_sigv4_aws_test_vectors():
    when = dt.datetime(2015, 8, 30, 12, 36, 0, tzinfo=dt.timezone.utc)
    common = dict(region="us-east-1", service="service", access_key="AKIDEXAMPLE",
                  secret_key="wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", now=when, content_sha256_header=False)
    # get-vanilla and get-vanilla-query-order-key-case from the AWS SigV4 test suite
    a = sigv4_headers("GET", "https://example.amazonaws.com/", **common)
    assert a["Authorization"].endswith("SignedHeaders=host;x-amz-date, Signature="
                                       "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31")
    b = sigv4_headers("GET", "https://example.amazonaws.com/?Param2=value2&Param1=value1", **common)
    assert b["Authorization"].endswith("b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500")
