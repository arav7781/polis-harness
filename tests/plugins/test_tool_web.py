"""Tests for polis.plugins.tool_web (local http.server only, no external network)."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from polis.kernel.services import ToolInvocation
from polis.kernel.types import ToolCall
from polis.plugins import tool_web
from polis.plugins.tool_web import Plugin, address_blocked, html_to_text
from polis.testing import SimpleTools, make_ctx

HTML = """<!doctype html><html><head><title>Test  Page</title>
<style>body{color:red}</style><script>var secret = 1;</script></head>
<body><nav>Home | About</nav>
<h1>Main heading</h1><p>Hello <b>world</b>, see <a href="/other">the other page</a>.</p>
<h2>List</h2><ul><li>first</li><li>second</li></ul>
<footer>copyright footer</footer></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep test output quiet
        pass

    def _send(self, code, body: bytes, ctype: str, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        port = self.server.server_address[1]
        p = self.path
        if p == "/page":
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
        elif p == "/json":
            self._send(200, b'{"a":1,"b":[1,2]}', "application/json")
        elif p == "/latin1":
            self._send(200, "caf\xe9".encode("latin-1"), "text/plain; charset=iso-8859-1")
        elif p == "/big":
            self._send(200, b"x" * 5000, "text/plain")
        elif p == "/ua":
            self._send(200, self.headers.get("User-Agent", "").encode(), "text/plain")
        elif p == "/redir":
            self._send(302, b"", "text/plain", {"Location": "/page"})
        elif p == "/redir-local":
            self._send(302, b"", "text/plain", {"Location": f"http://localhost:{port}/page"})
        elif p.startswith("/loop"):
            n = int(p[5:] or 0)
            self._send(302, b"", "text/plain", {"Location": f"/loop{n + 1}"})
        elif p == "/missing":
            self._send(404, b"<html><body><p>not here</p></body></html>", "text/html")
        else:
            self._send(200, b"ok", "text/plain")


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


async def _setup(**cfg):
    tools = SimpleTools()
    ctx = await make_ctx(tools=tools)
    pctx = await ctx.plugin(Plugin, Plugin.Config(**cfg))
    return ctx, pctx, tools


def call(tools, name, **args):
    return tools.execute(ToolInvocation(ToolCall("c1", name, args), None))


def run(coro):
    return asyncio.run(coro)


def test_registers_and_unregisters():
    async def go():
        ctx, pctx, tools = await _setup()
        assert tools.get("web_fetch").permission == "network"
        assert tools.get("web_search").permission == "network"
        await pctx.dispose()
        assert tools.get("web_fetch") is None and tools.get("web_search") is None
    run(go())


def test_fetch_html(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/page")
        assert not r.is_error, r.content
        c = r.content
        assert "Title: Test Page" in c
        assert "# Main heading" in c and "## List" in c
        assert f"the other page ({server}/other)" in c
        assert "- first" in c and "- second" in c
        assert "secret" not in c and "color:red" not in c
        assert "Home | About" not in c and "copyright footer" not in c
        assert r.data["status"] == 200
    run(go())


def test_fetch_json_pretty_and_raw(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/json")
        assert '{\n  "a": 1,' in r.content
        r = await call(tools, "web_fetch", url=server + "/page", raw=True)
        assert "<script>var secret = 1;</script>" in r.content
    run(go())


def test_charset_and_user_agent(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/latin1")
        assert r.content.endswith("café")
        r = await call(tools, "web_fetch", url=server + "/ua")
        assert r.content.endswith("Polis-Harness/0.2")
    run(go())


def test_max_chars_truncation(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/big", max_chars=100)
        assert "x" * 100 in r.content and "x" * 101 not in r.content
        assert "[truncated: showing 100 of 5000 characters" in r.content
        assert r.data["truncated"] is True
    run(go())


def test_max_bytes_cap(server):
    async def go():
        _, _, tools = await _setup(allow_private=True, max_bytes=1000)
        r = await call(tools, "web_fetch", url=server + "/big")
        assert "x" * 1000 in r.content and "x" * 1001 not in r.content
        assert r.data["bytes_truncated"] is True
    run(go())


def test_redirect_followed(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/redir")
        assert not r.is_error
        assert "# Main heading" in r.content
        assert r.data["url"] == server + "/page"
        assert r.data["redirects"] == [server + "/page"]
    run(go())


def test_too_many_redirects(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/loop0")
        assert r.is_error and "too many redirects" in r.content
    run(go())


def test_http_error_status(server):
    async def go():
        _, _, tools = await _setup(allow_private=True)
        r = await call(tools, "web_fetch", url=server + "/missing")
        assert r.is_error and "Status: 404" in r.content and "not here" in r.content
    run(go())


def test_guard_blocks_hostname_resolving_to_loopback(server):
    async def go():
        _, _, tools = await _setup(allow_private=False)
        port = server.rsplit(":", 1)[1]
        r = await call(tools, "web_fetch", url=f"http://localhost:{port}/page")
        assert r.is_error and "refusing to connect" in r.content and "loopback" in r.content
        assert r.meta.get("blocked") is True
        r = await call(tools, "web_fetch", url=server + "/page")
        assert r.is_error and "refusing" in r.content
        r = await call(tools, "web_fetch", url=f"http://[::1]:{port}/page")
        assert r.is_error and "refusing" in r.content
    run(go())


def test_guard_rechecks_redirect_hops(server):
    """127.0.0.1 is allow-listed, but it redirects to localhost (also 127.0.0.1)
    which is not: the second hop must be refused."""
    async def go():
        _, _, tools = await _setup(allow_private=False, allow_hosts=["127.0.0.1"])
        ok = await call(tools, "web_fetch", url=server + "/redir")
        assert not ok.is_error, ok.content
        r = await call(tools, "web_fetch", url=server + "/redir-local")
        assert r.is_error and "refusing to connect to localhost" in r.content
    run(go())


def test_non_http_scheme_refused():
    async def go():
        _, _, tools = await _setup(allow_private=True)
        for url in ("file:///etc/passwd", "ftp://example.com/x", "gopher://x", "/relative", ""):
            r = await call(tools, "web_fetch", url=url)
            assert r.is_error, url
            assert "only http and https" in r.content
    run(go())


@pytest.mark.parametrize("addr", ["127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254",
                                  "0.0.0.0", "224.0.0.1", "240.0.0.1", "100.64.0.1", "::1", "::",
                                  "fe80::1", "fc00::1", "ff02::1", "::ffff:127.0.0.1", "2002:7f00:1::"])
def test_address_blocked(addr):
    assert address_blocked(addr)


@pytest.mark.parametrize("addr", ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"])
def test_address_public(addr):
    assert address_blocked(addr) is None


def test_html_to_text_helper():
    title, text = html_to_text("<title>T</title><h3>Sub</h3><ol><li>a</li></ol><a href='x'>y</a>",
                               "https://e.org/dir/")
    assert title == "T"
    assert "### Sub" in text and "- a" in text and "y (https://e.org/dir/x)" in text


class FakeSearch:
    def __init__(self):
        self.calls = []

    async def search(self, query, limit):
        self.calls.append((query, limit))
        return [{"title": f"R{i}", "url": f"https://r{i}.example", "snippet": f"snippet  {i}"}
                for i in range(10)]


def test_search_absent():
    async def go():
        _, _, tools = await _setup()
        r = await call(tools, "web_search", query="polis")
        assert r.is_error and "no search provider configured" in r.content
    run(go())


def test_search_present():
    async def go():
        search = FakeSearch()
        tools = SimpleTools()
        ctx = await make_ctx(tools=tools, search=search)
        await ctx.plugin(Plugin, Plugin.Config())
        r = await call(tools, "web_search", query="polis harness", limit=3)
        assert not r.is_error
        assert search.calls == [("polis harness", 3)]
        assert "1. R0\n   https://r0.example\n   snippet 0" in r.content
        assert "3. R2" in r.content and "R3" not in r.content
        assert len(r.data) == 3
    run(go())


def test_config_from_dict_and_loader():
    from polis.kernel.loader import build_config
    cfg = build_config(Plugin, {"allow_private": True, "timeout": 3})
    assert cfg.allow_private is True and cfg.timeout == 3 and cfg.max_bytes == 5 * 1024 * 1024
    assert tool_web.USER_AGENT == "Polis-Harness/0.2"
