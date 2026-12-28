"""Web tools: ``web_fetch`` and ``web_search``.

Design
------
``web_fetch(url, max_chars=20000, raw=False)`` downloads one page with
``urllib`` (run in ``asyncio.to_thread`` so the event loop never blocks) and
turns it into something a model can read:

* HTML becomes readable text through ``html.parser``: ``script``, ``style``,
  ``nav``, ``footer`` (and similar chrome) are dropped, headings become
  ``# Heading`` (one ``#`` per level), links become ``text (url)`` with the
  URL resolved against the page, list items become ``- item``. The page
  title is reported separately.
* JSON is pretty-printed. Other text is passed through. Binary bodies are
  described, not dumped.
* ``raw=True`` returns the decoded body untouched.
* The text is cut at ``max_chars`` with a note saying how much was left out.

SSRF guard. Agents fetch URLs that came from models, pages and users, so
the fetcher refuses to talk to the machine it runs on or to its network
unless ``Config.allow_private`` is set. The check is done **at connect
time**, on the very addresses the socket connects to: the connection class
resolves the host itself, refuses if *any* resolved address is loopback,
private, link-local, multicast, reserved, unspecified or otherwise not
globally routable (IPv4 and IPv6, IPv4-mapped IPv6 unwrapped), and then
connects to the vetted IP. Re-resolving later cannot swap in another
address (no DNS-rebinding window). Redirects are not followed by urllib;
the tool follows at most ``Config.max_redirects`` (5) itself, re-checking
the scheme and the address of every hop. ``Config.allow_hosts`` exempts
named hosts (an intranet allowlist). With ``Config.use_env_proxy`` the
request goes through the environment's proxy; the target host is then
checked by resolving it before the request (best effort, since the proxy
resolves it again).

Limits: ``Config.timeout`` (20 s, per socket operation), ``Config.max_bytes``
(5 MB read cap). The User-Agent is ``Polis-Harness/0.2`` and carries no
personal information.

``web_search(query, limit=5)`` delegates to a ``search`` service if some
plugin provides one (``async search(query, limit) -> list[{title, url,
snippet}]``; a sync method is tolerated). It is looked up at call time, so a
provider loaded after this plugin works. Without one the tool returns the
error ``no search provider configured``.

Both tools have permission ``network``.
"""

from __future__ import annotations

import asyncio
import codecs
import http.client
import inspect
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Callable, Optional

from polis.kernel import Plugin as _Plugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import ToolResult

USER_AGENT = "Polis-Harness/0.2"


class FetchError(Exception):
    """A fetch that must not or could not complete (reported to the model)."""


class BlockedAddress(FetchError):
    """The SSRF guard refused a destination."""


# ---------------------------------------------------------------- SSRF guard

def address_blocked(addr: str) -> Optional[str]:
    """Why ``addr`` (an IP literal) is refused, or None if it is public."""
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])  # drop an IPv6 zone id
    except ValueError:
        return "not an IP address"
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
        elif ip.teredo is not None:
            ip = ip.teredo[1]
    for attr in ("is_loopback", "is_private", "is_link_local", "is_multicast",
                 "is_reserved", "is_unspecified"):
        if getattr(ip, attr, False):
            return attr[3:].replace("_", "-")
    if not ip.is_global:
        return "not globally routable"
    return None


def _resolve(host: str, port: int) -> list[tuple[int, str]]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise FetchError(f"cannot resolve host {host!r}: {e}") from None
    out: list[tuple[int, str]] = []
    for family, _t, _p, _c, sockaddr in infos:
        item = (family, str(sockaddr[0]))
        if item not in out:
            out.append(item)
    if not out:
        raise FetchError(f"cannot resolve host {host!r}")
    return out


@dataclass
class Guard:
    """The destination policy shared by every hop of one fetch."""
    allow_private: bool = False
    allow_hosts: tuple[str, ...] = ()

    def exempt(self, host: str) -> bool:
        return self.allow_private or host.lower().strip("[]") in self.allow_hosts

    def vet(self, host: str, port: int) -> list[tuple[int, str]]:
        """Resolve ``host`` and return the addresses to connect to, or raise."""
        addrs = _resolve(host, port)
        if self.exempt(host):
            return addrs
        for _fam, addr in addrs:
            why = address_blocked(addr)
            if why:
                raise BlockedAddress(f"refusing to connect to {host} ({addr}): address is {why}")
        return addrs

    def connector(self) -> Callable[..., socket.socket]:
        """A drop-in for ``socket.create_connection`` that connects only to vetted IPs."""
        def create_connection(address: tuple, timeout: Any = socket._GLOBAL_DEFAULT_TIMEOUT,  # type: ignore[attr-defined]
                              source_address: Any = None, *args: Any, **kw: Any) -> socket.socket:
            host, port = address
            last: Optional[BaseException] = None
            for _fam, addr in self.vet(host, port):
                try:
                    return socket.create_connection((addr, port), timeout, source_address)
                except OSError as e:
                    last = e
            raise last or FetchError(f"cannot connect to {host}")
        return create_connection


def _guarded_classes(guard: Guard) -> tuple[type, type]:
    connect = guard.connector()

    class GuardedHTTP(http.client.HTTPConnection):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._create_connection = connect  # type: ignore[assignment]

    class GuardedHTTPS(http.client.HTTPSConnection):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self._create_connection = connect  # type: ignore[assignment]

    return GuardedHTTP, GuardedHTTPS


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a: Any, **kw: Any) -> None:  # we follow redirects ourselves
        return None


def _opener(guard: Guard, use_env_proxy: bool) -> urllib.request.OpenerDirector:
    if use_env_proxy:
        return urllib.request.build_opener(_NoRedirect())
    http_cls, https_cls = _guarded_classes(guard)

    class H(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(http_cls, req)

    class HS(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(https_cls, req, context=self._context)

    return urllib.request.build_opener(urllib.request.ProxyHandler({}), H(), HS(), _NoRedirect())


# ---------------------------------------------------------------- fetching

@dataclass
class Fetched:
    url: str                 # final URL after redirects
    status: int
    content_type: str
    charset: Optional[str]
    body: bytes
    truncated: bool          # body hit max_bytes
    redirects: list[str] = field(default_factory=list)


def _check_url(url: str) -> urllib.parse.SplitResult:
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme.lower() not in ("http", "https"):
        raise FetchError(f"only http and https URLs are allowed, not {parts.scheme or 'no scheme'!r}")
    if not parts.hostname:
        raise FetchError(f"URL has no host: {url!r}")
    return parts


def fetch_bytes(url: str, *, timeout: float = 20.0, max_bytes: int = 5 * 1024 * 1024,
                max_redirects: int = 5, guard: Optional[Guard] = None,
                use_env_proxy: bool = False) -> Fetched:
    """Blocking fetch with the SSRF guard and manual redirects."""
    guard = guard or Guard()
    opener = _opener(guard, use_env_proxy)
    hops: list[str] = []
    current = url.strip()
    for _ in range(max_redirects + 1):
        parts = _check_url(current)
        current = urllib.parse.urlunsplit(parts._replace(fragment=""))
        if use_env_proxy:  # the proxy connects; check the target ourselves first
            guard.vet(parts.hostname or "", parts.port or (443 if parts.scheme == "https" else 80))
        req = urllib.request.Request(current, headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,text/*;q=0.8,*/*;q=0.5",
            "Accept-Encoding": "identity",
        })
        try:
            resp = opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                nxt = urllib.parse.urljoin(current, e.headers["Location"])
                e.close()
                hops.append(nxt)
                current = nxt
                continue
            resp = e  # 4xx/5xx: still read the body
        except urllib.error.URLError as e:
            reason = e.reason
            if isinstance(reason, FetchError):
                raise reason from None
            raise FetchError(f"cannot fetch {current}: {reason}") from None
        try:
            body = resp.read(max_bytes + 1)
            headers = resp.headers
            status = getattr(resp, "status", None) or resp.getcode() or 0
        finally:
            resp.close()
        return Fetched(current, int(status), headers.get_content_type() if headers else "",
                       headers.get_content_charset() if headers else None,
                       body[:max_bytes], len(body) > max_bytes, hops)
    raise FetchError(f"too many redirects (more than {max_redirects}) starting at {url}")


# ---------------------------------------------------------------- HTML -> text

_SKIP = {"script", "style", "nav", "footer", "noscript", "template", "svg", "head", "iframe",
         "object", "canvas", "form", "button", "select"}
_BLOCK = {"p", "div", "section", "article", "main", "header", "aside", "blockquote", "table",
          "tr", "ul", "ol", "dl", "dt", "dd", "figure", "figcaption", "address", "hr", "body"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "area", "base", "col",
         "embed", "param", "track"}


class _TextExtractor(HTMLParser):
    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.title = ""
        self.out: list[str] = []
        self.skip = 0                     # depth inside skipped elements
        self.in_title = False
        self.pre = 0
        self.links: list[tuple[str, int]] = []  # (href, index in out where link text starts)

    # helpers
    def _newline(self, n: int = 1) -> None:
        self.out.append("\n" * n)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag == "title" and not self.title:
            self.in_title = True
            return
        if tag in _SKIP:
            if tag not in _VOID:
                self.skip += 1
            return
        if self.skip:
            return
        a = dict(attrs)
        if tag in _BLOCK:
            self._newline(2)
        if tag == "br":
            self._newline()
        elif tag == "img" and a.get("alt"):
            self.out.append(f"[image: {a['alt']}]")
        elif re.fullmatch(r"h[1-6]", tag):
            self._newline(2)
            self.out.append("#" * int(tag[1]) + " ")
        elif tag == "li":
            self._newline()
            self.out.append("- ")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag == "pre":
            self._newline(2)
            self.pre += 1
        elif tag == "a":
            self.links.append((a.get("href") or "", len(self.out)))

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self.in_title:
            self.in_title = False
            return
        if tag in _SKIP:
            if tag not in _VOID and self.skip:
                self.skip -= 1
            return
        if self.skip:
            return
        if tag == "a" and self.links:
            href, start = self.links.pop()
            text = "".join(self.out[start:]).strip()
            href = href.strip()
            if href and not href.lower().startswith(("javascript:", "#", "data:")):
                url = urllib.parse.urljoin(self.base, href)
                self.out.append(f" ({url})" if text else url)
        elif re.fullmatch(r"h[1-6]", tag) or tag in _BLOCK:
            self._newline(2)
        elif tag == "pre":
            self.pre = max(0, self.pre - 1)
            self._newline(2)
        elif tag == "li":
            self._newline()

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title += data
            return
        if self.skip:
            return
        if self.pre:
            self.out.append(data)
        else:
            self.out.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        raw = "".join(self.out)
        lines = [ln.strip() if not ln.startswith("    ") else ln.rstrip() for ln in raw.split("\n")]
        txt = "\n".join(lines)
        txt = re.sub(r"\n{3,}", "\n\n", txt)
        txt = re.sub(r"[ \t]{2,}", " ", txt)
        return txt.strip()


def html_to_text(html: str, base_url: str = "") -> tuple[str, str]:
    """Return ``(title, readable_text)`` for an HTML document."""
    p = _TextExtractor(base_url)
    try:
        p.feed(html)
        p.close()
    except Exception:  # html.parser is lenient; never fail a fetch on bad markup
        pass
    return re.sub(r"\s+", " ", p.title).strip(), p.text()


_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([A-Za-z0-9_\-:.]+)""", re.I)


def decode_body(body: bytes, charset: Optional[str], content_type: str = "") -> str:
    """Decode with the header charset, a ``<meta charset>``, a BOM, or UTF-8."""
    candidates: list[str] = []
    if body.startswith(codecs.BOM_UTF8):
        candidates.append("utf-8-sig")
    if charset:
        candidates.append(charset)
    if "html" in content_type or not charset:
        m = _META_CHARSET.search(body[:4096])
        if m:
            candidates.append(m.group(1).decode("ascii", "ignore"))
    candidates.append("utf-8")
    for enc in candidates:
        try:
            codecs.lookup(enc)
        except LookupError:
            continue
        return body.decode(enc, errors="replace")
    return body.decode("utf-8", errors="replace")


def _is_text(ct: str) -> bool:
    return (not ct or ct.startswith("text/") or "json" in ct or "xml" in ct
            or "javascript" in ct or ct in ("application/x-www-form-urlencoded",))


def render(f: Fetched, *, raw: bool = False) -> tuple[str, str]:
    """Turn a fetched body into ``(title, text)`` for the model."""
    ct = f.content_type.lower()
    if not _is_text(ct) and not raw:
        return "", f"[binary content of type {ct} ({len(f.body)} bytes) not shown]"
    text = decode_body(f.body, f.charset, ct)
    if raw:
        return "", text
    if "html" in ct or (not ct and re.search(r"<html|<body|<!doctype html", text[:2048], re.I)):
        return html_to_text(text, f.url)
    if "json" in ct:
        try:
            return "", json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError:
            return "", text
    return "", text


def truncate(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    note = (f"\n\n[truncated: showing {max_chars} of {len(text)} characters; "
            f"call web_fetch again with a larger max_chars to see more]")
    return text[:max_chars] + note, True


# ---------------------------------------------------------------- plugin

FETCH_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string", "description": "An http:// or https:// URL."},
        "max_chars": {"type": "integer", "description": "Cut the text after this many characters.",
                      "default": 20000, "minimum": 1},
        "raw": {"type": "boolean", "description": "Return the body as is (no HTML to text).",
                "default": False},
    },
    "required": ["url"],
}

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "What to search the web for."},
        "limit": {"type": "integer", "description": "Number of results (1-20).", "default": 5,
                  "minimum": 1, "maximum": 20},
    },
    "required": ["query"],
}


class Plugin(_Plugin):
    """Registers ``web_fetch`` and ``web_search`` on the ``tools`` service."""

    name = "tool_web"
    requires = ("tools",)
    provides = ()

    @dataclass
    class Config:
        allow_private: bool = False       # let the guard pass loopback/private/... addresses
        allow_hosts: list = field(default_factory=list)  # host names exempt from the guard
        timeout: float = 20.0             # seconds per socket operation
        max_bytes: int = 5 * 1024 * 1024  # read cap
        max_redirects: int = 5
        use_env_proxy: bool = False       # go through HTTP(S)_PROXY from the environment

    def setup(self) -> None:
        self.cfg = self.config if isinstance(self.config, Plugin.Config) else Plugin.Config(
            **(self.config or {}))
        tools = self.ctx.require("tools")
        per_call = self.cfg.timeout * (self.cfg.max_redirects + 1) + 5
        self.ctx.effect(tools.register(Tool(
            "web_fetch",
            "Fetch a web page (http/https) and return its readable text: HTML converted to text "
            "(headings as '# ', links as 'text (url)', lists as '- '), JSON pretty-printed. "
            "Private and local network addresses are refused.",
            FETCH_SCHEMA, self.web_fetch, permission="network", timeout=per_call)))
        self.ctx.effect(tools.register(Tool(
            "web_search",
            "Search the web. Returns a numbered list of results with title, URL and snippet.",
            SEARCH_SCHEMA, self.web_search, permission="network", timeout=self.cfg.timeout + 10)))

    # -- tools ----------------------------------------------------------------
    async def web_fetch(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        url = str(args.get("url") or "").strip()
        raw = bool(args.get("raw", False))
        try:
            max_chars = int(args.get("max_chars", 20000))
        except (TypeError, ValueError):
            return ToolResult("max_chars must be an integer", is_error=True)
        if max_chars < 1:
            return ToolResult("max_chars must be at least 1", is_error=True)
        guard = Guard(bool(self.cfg.allow_private),
                      tuple(h.lower() for h in (self.cfg.allow_hosts or ())))
        try:
            _check_url(url)
            f = await asyncio.to_thread(
                fetch_bytes, url, timeout=float(self.cfg.timeout), max_bytes=int(self.cfg.max_bytes),
                max_redirects=int(self.cfg.max_redirects), guard=guard,
                use_env_proxy=bool(self.cfg.use_env_proxy))
        except FetchError as e:
            return ToolResult(f"web_fetch: {e}", is_error=True,
                              meta={"blocked": isinstance(e, BlockedAddress)})
        except (OSError, http.client.HTTPException, ValueError) as e:
            return ToolResult(f"web_fetch: cannot fetch {url}: {type(e).__name__}: {e}", is_error=True)
        title, text = render(f, raw=raw)
        text, cut = truncate(text, max_chars)
        head = [f"URL: {f.url}"]
        if f.redirects:
            head.append(f"Redirected {len(f.redirects)} time(s)")
        head.append(f"Status: {f.status}  Content-Type: {f.content_type or 'unknown'}")
        if title:
            head.append(f"Title: {title}")
        if f.truncated:
            head.append(f"[body cut at {self.cfg.max_bytes} bytes]")
        content = "\n".join(head) + "\n\n" + text
        data = {"url": f.url, "status": f.status, "content_type": f.content_type, "title": title,
                "redirects": f.redirects, "truncated": cut, "bytes_truncated": f.truncated}
        return ToolResult(content, is_error=f.status >= 400, data=data,
                          meta={"truncated": cut or f.truncated})

    async def web_search(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult("web_search: query is empty", is_error=True)
        try:
            limit = max(1, min(20, int(args.get("limit", 5))))
        except (TypeError, ValueError):
            return ToolResult("web_search: limit must be an integer", is_error=True)
        provider = self.ctx.get("search")
        if provider is None or not hasattr(provider, "search"):
            return ToolResult("web_search: no search provider configured", is_error=True)
        try:
            r = provider.search(query, limit)
            if inspect.isawaitable(r):
                r = await r
        except Exception as e:
            return ToolResult(f"web_search: search provider failed: {type(e).__name__}: {e}",
                              is_error=True)
        results = [dict(x) for x in list(r or [])[:limit] if isinstance(x, dict)]
        if not results:
            return ToolResult(f"No results for {query!r}.", data=[])
        lines = []
        for i, x in enumerate(results, 1):
            lines.append(f"{i}. {x.get('title') or '(no title)'}\n   {x.get('url', '')}")
            if x.get("snippet"):
                snippet = re.sub(r"\s+", " ", str(x["snippet"])).strip()
                lines.append(f"   {snippet}")
        return ToolResult("\n".join(lines), data=results)
