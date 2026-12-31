"""The scripted model and the benchmark tools behind HTTP, on 127.0.0.1 only.

Some harnesses can only reach a model over HTTP (OpenCode: an OpenAI-compatible
``baseURL``) and can only reach tools that are not their own through MCP. This
module serves both from one local process (or from inside a benchmark worker):

* ``POST /v1/chat/completions``: an OpenAI-compatible Chat Completions endpoint,
  plain JSON or server-sent events (``"stream": true``), whose answers come from a
  *policy*: the same scripted behaviour the in-process adapters use
  (``bench.harnesses.common.decide`` by default). Model latency is
  ``await asyncio.sleep(latency)`` per call, as in every other adapter.
  ``GET /v1/models`` lists the one model.
* ``POST /mcp``: a minimal MCP server (streamable HTTP transport, JSON responses,
  no server-initiated messages): ``initialize``, ``tools/list``, ``tools/call``,
  ``ping``. The tools are given by the caller (``work`` and the contention tools
  by default).
* ``GET /stats``: request counts by kind, for the results file.

It is not a model and it answers only the benchmark's prompts. The same server
serves Polis's OpenAI-compatible adapter in the "Polis (HTTP)" rows, so both
harnesses pay the same HTTP round trips to the same model.

    python -m bench.harnesses.http_stub --port 0 --latency 0.05     # prints "LISTENING <port>"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Awaitable, Callable, Optional

from .common import decide, work

TITLE_HINTS = ("title generator", "generate a title", "a short title", "conversation title")


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                out.append(str(p.get("text") or p.get("content") or ""))
            else:
                out.append(str(p))
        return "\n".join(out)
    return str(content)


def messages_of(body: dict) -> tuple[str, list[str], list[str], str]:
    """(system text, user texts, tool results in order, every character of the input)."""
    msgs = body.get("messages") or []
    system, users, results, parts = [], [], [], []
    for m in msgs:
        role = m.get("role")
        t = _text(m.get("content"))
        if role in ("system", "developer"):
            system.append(t)
        elif role == "user":
            users.append(t)
        elif role == "tool":
            results.append(t)
        elif role == "assistant":
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or {}
                t += f"\n{fn.get('name')}({fn.get('arguments')})"
        parts.append(t)
    return "\n".join(system), users, results, "\n".join(parts)


def is_title_request(body: dict) -> bool:
    """A harness's own side request (OpenCode names every new session with a model
    call): no tools, and a system prompt about titles."""
    if body.get("tools"):
        return False
    system, _, _, _ = messages_of(body)
    s = system.lower()
    return any(h in s for h in TITLE_HINTS)


def tool_names(body: dict) -> list[str]:
    return [((t.get("function") or {}).get("name") or t.get("name") or "") for t in body.get("tools") or []]


def resolve_tool(name: str, available: list[str]) -> str:
    """The wire name of a benchmark tool: MCP tools reach a model as
    ``<server>_<tool>``; pick the available name that ends with the tool's name."""
    if not available or name in available:
        return name
    for a in available:
        if a.endswith("_" + name) or a.endswith("." + name) or a.endswith("__" + name):
            return a
    return name


# -- policies ------------------------------------------------------------------------

Policy = Callable[[dict], Awaitable[dict]]


FANOUT_RE = re.compile(r"Fan out (\d+) jobs")
CHILD_DONE_RE = re.compile(r"done P-c\d+: P-c\d+:\d+:ok")


def _fanout_turn(body: dict, users: list, results: list):
    """The fan-out parent (bench_fanout): one planning turn that starts K children
    with the harness's own sub-agent tool, then a merge turn that returns the
    children's answers. Polis: one ``fan_out`` call with K jobs; OpenCode: K calls
    of its ``task`` tool in one turn (it runs them concurrently); DeepSeek Harness: K
    calls of its ``subagent`` tool in one turn (children run in the background)."""
    from .common import prompt_for
    m = next((FANOUT_RE.search(u) for u in users if FANOUT_RE.search(u or "")), None)
    if m is None:
        return None
    k, avail = int(m.group(1)), tool_names(body)
    if "subagent" in avail:
        # DeepSeek Harness: the tool answers "started subagent <name>" at once; each finished
        # child then reports in a message to the parent, which starts another parent turn. The
        # merge turn is the first one that has every child's report; earlier turns just wait.
        if not results:
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"call_0_{j}", "type": "function", "function": {"name": "subagent", "arguments": json.dumps(
                    {"description": f"job {j}", "prompt": prompt_for(f"P-c{j}")})}} for j in range(k)]}
        done = dict.fromkeys(x for u in users for x in CHILD_DONE_RE.findall(u or ""))
        return {"role": "assistant", "content": "\n".join(done) if len(done) >= k else f"waiting: {len(done)} of {k}"}
    if results:
        return {"role": "assistant", "content": "\n".join(results)}
    if "fan_out" in avail:
        jobs = [{"agent": "bench_child", "prompt": prompt_for(f"P-c{j}")} for j in range(k)]
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_0_0", "type": "function",
             "function": {"name": "fan_out", "arguments": json.dumps({"jobs": jobs, "concurrency": k})}}]}
    if "task" in avail:
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_0_{j}", "type": "function", "function": {"name": "task", "arguments": json.dumps(
                {"description": f"job {j}", "prompt": prompt_for(f"P-c{j}"), "subagent_type": "benchchild"})}}
            for j in range(k)]}
    return None


def harness_policy(latency: float, decide_fn=decide, policies: Optional[dict] = None) -> Policy:
    """The harness benchmarks' behaviour (bench.harnesses.common.decide) over HTTP.
    Returns an OpenAI ``message`` dict. ``policies`` holds alternatives chosen with
    ``POST /policy {"name": ...}`` (the contention benchmark's read-modify-write and
    atomic behaviours); the active one is ``policies["_active"]``."""
    policies = policies if policies is not None else {}

    async def policy(body: dict) -> dict:
        await asyncio.sleep(latency)
        if is_title_request(body):
            return {"role": "assistant", "content": "Benchmark task"}
        _, users, results, _ = messages_of(body)
        fo = _fanout_turn(body, users, results)
        if fo is not None:
            return fo
        user = next((u for u in users if "task " in u or "contention" in u), users[0] if users else "")
        fn = policies.get(policies.get("_active", ""), decide_fn)
        kind, out = fn(user, results)
        if kind == "final":
            return {"role": "assistant", "content": out}
        calls = out if isinstance(out, list) else [out]
        avail = tool_names(body)
        n = len(results)
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n}_{j}", "type": "function",
             "function": {"name": resolve_tool(nm, avail), "arguments": json.dumps(args)}}
            for j, (nm, args) in enumerate(calls)]}

    return policy


# -- the server ----------------------------------------------------------------------

class Stub:
    """One Starlette app: the model endpoint and the MCP endpoint."""

    def __init__(self, policy: Policy, tools: Optional[dict] = None, model: str = "scripted",
                 policies: Optional[dict] = None):
        self.policy = policy
        self.policies = policies if policies is not None else {}
        self.tools = tools or {}          # name -> (description, json schema, fn(**args) -> str | awaitable)
        self.model = model
        self.stats: Counter = Counter()
        self.server = None
        self.port = None

    # model
    async def chat(self, request):
        from starlette.responses import JSONResponse, StreamingResponse
        body = await request.json()
        kind = "title" if is_title_request(body) else "agent"
        self.stats[f"model_{kind}"] += 1
        try:
            msg = await self.policy(body)
        except StubError as e:
            self.stats["model_errors"] += 1
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error", "code": e.code}},
                                status_code=e.status)
        inp = len(json.dumps(body.get("messages") or [])) // 4
        out = max(1, len(json.dumps(msg)) // 4)
        usage = {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}
        self.stats["prompt_tokens"] += inp
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        rid = f"stub-{time.time_ns()}"
        if not body.get("stream"):
            return JSONResponse({"id": rid, "object": "chat.completion", "created": int(time.time()),
                                 "model": body.get("model", self.model),
                                 "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                 "usage": usage})

        def chunk(delta: dict, fin=None, use=None) -> bytes:
            d = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()),
                 "model": body.get("model", self.model), "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            if use is not None:
                d["usage"] = use
            return b"data: " + json.dumps(d).encode() + b"\n\n"

        async def gen():
            yield chunk({"role": "assistant", "content": ""})
            if msg.get("content"):
                yield chunk({"content": msg["content"]})
            for i, c in enumerate(msg.get("tool_calls") or []):
                yield chunk({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                             "function": {"name": c["function"]["name"],
                                                          "arguments": c["function"]["arguments"]}}]})
            yield chunk({}, finish, usage)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def models(self, request):
        from starlette.responses import JSONResponse
        return JSONResponse({"object": "list", "data": [{"id": self.model, "object": "model", "owned_by": "bench"}]})

    async def get_stats(self, request):
        from starlette.responses import JSONResponse
        return JSONResponse(dict(self.stats))

    async def set_policy(self, request):
        from starlette.responses import JSONResponse
        name = (await request.json()).get("name", "")
        if name and name not in self.policies:
            return JSONResponse({"error": f"no policy {name}"}, status_code=400)
        self.policies["_active"] = name
        return JSONResponse({"active": name})

    # MCP (streamable HTTP, JSON responses)
    async def mcp(self, request):
        from starlette.responses import JSONResponse, Response
        if request.method != "POST":
            return Response(status_code=405)
        msg = await request.json()
        batch = msg if isinstance(msg, list) else [msg]
        out = []
        for m in batch:
            r = await self._mcp_one(m)
            if r is not None:
                out.append(r)
        if not out:
            return Response(status_code=202)
        headers = {"mcp-session-id": "bench"}
        return JSONResponse(out if isinstance(msg, list) else out[0], headers=headers)

    async def _mcp_one(self, m: dict):
        method, mid = m.get("method"), m.get("id")
        if mid is None:                       # a notification
            return None
        self.stats[f"mcp_{method}"] += 1
        if method == "initialize":
            pv = (m.get("params") or {}).get("protocolVersion") or "2025-06-18"
            res = {"protocolVersion": pv, "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": "bench", "version": "1.0"}}
        elif method == "tools/list":
            res = {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (d, s, _) in self.tools.items()]}
        elif method == "tools/call":
            p = m.get("params") or {}
            name, args = p.get("name"), p.get("arguments") or {}
            if name not in self.tools:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
            try:
                v = self.tools[name][2](**args)
                if asyncio.iscoroutine(v):
                    v = await v
                res = {"content": [{"type": "text", "text": v if isinstance(v, str) else json.dumps(v)}],
                       "isError": False}
            except Exception as e:  # noqa: BLE001 - report to the model, as a tool error
                res = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
        elif method == "ping":
            res = {}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": res}

    def app(self):
        from starlette.applications import Starlette
        from starlette.routing import Route
        return Starlette(routes=[Route("/v1/chat/completions", self.chat, methods=["POST"]),
                                 Route("/chat/completions", self.chat, methods=["POST"]),
                                 Route("/v1/models", self.models, methods=["GET"]),
                                 Route("/stats", self.get_stats, methods=["GET"]),
                                 Route("/policy", self.set_policy, methods=["POST"]),
                                 Route("/mcp", self.mcp, methods=["GET", "POST", "DELETE"])])

    async def start(self, port: int = 0) -> int:
        """Serve on 127.0.0.1 inside the running event loop; returns the port."""
        import socket

        import uvicorn
        # proto=IPPROTO_TCP matters: asyncio sets TCP_NODELAY on accepted connections only
        # for sockets whose proto is IPPROTO_TCP; with proto 0 every response whose
        # headers and body are written separately waits ~40 ms (Nagle + delayed ACK)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(4096)
        self.port = sock.getsockname()[1]
        cfg = uvicorn.Config(self.app(), log_level="warning", access_log=False, lifespan="off",
                             backlog=4096, timeout_keep_alive=120, limit_concurrency=None)
        self.server = uvicorn.Server(cfg)
        self.server.install_signal_handlers = lambda: None
        self._task = asyncio.create_task(self.server.serve(sockets=[sock]))
        while not self.server.started:
            await asyncio.sleep(0.01)
        return self.port

    async def stop(self) -> None:
        if self.server is not None:
            self.server.should_exit = True
            try:
                await asyncio.wait_for(self._task, 10)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                pass


class StubError(Exception):
    """Raised by a policy to answer with an HTTP error (e.g. a non-retryable 400)."""

    def __init__(self, message: str, status: int = 400, code: str = "bench_error"):
        super().__init__(message)
        self.status, self.code = status, code


# -- the harness benchmarks' tools -----------------------------------------------------

def harness_tools() -> dict:
    """``work`` (the scale/overhead/fan-out/crash tool) and the contention tools,
    over shared state held by this server process. ``naive`` contention tools
    read and write without a lock; ``add_shared`` takes an asyncio lock
    (application code, as in the other frameworks' lock rows)."""
    state: dict[str, Any] = {}
    lock = asyncio.Lock()

    def _st(run: str) -> dict:
        return state.setdefault(run, {"counter": 0, "items": []})

    def read_shared(run: str = "default") -> str:
        s = _st(run)
        return json.dumps({"counter": s["counter"], "items": list(s["items"])})

    def write_shared(counter: int, items: list, run: str = "default") -> str:
        s = _st(run)
        s["counter"], s["items"] = int(counter), list(items)
        return "ok"

    async def add_shared(delta: int, item: str, run: str = "default") -> str:
        async with lock:
            s = _st(run)
            s["counter"] += int(delta)
            s["items"].append(item)
        return "ok"

    def get_state(run: str = "default") -> str:
        return read_shared(run)

    obj = lambda props, req: {"type": "object", "properties": props, "required": req}  # noqa: E731
    return {
        "work": ("Do the work for a task.", obj({"task": {"type": "string"}, "i": {"type": "integer"}}, ["task", "i"]),
                 lambda task, i: work(task, i)),
        "read_shared": ("Read the shared value.", obj({"run": {"type": "string"}}, []), read_shared),
        "write_shared": ("Write the shared value.",
                         obj({"counter": {"type": "integer"}, "items": {"type": "array", "items": {"type": "string"}},
                              "run": {"type": "string"}}, ["counter", "items"]), write_shared),
        "add_shared": ("Add to the shared value.",
                       obj({"delta": {"type": "integer"}, "item": {"type": "string"}, "run": {"type": "string"}},
                           ["delta", "item"]), add_shared),
        "get_state": ("Benchmark only: read the final shared value.", obj({"run": {"type": "string"}}, []), get_state),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--latency", type=float, default=0.05)
    a = ap.parse_args(argv)
    from .common import install_net_guard
    install_net_guard()

    async def run():
        from .contention import atomic_policy, rmw_policy
        pols = {"naive": rmw_policy, "atomic": atomic_policy}
        stub = Stub(harness_policy(a.latency, policies=pols), harness_tools(), policies=pols)
        port = await stub.start(a.port)
        print(f"LISTENING {port}", flush=True)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        import signal
        for s in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(s, stop.set)
        await stop.wait()
        await stub.stop()

    asyncio.run(run())
    return 0


if __name__ == "__main__":
    sys.exit(main())
