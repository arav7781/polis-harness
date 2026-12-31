"""A loopback gateway in front of the local model server, shared by every framework's run.

    python -m bench.slm.gateway --upstream http://127.0.0.1:11435 --port 11434 --cache /tmp/answers.jsonl

It does two things, for every framework alike, and nothing else:

* **One answer per identical request.** At temperature 0 the same request (same messages, tools and
  limits) should get the same answer, but a batching CPU server can flip a token between runs. The
  gateway keeps the model's first answer to each request and gives it to every framework that sends the
  same one. The writer agents' requests are the same in every framework, so their model behaves
  *identically* across the comparison, and a 1,000-agent run does not pay for the same answer seven
  times. What each harness puts in front of a *question* agent differs, so those requests are the
  model's own fresh answers. Latencies measured through this gateway are therefore not a speed
  comparison, and none is reported.
* **One tool call per turn.** The benchmark's policy uses the first tool call of a turn and ignores the
  rest. The gateway stops generation when a second call starts, which saves the time of writing it.

``GET /gateway/stats`` counts requests, answers from the cache and tokens the model really processed.
Every (request hash, answer) pair is appended to the cache file.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from collections import Counter

KEYS = ("messages", "tools", "tool_choice", "max_tokens", "max_completion_tokens", "temperature", "stop",
        "response_format", "seed", "top_p")


def request_key(body: dict) -> str:
    """The parts of a request that decide the answer; tool-call ids are normalised (they are random)."""
    ids: dict = {}
    msgs = json.loads(json.dumps(body.get("messages") or []))
    for m in msgs:
        for c in m.get("tool_calls") or []:
            c["id"] = ids.setdefault(c.get("id"), f"id{len(ids)}")
        if m.get("tool_call_id") is not None:
            m["tool_call_id"] = ids.setdefault(m["tool_call_id"], f"id{len(ids)}")
    d = {k: body[k] for k in KEYS if body.get(k) is not None}
    d["messages"] = msgs
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Gateway:
    def __init__(self, upstream: str, cache_path: str = "", concurrency: int = 8):
        import httpx
        self.up = upstream.rstrip("/")
        self.client = httpx.AsyncClient(timeout=None, trust_env=False,
                                        limits=httpx.Limits(max_connections=None, max_keepalive_connections=32))
        self.sem = asyncio.Semaphore(concurrency)
        self.cache: dict = {}
        self.inflight: dict = {}
        self.stats: Counter = Counter()
        self.path = cache_path
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    self.cache[r["key"]] = r["answer"]
        self.stats["loaded"] = len(self.cache)

    async def _generate(self, body: dict) -> dict:
        """Stream the upstream answer; stop at the first complete tool call."""
        req = {**body, "stream": True, "stream_options": {"include_usage": True}}
        content, name, args, finish, usage, cut = "", "", "", None, {}, False
        out_chunks = 0
        async with self.client.stream("POST", f"{self.up}/v1/chat/completions", json=req) as r:
            if r.status_code != 200:
                raise UpstreamError(r.status_code, (await r.aread()).decode(errors="replace")[:2000])
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("error"):
                    raise UpstreamError(500, json.dumps(d["error"])[:2000])
                usage = d.get("usage") or usage
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    finish = ch.get("finish_reason") or finish
                    if delta.get("content"):
                        content += delta["content"]
                        out_chunks += 1
                    for tc in delta.get("tool_calls") or []:
                        if (tc.get("index") or 0) >= 1:
                            cut = True
                            break
                        fn = tc.get("function") or {}
                        name += fn.get("name") or ""
                        args += fn.get("arguments") or ""
                        out_chunks += 1
                if cut:
                    break
        msg: dict = {"role": "assistant", "content": content}
        if name:
            msg["tool_calls"] = [{"id": "call_0", "type": "function", "function": {"name": name, "arguments": args}}]
            finish = "tool_calls"
        return {"message": msg, "finish_reason": finish or "stop", "cut": cut,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens") or out_chunks}

    async def answer(self, body: dict) -> dict:
        key = request_key(body)
        self.stats["requests"] += 1
        if key in self.cache:
            self.stats["from_cache"] += 1
            return self.cache[key]
        fut = self.inflight.get(key)
        if fut is not None:
            self.stats["from_cache"] += 1
            return await asyncio.shield(fut)
        fut = self.inflight[key] = asyncio.get_running_loop().create_future()
        try:
            async with self.sem:
                t = time.perf_counter()
                a = await self._generate(body)
                a["seconds"] = round(time.perf_counter() - t, 3)
            self.stats["generated"] += 1
            self.stats["completion_tokens"] += a["completion_tokens"] or 0
            self.stats["prompt_tokens"] += a["prompt_tokens"] or 0
            self.cache[key] = a
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps({"key": key, "answer": a}, ensure_ascii=False) + "\n")
            fut.set_result(a)
            return a
        except BaseException as e:
            self.stats["errors"] += 1
            if not fut.done():
                fut.set_exception(e if isinstance(e, Exception) else RuntimeError("cancelled"))
                fut.exception()
            raise
        finally:
            self.inflight.pop(key, None)

    def app(self):
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse
        from starlette.routing import Route

        async def chat(request):
            body = await request.json()
            if body.get("stream"):
                return JSONResponse({"error": {"message": "the gateway answers non-streaming requests"}}, 400)
            try:
                a = await self.answer(body)
            except UpstreamError as e:
                return JSONResponse({"error": {"message": e.text}}, status_code=e.status)
            p, c = a.get("prompt_tokens") or 0, a.get("completion_tokens") or 0
            return JSONResponse({"id": "gw", "object": "chat.completion", "created": int(time.time()),
                                 "model": body.get("model"),
                                 "choices": [{"index": 0, "message": a["message"], "finish_reason": a["finish_reason"]}],
                                 "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}})

        async def passthrough(request):
            r = await self.client.get(self.up + request.url.path)
            try:
                return JSONResponse(r.json(), status_code=r.status_code)
            except ValueError:
                return JSONResponse({}, status_code=r.status_code)

        async def stats(request):
            return JSONResponse({**self.stats, "cached": len(self.cache)})

        return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"]),
                                 Route("/v1/models", passthrough), Route("/health", passthrough),
                                 Route("/props", passthrough), Route("/gateway/stats", stats)])


class UpstreamError(Exception):
    def __init__(self, status: int, text: str):
        super().__init__(f"HTTP {status}: {text}")
        self.status, self.text = status, text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:11435")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--cache", default="")
    ap.add_argument("--concurrency", type=int, default=8, help="requests in flight upstream (its slots)")
    a = ap.parse_args(argv)
    import uvicorn

    async def serve():
        gw = Gateway(a.upstream, a.cache, a.concurrency)
        await uvicorn.Server(uvicorn.Config(gw.app(), host="127.0.0.1", port=a.port, log_level="warning",
                                            access_log=False)).serve()
    asyncio.run(serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
