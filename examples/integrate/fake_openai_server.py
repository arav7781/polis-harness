"""Stand-in for a local model server (Ollama, vLLM, LM Studio, llama.cpp), standard library only.

Speaks the OpenAI-compatible endpoints those servers expose:
``GET /v1/models``, ``GET /api/tags`` (Ollama) and ``POST /v1/chat/completions``
(plain JSON, or server-sent events when ``"stream": true``). It answers
``"[<model>] <the last user message>"`` so tests can check what reached it.
Used by 10_own_models.py so the example runs with no model installed; with a
real Ollama, point the same code at ``http://localhost:11434/v1``.

    python fake_openai_server.py --port 11435
"""

from __future__ import annotations

import argparse
import http.server
import json
import time

MODELS = ["qwen3:8b", "llama3.2:3b"]
REQUESTS: list = []


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, obj: dict, code: int = 200) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json({"object": "list", "data": [{"id": m, "object": "model"} for m in MODELS]})
        elif self.path.startswith("/api/tags"):
            self._json({"models": [{"name": m, "model": m} for m in MODELS]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        REQUESTS.append(body)
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json({"error": "not found"}, 404)
        users = [m for m in body.get("messages", []) if m.get("role") == "user"]
        last = users[-1]["content"] if users else ""
        if isinstance(last, list):
            last = " ".join(p.get("text", "") for p in last if isinstance(p, dict))
        text = f"[{body.get('model')}] {' '.join(str(last).split())[:200]}"
        usage = {"prompt_tokens": sum(len(str(m.get("content", ""))) for m in body.get("messages", [])) // 4,
                 "completion_tokens": len(text) // 4}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        rid, now = f"chatcmpl-{len(REQUESTS)}", int(time.time())
        if not body.get("stream"):
            return self._json({"id": rid, "object": "chat.completion", "created": now, "model": body.get("model"),
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": text}}],
                               "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        chunks = [{"role": "assistant", "content": ""}, {"content": text}]
        for i, delta in enumerate(chunks + [{}]):
            ch = {"id": rid, "object": "chat.completion.chunk", "created": now, "model": body.get("model"),
                  "choices": [{"index": 0, "delta": delta, "finish_reason": "stop" if i == len(chunks) else None}]}
            if i == len(chunks):
                ch["usage"] = usage
            self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, *a):
        pass


def start(port: int = 0) -> http.server.ThreadingHTTPServer:
    """Start in a background thread; returns the server (``server.server_address[1]`` is the port)."""
    import threading
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11435)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", ap.parse_args().port), Handler)
    srv.serve_forever()
