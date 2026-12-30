"""A stand-in OpenAI-compatible server on 127.0.0.1 for *plumbing tests only*. It is not a model.

It answers ``POST /v1/chat/completions`` the way a competent agent would answer the goal
benchmark's two prompts (a writer calls ``observe`` then ``share``; a question agent copies the
last value given for each id it is asked about), and every other prompt with a short fixed
phrase, so the whole path (framework -> adapter -> model policy -> metered router client -> HTTP
-> tool-call parsing) can be exercised without model weights. Optional ``--bad-rate`` makes a
share of writer turns malformed (text instead of a tool call), to exercise the format repair.

Results produced against this server measure the harness plumbing, never a model: the SLM runner
refuses to write them under bench/results/slm/.

    python -m bench.slm.stub_server --port 11499
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_LINE = re.compile(r"\b([a-z]{3}\d{5}) [a-z ]+?: ([A-Za-z]+-[0-9a-f]{6})")
_ASK = re.compile(r"\b(?:supplier|part|service|invoice) ([a-z]{3}\d{5})")
_TASK = re.compile(r"TASK:(\S+?)(?=[\s.,]|$)")


def reply(body: dict, rng: random.Random, bad_rate: float) -> dict:
    msgs = body.get("messages") or []
    text = lambda m: m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
    users = [text(m) for m in msgs if m.get("role") == "user"]
    tools = [m for m in msgs if m.get("role") == "tool"]
    msg: dict = {"role": "assistant", "content": ""}
    joined = "\n".join(text(m) or "" for m in msgs)
    if body.get("tools") and users and _TASK.search(users[0] or ""):
        task = _TASK.search(users[0]).group(1)
        if rng.random() < bad_rate:
            msg["content"] = "I will read the report now."
        elif not tools:
            msg["tool_calls"] = [{"id": "c0", "type": "function",
                                  "function": {"name": "observe", "arguments": json.dumps({"task": task})}}]
        elif len(tools) == 1 and tools[0]["content"].startswith("{"):
            rep = json.loads(tools[0]["content"])
            msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {
                "name": "share", "arguments": json.dumps({"key": rep["key"], "text": rep["line"]})}}]
        elif (m := re.search(r"write again with expected_version (\d+)", tools[-1]["content"])) and len(tools) < 5:
            rep = json.loads(tools[0]["content"])
            msg["tool_calls"] = [{"id": f"c{len(tools)}", "type": "function", "function": {
                "name": "share", "arguments": json.dumps({"key": rep["key"], "text": rep["line"],
                                                          "expected_version": int(m.group(1))})}}]
        else:
            msg["content"] = f"filed {task}"
    elif "QUESTION:" in joined:
        q = users[-1]
        asked = _ASK.findall(q.split("you need:", 1)[-1])
        vals: dict = {}
        for line in joined.splitlines():
            if "REJECTED" in line:
                continue
            for sid, v in _LINE.findall(line):
                vals[sid] = v
        msg["content"] = "\n".join(f"{sid}: {vals.get(sid, 'unknown')}" for sid in asked)
    else:
        msg["content"] = "unknown"
    inp = len(json.dumps(msgs)) // 4
    out = max(1, len(json.dumps(msg)) // 4)
    return {"id": f"stub-{time.time_ns()}", "object": "chat.completion", "model": body.get("model", "stub"),
            "choices": [{"index": 0, "message": msg,
                         "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11499)
    ap.add_argument("--bad-rate", type=float, default=0.0)
    ap.add_argument("--latency", type=float, default=0.0)
    a = ap.parse_args(argv)
    rng = random.Random(0)
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            data = json.dumps({"object": "list", "data": [{"id": "stub", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if a.latency:
                time.sleep(a.latency)
            with lock:
                out = reply(body, rng, a.bad_rate)
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"stub server on http://127.0.0.1:{a.port}/v1 (plumbing tests only; not a model)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
