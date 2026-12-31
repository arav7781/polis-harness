"""The goal benchmark's scripted policy behind an OpenAI-compatible endpoint.

For harnesses that reach their model over HTTP (OpenCode; and Polis's own
OpenAI-compatible adapter in the "Polis (HTTP)" rows), the adapter starts a
:class:`bench.harnesses.http_stub.Stub` inside the benchmark worker whose policy is
the adapter's own ``Base.turn`` (the same function every in-process adapter calls
from its framework's model interface), so the behaviour, the latency per call and
the record of what each question agent saw are the same as everywhere else.

The crash variant: an in-process adapter's model raises ``Killed`` (a
``BaseException``) right after the agent read its one-time report. Over HTTP the
model cannot raise into the harness, so the stub answers that call with a
non-retryable HTTP 400 instead; the harness ends the run with an error (no retry:
neither Polis's adapter nor OpenCode retries a 400), and the successor goes
through the harness's documented way to continue (Polis: ``agents.resume`` +
``run(None)``; OpenCode: a new prompt in the same session).
"""

from __future__ import annotations

import json

from bench.harnesses.http_stub import StubError, is_title_request, messages_of, resolve_tool, tool_names

from .world import Killed


def goal_policy(adapter):
    async def policy(body: dict) -> dict:
        if is_title_request(body):
            return {"role": "assistant", "content": "Field task"}
        _, users, results, full = messages_of(body)
        try:
            kind, *rest = await adapter.turn(users, results, full)
        except Killed as k:
            raise StubError(f"benchmark kill: the agent's process died here ({k})", 400, "bench_killed")
        if kind == "final":
            return {"role": "assistant", "content": rest[0]}
        name, args = rest
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{len(results)}", "type": "function",
             "function": {"name": resolve_tool(name, tool_names(body)), "arguments": json.dumps(args)}}]}

    return policy
