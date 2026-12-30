"""(f) Use your own models: cloud APIs with your keys, or local models (Ollama, vLLM, LM Studio).

Studio: add a *connection* (provider + key or address) once; every flow step
then picks a model as ``<connection id>/<model id>``. Keys go into the
backend's encrypted vault and are never returned by the API. Mix models per
step: a small local model for a 1,000-agent swarm, a stronger cloud model for
the final review.

SDK / CLI: the ``llm`` plugin talks to any OpenAI-compatible endpoint
(``llm.base_url``) or Anthropic (``--patch llm=polis.plugins.llm_anthropic``).

This example runs against a stand-in local server (fake_openai_server.py), so
it needs no model install; with Ollama running, use http://localhost:11434/v1.

    POLIS_URL=... POLIS_TOKEN=... python examples/integrate/10_own_models.py
    LOCAL_MODEL_URL=http://localhost:11434/v1 LOCAL_MODEL=qwen3:8b ... python examples/integrate/10_own_models.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from polis_client import StudioClient  # noqa: E402


def local_server() -> tuple[str, str, object]:
    if os.environ.get("LOCAL_MODEL_URL"):
        return os.environ["LOCAL_MODEL_URL"], os.environ.get("LOCAL_MODEL", "qwen3:8b"), None
    import fake_openai_server
    srv = fake_openai_server.start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1", "qwen3:8b", srv


def in_studio(base_url: str, model: str) -> None:
    c = StudioClient(os.environ.get("POLIS_URL", "http://127.0.0.1:8080"), os.environ.get("POLIS_TOKEN", ""))
    conn = c.add_connection("ollama", "Local Ollama", base_url=base_url)
    # a cloud provider is the same call with a key, e.g.:
    #   c.add_connection("anthropic", "Anthropic (team key)", secrets={"api_key": key_from_your_secret_store})
    test = c.test_connection(conn["id"])
    print("connection test:", test.get("ok"), "| models:", [m.get("id") for m in test.get("models", [])][:4])
    assert test.get("ok"), test
    ref = f"{conn['id']}/{model}"
    assert any(m["ref"] == ref for m in c.models()), "model not listed"
    flow = c.create_flow({
        "name": "Summarise with a local model",
        "nodes": [
            {"id": "doc", "type": "input", "label": "Text",
             "config": {"fields": [{"name": "text", "type": "text", "required": True}]}},
            {"id": "sum", "type": "agent", "label": "Summariser",
             "config": {"model": ref, "instructions": "Summarise in one sentence.", "prompt": "{{input.text}}",
                        "memory": {"read": [], "write": "run"}}},
            {"id": "out", "type": "output", "label": "Summary", "config": {"template": "{{sum.output}}"}}],
        "edges": [{"id": "a", "source": "doc", "target": "sum"}, {"id": "b", "source": "sum", "target": "out"}]})
    run = c.wait(c.start_run(flow["id"], {"text": "Quarterly revenue rose 12 percent."})["id"], timeout=60, poll=0.1)
    print("Studio run on", ref, "->", run["status"], "|", run["outputs"].get("out") or run["error"])
    assert run["status"] == "succeeded" and "Quarterly revenue rose 12 percent" in run["outputs"]["out"]


async def in_sdk(base_url: str, model: str) -> None:
    from polis.sdk import Polis
    settings = {"llm": {"base_url": base_url}}          # no key needed for a loopback server
    async with Polis(profile="headless", model=model, settings=settings,
                     workspace=tempfile.mkdtemp(prefix="polis-local-"), yes=True) as p:
        r = await p.run("Say hello to the finance team.", agent="general", tools=[])
        print("SDK run on", model, "->", r.status, "|", r.output)
        assert r.status == "completed" and "finance team" in r.output


def main() -> int:
    base_url, model, srv = local_server()
    try:
        in_studio(base_url, model)
        asyncio.run(in_sdk(base_url, model))
    finally:
        if srv is not None:
            srv.shutdown()
    print("OK 10_own_models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
