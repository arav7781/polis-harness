"""(e) Share memory with agents and apps that are not Polis.

Two ways, depending on where your code runs:

1. **Over HTTP (any language, any number of apps).** Read with
   ``POST /api/memory/recall`` (budgeted, cited context ready to paste into
   any model's prompt) and ``GET /api/memory/scan``. Write by running a tiny
   flow whose ``memory`` step remembers what you send: the write then goes
   through the backend's single writer, with versions, provenance and the
   team's digest, exactly like an agent's write.
2. **In process (Python, a service that owns its own store).** Open an
   Engram store and call ``remember`` / ``recall`` directly. One process
   owns a store directory at a time; share it between processes through
   the HTTP API (1.), or point several readers at S3-compatible storage.

    POLIS_URL=... POLIS_TOKEN=... python examples/integrate/08_shared_memory.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polis_client import StudioClient  # noqa: E402

MODEL = os.environ.get("MODEL", "demo/scripted")

REMEMBER_FLOW = {                    # "an API for writes": one input step, one memory step
    "name": "Remember a fact (API)",
    "settings": {"memory_team": "support"},
    "nodes": [
        {"id": "fact", "type": "input", "label": "Fact",
         "config": {"fields": [{"name": "key", "type": "text", "required": True},
                               {"name": "text", "type": "text", "required": True}]}},
        {"id": "save", "type": "memory", "label": "Remember",
         "config": {"op": "remember", "scope": "team", "kind": "semantic",
                    "key": "{{input.key}}", "value": "{{input.text}}"}},
        {"id": "ok", "type": "output", "label": "Saved", "config": {"template": "{{save.output}}"}}],
    "edges": [{"id": "a", "source": "fact", "target": "save"}, {"id": "b", "source": "save", "target": "ok"}],
}

ASK_FLOW = {                         # a Polis agent that reads the same team memory
    "name": "Support answer from team memory",
    "settings": {"memory_team": "support"},
    "nodes": [
        {"id": "q", "type": "input", "label": "Question",
         "config": {"fields": [{"name": "question", "type": "text", "required": True}]}},
        {"id": "agent", "type": "agent", "label": "Support agent",
         "config": {"model": MODEL, "instructions": "Answer from the team's memory.",
                    "prompt": "{{input.question}}",
                    "memory": {"read": ["team"], "write": "run", "recall_budget": 600}}},
        {"id": "a", "type": "output", "label": "Answer", "config": {"template": "{{agent.output}}"}}],
    "edges": [{"id": "e1", "source": "q", "target": "agent"}, {"id": "e2", "source": "agent", "target": "a"}],
}


def over_http() -> None:
    c = StudioClient(os.environ.get("POLIS_URL", "http://127.0.0.1:8080"), os.environ.get("POLIS_TOKEN", ""))
    remember = c.ensure_flow(REMEMBER_FLOW)["id"]
    # an existing app (say your CRM's webhook handler) writes two facts
    for key, text in [("policy/refund-window", "Refunds are allowed within 30 days of delivery."),
                      ("customer/C-1042/tier", "Customer C-1042 (Acme Ltd) is on the Enterprise tier.")]:
        run = c.wait(c.start_run(remember, {"key": key, "text": text})["id"], timeout=60, poll=0.1)
        assert run["status"] == "succeeded", run["error"]
    # ... and a CrewAI / LangGraph / plain-LLM agent reads budgeted, cited context for its prompt
    got = c.recall("how long is the refund window?", scopes=["team:support"], budget_tokens=300)
    print("recall context for an outside agent's prompt:\n  " + got["context"].replace("\n", "\n  "))
    assert "30 days" in got["context"] and got["tokens"] <= 300
    # a Polis agent in Studio sees the same memory
    run = c.wait(c.start_run(c.ensure_flow(ASK_FLOW)["id"], {"question": "What is the refund window?"})["id"],
                 timeout=60, poll=0.1)
    print("Polis agent:", run["outputs"]["a"])
    assert run["status"] == "succeeded" and "shared memor" in run["outputs"]["a"]
    versions = [r for r in c.scan("team:support", kind="semantic") if r.get("key") == "policy/refund-window"]
    print("record:", json.dumps({k: versions[0][k] for k in ("id", "scope", "key", "version", "writer")}))


def in_process() -> None:
    from polis.engram import Actor, Engram, ScopeChain, recall

    eng = Engram.open(tempfile.mkdtemp(prefix="engram-"), shards=4)       # or "s3://bucket/prefix?..."
    try:
        app = Actor(agent_id="app:billing", team="billing")                 # who writes (shows in provenance)
        eng.remember(app, "team:billing", "semantic", "Invoices over 10,000 EUR need two approvers.",
                     key="policy/approvers", entities=["policy"])
        r1 = eng.head("team:billing", "policy/approvers")
        # compare-and-set: change it only if nobody else did since version 1
        eng.remember(app, "team:billing", "semantic", "Invoices over 5,000 EUR need two approvers.",
                     key="policy/approvers", expected=r1.version)
        packed = recall(eng, ScopeChain.of(agent="langgraph-bot", team="billing"),
                        "who has to approve a 7,000 EUR invoice?", budget_tokens=200)
        print("in-process recall:", packed.context.strip().splitlines()[-1])
        assert "5,000" in packed.context and "10,000" not in packed.context     # only the current version
        assert [r.version for r in eng.history("team:billing", "policy/approvers")] == [1, 2]
    finally:
        eng.close()


if __name__ == "__main__":
    over_http()
    in_process()
    print("OK 08_shared_memory")
