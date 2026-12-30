"""The Studio HTTP API end to end (FastAPI TestClient, no network): auth,
CORS, providers and connections (against a local fake provider), flows,
templates, runs with the free demo model (a 1,000-agent swarm too), events,
the SSE stream, approvals, cancel, memory endpoints, info, the server entry
point and the ``polis studio`` CLI."""

from __future__ import annotations

import json
import os
import stat
import threading
import time

import pytest
from fastapi.testclient import TestClient

from polis.studio.api import create_app
from polis.studio.app import DEMO_REF, Studio
from polis.studio.config import StudioConfig
from polis.studio.vault import KEY_ENV

from .test_connections import KEY, FakeServer, Reply

TOKEN = "test-token-0123456789"
H = {"Authorization": f"Bearer {TOKEN}"}


# -- fixtures ------------------------------------------------------------------------------

def make_studio(tmp_path, demo=True, **over):
    cfg = StudioConfig.from_env(env={}, data_dir=str(tmp_path / "data"), engram_url=over.pop("engram_url", "mem://"),
                                demo=demo, token=TOKEN, **over)
    return Studio(cfg, fsync=False)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    studio = make_studio(tmp_path)
    with TestClient(create_app(studio)) as c:
        c.studio = studio
        yield c


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.close()


def node(id, type, **config):
    return {"id": id, "type": type, "label": id.replace("_", " ").title(), "config": config}


def edge(s, t, handle=None):
    return {"id": f"{s}-{t}", "source": s, "target": t, "source_handle": handle}


def two_node_flow(**settings):
    """input -> agent (demo model, shared memory) -> output"""
    return {"name": "Ask once", "settings": settings, "nodes": [
        node("start", "input", fields=[{"name": "question", "label": "Question", "type": "text", "required": True}]),
        node("answer", "agent", model=DEMO_REF, instructions="Answer in one line.",
             prompt="Question: {{input.question}}",
             memory={"read": ["run", "team", "org"], "write": "run", "recall_budget": 800}),
        node("done", "output", template="{{answer.output}}")],
        "edges": [edge("start", "answer"), edge("answer", "done")]}


def create(c, flow):
    r = c.post("/api/flows", json=flow, headers=H)
    assert r.status_code == 200, r.text
    return r.json()


def wait_run(c, run_id, until=("succeeded", "failed", "cancelled"), timeout=60.0):
    deadline = time.time() + timeout
    while True:
        run = c.get(f"/api/runs/{run_id}", headers=H).json()
        if run["status"] in until:
            return run
        assert time.time() < deadline, f"run {run_id} stuck in {run['status']}"
        time.sleep(0.02)


def start(c, flow_id, inputs):
    r = c.post(f"/api/flows/{flow_id}/runs", json={"inputs": inputs}, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["status"] in ("queued", "running")
    return r.json()


def wait_digest(c, scope, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for s in c.get("/api/memory/scopes", headers=H).json():
            if s["scope"] == scope and s["digest"]:
                return s
        time.sleep(0.05)
    raise AssertionError(f"no digest for {scope}")


# -- auth, CORS, errors ----------------------------------------------------------------------

def test_health_is_open_and_everything_else_needs_the_token(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["version"]
    for path in ("/api/info", "/api/providers", "/api/connections", "/api/models", "/api/flows",
                 "/api/templates", "/api/runs", "/api/memory/stats", "/api/memory/scopes", "/api/memory/scan"):
        r = client.get(path)
        assert r.status_code == 401, path
        assert set(r.json()) == {"error", "detail"} and "token" in r.json()["error"]
        assert r.headers.get("www-authenticate") == "Bearer"
    assert client.get("/api/info", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/info", headers={"Authorization": TOKEN}).status_code == 401
    # ?token= works on the stream route only
    assert client.get(f"/api/info?token={TOKEN}").status_code == 401
    assert client.get("/api/info", headers=H).status_code == 200


def test_cors_allows_configured_origin_only(client):
    r = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"
    pre = client.options("/api/flows", headers={"Origin": "http://localhost:3000",
                                                "Access-Control-Request-Method": "POST",
                                                "Access-Control-Request-Headers": "authorization,content-type"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "authorization" in pre.headers["access-control-allow-headers"].lower()
    other = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_cors_origins_from_env(tmp_path):
    cfg = StudioConfig.from_env(env={"POLIS_STUDIO_ORIGINS": "https://studio.acme.dev, http://x:3000/",
                                     "POLIS_STUDIO_TOKEN": TOKEN}, data_dir=str(tmp_path), engram_url="mem://")
    assert cfg.origins == ("https://studio.acme.dev", "http://x:3000")
    with TestClient(create_app(Studio(cfg, fsync=False))) as c:
        r = c.get("/api/health", headers={"Origin": "https://studio.acme.dev"})
        assert r.headers["access-control-allow-origin"] == "https://studio.acme.dev"


def test_errors_are_uniform(client):
    r = client.get("/api/flows/flow_nope", headers=H)
    assert r.status_code == 404 and r.json() == {"error": "Flow not found.", "detail": None}
    r = client.get("/api/nothing-here", headers=H)
    assert r.status_code == 404 and set(r.json()) == {"error", "detail"}
    r = client.post("/api/connections", json={"name": "x"}, headers=H)          # no provider
    assert r.status_code == 400 and "provider" in r.json()["error"]
    r = client.post("/api/connections", json={"provider": "openai", "name": "x", "secrets": {"api_key": 12345}},
                    headers=H)
    assert r.status_code == 400 and "12345" not in r.text                     # values are never echoed
    r = client.post("/api/flows", content=b"{not json", headers=dict(H, **{"Content-Type": "application/json"}))
    assert r.status_code == 400
    assert client.get("/api/memory/records/m_nope", headers=H).status_code == 404
    assert client.get("/api/runs/run_nope", headers=H).status_code == 404
    assert client.get("/api/runs/run_nope/events", headers=H).status_code == 404
    assert client.get("/api/memory/scan?kind=bogus", headers=H).status_code == 400


def test_openapi_docs(client):
    r = client.get("/api/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    for p in ("/api/health", "/api/connections/{conn_id}/test", "/api/runs/{run_id}/stream",
              "/api/runs/{run_id}/approvals/{approval_id}", "/api/memory/recall", "/api/templates/{template_id}/instantiate"):
        assert p in paths
    assert client.get("/api/docs").status_code == 200


# -- providers, connections, models -------------------------------------------------------------

def test_providers_and_demo_model(client, tmp_path):
    provs = client.get("/api/providers", headers=H).json()
    assert len(provs) == 23 and provs[0]["id"] == "demo"
    assert {"openai", "anthropic", "gemini", "bedrock", "azure"} <= {p["id"] for p in provs}
    assert all(p["logo"] for p in provs if p["id"] != "custom")      # "custom" has no brand
    models = client.get("/api/models", headers=H).json()
    assert models[0]["ref"] == DEMO_REF and models[0]["model"]["name"] == "Demo model (free, scripted)"
    # without demo mode: 22 providers and no demo model
    studio = make_studio(tmp_path / "plain", demo=False)
    with TestClient(create_app(studio)) as c:
        assert len(c.get("/api/providers", headers=H).json()) == 22
        assert c.get("/api/models", headers=H).json() == []


def test_connection_lifecycle_never_echoes_the_key(client, server):
    server.route("GET", "/v1/models", Reply(200, {"object": "list", "data": [{"id": "gpt-4.1-mini"}, {"id": "my-model"}]}))
    r = client.post("/api/connections", headers=H, json={"provider": "openai", "name": "My OpenAI",
                                                           "secrets": {"api_key": KEY}, "base_url": server.url + "/v1"})
    assert r.status_code == 200, r.text
    conn = r.json()
    assert KEY not in r.text and conn["key_hint"] and conn["key_hint"] != KEY and conn["status"] == "untested"
    cid = conn["id"]
    listed = client.get("/api/connections", headers=H)
    assert KEY not in listed.text and [c["id"] for c in listed.json()] == [cid]

    r = client.patch(f"/api/connections/{cid}", json={"name": "Work OpenAI"}, headers=H)
    assert r.status_code == 200 and r.json()["name"] == "Work OpenAI" and KEY not in r.text

    r = client.post(f"/api/connections/{cid}/test", headers=H)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["ok"] is True and "my-model" in [m["id"] for m in res["models"]] and KEY not in r.text
    assert server.requests[-1].headers["authorization"] == f"Bearer {KEY}"
    conn = client.get("/api/connections", headers=H).json()[0]
    assert conn["status"] == "ok"
    refs = [m["ref"] for m in client.get("/api/models", headers=H).json()]
    assert DEMO_REF in refs and f"{cid}/my-model" in refs

    # a rejected key: explained, not echoed
    server.route("GET", "/v1/models", Reply(401, {"error": {"message": f"Incorrect API key provided: {KEY}"}}))
    r = client.post(f"/api/connections/{cid}/test", headers=H)
    assert r.status_code == 200 and r.json()["ok"] is False and KEY not in r.text
    # a new key through PATCH is not echoed either
    r = client.patch(f"/api/connections/{cid}", json={"secrets": {"api_key": KEY + "-v2"}}, headers=H)
    assert r.status_code == 200 and KEY not in r.text

    assert client.delete(f"/api/connections/{cid}", headers=H).json() == {"ok": True}
    assert client.get("/api/connections", headers=H).json() == []
    assert client.delete(f"/api/connections/{cid}", headers=H).status_code == 404
    assert client.patch(f"/api/connections/{cid}", json={"name": "x"}, headers=H).status_code == 404
    assert client.post(f"/api/connections/{cid}/test", headers=H).status_code == 404
    assert client.post("/api/connections", json={"provider": "nope", "name": "x"}, headers=H).status_code == 400
    # the vault file holds the key only encrypted
    vault = open(os.path.join(client.studio.config.data_dir, "vault.json"), encoding="utf-8").read()
    assert KEY not in vault


# -- flows and templates -------------------------------------------------------------------------

def test_flows_crud_and_validate(client):
    f = create(client, two_node_flow())
    assert f["id"].startswith("flow_") and f["version"] == 1 and f["created_at"] > 0
    assert client.get(f"/api/flows/{f['id']}", headers=H).json()["name"] == "Ask once"
    f2 = dict(f, name="Ask twice", version=99, id="ignored")
    r = client.put(f"/api/flows/{f['id']}", json=f2, headers=H)
    assert r.status_code == 200 and r.json()["version"] == 2 and r.json()["name"] == "Ask twice"
    assert r.json()["id"] == f["id"]
    assert [x["id"] for x in client.get("/api/flows", headers=H).json()] == [f["id"]]

    v = client.post("/api/flows/validate", json=two_node_flow(), headers=H).json()
    assert v["ok"] is True and v["order"] == ["start", "answer", "done"]
    bad = two_node_flow()
    bad["nodes"][1]["config"]["model"] = ""
    v = client.post("/api/flows/validate", json=bad, headers=H).json()
    assert v["ok"] is False and any(i["node_id"] == "answer" for i in v["issues"])

    assert client.delete(f"/api/flows/{f['id']}", headers=H).json() == {"ok": True}
    assert client.get(f"/api/flows/{f['id']}", headers=H).status_code == 404
    assert client.put(f"/api/flows/{f['id']}", json={"name": "x"}, headers=H).status_code == 404
    assert client.delete(f"/api/flows/{f['id']}", headers=H).status_code == 404


def test_templates_list_and_instantiate(client):
    ts = client.get("/api/templates", headers=H).json()
    assert len(ts) >= 6 and all({"id", "name", "description", "category", "flow"} <= set(t) for t in ts)
    r = client.post("/api/templates/research-brief/instantiate", json={"name": "My brief"}, headers=H)
    assert r.status_code == 200, r.text
    f = r.json()
    assert f["name"] == "My brief" and f["template"] == "research-brief" and f["id"].startswith("flow_")
    assert f["settings"]["default_model"] == DEMO_REF      # demo mode, no connections: runs at once
    assert client.post("/api/flows/validate", json=f, headers=H).json()["ok"] is True
    r = client.post("/api/templates/support-triage/instantiate", headers=H)  # no body
    assert r.status_code == 200 and r.json()["template"] == "support-triage"
    assert client.post("/api/templates/nope/instantiate", json={}, headers=H).status_code == 404


# -- runs --------------------------------------------------------------------------------------

def test_two_node_run_events_and_stream(client):
    f = create(client, two_node_flow())
    run = start(client, f["id"], {"question": "What is input tax credit?"})
    done = wait_run(client, run["id"])
    assert done["status"] == "succeeded", done["error"]
    out = done["outputs"]["done"]
    assert out.startswith("Demo answer: Question: What is input tax credit?")
    assert "Answer in one line." in out
    assert done["agents_spawned"] == 1 and done["cost_usd"] == 0.0 and done["tokens"] > 0
    assert done["nodes"]["answer"]["status"] == "succeeded"

    evs = client.get(f"/api/runs/{run['id']}/events", headers=H).json()
    types = [e["type"] for e in evs]
    assert types[0] == "run.started" and types[-1] == "run.finished"
    assert {"node.started", "agent.spawned", "agent.message", "memory.recall", "memory.write"} <= set(types)
    assert [e["seq"] for e in evs] == list(range(1, len(evs) + 1))
    later = client.get(f"/api/runs/{run['id']}/events?since=3", headers=H).json()
    assert [e["seq"] for e in later] == [e["seq"] for e in evs[3:]]

    # the SSE stream: one data line per event, then "event: end"
    with client.stream("GET", f"/api/runs/{run['id']}/stream?token={TOKEN}") as s:
        assert s.status_code == 200 and s.headers["content-type"].startswith("text/event-stream")
        text = "".join(s.iter_text())
    datas = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line != "data: {}"]
    assert [d["seq"] for d in datas] == [e["seq"] for e in evs]
    assert datas[-1]["type"] == "run.finished" and text.rstrip().endswith("event: end\ndata: {}")
    with client.stream("GET", f"/api/runs/{run['id']}/stream?since={len(evs) - 1}", headers=H) as s:
        tail = "".join(s.iter_text())
    assert tail.count("data: {\"seq\"") == 1 and "event: end" in tail
    # unknown run: 404 before streaming; no token: 401
    assert client.get(f"/api/runs/run_nope/stream?token={TOKEN}").status_code == 404
    assert client.get(f"/api/runs/{run['id']}/stream").status_code == 401

    runs = client.get(f"/api/runs?flow_id={f['id']}", headers=H).json()
    assert [r["id"] for r in runs] == [run["id"]]
    assert client.get("/api/runs?flow_id=flow_other", headers=H).json() == []


def test_swarm_of_1000_agents(client):
    flow = {"name": "Thousand", "settings": {"max_agents": 2000}, "nodes": [
        node("start", "input", fields=[{"name": "items", "type": "json", "required": True}]),
        node("each", "swarm", model=DEMO_REF, instructions="Classify the invoice.", over="{{input.items}}",
             prompt="Invoice {{item}}", concurrency=64, max_agents=1000, reduce="list",
             # every agent writes; reading is covered below at a smaller size (each recall scores every
             # record of its scopes, so 1,000 readers of one growing scope cost ~15 ms a recall)
             memory={"read": [], "write": "run"}),
        node("done", "output", template="{{each.output}}")],
        "edges": [edge("start", "each"), edge("each", "done")]}
    f = create(client, flow)
    items = [f"INV-{i:04d}" for i in range(1000)]
    t0 = time.time()
    run = start(client, f["id"], {"items": items})
    done = wait_run(client, run["id"], timeout=180)
    elapsed = time.time() - t0
    assert done["status"] == "succeeded", done["error"]
    assert done["agents_spawned"] == 1000 and done["nodes"]["each"]["agents"] == 1000
    out = done["outputs"]["done"]
    assert isinstance(out, list) and len(out) == 1000
    assert out[0].startswith("Demo answer: Invoice INV-0000") and out[999].startswith("Demo answer: Invoice INV-0999")
    evs = client.get(f"/api/runs/{run['id']}/events", headers=H).json()
    finished = [e for e in evs if e["type"] == "node.finished" and e["node_id"] == "each"][0]
    assert 1 < finished["data"]["peak_concurrency"] <= 64
    assert sum(1 for e in evs if e["type"] == "agent.spawned") == 25          # sampled, not 1,000
    # every agent wrote one episodic record into the run's scope
    scope = f"run:{run['id']}"
    sc = [s for s in client.get("/api/memory/scopes", headers=H).json() if s["scope"] == scope][0]
    assert sc["records"] >= 1000
    assert elapsed < 180


def test_swarm_agents_read_what_earlier_agents_wrote(client):
    """200 agents in a swarm, each reading the run's memory before it answers:
    later agents are given earlier agents' answers, and cite them."""
    flow = {"name": "Readers", "nodes": [
        node("start", "input", fields=[{"name": "items", "type": "json", "required": True}]),
        node("each", "swarm", model=DEMO_REF, instructions="Check the supplier.", over="{{input.items}}",
             prompt="Supplier {{item}} invoice check", concurrency=8, max_agents=1000,
             memory={"read": ["run", "team", "org"], "write": "run", "recall_budget": 300}),
        node("done", "output", template="{{each.output}}")],
        "edges": [edge("start", "each"), edge("each", "done")]}
    f = create(client, flow)
    run = start(client, f["id"], {"items": [f"S{i:03d}" for i in range(200)]})
    done = wait_run(client, run["id"], timeout=120)
    assert done["status"] == "succeeded", done["error"]
    outs = done["outputs"]["done"]
    assert len(outs) == 200 and sum("shared memor" in o for o in outs) >= 150
    recs = client.get(f"/api/memory/scan?scope=run:{run['id']}&kind=episodic&limit=1000", headers=H).json()
    assert len(recs) == 200
    with_parents = [r for r in recs if r["parents"]]
    assert len(with_parents) >= 150
    ids = {r["id"] for r in recs}
    assert all(set(r["parents"]) <= ids for r in with_parents)       # cites siblings, nothing invented


def test_approval_approve_reject_and_conflict(client):
    flow = {"name": "Gate", "nodes": [
        node("start", "input", fields=[{"name": "doc", "type": "text", "required": True}]),
        node("gate", "approval", message="Send {{input.doc}}?"),
        node("done", "output", template="sent {{input.doc}}")],
        "edges": [edge("start", "gate"), edge("gate", "done")]}
    f = create(client, flow)
    run = start(client, f["id"], {"doc": "the Q3 report"})
    waiting = wait_run(client, run["id"], until=("waiting",))
    (apr,) = waiting["approvals"]
    assert apr["status"] == "pending" and apr["message"] == "Send the Q3 report?"
    assert client.post(f"/api/runs/{run['id']}/approvals/{apr['id']}", json={"decision": "maybe"},
                       headers=H).status_code == 400
    assert client.post(f"/api/runs/{run['id']}/approvals/apr_nope", json={"decision": "approve"},
                       headers=H).status_code == 404
    r = client.post(f"/api/runs/{run['id']}/approvals/{apr['id']}", json={"decision": "approve", "note": "ok"},
                    headers=H)
    assert r.status_code == 200, r.text
    done = wait_run(client, run["id"])
    assert done["status"] == "succeeded" and done["outputs"] == {"done": "sent the Q3 report"}
    assert done["approvals"][0]["status"] == "approved" and done["approvals"][0]["decided_by"] == "studio"
    # deciding again: the run is over
    again = client.post(f"/api/runs/{run['id']}/approvals/{apr['id']}", json={"decision": "reject"}, headers=H)
    assert again.status_code == 409 and set(again.json()) == {"error", "detail"}

    run2 = start(client, f["id"], {"doc": "x"})
    apr2 = wait_run(client, run2["id"], until=("waiting",))["approvals"][0]
    client.post(f"/api/runs/{run2['id']}/approvals/{apr2['id']}", json={"decision": "reject", "note": "not yet"},
                headers=H)
    failed = wait_run(client, run2["id"])
    assert failed["status"] == "failed" and "not yet" in failed["error"]


def test_stream_heartbeat_while_waiting(client):
    client.app.state.heartbeat = 0.05
    flow = {"name": "Gate", "nodes": [node("start", "input"), node("gate", "approval", message="Go?"),
                                      node("done", "output", template="done")],
            "edges": [edge("start", "gate"), edge("gate", "done")]}
    f = create(client, flow)
    run = start(client, f["id"], {})
    apr = wait_run(client, run["id"], until=("waiting",))["approvals"][0]
    got: dict = {}

    def follow():
        with client.stream("GET", f"/api/runs/{run['id']}/stream", headers=H) as s:
            got["text"] = "".join(s.iter_text())
    t = threading.Thread(target=follow)
    t.start()
    time.sleep(0.4)
    client.post(f"/api/runs/{run['id']}/approvals/{apr['id']}", json={"decision": "approve"}, headers=H)
    t.join(30)
    assert not t.is_alive()
    text = got["text"]
    assert ": keep-alive" in text and "approval.requested" in text and "approval.resolved" in text
    # the steps after the approval and the run's end reach the stream too
    assert '"node_id": "done"' in text.replace('"node_id":"done"', '"node_id": "done"') and "run.finished" in text
    assert text.rstrip().endswith("event: end\ndata: {}")


def test_cancel_a_waiting_run(client):
    flow = {"name": "Gate", "nodes": [node("start", "input"), node("gate", "approval", message="Go?"),
                                      node("done", "output")],
            "edges": [edge("start", "gate"), edge("gate", "done")]}
    f = create(client, flow)
    run = start(client, f["id"], {})
    wait_run(client, run["id"], until=("waiting",))
    r = client.post(f"/api/runs/{run['id']}/cancel", headers=H)
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert client.get(f"/api/runs/{run['id']}", headers=H).json()["status"] == "cancelled"
    # cancelling a finished run returns it unchanged
    assert client.post(f"/api/runs/{run['id']}/cancel", headers=H).json()["status"] == "cancelled"
    assert client.post("/api/runs/run_nope/cancel", headers=H).status_code == 404


def test_invalid_flow_and_inputs(client):
    bad = two_node_flow()
    bad["nodes"][1]["config"]["model"] = ""
    f = create(client, bad)
    r = client.post(f"/api/flows/{f['id']}/runs", json={"inputs": {"question": "x"}}, headers=H)
    assert r.status_code == 422
    issues = r.json()["detail"]["issues"]
    assert issues and any(i["node_id"] == "answer" and i["field"] == "model" for i in issues)
    good = create(client, two_node_flow())
    r = client.post(f"/api/flows/{good['id']}/runs", json={"inputs": {}}, headers=H)       # question missing
    assert r.status_code == 400 and r.json()["detail"]["issues"]
    assert client.post("/api/flows/flow_nope/runs", json={"inputs": {}}, headers=H).status_code == 404


# -- memory ----------------------------------------------------------------------------------------

def test_memory_endpoints_after_runs(client):
    flow = two_node_flow(memory_team="finance")
    flow["nodes"].append(node("note", "memory", op="remember", scope="team", key="last-answer",
                              value="{{answer.output}}"))
    flow["edges"].append(edge("answer", "note"))
    f = create(client, flow)
    run1 = start(client, f["id"], {"question": "Which suppliers filed GSTR-1 late?"})
    assert wait_run(client, run1["id"])["status"] == "succeeded"
    wait_digest(client, "team:finance")
    run2 = start(client, f["id"], {"question": "Which suppliers filed late again?"})
    assert wait_run(client, run2["id"])["status"] == "succeeded"
    wait_digest(client, f"run:{run2['id']}")

    stats = client.get("/api/memory/stats", headers=H).json()
    assert stats["records"] >= 4 and stats["by_kind"]["episodic"] == 2 and stats["shards"] == 16
    assert {"records", "shards", "scopes", "bytes", "by_kind", "writers"} <= set(stats)
    scopes = {s["scope"]: s for s in client.get("/api/memory/scopes", headers=H).json()}
    assert {f"run:{run1['id']}", f"run:{run2['id']}", "team:finance", "org"} <= set(scopes)
    assert "GSTR-1" in scopes["team:finance"]["digest"]

    # recall: what an agent reading run2 > team > org would get
    rc = client.post("/api/memory/recall", headers=H, json={
        "query": "suppliers filed late", "scopes": [f"run:{run2['id']}", "team:finance", "org"],
        "budget_tokens": 600}).json()
    assert rc["hits"] and rc["context"] and rc["tokens"] <= 600 and rc["budget"] == 600
    assert "## What the team knows" in rc["context"] and rc["digests"]
    assert all({"record", "score", "why"} <= set(h) for h in rc["hits"])
    anywhere = client.post("/api/memory/recall", headers=H, json={"query": "GSTR-1 late"}).json()
    assert anywhere["hits"]
    assert client.post("/api/memory/recall", headers=H, json={"query": "x", "scopes": ["nope"]}).status_code == 400

    # scan: newest first, by scope and kind
    eps = client.get("/api/memory/scan?kind=episodic", headers=H).json()
    assert len(eps) == 2 and eps[0]["hlc"] > eps[1]["hlc"]
    assert eps[0]["source"]["run_id"] == run2["id"] and eps[0]["writer"] == f"flow:{f['id']}:answer"
    only = client.get(f"/api/memory/scan?scope=run:{run1['id']}&kind=episodic", headers=H).json()
    assert [r["id"] for r in only] == [eps[1]["id"]]
    assert len(client.get("/api/memory/scan?scope=run:&kind=episodic&limit=1", headers=H).json()) == 1

    # the second answer was built on what the first run left: its parents are the recalled memories
    detail = client.get(f"/api/memory/records/{eps[0]['id']}", headers=H).json()
    assert detail["record"]["id"] == eps[0]["id"] and 0.0 < detail["trust"] <= 1.0
    assert detail["parents"], "the second run's answer should cite what it recalled"
    parent = detail["parents"][0]
    pdetail = client.get(f"/api/memory/records/{parent['id']}", headers=H).json()
    assert eps[0]["id"] in [c["id"] for c in pdetail["children"]]
    # a keyed record keeps its versions
    keyed = client.get("/api/memory/scan?scope=team:finance&kind=semantic", headers=H).json()
    assert len(keyed) == 1 and keyed[0]["key"] == "last-answer" and keyed[0]["version"] == 2
    kd = client.get(f"/api/memory/records/{keyed[0]['id']}", headers=H).json()
    assert [h["version"] for h in kd["history"]] == [1, 2]
    assert "late again" in kd["record"]["content"]


def test_info(client):
    create(client, two_node_flow())
    info = client.get("/api/info", headers=H).json()
    assert info["version"] and info["deployment"] == {"mode": "local", "target": "local", "storage": "memory"}
    assert info["providers"] == 23 and info["connections"] == 0 and info["flows"] == 1 and info["runs"] == 0
    assert info["engram"]["shards"] == 16 and info["demo"] is True
    assert TOKEN not in json.dumps(info)


def test_runs_survive_a_restart_on_local_disk(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    eng = str(tmp_path / "data" / "engram")
    with TestClient(create_app(make_studio(tmp_path, engram_url=eng))) as c:
        f = create(c, two_node_flow())
        run = start(c, f["id"], {"question": "durable?"})
        assert wait_run(c, run["id"])["status"] == "succeeded"
        wait_digest(c, "org")                       # consolidation (run -> team -> org) is done
        n = c.get("/api/memory/stats", headers=H).json()["records"]
        assert n == 4                               # the answer and three digests
    with TestClient(create_app(make_studio(tmp_path, engram_url=eng))) as c:
        assert c.get(f"/api/runs/{run['id']}", headers=H).json()["status"] == "succeeded"
        assert c.get("/api/memory/stats", headers=H).json()["records"] == n
        info = c.get("/api/info", headers=H).json()
        assert info["deployment"]["storage"] == "local" and info["runs"] == 1


# -- config, server entry point and CLI ----------------------------------------------------------------

def test_config_generates_and_keeps_a_private_token(tmp_path):
    env = {"POLIS_DATA_DIR": str(tmp_path / "d"), "POLIS_ENGRAM_SHARDS": "64", "POLIS_DEPLOY_MODE": "onprem",
           "POLIS_DEPLOY_TARGET": "bare-metal"}
    a = StudioConfig.from_env(env=env)
    assert a.token_generated and len(a.token) >= 32 and a.engram_shards == 64
    assert a.engram_url == str(tmp_path / "d" / "engram") and a.storage == "local"
    assert (a.deploy_mode, a.deploy_target) == ("onprem", "bare-metal")
    path = tmp_path / "d" / "token"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    b = StudioConfig.from_env(env=env)
    assert b.token == a.token                                   # reused across restarts
    c = StudioConfig.from_env(env=dict(env, POLIS_STUDIO_TOKEN="given"))
    assert c.token == "given" and not c.token_generated
    assert a.token not in repr(a)
    s3 = StudioConfig.from_env(env=dict(env, POLIS_ENGRAM_URL="s3://bucket/engram?region=x"))
    assert s3.storage == "s3" and s3.engram_url.startswith("s3://")
    with pytest.raises(ValueError):
        StudioConfig.from_env(env=dict(env, POLIS_ENGRAM_SHARDS="lots"))
    assert StudioConfig.from_env(env=dict(env, POLIS_STUDIO_DEMO="1")).demo is True


def test_server_main_starts_uvicorn(tmp_path, monkeypatch, capsys):
    import uvicorn

    from polis.studio import server
    seen = {}

    def fake_run(self):
        seen["host"], seen["port"] = self.config.host, self.config.port
        seen["app"] = self.config.app
    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    monkeypatch.delenv("POLIS_STUDIO_TOKEN", raising=False)
    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.setenv("POLIS_ENGRAM_URL", "mem://")
    assert server.main(["--data-dir", str(tmp_path / "srv"), "--demo", "--port", "8123"]) == 0
    out = capsys.readouterr().out
    token = (tmp_path / "srv" / "token").read_text().strip()
    assert token in out and "demo model: on" in out
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8123
    assert seen["app"].state.studio.config.demo is True
    seen["app"].state.studio.engine.close()


def test_access_log_redacts_query_tokens():
    import logging

    from polis.studio.server import RedactTokens
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("127.0.0.1:5", "GET", "/api/runs/r1/stream?since=0&token=SECRET", "1.1", 200), None)
    RedactTokens().filter(rec)
    assert "SECRET" not in rec.getMessage() and "token=[redacted]" in rec.getMessage()


def test_cli_studio_serve(monkeypatch, tmp_path):
    from polis import cli
    from polis.studio import server
    got = {}
    monkeypatch.setattr(server, "serve", lambda args: got.update(vars(args)) or 0)
    assert cli.main(["studio", "serve", "--host", "0.0.0.0", "--port", "9001", "--data-dir", str(tmp_path),
                     "--demo"]) == 0
    assert got["host"] == "0.0.0.0" and got["port"] == 9001 and got["data_dir"] == str(tmp_path) and got["demo"]
    got.clear()
    assert cli.main(["studio", "serve"]) == 0 and got["host"] == "127.0.0.1" and got["port"] == 8080
    assert cli.main(["studio"]) == cli.EXIT_USAGE


def test_harness_uses_the_studio_llm_and_one_memory_store(tmp_path):
    studio = make_studio(tmp_path)
    rows = {r["id"]: r for r in studio.build_harness().rows}
    assert rows["llm"]["use"] == "polis.studio.app:StudioLLMPlugin" and rows["llm"]["config"]["demo"] is True
    assert "engram" not in rows                  # flow memory goes to Studio's engine only
    assert "lex" in rows and "gst" in rows      # rule steps have the GST pack
    studio.engine.close()
