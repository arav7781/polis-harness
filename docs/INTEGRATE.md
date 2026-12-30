# Adding Polis to what you already run

You don't have to move anything to Polis to use it. It runs as one backend in
your own account and connects to the systems you have: your apps call it over
HTTP or the Python SDK, your webhooks, cron jobs and queues start its flows,
its agents call your tools and MCP servers, agents built on other frameworks
share its memory and business rules, and it uses your models, from cloud APIs
or your own hardware.

![How Polis fits into an existing stack](assets/integration.png)

![The life of one request](assets/integration-lifecycle.png)

| You want to | Use | Example (tested) |
|---|---|---|
| run an agent or a swarm from Python and get the result back | the SDK, `polis.sdk.Polis` | [`01_sdk.py`](../examples/integrate/01_sdk.py) |
| start flows from any language, stream events, approve steps | the Studio HTTP API | [`02_studio_api.sh`](../examples/integrate/02_studio_api.sh) (curl), [`03_studio_client.ts`](../examples/integrate/03_studio_client.ts) (TypeScript) |
| start flows from webhooks, cron or a queue | a small service of yours that calls the API | [`04_webhook_trigger.py`](../examples/integrate/04_webhook_trigger.py), [`05_queue_worker.py`](../examples/integrate/05_queue_worker.py) |
| let agents use your functions and MCP servers | `@p.tool`, a plugin, settings `mcp.servers` | [`06_tools_and_mcp.py`](../examples/integrate/06_tools_and_mcp.py), [`07_studio_with_your_tools.py`](../examples/integrate/07_studio_with_your_tools.py) |
| share memory with apps and non-Polis agents | the memory API, or Engram in process | [`08_shared_memory.py`](../examples/integrate/08_shared_memory.py) |
| give other frameworks the same business rules | Lex over MCP | [`09_lex_from_other_agents.py`](../examples/integrate/09_lex_from_other_agents.py) |
| use your own models (cloud or local) | Studio connections, `llm.base_url` | [`10_own_models.py`](../examples/integrate/10_own_models.py) |
| keep an existing LangGraph / CrewAI / AutoGen agent | wrap it as a tool | [`11_wrap_existing_agent.py`](../examples/integrate/11_wrap_existing_agent.py) |
| run it next to your stack | Docker Compose, Helm, Terraform, `install.sh` | [deploy/README.md](../deploy/README.md) |

**How these examples were tested.** Every code block on this page comes from a
file in [`examples/integrate/`](../examples/integrate/), and
`bash examples/integrate/run_all.sh` runs all of them: it starts a Studio
backend with the free demo model on a free local port (fresh data directory,
its own token), runs each example against it, and stops the backend by its
pid. The SDK examples use the real harness (agent loop, tools, Engram, board,
orchestrator) with only the model swapped for the deterministic scripted
model; the local-model example uses a stand-in OpenAI-compatible server
(`fake_openai_server.py`) instead of Ollama. Result on the build machine
(Python 3.13, Node 22, 2026-12-30): **11 passed, 0 failed**, no API key, no
network beyond 127.0.0.1. The TypeScript client also passes `tsc --strict`.
What was *not* tested: any real model provider, a real Ollama, and the
`POLIS_LIVE=1` paths of the SDK examples.

```bash
pip install -e '.[studio]'                 # Polis + the Studio backend
bash examples/integrate/run_all.sh         # PYTHON_LANGGRAPH=<python with langgraph> for example 11
```

---

## (a) Call Polis from your Python code

`Polis(...)` builds a harness from a profile, starts it on `async with`, and
gives you `run` (one agent), `stream` (its events as dicts), `swarm` (planner
or your task list -> board -> N workers -> verifier), `spawn` / `fan_out`
(subagents) and `@p.tool` (your function as a tool). From
[`01_sdk.py`](../examples/integrate/01_sdk.py):

```python
async with Polis(**kw) as p:
    # 1. Your function becomes a tool (schema from the type hints and docstring).
    @p.tool(permission="read")
    def lookup_customer(customer_id: str) -> str:
        """Look up a customer in our CRM.

        Args:
            customer_id: the CRM id, e.g. C-1042
        """
        return CRM.get(customer_id, "not found")

    # 2. One agent run, result back in your code.
    result = await p.run("Who is customer C-1042 and when do they renew?", agent="general")
    print("run:", result.status, "|", result.output, "| tokens", result.usage.input_tokens)

    # 3. The same, streamed: forward these events to your UI, logs or queue.
    async for ev in p.stream("Look up C-1042", agent="general"):
        kinds.append(ev["type"])

    # 4. A swarm: your task list, N workers claiming tasks from the board, a verifier gate.
    tasks = [{"id": f"t{i}", "title": f"check invoice INV-{i:03d}",
              "instructions": f"Reconcile invoice INV-{i:03d} against the ledger."} for i in range(12)]
    report = await p.swarm("Reconcile this week's invoices", workers=4, tasks=tasks)
```

`kw` is `dict(profile="headless", workspace=..., yes=True)` plus, offline,
`patches=[[{"id": "llm", "use": "polis.plugins.llm_scripted"}]]` (swap only
the model) or, with a real model, `model="deepseek-chat"` and the provider's
key in its usual environment variable. `yes=True` approves every tool call
(unattended); leave it out to use the approval presets. Output of the test
run:

```
run: completed | Customer record: Acme Ltd, plan pro, renews 2027-03-01, owner priya@acme.example | tokens 1178
  tool call: lookup_customer {'customer_id': 'C-1042'}
stream events: user assistant tool_call tool_result text ... assistant result
swarm: completed, 12/12 tasks done
```

For a one-off script there is `polis.sdk.run_sync(prompt, profile=..., agent=...)`.

## (b) Call the Studio HTTP API from any language

The backend (`python -m polis.studio.server`) serves the API under `/api`
([docs/STUDIO_API.md](STUDIO_API.md); interactive docs at `/api/docs`). Every
route but `/api/health` needs `Authorization: Bearer <token>`. The calls you
need to embed Polis in an app:

| step | call |
|---|---|
| create a flow once (or build it in Studio and copy its id) | `POST /api/flows` |
| start a run | `POST /api/flows/{flow_id}/runs` with `{"inputs": {...}}`, returns the run at once |
| follow it live | `GET /api/runs/{id}/stream` (server-sent events, one `RunEvent` per `data:` line, `id:` = its seq) |
| catch up / poll | `GET /api/runs/{id}/events?since=<seq>`, `GET /api/runs/{id}` (status, outputs, approvals) |
| answer an approval | `POST /api/runs/{id}/approvals/{approval_id}` with `{"decision": "approve" \| "reject", "note"}` |
| cancel | `POST /api/runs/{id}/cancel` |

With curl and jq, from [`02_studio_api.sh`](../examples/integrate/02_studio_api.sh):

```bash
RUN_ID=$("${CURL[@]}" -X POST "${AUTH[@]}" "$POLIS_URL/api/flows/$FLOW_ID/runs" \
  -d '{"inputs": {"text": "Order 5521 arrived broken, I want my money back"}}' | jq -r .id)

# 3. follow the events (SSE) in the background; one JSON event per "data:" line
"${CURL[@]}" -N -H "Authorization: Bearer ${POLIS_TOKEN}" "$POLIS_URL/api/runs/$RUN_ID/stream" \
  > "$WORK/events.sse" &

APPROVAL_ID=$("${CURL[@]}" "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID" | jq -r '.approvals[0].id')
"${CURL[@]}" -X POST "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID/approvals/$APPROVAL_ID" \
  -d '{"decision": "approve", "note": "approved from the support desk"}' > /dev/null
```

With TypeScript and `fetch` (Node 18+, Deno, Bun, browsers; `EventSource`
cannot send an `Authorization` header, so the stream is read with `fetch`),
from [`03_studio_client.ts`](../examples/integrate/03_studio_client.ts):

```ts
const run = await api<Run>("POST", `/api/flows/${flowId}/runs`, { inputs: { text: "Supplier may terminate at any time." } });

for await (const ev of runEvents(run.id)) {
  if (ev.type === "approval.requested") {
    // your app decides here: a Slack button, a ticket, a rules check ...
    await api("POST", `/api/runs/${run.id}/approvals/${ev.data.approval_id}`, { decision: "approve", note: "from TS" });
  }
}
const done = await api<Run>("GET", `/api/runs/${run.id}`);
```

In a browser, `EventSource` works too with `?token=` on the stream URL (the
backend accepts the token there for that one route and blanks it in its
logs); keep that for same-origin, short-lived pages.

For Python services there is a dependency-free client you can copy,
[`polis_client.py`](../examples/integrate/polis_client.py): `start_run`,
`wait`, `stream`, `approve` / `reject`, `recall`, `scan`, `add_connection`.

> **Always catch up after the stream closes.** When a run passes an approval
> step, the stream can end without its last events (the output step and
> `run.finished`); we saw this every time in testing and reported it as a
> backend issue. The examples therefore read `GET /events?since=<last id>`
> after the stream ends, which is the right thing to do after any disconnect
> anyway. `polis_client.StudioClient.stream` and the TypeScript `runEvents`
> do it for you.

## (c) Trigger flows from your systems

The pattern is the same for every trigger: your code receives the event,
starts a run, returns at once with the run id, and hands the result back when
the run ends. Nothing holds a long HTTP request open.

**Webhooks** ([`04_webhook_trigger.py`](../examples/integrate/04_webhook_trigger.py),
FastAPI): verifies an HMAC signature (`X-Signature: sha256=...`, the GitHub /
Stripe style), starts the triage flow, and posts the result to the sender's
callback URL from a background task.

```python
@app.post("/hooks/ticket")
async def ticket_hook(request: Request, background: BackgroundTasks,
                      x_signature: Optional[str] = Header(None)) -> dict:
    raw = await request.body()
    verify(raw, x_signature)
    event = json.loads(raw)
    run = polis.start_run(flow_id(), {"subject": event["subject"], "body": event["body"]})
    background.add_task(deliver, run["id"], event.get("callback_url"), str(event.get("id", "")))
    return {"accepted": True, "run_id": run["id"]}
```

The flow routes the ticket with a `router` step (a Lex expression such as
`contains(lower(input.subject + " " + input.body), "refund")`) to one of two
agents. The self-test posts a badly signed webhook (401) and two good ones,
and checks both callbacks arrive with `succeeded` and the right route.

**Queues and cron** ([`05_queue_worker.py`](../examples/integrate/05_queue_worker.py)):
take a job, start a run, acknowledge only after the result is written back;
a crash before the ack leaves the job in the queue for a retry. The example's
queue is a spool directory so it runs anywhere; the three methods map to SQS
(receive / delete), Redis streams (XREADGROUP / XACK), Kafka (poll / commit),
RabbitMQ (basic_get / basic_ack), Celery or Cloud Tasks.

```python
def handle_job(polis: StudioClient, flow_id: str, q: SpoolQueue, handle: Path, job: dict) -> dict:
    try:
        run = polis.start_run(flow_id, {"company": job["company"], "job_id": job["id"]})
        done = polis.wait(run["id"], timeout=900)
    except Exception:
        q.release(handle)
        raise
    result = {"job_id": job["id"], "run_id": run["id"], "status": done["status"],
              "summary": done["outputs"].get("result"), "error": done.get("error", "")}
    q.ack(handle, result)
    return result
```

Cron: `--once` drains the queue and exits, e.g.
`0 2 * * *  cd /srv/app && POLIS_URL=... POLIS_TOKEN=... python 05_queue_worker.py --spool /srv/jobs --once`.
The flow's `memory` step keys each lead by its job id (`lead/{{input.job_id}}`),
so a retried job updates the same record instead of adding a duplicate.

`ensure_flow` finds a flow by name and creates it on first use, which is
convenient at start-up; when you change a flow's definition, give it a new
name or `PUT /api/flows/{id}` (the version goes up and runs record which
version they used).

## (d) Plug in the tools you already have

**Python functions.** In the SDK, `@p.tool` (above). For the CLI, the Studio
backend and any harness, a plugin of a few lines,
[`acme_tools.py`](../examples/integrate/acme_tools.py):

```python
class Plugin(_Plugin):
    name = "acme_tools"
    requires = ("tools",)

    def setup(self) -> None:
        for fn, perm in ((lookup_order, "read"), (refund_quote, "none")):
            self.ctx.effect(self.ctx.tools.register(function_tool(fn, permission=perm)))
```

Load it with `polis --patch acme_tools=acme_tools run "..."` or
`Polis(patches=[[{"id": "acme_tools", "use": "acme_tools"}]])`.

**MCP servers.** List the servers under settings `mcp.servers`; their tools
appear as `mcp__<server>__<tool>`. The client speaks MCP over stdio (protocol
2025-06-18), restarts a server that died once, and gives each server process
only a small passthrough environment plus its own `env`, so other keys in
your environment don't leak into third-party servers. From
[`06_tools_and_mcp.py`](../examples/integrate/06_tools_and_mcp.py):

```python
SETTINGS = {
    "mcp": {"servers": {
        # your server: ["npx", "-y", "@acme/inventory-mcp"], ["uvx", "acme-mcp"], ["/opt/acme/mcp"] ...
        "inventory": {"command": [sys.executable, os.path.join(HERE, "inventory_mcp_server.py")],
                      "permission": "read",
                      "env": {"INVENTORY_API_TOKEN": "${INVENTORY_API_TOKEN}"},   # passed through, if set
                      "timeout": 30},
    }},
}
```

In the test the agent checks stock over MCP (`mcp__inventory__stock_level`),
sees zero units and opens a purchase order through a Python tool. Only
stdio servers are supported by the built-in client; for a server reachable
only over HTTP, run a stdio bridge as its command.

**Your tools in Studio flows.** Start the backend from a few lines of Python
that add plugin rows ([`07_studio_with_your_tools.py`](../examples/integrate/07_studio_with_your_tools.py));
a `tool` step, or an agent step's `tools: [...]` with a model that supports
tools, can then call them:

```python
EXTRA_PLUGINS = [
    {"id": "acme_tools", "use": "acme_tools"},                         # your Python tools
    {"id": "mcp", "config": {"servers": {                              # your MCP servers
        "inventory": {"command": [sys.executable, os.path.join(HERE, "inventory_mcp_server.py")],
                      "permission": "read"}}}},
]
...
studio = Studio(cfg, harness_patch=EXTRA_PLUGINS)
uvicorn.run(create_app(studio), host=host, port=port, log_level="warning")
```

The self-test runs a flow `lookup_order -> refund_quote -> mcp__inventory__stock_level`
over HTTP and gets `refund 129.0; SKU-1: 42 units`. In a container, use this
file as the backend's command instead of `python -m polis.studio.server`.

## (e) Share memory and rules with agents that are not Polis

**Engram over HTTP** (any language, any number of apps;
[`08_shared_memory.py`](../examples/integrate/08_shared_memory.py)). Read with
`POST /api/memory/recall`: it returns `context`, a budgeted, cited block you
can paste into any model's prompt (CrewAI, LangGraph, a plain API call), plus
the hits and the tokens used. Write by running a tiny flow whose `memory`
step remembers what you send, so the write goes through the backend like an
agent's (versioned key, provenance, the team's digest):

```python
for key, text in [("policy/refund-window", "Refunds are allowed within 30 days of delivery."),
                  ("customer/C-1042/tier", "Customer C-1042 (Acme Ltd) is on the Enterprise tier.")]:
    run = c.wait(c.start_run(remember, {"key": key, "text": text})["id"], timeout=60, poll=0.1)
got = c.recall("how long is the refund window?", scopes=["team:support"], budget_tokens=300)
```

```
## Relevant memories
[615cad team:support policy/refund-window v1 trust 1.00] Refunds are allowed within 30 days of delivery.
[a4adbd team:support customer/C-1042/tier v1 trust 1.00] Customer C-1042 (Acme Ltd) is on the Enterprise tier.
```

A Polis agent in Studio with `memory.read: ["team"]` sees the same records.
Scopes in Studio: `run:<run id>`, `team:<flow's memory_team>`, `org`.

**Engram in process** (a Python service that owns its own store):

```python
eng = Engram.open(tempfile.mkdtemp(prefix="engram-"), shards=4)       # or "s3://bucket/prefix?..."
app = Actor(agent_id="app:billing", team="billing")                 # who writes (shows in provenance)
eng.remember(app, "team:billing", "semantic", "Invoices over 10,000 EUR need two approvers.",
             key="policy/approvers", entities=["policy"])
r1 = eng.head("team:billing", "policy/approvers")
# compare-and-set: change it only if nobody else did since version 1
eng.remember(app, "team:billing", "semantic", "Invoices over 5,000 EUR need two approvers.",
             key="policy/approvers", expected=r1.version)
packed = recall(eng, ScopeChain.of(agent="langgraph-bot", team="billing"),
                "who has to approve a 7,000 EUR invoice?", budget_tokens=200)
```

Recall returns only the current version (the superseded 10,000 EUR rule is
not in the context). One process owns a store directory at a time; to share
a store between processes or machines, go through the HTTP API.

**Lex over MCP** ([`09_lex_from_other_agents.py`](../examples/integrate/09_lex_from_other_agents.py)).
`python -m polis.lex.mcp_server --db <polis.db> --packs gst` serves `lex_search`,
`lex_get`, `lex_eval`, `lex_propose`, `lex_feedback` and `lex_lineage` over
MCP stdio, so an agent built on LangGraph (`langchain-mcp-adapters`), CrewAI
(`MCPServerAdapter`), the OpenAI Agents SDK (`MCPServerStdio`), AutoGen
(`McpWorkbench`) or Claude Code evaluates exactly the definitions Polis agents
and the verifier use, and can propose changes that a human steward approves.
The example is the client side in standard-library Python (what those
adapters do for you); only that minimal client was tested here, not the
adapters themselves:

```python
lex = MCPStdio([sys.executable, "-m", "polis.lex.mcp_server", "--db", db, "--packs", "gst"])
out = json.loads(lex.call("lex_eval", key="gst/normalise_invoice", input={"s": "inv/0042"}))
print(f"eval {out['ref']} ({out['tier']}) on 'inv/0042' ->", out["value"])   # gst/normalise_invoice@1 (governed) -> INV42
```

## (f) Use your own models

**Studio.** Add a connection once (in the web app's Models page, or the API);
every agent step then names a model as `<connection id>/<model id>`, so a
swarm can run on a small local model and a review step on a strong cloud
model. Keys go into the backend's encrypted vault and are never returned.
From [`10_own_models.py`](../examples/integrate/10_own_models.py):

```python
conn = c.add_connection("ollama", "Local Ollama", base_url=base_url)
# a cloud provider is the same call with a key, e.g.:
#   c.add_connection("anthropic", "Anthropic (team key)", secrets={"api_key": key_from_your_secret_store})
test = c.test_connection(conn["id"])
ref = f"{conn['id']}/{model}"
```

The 22 providers are in `polis/studio/catalog.json` (OpenAI, Anthropic,
Gemini, DeepSeek, Mistral, Groq, xAI, Together, Fireworks, OpenRouter, Bedrock,
Azure, Ollama, LM Studio, any OpenAI-compatible server, ...). The routing is
`polis/studio/router.py` (`llm_router` plugin for harnesses outside Studio).

**SDK and CLI.** The default `llm` plugin talks to any OpenAI-compatible
endpoint; no key is needed for a loopback server:

```python
settings = {"llm": {"base_url": base_url}}          # no key needed for a loopback server
async with Polis(profile="headless", model=model, settings=settings,
                 workspace=tempfile.mkdtemp(prefix="polis-local-"), yes=True) as p:
    r = await p.run("Say hello to the finance team.", agent="general", tools=[])
```

CLI equivalents (not run here):
`polis --set llm.base_url=http://localhost:11434/v1 --model qwen3 run "..."` for
Ollama, `polis --patch llm=polis.plugins.llm_anthropic run "..."` for Anthropic
with `ANTHROPIC_API_KEY` set.

The example ran against `fake_openai_server.py`, a stand-in that speaks the
same endpoints as Ollama and vLLM; set `LOCAL_MODEL_URL=http://localhost:11434/v1`
to run it against a real Ollama.

## (g) Deploy next to your stack

The backend runs in your cloud account or on your servers; Polis hosts
nothing and never sees your keys. [deploy/README.md](../deploy/README.md) has
the options and their files:

| you have | use |
|---|---|
| a laptop or one server with Docker | `deploy/docker-compose.yml` |
| a Linux server (on-prem or any cloud) | `deploy/onprem/install.sh` |
| AWS / Google Cloud / Azure | `deploy/terraform/<aws\|gcp\|azure>/` (one VM + Docker Compose + disk, optional bucket) |
| a Kubernetes cluster | `deploy/helm/polis/` |

What matters when it sits next to your systems:

* **Network.** Keep the backend on your private network or VPN, or use the
  Compose `tls` profile (Caddy, automatic HTTPS). Your webhook receiver and
  workers call it with the token; only the web app's origin needs to be in
  `POLIS_STUDIO_ORIGINS`.
* **Secrets.** `POLIS_STUDIO_TOKEN` and `POLIS_VAULT_KEY` come from your
  secret store; provider keys go into the vault through the API or web app.
* **Storage.** Memory on the data disk by default, or on S3 / Google Cloud
  Storage / MinIO (`POLIS_ENGRAM_URL=s3://...`). Snapshot the disk or version
  the bucket for backups.
* **Your own tools in the container.** Build an image `FROM` the backend
  image, copy your plugin and the launcher from (d), and make the launcher
  the command.
* **Limits.** The backend is one process today (the large size is a big
  machine, not a cluster); with real models the limit is usually your
  provider's rate limits and budget, not this machine.

## (h) Moving from LangGraph, CrewAI or AutoGen

You can migrate one piece at a time: keep a working graph or crew and call it
as a Polis tool ([`11_wrap_existing_agent.py`](../examples/integrate/11_wrap_existing_agent.py)
wraps a compiled LangGraph `StateGraph` and runs it from a 4-worker swarm over
8 invoices), then port pieces to native Polis agents when coordination or
shared memory pays off.

```python
@p.tool(permission="read")
async def check_invoice(invoice: str) -> str:
    """Run our existing invoice-check graph (LangGraph) on one invoice.

    Args:
        invoice: invoice number, e.g. INV-0042
    """
    out = await invoice_graph.ainvoke({"invoice": invoice, "checks": []})
    return f"{invoice}: " + ", ".join(out["checks"])
```

What maps to what:

| concept | LangGraph | CrewAI | AutoGen (AgentChat) | Polis |
|---|---|---|---|---|
| an agent | `create_react_agent`, a node | `Agent` | `AssistantAgent` | an agent preset / `AgentSpec`; a Studio `agent` step |
| a workflow | `StateGraph` (nodes, edges, conditional edges) | `Crew` + `Process.sequential / hierarchical` | teams (`RoundRobinGroupChat`, `SelectorGroupChat`, `GraphFlow`) | a Studio flow (steps + edges, `router` for branches); in code, your own `async` Python around `p.run` |
| many workers on many items | `Send` (map-reduce) | several agents / tasks | several agents in a team | `swarm` step (up to 10,000 agents per step) or `p.swarm` with leases, fencing and a verifier on a shared board |
| a manager that splits work | supervisor graph | hierarchical process, `manager_llm` | `SelectorGroupChat`, `MagenticOneGroupChat` | the orchestrator's planner -> board -> workers -> verifier |
| tools | LangChain tools, `ToolNode` | `BaseTool`, `@tool` | `FunctionTool` | `@p.tool`, `function_tool`, a plugin; MCP via `mcp.servers` |
| MCP | `langchain-mcp-adapters` | `MCPServerAdapter` | `McpWorkbench` | built-in stdio client; Lex is itself an MCP server |
| conversation state, resume | checkpointer (`InMemorySaver`, Postgres...) and `thread_id` | crew checkpoints | `save_state` / `load_state` | the session event log (`sessions`); `agents.resume(session_id)`; Engram capsules for a successor that takes over a task |
| long-term memory | `BaseStore` (`InMemoryStore`, Postgres) | `Memory` (LanceDB) | `Memory` (`ListMemory`, Chroma, Mem0) | Engram: scopes from agent to org, budgeted recall with citations, compare-and-set, provenance, trust from verified outcomes |
| human in the loop | `interrupt()` + `Command(resume=...)` | `human_input=True` | `UserProxyAgent`, handoff to user | Studio `approval` step and `POST /api/runs/{id}/approvals/{a}`; approval presets for tool calls |
| shared definitions | (none) | (none) | (none) | Lex: versioned, tested, steward-approved rules every agent and the verifier evaluate |
| streaming | `astream` / `astream_events` | event listeners | `run_stream` | `p.stream(...)`, SSE `GET /api/runs/{id}/stream` |
| model choice | LangChain chat models | `LLM(...)` (LiteLLM) | model clients | Studio connections per step; `llm` plugin (`llm_openai`, `llm_anthropic`, router) |
| deploy | LangGraph Platform or your own server | your own | your own | the Studio backend in your cloud or on-prem (deploy/) |

The Polis column is what these docs and examples describe; for the other
frameworks it lists their own documented equivalents, which may change
between their versions. How each one's memory compares under a shared,
measured workload is in [docs/bench/GOAL.md](bench/GOAL.md).
