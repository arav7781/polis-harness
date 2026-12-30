# Polis Studio HTTP API

Base path `/api`. JSON in and out. Shapes are the dataclasses in
`polis/studio/types.py` (`to_dict()`), mirrored in `studio/src/lib/types.ts`.

Auth: `Authorization: Bearer <token>` on every route except `GET /api/health`.
The token comes from `POLIS_STUDIO_TOKEN` or is generated and printed when the
server starts. CORS origins come from `POLIS_STUDIO_ORIGINS` (comma list;
default `http://localhost:3000`). Errors are `{"error": "<message>", "detail": ...}`
with status 400 (bad input), 401, 404, 409 (conflict), 422 (invalid flow), 500.

## System
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{ok: true, version}` (no auth) |
| GET | `/info` | | `{version, deployment: {mode, target, storage}, engram: stats, providers: n, connections: n, flows: n, runs: n}` |

## Providers and connections
| GET | `/providers` | | `Provider[]` |
| GET | `/connections` | | `Connection[]` (never includes keys) |
| POST | `/connections` | `{provider, name, secrets: {api_key: "..."}, base_url?, extra?}` | `Connection` |
| PATCH | `/connections/{id}` | any of `{name, secrets, base_url, extra}` | `Connection` |
| DELETE | `/connections/{id}` | | `{ok: true}` |
| POST | `/connections/{id}/test` | | `TestResult` (also updates the connection's status and models) |
| GET | `/models` | | `[{ref: "<conn>/<model>", connection_id, provider, model: ModelInfo}]` |

## Flows and templates
| GET | `/flows` | | `Flow[]` |
| POST | `/flows` | `Flow` without id/version/timestamps | `Flow` |
| GET | `/flows/{id}` | | `Flow` |
| PUT | `/flows/{id}` | `Flow` fields | `Flow` (version + 1) |
| DELETE | `/flows/{id}` | | `{ok: true}` |
| POST | `/flows/validate` | `Flow` | `Validation` |
| GET | `/templates` | | `Template[]` |
| POST | `/templates/{id}/instantiate` | `{name?}` | `Flow` |

## Runs
| POST | `/flows/{id}/runs` | `{inputs: {}}` | `Run` (status queued or running) |
| GET | `/runs?flow_id=&limit=` | | `Run[]`, newest first |
| GET | `/runs/{id}` | | `Run` |
| POST | `/runs/{id}/cancel` | | `Run` |
| GET | `/runs/{id}/events?since=0` | | `RunEvent[]` |
| GET | `/runs/{id}/stream?since=0` | | `text/event-stream`, one `data: <RunEvent json>` per event, `event: end` after `run.finished`. Token may also be passed as `?token=` for EventSource. |
| POST | `/runs/{id}/approvals/{approval_id}` | `{decision: "approve" \| "reject", note?}` | `Run` |

## Memory (Engram)
| GET | `/memory/stats` | | `{records, shards, scopes, bytes, by_kind: {}, writers}` |
| GET | `/memory/scopes` | | `[{scope, records, last_hlc, digest}]` |
| POST | `/memory/recall` | `{query, scopes?, kinds?, budget_tokens?}` | `{hits: [{record, score, why}], context, tokens, budget, dropped, digests}` |
| GET | `/memory/records/{id}` | | `{record, trust, parents: Record[], children: Record[], history: Record[]}` |
| GET | `/memory/scan?scope=&kind=&limit=` | | `Record[]` newest first |

## Flow node configs
| type | config |
|---|---|
| `input` | `{fields: [{name, label, type: "text" \| "number" \| "json" \| "file", required}]}` |
| `agent` | `{model: "<conn>/<model>", instructions, tools: [], max_steps: 8, temperature: 0.2, memory: {read: ["run", "team", "org"], write: "run", recall_budget: 1200}}` |
| `swarm` | agent config plus `{over: "{{input.items}}", concurrency: 16, max_agents: 1000, reduce: "list" \| "concat" \| "agent"}`; one agent per item |
| `router` | `{routes: [{handle, when}], default: "else"}`; `when` is a Lex expression over `input` (the incoming value), e.g. `contains(lower(input), "refund")` |
| `tool` | `{tool, args: {}}`; args may use templates |
| `memory` | `{op: "recall" \| "remember", scope: "run", query?, key?, value?, budget_tokens?}` |
| `rule` | `{definition: "gst/amount_match", input: "{{agent_1.output}}"}`; runs a Lex definition |
| `approval` | `{message, timeout_s?}`; run waits until a person decides |
| `output` | `{template: "{{agent_1.output}}"}` |

Templates: `{{input.<field>}}`, `{{<node_id>.output}}`, `{{<node_id>.output.<path>}}`, `{{item}}` inside a swarm.
