# Polis harness architecture (v0.2)

Polis is a full agent harness in the spirit of DeepSeek Harness (dsh):
**everything is a plugin**. The agent loop, the model adapter, the tool
pipeline, the session log, subagents and the Polis coordination core (board,
fencing, journals, versioned memory, CVs) are all plugins that can be swapped
by configuration. What Polis adds on top of a dsh-style harness is the
crash-safe coordination layer from docs/SPEC.md, so many agents can work on
one business problem without losing or corrupting work.

Python 3.11+, standard library plus `cryptography`. No other dependencies.

## 1. Kernel (`polis/kernel/`)

* `context.py`: `Context` (services, events, effects, child contexts,
  background tasks) and `Plugin`.
* `types.py`: every shared data type (Message, ToolCall, ToolSpec, LLMRequest,
  LLMResponse, StreamChunk, Usage, ToolResult, ApprovalRequest, Decision,
  SessionEvent, AgentSpec, AgentResult, event type constants).
* `services.py`: the service protocols (seams), `Tool`, `ToolInvocation`,
  `ToolDenied`, `AgentStop`, and `EVENTS`, the list of event names.
* `loader.py`: `Harness` (loads ordered plugin rows), patches, TOML.
* `polis/bundles.py`: default bundles and profiles (`headless`, `gst`, `web`, `test`).
* `polis/testing.py`: fakes for tests (`FakeLLM`, `MemorySessions`,
  `SimpleTools`, `AllowAll`, `make_ctx`, `project_messages`).

### Kernel rules

* Services live on the root; `ctx.provide("tools", impl)` registers,
  `ctx.require("tools")` / `ctx.tools` / `ctx.get("tools")` read.
  Optional dependencies: `ctx.get("cost")` may be None. Never crash because an
  optional service is missing.
* Everything a plugin does must be undone when its context is disposed:
  register via `ctx.provide`, `ctx.on`, `ctx.effect(unregister)`, `ctx.task`.
* Events: `emit` (sync notify), `serial`, `bail`, `parallel`, `waterfall`
  (`fn(value, next)`; call `await next(value)` to continue).
* The workspace (directory tools may touch) is `ctx.root().workspace`
  (may be None in tests; then use `os.getcwd()`), or `inv.workspace` /
  `agent.workspace` when present.
* Settings: plugin config arrives as the `Config` dataclass. For values a
  user sets globally, read `ctx.get("settings")` with
  `settings.get("section.key", default)` when that service exists.

### Plugin module convention

`polis/plugins/<id>.py` (or a package `polis/plugins/<id>/`) exposes
`class Plugin(polis.kernel.Plugin)` with `name`, `requires`, `provides`,
optional `@dataclass Config`, and `setup()` (sync or async). Plugins may also
expose helpers for direct use and tests.

## 2. The agent loop (service `agents`, plugin `agent_loop`)

`agents.create(spec, session=None, parent=None, workspace=None, identity=None)`
returns an `Agent` (see `services.Agent`: `id, spec, session, parent, depth,
workspace, identity, usage, steps, status, meta`). `await agent.run(input)`:

1. Append the input as `message/user` to the session; `serial("agent/start", agent, input)`.
2. For `step` in `1..spec.max_steps`:
   1. Stop if cancelled. `serial("agent/pre-step", agent, step)`; a listener
      may raise `AgentStop(status, reason)` (guard, budget).
   2. `system = await system_prompt.assemble(agent)` (if provided; else
      `spec.instructions`). Log `message/system` when it changes.
   3. `messages = session.messages()`; if `compaction`:
      `messages = await compaction.maybe_compact(agent, messages, system)`.
   4. `req = LLMRequest(messages, tools.specs(spec.tools), spec.model, system,
      meta={"session_id", "agent_id", "agent": spec.name, "step"})`.
   5. `resp = await ctx.waterfall("agent/request", req, final=llm.complete)`;
      on exception `bail("agent/request-error", agent, exc)` returning
      `"retry"` retries (bounded), else the run ends with status `error`.
   6. Price it with `cost.record(agent.id, model, usage)` when present; add to
      `agent.usage`. Append `message/assistant` (with `usage`).
      `serial("agent/response", agent, resp)`.
   7. If the message has tool calls: build one `ToolInvocation` per call and
      run them **concurrently** (`asyncio.gather`, results kept in call
      order) through `tools.execute(inv)`; append one `message/tool` per
      result (`tool_call_id`, `name`, `is_error`). Continue.
   8. Else `cont = await bail("agent/turn-stopping", agent, resp)`; a Message
      means append it as `message/user` and continue; None means finish with
      status `completed` and `output = resp.message.content`.
3. After `max_steps`: status `max_steps`. `serial("agent/finish", agent, result)`.

Presets: `agents.register_preset(AgentSpec)` / `agents.presets()`; built in:
`general`, `planner`, `worker`, `verifier`, `explorer` (read-only tools).

## 3. Tools (service `tools`, plugin `tools`)

`tools.register(Tool(name, description, parameters_json_schema, handler,
permission, timeout))` returns an unregister function. `polis.plugins.tools`
also exports a `@tool(permission=...)` decorator building the JSON Schema from
type hints and the docstring.

`tools.execute(inv)` pipeline:
`waterfall("tools/pre-execute", inv)` -> approval
(`approval.check(ApprovalRequest)`, deny gives an error result) ->
`waterfall("tools/execute", inv, final=handler)` with timeout ->
`waterfall("tools/post-execute", (inv, result))` (pruning, spill) ->
`ToolResult`. Exceptions in handlers become error results the model reads;
they never crash the loop. Unknown tool names give an error result.

Permissions: `read, write, exec, network, spawn, memory, board, none`.
Presets (`approval` plugin): `read-only`, `workspace-write` (default: read,
write inside workspace, memory, board, spawn allowed; exec and network ask),
`full-auto` (everything allowed), plus rules from settings. "ask" is resolved
by an asker callback (CLI prompt, web UI, or deny when unattended).

`sandbox.resolve(workspace, path, write)` confines paths to the workspace
(no `..` escape, no symlink escape). `sandbox.run(...)` runs commands with a
timeout, scrubbed environment and output caps.

## 4. Sessions (service `sessions`, plugin `session`)

A session is a durable, append-only event stream, not a message list.
Backends: `jsonl` (default; one file per session under
`<workspace>/.polis/sessions/`) and `sqlite`. `session.messages()` is the
model-visible projection, defined by `polis.testing.project_messages`:
after the latest `context/compaction` event, messages with
`seq <= through_seq` are replaced by one summary message. Invariant: what the
model sees can be rebuilt from the log. Every append emits `session/event`.
Subagent sessions carry `parent_session` in their meta.

## 5. Context management (`compaction`, `system_prompt`)

* `system_prompt`: ordered sections (`add(key, text_or_fn, order)`),
  assembled through `waterfall("system-prompt/assemble", sections)`. Built-in
  sections: identity and role (`spec.instructions`), environment (cwd, OS,
  date), project instructions (`POLIS.md` or `AGENTS.md` in the workspace),
  tool usage rules, skills index, Polis board rules for agents on the board.
* `compaction`: a token meter (chars/4 heuristic, overridable), compaction
  when the projection exceeds `max_context_tokens * threshold` (summary by the
  model through `ctx.llm`, keeps the last N messages, appends
  `context/compaction`), and a tool-result spill on `tools/post-execute`:
  results over `spill_chars` are written to `<workspace>/.polis/spill/` and
  the model sees the head, the tail and the path (a pointer, not a copy).

## 6. Subagents (service `subagents`, plugin `subagents`)

`spawn(parent, spec_or_preset, task)` creates a child agent with its own
session (`parent_session`), `parent`, `depth = parent.depth + 1`, runs it and
returns its `AgentResult`. `fan_out(parent, jobs, concurrency)` runs many
children in parallel under an `asyncio.Semaphore` (default
`subagents.max_concurrency = 32`), returning results in job order; one
child's failure never cancels its siblings. Limits: `max_depth`,
`max_children_per_agent`, `max_total`. Cancelling a parent cancels its
children. Children only narrow: tools are a subset of the parent's, cost cap
a slice of the parent's remaining cap. If the `polis` service exists, each
child gets a Polis identity spawned from its parent's (capabilities and
budget can only narrow; see docs/SPEC.md).

Tools for the model: `task` (one subagent) and `fan_out` (many at once).

## 7. The Polis core in the harness (`polis_core`, `tool_memory`, `orchestrator`)

* `polis_core` provides `polis` (`services.PolisCore`): the existing board,
  journals, memory, CV and verifier behind async methods, plus identities for
  agents and `keep_alive` (heartbeats while an agent works on a lease).
* `tool_memory` gives agents `memory_get`, `memory_put` (compare-and-set),
  `memory_search` (by prefix), `journal_note`. Writes made while working a
  lease are fenced by it.
* `orchestrator` provides `orchestrator.run(goal, workers=N, ...)`: a
  planner agent posts tasks (with dependencies) to the board; N worker
  subagents, each with its own identity, claim tasks with leases kept alive by
  heartbeats while the model works; results go through the verifier gate,
  which writes CVs; failed tasks reopen; tasks are routed by CV. Also exposed
  to the model as the `orchestrate` tool.

## 8. Models (`llm`)

* `llm_openai`: any OpenAI-compatible chat completions endpoint: DeepSeek
  (default `https://api.deepseek.com`, models `deepseek-chat`,
  `deepseek-reasoner`), OpenAI, Ollama, vLLM, OpenRouter. Tools, streaming
  (SSE), retries with backoff, `urllib` only. Key from credentials
  (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, or `llm.api_key_env`).
* `llm_anthropic`: Anthropic Messages API.
* `llm_scripted`: deterministic model for tests and demos; plugins register
  policies per preset (`llm.register(preset, fn)`).
* `llm_replay`: wraps another `llm`, records request/response pairs to JSONL,
  or replays them for deterministic regression tests.

## 9. Interfaces

* `polis` CLI (`polis.cli`): `run`, `chat`, `sessions`, `plugins`, `web`,
  `demo`, `swarm`, with `--profile`, `--patch id=module`, `--model`, `--yes`.
* `web`: a stdlib HTTP server with a single-page UI (sessions, chat, tool
  calls, subagent tree, board) and server-sent events of `session/event`.
* `polis.sdk`: `async with Polis(profile=...) as p: await p.run("...")`.
* `hooks`: Claude-Code-style shell hooks (`PreToolUse`, `PostToolUse`,
  `UserPromptSubmit`, `Stop`) from settings; exit code 2 blocks.
* `mcp`: stdio MCP client; servers from settings become tools named
  `mcp__<server>__<tool>`.
* `skills`: `SKILL.md` folders (frontmatter `name`, `description`) from
  `<workspace>/skills`, `~/.polis/skills` and plugins; a `skill` tool loads one.
* `telemetry`: JSONL traces of every session event and a usage summary.

## 10. Safety

Polis is a developer preview. Sandboxing and approvals reduce risk; they do
not guarantee isolation. Tests never call a paid model; use `llm_scripted` or
`llm_replay`. Never put real taxpayer data in the GST plugin.
