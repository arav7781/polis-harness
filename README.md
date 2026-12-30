<p align="center"><img src="docs/assets/mascot-banner.png" alt="Polis, with Glaux the owl" width="560"></p>

# Polis

A **plugin-first agent harness** in the spirit of
[DeepSeek Harness (dsh)](https://github.com/deepseek-ai/deepseek-harness),
with one thing no other harness has built in: a **crash-safe coordination
layer**, so tens, hundreds and eventually thousands of agents can work on one
business problem **without losing or corrupting work**, and remember across
crashes, restarts and months of data.

* **Everything is a plugin.** The agent loop, model adapter, tool pipeline,
  session log, subagents, approvals and the coordination core are plugins on
  a small kernel (contexts, services, events, effects). Swap any part with a
  one-line patch.
* **Subagents at scale.** One agent can `fan_out` 25 subagents that run at the
  same time, each with its own session, tools and identity; an orchestrator
  runs a planner, N workers and a verifier on a shared task board.
* **Shared business definitions (Lex).** Agents read the same governed,
  versioned rules, run them, pin the version each task used, and propose
  changes that are tested and checked against evidence before a human steward
  approves them. See [docs/LEX.md](docs/LEX.md).
* **Engram, memory for thousands of agents.** An append-only, content-addressed
  memory log (no SQLite) with scopes from agent to org, cited summaries at each
  level, budgeted recall, compare-and-set and merging keys, fencing, signed
  provenance, trust from verified outcomes and crash-handoff capsules. In a
  test with 5,000 scripted agents, every question agent had every fact it needed
  in its prompt, with no stale or wrong values. See [docs/ENGRAM.md](docs/ENGRAM.md)
  and [docs/ENGRAM_BENCH.md](docs/ENGRAM_BENCH.md).
* **Polis Studio, no code needed.** A Next.js web app (`studio/`) and an HTTP
  API where people connect their own models from 22 providers, draw agent
  flows (agents, swarms, routers, rules, approvals, memory), run them and watch
  them live. The backend is self-hosted in your own cloud (AWS, Google Cloud,
  Azure, any Kubernetes) or on your own servers; the setup wizard writes the
  deploy files. See [docs/STUDIO_API.md](docs/STUDIO_API.md) and [deploy/](deploy/README.md).
* **Coordination you can trust.** Workers claim tasks with leases that
  expire unless heartbeated. Every claim carries a rising fencing number, so
  an agent that froze or crashed and comes back late **cannot** overwrite
  newer work. Shared memory is versioned compare-and-set. Every agent has a
  CV of checked work, written only by the verifier, that decides who gets the
  next task.

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (the harness) and
[docs/SPEC.md](docs/SPEC.md) (the coordination core). Measurements:
[docs/BENCHMARK.md](docs/BENCHMARK.md).

> Developer preview, MIT license. Python 3.11+, one dependency (`cryptography`).
> Sandboxing and approvals reduce risk; they are not a security boundary.

## Quick start

```bash
pip install cryptography pytest        # or: pip install -e '.[dev]'
pytest                                 # 1,247 tests, about 3 min, no network, no paid calls

python -m polis.fanout_demo --children 25          # one agent, 25 subagents at once
python -m polis.swarm_demo --workers 30 --suppliers 60 --months 2   # 30-agent GST swarm
python -m polis.lex_demo                           # shared definitions: propose, evidence, approve, impact
python -m polis.engram_swarm --agents 2000         # context richness across 2,000 agents
python -m polis.engram_crash_demo                  # an agent dies mid-task, its successor resumes
python -m polis.demo                               # kill -9 / SIGSTOP crash demo (processes)
python -m polis.bench                              # plain locks vs Polis, CV vs random
```

All of these use the deterministic scripted model. To use a real model:

```bash
export DEEPSEEK_API_KEY=...                        # paid calls
python -m polis run "summarise the TODOs in this repo" --profile headless
python -m polis chat
python -m polis web                                # local UI at 127.0.0.1:3080
python -m polis --set llm.base_url=http://localhost:11434/v1 --model qwen3 run "..."   # Ollama
python -m polis --patch llm=polis.plugins.llm_anthropic run "..."                       # Anthropic
```

## Benchmarks

Every number here comes from a run in this repo, with raw JSON in
`bench/results/` and the method in `docs/bench/`. These runs measure **the
harness**: every framework gets the same deterministic scripted model, so no
model API is called. Results with real models are not in yet: the official
runners for LoCoMo question answering and tau-bench are built and tested
offline ([docs/bench/OFFICIAL.md](docs/bench/OFFICIAL.md),
[docs/bench/CLAUDE_RUNS.md](docs/bench/CLAUDE_RUNS.md)) and need your own API
key to run.

Machine: one 4-vCPU Xeon at 2.1 GHz, 15.7 GB RAM, Python 3.13, one process.
Frameworks: LangGraph 1.3.6, AutoGen AgentChat 0.7.5, CrewAI 1.15.56, OpenAI
Agents SDK 0.20.0 ([bench/harnesses/requirements.txt](bench/harnesses/requirements.txt)).

### Can the team get its goal done?

Writer agents discover facts (some later corrected, some wrong and rejected by
a checker); question agents must answer from what the harness puts in their
context, under a 1,500-token budget. Same scripted policy everywhere; mean of
3 seeds. [Method and every table](docs/bench/GOAL.md).

<p align="center"><img src="docs/bench/goal_accuracy.png" alt="Answer accuracy with 1,000 writer agents: Polis 1.00, LangGraph 0.49, AutoGen 0.27, OpenAI Agents SDK 0.27, plain asyncio 0.27, CrewAI 0.06" width="720"></p>

| 1,000 writer agents | accuracy | goal completed | stale values in context | wrong values in context |
|---|---|---|---|---|
| **Polis** | **1.000** | **1.000** | **0** | **0** |
| LangGraph | 0.490 | 0.003 | 0 | 0 |
| AutoGen | 0.274 | 0 | 0.074 | 0 |
| OpenAI Agents SDK | 0.271 | 0 | 0.071 | 0 |
| Plain asyncio | 0.273 | 0 | 0.071 | 0 |
| CrewAI | 0.063 | 0 | 0.052 | 0 |

At 50 and 200 writers LangGraph, AutoGen, the Agents SDK and plain asyncio
also reach or come close to 1.0; the gap opens when the team's knowledge no
longer fits one context window. Polis took two rounds of fixes to get here
(round 1: 0.646 at 1,000 writers); both rounds are written up in GOAL.md.
Polis's run took 39 s against LangGraph's 10.5 s and AutoGen's 3.6 s.

### Coordination under crashes and races

| | Polis | LangGraph | AutoGen | CrewAI | Agents SDK |
|---|---|---|---|---|---|
| 1,000 agents updating one shared counter: lost updates | **0** (CRDT key) | 0 (reducer) | 0 (ListMemory) | no primitive | no primitive |
| frozen worker wakes up after its task was reassigned: stale result accepted | **never** (fencing) | 3 of 3 | n/a | n/a | n/a |
| 200-task job killed at 50%: tasks done twice after restart | **0.3** | 0 | 100 | 100 | 100 |

<p align="center"><img src="docs/bench/crash_recovery.png" alt="Tasks done twice after a crash and restart" width="640"></p>

### Speed and scale

Wall time for N agents running at once (2 model calls of 50 ms plus 1 tool
call each). Polis keeps a durable session log, signed identities and shared
memory on every step; LangGraph ran without a checkpointer here.

<p align="center"><img src="docs/bench/scale_wall_time.png" alt="Wall time for N concurrent agents, log scale" width="720"></p>

| seconds | N = 1,000 | N = 5,000 | N = 10,000 | peak RSS at 10,000 |
|---|---|---|---|---|
| Polis | 3.4 | 16.1 | 34.6 | 629 MB |
| LangGraph | 3.8 | 27.4 | 60.0 | 710 MB |
| AutoGen | 1.0 | 6.1 | 13.6 | 359 MB |
| OpenAI Agents SDK | 2.8 | 24.0 | 51.3 | 630 MB |
| CrewAI | 43.3 | 569 | over 10 min | |

AutoGen is faster than Polis at every size and uses about half the memory.
The Polis rows were re-measured after two optimisation rounds (it was 95.5 s
at 10,000 agents before); the other rows are from an earlier, busier run of
the same code. [Full tables, overhead per step and fan-out](docs/bench/HARNESSES.md).

### Memory: LoCoMo and thousands of agents

On LoCoMo (Maharana et al., ACL 2024), retrieval only (no model answers),
Engram finds the evidence turn in its top 10 for 61.7% of questions on the 7
held-out conversations, against 53.4% for BM25. Four fusion weights were
tuned on the other 3 conversations. Published LoCoMo scores from memory
products measure model answers with learned embeddings and are not comparable;
Engram here uses a hashing embedder.

<p align="center"><img src="docs/bench/locomo_recall_at_k.png" alt="LoCoMo evidence recall at k" width="640"></p>

In the swarm experiment (`python -m polis.engram_swarm`), every question agent
had every fact it needed in context, with no stale or wrong values, at 100,
500, 1,000, 2,000 and 5,000 agents, and at 2,000 agents with budgets from 500
to 3,000 tokens.
Flat shared notes fell from 0.88 to 0.03 coverage as agents grew.
[Engram benchmarks](docs/bench/MEMORY.md).

### Testing

1,247 tests (unit, property-based with Hypothesis, model-based state
machines, chaos), 87% branch coverage. Chaos runs over 50 seeds: 429 kills,
420 freezes and 531 restarts of worker processes, every task done exactly once
and 0 stale writes accepted; 300 SIGKILLs of an Engram writer lost 0 of
955,194 acknowledged records. The property tests found 7 real bugs, all fixed.
[docs/TESTING.md](docs/TESTING.md).

## Add Polis to what you already run

<p align="center"><img src="docs/assets/integration.png" alt="How Polis fits between your existing systems, your models and your infrastructure" width="760"></p>

Call it from Python or any language over HTTP, trigger flows from webhooks,
queues or cron, plug in your tools and MCP servers, share memory with agents
built on other frameworks, and bring your own models. Eleven runnable examples
in [examples/integrate/](examples/integrate/), all tested offline; the guide is
[docs/INTEGRATE.md](docs/INTEGRATE.md).

## Polis Studio

```bash
pip install -e '.[studio]'
polis studio serve --demo                          # backend on 127.0.0.1:8080; prints its access token
cd studio && npm install && npm run build && npm start   # web app on localhost:3000
```

Open http://localhost:3000/setup, choose "Just this computer", paste the token,
and run any template on the free demo model. Add a real model on the Models
page when you're ready; keys are encrypted on your backend and never sent back
to the browser. To run the backend for a team, pick your cloud or your own
servers in the wizard and follow the steps it writes (Docker Compose, Helm or
Terraform; see [deploy/README.md](deploy/README.md)).

## What the demos show

**Fan-out** (`polis.fanout_demo`): a lead agent calls `fan_out` once with 25
jobs. 25 explorer subagents run at the same time (peak 25), each reads its
file with its own tool calls and reports back; the whole run takes about four
model turns of wall time instead of 25.

**Swarm** (`polis.swarm_demo`, synthetic GSTR-2B input tax credit
reconciliation): 30 worker agents, 60 suppliers, two months.

```
tasks verified           120/120
failed attempts (CV)     9  (reopened and redone)
parallel peak            30 agents running at once (30 model requests in flight)
model calls              387
memory across months     correct
```

Each worker is a model agent with a Polis identity. It claims a supplier's
task with a lease that is heartbeated while the model works, reads the
supplier's late filings from shared memory, writes them back with
compare-and-set, and answers with a result the verifier checks before it
counts. Three sloppy workers get answers wrong; the verifier reopens those
tasks and their CVs route work away from them.

**Crashes** (`polis.demo`, real OS processes): kill -9 one worker, SIGSTOP
another until both months are done, then wake it. Polis rejects the zombie's
late memory write and commit; plain locks accept them and silently roll back a
supplier's remembered filings.

**Benchmark** (`polis.bench`, 200 tasks, 10% fault rate, 3 seeds): with
fencing, 0 stale commits accepted, 0 tasks lost and 0 corrupted suppliers at
8, 16, 32 and 64 workers. Plain locks accepted on average 9 to 58 stale commits per run
and corrupted suppliers' memory in every configuration. CV routing raised the
first-try pass rate from 0.86 to 0.97 at 32 workers. Details and limits in
[docs/BENCHMARK.md](docs/BENCHMARK.md).

**Lex** (`polis.lex_demo`): the GST rules are seeded as governed
definitions and month 1 runs with 12 workers, every task pinning
`gst/amount_match@1`. Two analyst agents propose new versions. Lex runs both
on 43 sample invoice pairs: the careful rewrite agrees with the governed rule
on every sample; the other would call invoices 10% apart a match, and the
report shows exactly which. A human steward rejects one and approves the
other; the impact report lists the 24 month-1 tasks that used the old
version and confirms none of their answers change. Month 2 runs on version 2,
and discovery turns finished tasks into learned supplier facts.

### Lex compared with Unity Ontology

Databricks' [Unity Ontology](https://databricks.com/blog/introducing-unity-ontology-open-governed-context-layer-enterprise-ai)
gives agents governed Markdown pages, learned snippets and three MCP tools
(search, feedback, draft a page). Lex keeps the same idea, agents sharing one
set of business definitions with people in the loop, and adds what that
announcement does not describe:

| | Unity Ontology (as announced) | Polis Lex |
|---|---|---|
| A definition | Markdown page | typed record with an executable spec and test examples |
| Versions | draft and published | immutable versions, history, as-of reads, per-task pins |
| Clashing definitions | not described | both run on the same samples; the report shows where they differ |
| Feedback | "was it useful" | outcome scores from verifier verdicts on tasks that pinned it |
| A rule changes | not described | impact analysis: tasks that used the old version, dependants, changed answers |
| Concurrent edits | not described | compare-and-set, so no agent silently overwrites another |

## Command line

```bash
polis --version                     # or: polis version [--short] [--json]
polis mascot [--png owl.png]        # Glaux, the pixel owl
polis run "..." | chat | sessions list | plugins | swarm "..." | web
polis --profile gst lex list | search "tolerance" | show gst/classify --history
polis --profile gst lex eval gst/normalise_invoice --input '{"s": "inv/42"}'
polis --profile gst lex propose def.json --rationale "..." ; polis lex queue
polis --profile gst lex approve gst/amount_match 2 ; polis lex impact gst/amount_match 1 2
polis --profile gst lex lineage gst/classify | export -o gst.json | import gst.json
```

## The plugins

| Area | Plugins |
|---|---|
| Kernel | `polis.kernel`: Context, services, events (emit, serial, bail, parallel, waterfall), effects, loader with bundles, profiles and patches |
| Core | `settings`, `cost`, `session` (jsonl/sqlite event log), `system_prompt`, `sandbox`, `approval`, `tools`, `guard`, `compaction` |
| Models | `llm_openai` (DeepSeek default, any OpenAI-compatible), `llm_anthropic`, `llm_scripted`, `llm_replay` |
| Agents | `agent_loop` (presets, parallel tool calls, resume), `subagents` (`task`, `fan_out`) |
| Tools | `tool_fs`, `tool_shell`, `tool_web`, `tool_todo`, `skills`, `hooks`, `mcp` |
| Polis | `polis_core` (board, journals, memory, CVs, identities), `lex` (shared definitions), `tool_memory`, `orchestrator`, `telemetry` |
| Business | `gst_agents` (synthetic GST reconciliation) |
| Interfaces | `polis` CLI, `web` UI, `polis.sdk` |

Profiles: `headless`, `gst`, `web`, `test` (scripted model, no network).
Swap a part: `--patch llm=polis.plugins.llm_scripted`, disable one:
`--patch tool_web=off`, set a value: `--set guard.max_total_cost=5`.

## Writing a plugin

```python
from dataclasses import dataclass
from polis.kernel import Plugin, Tool

class Plugin(Plugin):
    name = "hello"
    requires = ("tools",)

    @dataclass
    class Config:
        greeting: str = "hello"

    def setup(self):
        tool = Tool("greet", "Greet someone.", {"type": "object",
                    "properties": {"who": {"type": "string"}}, "required": ["who"]},
                    lambda args, inv: f"{self.config.greeting}, {args['who']}")
        self.ctx.effect(self.ctx.tools.register(tool))        # undone on unload
        self.ctx.on("agent/pre-step", lambda agent, step: None)
```

Load it with `--patch hello=mypkg.hello`. See the built-in
`plugin-development` skill for more.

## SDK

```python
from polis.sdk import Polis

async with Polis(profile="headless") as p:
    result = await p.run("find every TODO and group them by file", agent="explorer")
    report = await p.swarm("reconcile November for every supplier", workers=30)
```

## Status and next steps

* Real-model results: every model adapter is tested against local fake
  servers only, and no paid call was made while building this. The official
  benchmark runners and a Claude plan with cost estimates are ready
  ([docs/bench/CLAUDE_RUNS.md](docs/bench/CLAUDE_RUNS.md)); a small open model
  run is set up in [docs/bench/SLM.md](docs/bench/SLM.md) but couldn't download
  weights in the build environment.
* Speed: AutoGen is still faster per agent and at scale. Everything runs in
  one Python process; spreading agents over processes (the board server
  already supports it) is the next step.
* The board is one SQLite file (single writer). Next: shard it by task group,
  then 100,000 to 1 million sleeping identities.

## License

MIT. See [LICENSE](LICENSE). Provider logos in `studio/public/providers/` belong to their owners.
