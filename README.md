<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/polis-banner.png">
    <img src="docs/assets/polis-banner.gif" alt="Pixels drift as separate groups of agents, then come together as Glaux, the Polis owl" width="100%">
  </picture>
</p>

# Polis

A **plugin-first agent harness** in the spirit of
[DeepSeek Harness (dsh)](https://github.com/deepseek-ai/deepseek-harness),
built around a **crash-safe coordination layer**: many agents work on one
business problem, a crashed or frozen agent's task moves to another one, late
writes from the old one are refused, and what the team learned stays available
across crashes and restarts.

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
  provenance, trust from verified outcomes and crash-handoff capsules. Its index has a compiled Rust core that gives the
  same results as the Python one, faster. In a test we wrote, with 5,000
  scripted agents, every question agent had every fact it needed in its prompt,
  with no stale or wrong values. See [docs/ENGRAM.md](docs/ENGRAM.md)
  and [docs/ENGRAM_BENCH.md](docs/ENGRAM_BENCH.md). On tests designed by others it is
  mostly level with the other memories ([Benchmarks](#benchmarks)).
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
pytest                                 # 1,297 tests, about 2 min, no network, no paid calls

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

Two questions, asked of every harness on exactly the same tasks: **how well does
it manage memory**, and **how many tasks does it finish**. Speed, crash handling
and the rest come after that.

| | Designed by | Polis against the six other harnesses | Polis against plain keyword search |
|---|---|---|---|
| Tasks finished, 50 and 200 agents | us | **ahead of all six** | too close to call |
| Memory, 200 agents | us | **ahead of all six** | level |
| The same with 1,000 agents and a script instead of a model | us | **ahead of all six** | **ahead** |
| Deep research | public questions, our team task | **last**; clearly behind LangGraph and CrewAI | clearly behind |
| LoCoMo | others | too close to call with the three that could run it fairly | too close to call |
| MemoryAgentBench, three sizes | others | highest score of the harnesses that ran it; not clearly ahead of LangGraph or CrewAI | clearly ahead at two of three |
| BFCL | others | level with the four that ran it | level with the model alone |
| Speed, 10,000 agents | us | AutoGen is more than twice as fast; the other five are slower | |
| A job killed half way | us | level with LangGraph; the other five redo more work | |

So Polis doesn't lead overall. It is strongest where many agents share facts that
change, and weakest at research that takes several steps. OpenCode and DeepSeek
Harness have no shared memory of their own, so they sat out LoCoMo,
MemoryAgentBench and BFCL. [The tester's report](docs/bench/INDEPENDENT_TEST.md).

<p align="center"><img src="docs/bench/independent_scorecard.png" alt="Polis against each other harness and keyword search, test by test: ahead, too close to call or behind" width="820"></p>

* **Who tested.** Polis's authors built the benchmark programs and wrote every
  adapter, Polis's and the others'. That is a conflict of interest. So the code
  was frozen first, and a separate AI session that had not worked on Polis reviewed
  it, picked unseen worlds, fixed the rules for a win in advance and ran it
  ([review](docs/bench/TEST_REVIEW.md), [rules](docs/bench/TEST_PROTOCOL.md)).
* **Finished on 2 January 2027.** Every table in this section is from that run.
* **The same for everyone.** Model, tasks, tools, output limits, memory budget,
  time limits and machine; the harnesses run in a shuffled order. Each uses its
  own memory feature, in the best of three setups
  ([which ones](bench/goal/setups.py)).
* **Not the same.** Polis's own code was improved in several rounds while looking
  at this kind of task. The others got three setups each, not changes to their
  code.
* **A win is only a win when the ranges don't overlap.** All runs, failures
  included, are in `bench/results/`. The tables are written from them by
  `python -m bench.readme`, and a test fails if they differ.

<!-- machine:start -->

Machine: Intel Xeon Processor @ 2.10GHz, 4 virtual CPUs, 15.7 GB RAM, Python 3.13.18, one process per run. Frameworks: LangGraph 1.3.6, AutoGen AgentChat 0.7.5, CrewAI 1.15.56, OpenAI Agents SDK 0.20.0, OpenCode and DeepSeek Harness through their official SDKs ([exact versions](bench/results/harnesses/provenance.json)).

<!-- machine:end -->

### Memory and tasks with a real small model

Writer agents each find a fact with a tool and share it; some facts are corrected
later, some claims are refuted. Then question agents have to answer eight
questions each from what their harness puts in front of them. The same small model
makes every tool call and writes every answer. We designed this one around the
problem Polis is built for, so weigh it accordingly. [Method and all
tables](docs/bench/SLM.md).

* **Tasks finished:** Polis is ahead of all six harnesses at both sizes. Against
  plain keyword search over a shared list, with no harness at all, it is **too
  close to call**: the average is higher, but the ranges overlap.
* **Memory:** at 200 writers Polis is ahead of all six harnesses and level with
  keyword search (0.999 and 1.000). At 50 writers everybody is level.
* The questions name exact ids, which suits word matching, and that is what
  Polis's memory and keyword search have in common. Polis also shows the model
  less text (about 115 tokens of memory at 200 writers, 140 with the text around it, the
  others 1,000 to 1,500). That probably helps a model this small; expect a smaller gap with a
  large one.

<p align="center"><img src="docs/bench/fair_tasks.png" alt="Question tasks with all 8 answers right, per harness, at 50 and 200 writers" width="760"></p>

<!-- slm:start -->

| 50 writer agents, 4 worlds, small model | memory: needed facts found, up to date and clean | tasks finished, all answers right | single answers right |
|---|---|---|---|
| **Polis** | 0.99 (0.97-1.00) | 0.59 (0.47-0.72) | 0.91 (0.86-0.95) |
| LangGraph | 0.99 (0.97-1.00) | 0.21 (0.16-0.28) | 0.82 (0.78-0.85) |
| AutoGen | 0.99 (0.97-1.00) | 0.20 (0.16-0.25) | 0.78 (0.75-0.80) |
| CrewAI | 0.96 (0.90-1.00) | 0.09 (0.00-0.16) | 0.74 (0.70-0.79) |
| OpenAI Agents SDK | 0.99 (0.97-1.00) | 0.09 (0.00-0.19) | 0.74 (0.68-0.80) |
| OpenCode | 0.99 (0.97-1.00) | 0.07 (0.03-0.16) | 0.71 (0.66-0.75) |
| DeepSeek Harness | 0.99 (0.97-1.00) | 0.03 (0.00-0.06) | 0.61 (0.58-0.66) |
| Plain asyncio | 0.99 (0.97-1.00) | 0.13 (0.03-0.28) | 0.78 (0.73-0.81) |
| Keyword search, no harness | 0.99 (0.97-1.00) | 0.52 (0.38-0.66) | 0.89 (0.85-0.94) |

| 200 writer agents, 4 worlds, small model | memory: needed facts found, up to date and clean | tasks finished, all answers right | single answers right |
|---|---|---|---|
| **Polis** | 1.00 (1.00-1.00) | 0.66 (0.62-0.69) | 0.94 (0.94-0.95) |
| LangGraph | 0.94 (0.92-0.95) | 0.01 (0.00-0.03) | 0.59 (0.54-0.67) |
| AutoGen | 0.97 (0.96-0.98) | 0.08 (0.06-0.12) | 0.63 (0.55-0.71) |
| CrewAI | 0.96 (0.95-0.97) | 0.03 (0.00-0.06) | 0.55 (0.49-0.61) |
| OpenAI Agents SDK | 0.91 (0.88-0.93) | 0.01 (0.00-0.03) | 0.48 (0.41-0.58) |
| OpenCode | 0.90 (0.88-0.92) | 0.00 (0.00-0.00) | 0.41 (0.36-0.45) |
| DeepSeek Harness | 0.92 (0.91-0.94) | 0.02 (0.00-0.03) | 0.46 (0.38-0.53) |
| Plain asyncio | 0.92 (0.88-0.95) | 0.00 (0.00-0.00) | 0.50 (0.46-0.53) |
| Keyword search, no harness | 1.00 (1.00-1.00) | 0.45 (0.31-0.66) | 0.89 (0.86-0.93) |

<!-- slm:end -->

Mean over 4 worlds, lowest and highest in brackets, 32 question agents in each.
LangGraph, AutoGen and CrewAI were also run with a learned embedder; none did better
with it here ([table](docs/bench/SLM.md#with-a-learned-embedder)). "Ahead" always
means ahead of the better of the two runs.

### Public benchmarks

Official data and scoring, with a small open model (Qwen2.5-1.5B, on the CPU)
where one is needed. These are the numbers to trust most, because others designed
them.

<!-- public:start -->

|  | LongMemEval: all the evidence in the top 5 (no model) | LoCoMo: answer F1 | MemoryAgentBench: right after facts changed (32k pool) | BFCL v3: right function call |
|---|---|---|---|---|
| **Polis** | 0.84 ± 0.03 | 0.24 ± 0.06 | 0.64 ± 0.13 | 0.84 ± 0.07 |
| LangGraph | 0.50 ± 0.05 | 0.24 ± 0.07 | 0.58 ± 0.14 | 0.85 ± 0.07 |
| AutoGen | - | 0.21 ± 0.07 | 0.38 ± 0.14 | 0.85 ± 0.07 |
| CrewAI | - | 0.26 ± 0.07 | 0.56 ± 0.14 | 0.83 ± 0.07 |
| OpenAI Agents SDK | - | 0.07 ± 0.04 | - | 0.85 ± 0.07 |
| Keyword search, no harness | 0.74 ± 0.04 | 0.26 ± 0.07 | 0.50 ± 0.14 | 0.85 ± 0.07 |

<!-- public:end -->

* **LoCoMo:** nobody is clearly ahead. With a learned embedder LangGraph gets 0.27,
  and with no memory at all the model gets 0.18. 61 of the OpenAI Agents SDK's 100
  questions didn't fit the small model, so its score is not a fair one.
* **MemoryAgentBench:** Polis has the highest score at 455, 2,310 and 18,332 facts
  (0.54, 0.64, 0.52). It is clearly ahead of AutoGen at the two larger sizes, and
  too close to call with LangGraph and CrewAI at all three.
* **LongMemEval:** most of the lead over the benchmark's BM25 is better word
  splitting; BM25 with Polis's splitting gets 0.83. We had seen this data before.

± is a 95% interval. Samples under a 1.5B model, not comparable with any
leaderboard or published score. "Keyword search" is about 20 lines of code around
BM25 (for LongMemEval, the benchmark's own BM25 baseline; for BFCL, the model
alone). [Samples, charts, and which popular benchmarks could not run
here](docs/bench/PUBLIC.md).

**Deep research in a team.** Agents plan, search a fixed library, share what they
find and answer from shared memory, on public questions that need two documents:

<!-- research:start -->

| 3 samples of 16 questions, small model | HotpotQA (2 steps): answer F1 | own findings at hand |
|---|---|---|
| **Polis** | 0.14 (0.00-0.21) | 0.78 (0.66-0.89) |
| LangGraph | 0.32 (0.12-0.49) | 0.99 (0.98-1.00) |
| AutoGen | 0.17 (0.12-0.23) | 1.00 (1.00-1.00) |
| CrewAI | 0.29 (0.13-0.43) | 0.99 (0.98-1.00) |
| OpenAI Agents SDK | 0.18 (0.06-0.28) | 0.76 (0.66-0.84) |
| OpenCode | 0.20 (0.06-0.36) | 0.81 (0.78-0.84) |
| DeepSeek Harness | 0.18 (0.06-0.33) | 0.92 (0.77-1.00) |
| Plain asyncio | 0.15 (0.06-0.21) | 0.81 (0.77-0.84) |
| Keyword search, no harness | 0.27 (0.12-0.41) | 0.99 (0.97-1.00) |
| One search, one answer, no team | 0.29 (0.23-0.38) | - |

<!-- research:end -->

**Polis did worst here.** Question by question over all 48, it is clearly behind
LangGraph, CrewAI, keyword search and a single search without a team, and too close
to call with the rest. Its memory leaves out findings that don't look related to
the question, and the second step of a search often doesn't.

<p align="center"><img src="docs/bench/public_research.png" alt="Deep research: official answer F1 per harness" width="720"></p>

Official answer scores. "Own findings at hand" is the memory measure: what the team
found that the harness put in front of the agent who answers.

### The same task at 1,000 writers (scripted model)

A script stands in for the model, so only the harness counts. It reads perfectly,
and the task is ours. This is the one test where Polis is clearly ahead of
everything, keyword search included. [Method and every
table](docs/bench/GOAL.md).

<!-- goal:start -->

| 1,000 writer agents, 3 worlds, scripted model | memory: needed facts found, up to date and clean | tasks finished, all answers right | single answers right |
|---|---|---|---|
| **Polis** | 1.00 (0.99-1.00) | 0.98 (0.93-1.00) | 1.00 (0.99-1.00) |
| LangGraph | 0.45 (0.43-0.47) | 0.00 (0.00-0.00) | 0.45 (0.43-0.47) |
| AutoGen | 0.46 (0.43-0.48) | 0.00 (0.00-0.00) | 0.46 (0.43-0.48) |
| CrewAI | 0.49 (0.48-0.50) | 0.00 (0.00-0.00) | 0.49 (0.48-0.50) |
| OpenAI Agents SDK | 0.26 (0.25-0.26) | 0.00 (0.00-0.00) | 0.26 (0.25-0.26) |
| OpenCode | 0.26 (0.25-0.26) | 0.00 (0.00-0.00) | 0.26 (0.25-0.26) |
| DeepSeek Harness | 0.26 (0.25-0.27) | 0.00 (0.00-0.00) | 0.26 (0.25-0.27) |
| Plain asyncio | 0.26 (0.25-0.26) | 0.00 (0.00-0.00) | 0.26 (0.25-0.26) |
| Keyword search, no harness | 0.94 (0.93-0.95) | 0.70 (0.69-0.72) | 0.94 (0.93-0.95) |

<!-- goal:end -->

### Coordination under crashes and races

<!-- coordination:start -->

|  | **Polis** | LangGraph | AutoGen | CrewAI | OpenAI Agents SDK | OpenCode | DeepSeek Harness |
|---|---|---|---|---|---|---|---|
| 1,000 agents add 1 to a shared counter, plain read then write: updates lost | 999 | 999 | 999 | 999 | 999 | - | 999 |
| the same with the framework's own safe way | 0 | 0 | 0 | no such feature | no such feature | no such feature | no such feature |
| a frozen worker wakes after its task moved on: stale result accepted | 0 of 3 | 3 of 3 | not measured | not measured | not measured | not measured | not measured |
| a 200-task job killed half way: tasks done twice | 0.3 | 0.3 | 100.0 | 100.0 | 100.0 | 3.0 | 2.0 |

<!-- coordination:end -->

"Own safe way" is Polis's counter key, LangGraph's reducer and AutoGen's
append-only memory. In the others the application brings its own lock.

<p align="center"><img src="docs/bench/crash_recovery.png" alt="Tasks done twice after a crash and restart" width="640"></p>

### Speed and scale

Wall time for N agents running at once (2 model calls of 50 ms plus 1 tool call
each), the median of three passes; CrewAI finished 5,000 agents in one of its
three. Polis keeps a durable session log, signed identities and shared memory on
every step; LangGraph ran without a checkpointer here. OpenCode and DeepSeek Harness
are coding agents that run as a server, driven over HTTP; they were not built to
hold thousands of sessions at once.

<p align="center"><img src="docs/bench/scale_wall_time.png" alt="Wall time for N concurrent agents, log scale" width="720"></p>

<!-- scale:start -->

| seconds | N = 1,000 | N = 5,000 | N = 10,000 | peak memory at the largest size without errors |
|---|---|---|---|---|
| **Polis** | 3.3 | 16.1 | 33.2 | 532 MB (N = 10,000) |
| LangGraph | 3.8 | 28.4 | 61.1 | 726 MB (N = 10,000) |
| AutoGen | 1.0 | 6.4 | 14.5 | 358 MB (N = 10,000) |
| CrewAI | 51.3 | 574.5 | did not finish | 874 MB (N = 5,000) |
| OpenAI Agents SDK | 2.9 | 24.7 | 50.0 | 631 MB (N = 10,000) |
| OpenCode | 51.2 | 195.8 (broken runs) | 337.1 (broken runs) | 1,796 MB (N = 1,000) |
| DeepSeek Harness | 15.2 | 132.7 | 488.8 (broken runs) | 2,410 MB (N = 5,000) |
| Plain asyncio | 0.1 | 0.2 | 0.3 | 66 MB (N = 10,000) |

Faster than Polis at all three sizes: AutoGen.

<!-- scale:end -->

"Broken runs": agents failed or answered wrong. OpenCode gave 3,993 wrong answers of
5,000 and lost connections at 10,000; DeepSeek Harness ran out of open files at 10,000
(the limit on this machine was 20,000).

[Full tables, overhead per step and fan-out](docs/bench/HARNESSES.md).

### The Rust core

Engram's search index runs in compiled Rust, called in-process from Python, much
as PySpark hands its heavy work to the JVM (without a second process). It is
optional: without it the Python index does the same work and returns exactly the
same results, which the tests check.

<!-- core:start -->

| what | Python | Rust, 1 thread | Rust, all cores | Python / Rust |
|---|---|---|---|---|
| 1,000 records: save a record (CPU) | 338 us | 107 us | 88 us | 3.8x |
| 1,000 records: search all records, median | 4.04 ms | 0.42 ms | 0.33 ms | 12.2x |
| 1,000 records: search one scope, median | 0.56 ms | 0.16 ms | 0.13 ms | 4.3x |
| 10,000 records: save a record (CPU) | 327 us | 84 us | 75 us | 4.4x |
| 10,000 records: search all records, median | 7.37 ms | 1.25 ms | 1.09 ms | 6.8x |
| 10,000 records: search one scope, median | 3.43 ms | 0.44 ms | 0.40 ms | 8.5x |
| 100,000 records: save a record (CPU) | 396 us | 83 us | 84 us | 4.7x |
| 100,000 records: search all records, median | 26.01 ms | 3.68 ms | 3.93 ms | 6.6x |
| 100,000 records: search one scope, median | 30.67 ms | 1.39 ms | 1.40 ms | 21.9x |
| goal benchmark, 1,000 writers: wall time | 41.8 s | | 16.3 s | 2.6x |
| goal benchmark, 1,000 writers: CPU time | 41.5 s | | 16.1 s | 2.6x |

<!-- core:end -->

Building it takes a Rust toolchain: `pip install maturin`, then
`maturin build --release -m rust/polis-core/Cargo.toml` and install the wheel.
Without it everything works, slower ([docs/ENGRAM.md](docs/ENGRAM.md)).

### Memory: LoCoMo retrieval and thousands of agents

<!-- memory:start -->

* **LoCoMo, retrieval only** (Maharana et al., ACL 2024): Engram finds 61.7% of the evidence in its top 10, BM25 53.4%.
* **Swarm, 100 to 5,000 scripted agents**: Engram puts at least 100% of the needed facts in context, with an outdated or refuted value for at most 0% of the changed ones. Newest-first shared notes hold 88% at 100 agents and 2% at 5,000.

<!-- memory:end -->

<p align="center"><img src="docs/bench/locomo_recall_at_k.png" alt="LoCoMo evidence recall at k" width="640"></p>

Four fusion weights were tuned on 3 of LoCoMo's 10 conversations; the number above
is from the other 7. The swarm experiment is ours, with scripted agents.
[Engram benchmarks](docs/bench/MEMORY.md).

### Testing

1,297 tests (unit, property-based with Hypothesis, model-based state machines), with
87% of lines and branches covered. A separate crash suite kills and freezes real
worker processes: over 50 seeds, 426 kills and 428 freezes, all 1,600 tasks were done
exactly once and no stale write was accepted.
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
8, 16, 32 and 64 workers. Plain locks accepted on average 11 to 82 stale commits per run
and corrupted suppliers' memory in every configuration. CV routing raised the
first-try pass rate from 0.84 to 0.97 at 32 workers. (The independent run; details, limits and an
earlier run in [docs/BENCHMARK.md](docs/BENCHMARK.md).)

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

* Deep research: Polis scored lowest in the independent test. Its automatic context has to keep
  the findings of a second step that don't look related to the question.
* Results with large models: none yet. The runners for LoCoMo question
  answering and tau-bench are built and tested offline, with a plan and cost
  estimates ([docs/bench/OFFICIAL.md](docs/bench/OFFICIAL.md),
  [docs/bench/CLAUDE_RUNS.md](docs/bench/CLAUDE_RUNS.md)); they need your own
  API key. No paid call was made while building this.
* Speed: AutoGen is still faster per agent and at scale. Everything runs in
  one Python process; spreading agents over processes (the board server
  already supports it) is the next step.
* The board is one SQLite file (single writer). Next: shard it by task group,
  then 100,000 to 1 million sleeping identities.

## License

MIT. See [LICENSE](LICENSE). Provider logos in `studio/public/providers/` belong to their owners.
