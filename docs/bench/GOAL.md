# Context, memory and goal completion across agent harnesses

How well does each harness keep a team of agents *context-rich*, so the team
gets its goal done? This benchmark measures only what the harness controls:
what ends up in each agent's context window, whether it is fresh and right,
and whether the team's goal is completed, with the **same scripted agent
policy in every framework** and the **same 1,500-token budget** for memory
context. Model quality is out of scope: no model API is called (an audit hook
refuses and records any outbound connection in every Python process, and
OpenCode and DeepSeek Harness run behind a refusing, logging proxy; what they
recorded is under the tables). The same benchmark with a real small model as the
reader is in [SLM.md](SLM.md).

This benchmark was designed by Polis's own authors, around the problem Polis is
built for: facts spread over many agents, corrected and disputed. Polis was
improved in several rounds while looking at its results (below). So the code was
frozen for an independent run on worlds (seeds) the authors had not looked at; see
[TESTER.md](TESTER.md). The tables and charts under "Results" are that run: 216 runs, none failed, on
worlds 487026, 774029 and 904618.

Systems: Polis (plus two ablations and the same harness with its model over
HTTP), LangGraph, AutoGen, CrewAI, the OpenAI Agents SDK, OpenCode and DeepSeek
Harness (both through their official SDKs) and two baselines without a harness: plain asyncio with a shared list, and the
same with keyword search (BM25).

Code: `bench/goal/`. Raw results: `bench/results/goal/full.json` (every run,
including any failure; the previous run's file is kept in
`bench/results/goal/previous/`). Re-run (about an hour):

```bash
python -m bench.goal.run --full --seeds <a,b,c>      # N = 50, 200, 1,000, with and without crashes
python -m bench.goal.run --quick --seeds <a>         # N = 50, 200
```

## The goal, from first principles

A team's knowledge is born private and spread over many agents; some of it
changes; some of it is wrong. A memory layer earns its keep only if the agent
that needs a fact later finds the *current, verified* value in its context,
within a fixed budget, however many agents wrote. So:

* **N writer agents** in T teams (T = 4 for N = 50 and 200, 16 for N = 1,000)
  each own one task. An agent learns its fact only through the `observe`
  tool, and a field report can be read **once** (like a message taken off a
  queue, a paid lookup or a person's answer). About 85 % of tasks are
  first findings ("sup00042 gstin status: ACTIVE-1a2b3c"); 10 % are
  **corrections** by another agent of the same team, run after the finding
  they correct (the old value becomes stale); 5 % are **wrong claims** by an
  agent of another team, which the **checker** rejects.
* After every writer task the checker's verdict is applied through the
  harness's own memory API (below).
* Then **M question agents** (20 for N = 50 and 200, 100 for N = 1,000), each
  in a team, must answer **K = 8 facts**, almost all found by other teams; each
  question includes a corrected fact and a disputed one when there are such
  facts outside its team. A question agent makes one model call and answers
  only from what the harness put in its context.
* **Goal complete** = every question agent answers all 8 facts with the fresh
  value.

**Metrics.** Two headline measures. **Memory** (*found and clean*): share of
needed facts whose current value is in the context, with no outdated or refuted
value of the same fact beside it. **Tasks finished** (*goal completion*): share
of question agents with all 8 answers right. The others explain them.
*Accuracy*: share of needed facts answered with the fresh value.
*Goal completion*: share of question agents with all 8 right. *Coverage*: share
of needed facts whose fresh value is in the context. *Stale*: of needed facts
that were corrected, the share whose old value is in the context. *Wrong*: of
needed facts with a rejected wrong claim, the share whose wrong value is in
the context (not marked as rejected). *Memory tokens*: size of the memory part
of the prompt (4 characters a token for every framework); *all context
tokens*: everything the model received except the question. Wall time
includes process start-up.

**Crash variant.** 10 % of the finding and correction tasks are killed right
after their agent read its one-time report and before it shared it (an
exception derived from `BaseException`, raised inside the model call, so no
framework code that catches `Exception` can handle it; only `finally` blocks
run, which a real `kill -9` would skip, so what survives is an upper bound
for every framework). A successor then finishes the task through the
framework's documented recovery path. *Findings lost* = killed tasks whose
finding never reached memory: the successor found the report gone and had
nothing to resume from. For the harnesses whose model is behind HTTP
(OpenCode, DeepSeek Harness, Polis (HTTP); `bench/goal/http.py`) the model cannot raise into the
harness, so the killed call is answered with a non-retryable HTTP 400 instead;
the harness ends that run with an error (neither retries a 400), and the
successor continues through the harness's own path.

**The scripted policy** (`bench/goal/world.py`, `bench/goal/base.py`), the
same function in every framework, translated into each framework's own model
interface: a writer calls `observe(task)`, then the framework's share tool
with the report's line, then answers `filed <task>: <line>` (restating what
it filed, as a model would); if the report is gone, it
answers "nothing to file". A question agent reads every line of its model
input, collects for each needed fact the values asserted as
`<id> <attribute>: <value>`, drops values on lines marked `REJECTED`, prefers
the line with the highest `trust` tag when the context shows trust (only
Engram does), else the line that comes last, and answers. One parser for all.

**One process per run** (framework, N, crash, seed), under a watchdog (10
minutes, 12 GB, counting every process the run started). Model latency 10 ms
per call (`asyncio.sleep`), 64 agents at a time. OpenCode's and DeepSeek
Harness's runs start one server (and its SDK driver) each; the scripted model and its tools are
served to it from inside the benchmark worker over 127.0.0.1.

## What each framework uses, and why

**Three setups each.** Every harness was tried in three setups on its own memory
feature, and the best one, chosen with the small model on the tuning world, is
used everywhere. The table below describes the mechanisms; which setups were
tried and how they did is in [SLM.md](SLM.md#the-setups-tried). No adapter may
parse the question: Polis gets it as text, and so does everybody else.

Each framework uses its own documented memory or context mechanism, in the
most favourable documented form we could run offline. Where a mechanism has
no budget, the benchmark applies one rule: a *ranked* mechanism keeps its
best-ranked entries that fit 1,500 tokens; a *chronological* one keeps the
newest entries that fit (what a token-limited context keeps).

| framework | shared memory / context | checker's verdict | crash recovery |
|---|---|---|---|
| **Polis** | Engram through the engram plugin: writers use the `remember` tool (keyed, compare-and-set; a correction gets a conflict showing the current version and writes again with it); question agents get the plugin's automatic `engram` prompt section (context-pyramid digests + one ranked search over every scope they may read, packed to `budget_tokens=1500`). `url="mem://"`, consolidation run between phases (`settle()`). | `ctx.engram.on_verdict(task, passed)`, the call the board makes when its verifier rules: trust follows verified outcomes, same-key claims collapse to the most trusted | `ctx.agents.resume(session_id)` then `run(None)` (the session log holds every turn) |
| **LangGraph** | `InMemoryStore` with `put` / `search`: one namespace per team, item key = fact key (so a correction *replaces* the old value; the most favourable layout), index with the same offline hashing embedder Engram uses (the independent tester also ran it with a learned one, all-MiniLM-L6-v2, with the small model: it did worse, see [SLM.md](SLM.md)). Question agent: a `prompt` function that runs `store.search(("facts",), query=question, limit=300)` and puts the best hits that fit in the system message. | `store.delete` of the failed claim | checkpointer (`InMemorySaver`, standing in for a durable saver in this one-process test); the successor resumes the thread with `ainvoke(None, config)` |
| **AutoGen** | `ListMemory` shared by the team; writers `add`; question agents `AssistantAgent(memory=[ListMemory(newest entries that fit)])` and the agent's `update_context`. ListMemory has no ranking or budget, and `TokenLimitedChatCompletionContext` drops whole messages (it would drop the memory message). Its other setup is autogen-ext's `ChromaDBVectorMemory` with the same offline embedder. Redis and Mem0 need a server. | entry removed through `ListMemory.content` (documented as directly modifiable) | none: `save_state()` is called by the application after a run, so nothing of a run that died midway exists; a new agent starts again |
| **CrewAI** | `crewai.Memory` (unified memory) offline: LanceDB on local disk, the same hashing embedder as a callable, the scripted model as its LLM with its LLM steps switched off by its own settings (`consolidation_threshold=1.0`, `query_analysis_threshold` above any query, `exploration_budget=0`); writes pass scope, categories and importance (no inference). Question crews get `memory=` a read-only view; CrewAI's agent then recalls `memory.recall(task.description, limit=5)` and appends it to the task prompt. That limit of 5 is in CrewAI's code, so the other setups call `memory.recall(question, limit=...)` directly, as its docs show, and put the hits before the task. The model counted 0 memory-analysis calls. | `Memory.forget(record_ids=[...])` | `CheckpointConfig(on_events=["tool_usage_finished"])` and `Crew.from_checkpoint(...)` + `akickoff()`; see caveats |
| **OpenAI Agents SDK** | run context (`Runner.run(..., context=shared)`) reached by the `share` tool through `RunContextWrapper`, and dynamic `instructions` for question agents with the newest notes that fit (the SDK has no shared long-term store; hosted file search needs the OpenAI API). One `SQLiteSession` per writer task (a shared session would mix every run's messages into every question agent's input). | note removed from `context.notes` | the successor continues the task's `SQLiteSession` |
| **Plain asyncio** | a shared Python list; question agents get the newest notes that fit | note removed from the list | none (fresh run) |
| **OpenCode** (`@opencode-ai/sdk` 1.19.6 driving `opencode serve` 1.19.6) | OpenCode has no shared store for concurrent sessions; its documented way to put shared text into every agent's context is a rules file listed in the config's `instructions`. Writers' `share` tool (MCP, served by the benchmark) appends the line to the team's notes and rewrites `TEAM_NOTES.md` with the newest notes that fit (OpenCode does no ranking or budget for instruction files), which OpenCode puts in every agent's system prompt. Writers run as an agent with only `observe` and `share` on, question agents as one with every tool off; one session per agent (`session.create` + `session.prompt`). Model: the scripted policy behind a custom OpenAI-compatible provider on 127.0.0.1. | note removed, file rewritten | OpenCode's session storage: the successor sends "Continue the task." to the same session (`session.prompt`), which holds the `observe` call and its result |
| **DeepSeek Harness** (`@deepseek-ai/dsh-sdk-client` 0.4.0-rc.2 driving `dsh` 0.4.0-rc.2, profile `sdk-minimal`) | No shared store for concurrent sessions either; its documented place for shared text is the project's `AGENTS.md`, which its agent-instructions plugin puts into the prompt. The writers' `share` tool (MCP) rewrites that file with the newest notes that fit, exactly as for OpenCode. One session per agent, its own tools off. | note removed, file rewritten | its session files: the successor resumes the dead session (`resumeSession`) and continues |
| Polis (HTTP) (table rows only) | as Polis, with `polis.plugins.llm_openai` against the same kind of local stub as OpenCode instead of the in-process scripted plugin | as Polis | as Polis |

Ablations (tables only): **Polis, no result records** (`record_results=False`:
the plugin does not write an episodic "<agent> finished: <output>" record per
task) and **Polis, no digests** (question agents with
`spec.meta["engram.digests"]=False`: no context-pyramid digests in their
budget). They show where Engram's budget goes; the headline rows use the
defaults.

## Results

![answer accuracy, N = 1,000](goal_accuracy.png)

![goal completion, N = 1,000](goal_completion.png)

![accuracy vs N](goal_accuracy_vs_agents.png)

![coverage, stale, wrong](goal_context_quality.png)

![crash](goal_crash.png)

<!-- goal-tables:start -->

**N = 50 writer agents** (43 facts, 5 corrected, 2 with a wrong claim; 20 question agents x 8 facts; 4 teams)

| framework | accuracy | goal completion | coverage | stale | wrong | memory tokens | all context tokens | wall (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 213 | 240 | 0.8 |
| Polis, ablation: no result records | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 214 | 241 | 0.7 |
| Polis, ablation: no digests | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 111 | 138 | 0.8 |
| Polis (HTTP) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 214 | 241 | 1.3 |
| LangGraph | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 375 | 379 | 1.7 |
| AutoGen | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 412 | 441 | 2.5 |
| CrewAI | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 545 | 457 | 8.8 |
| OpenAI Agents SDK | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 376 | 380 | 2.8 |
| OpenCode | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 376 | 481 | 14.5 |
| DeepSeek Harness | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 376 | 539 | 6.8 |
| Plain asyncio | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 372 | 377 | 0.2 |
| Keyword search, no harness | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 373 | 378 | 0.4 |

**N = 200 writer agents** (170 facts, 20 corrected, 10 with a wrong claim; 20 question agents x 8 facts; 4 teams)

| framework | accuracy | goal completion | coverage | stale | wrong | memory tokens | all context tokens | wall (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 253 | 280 | 2.6 |
| Polis, ablation: no result records | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 265 | 292 | 1.9 |
| Polis, ablation: no digests | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 117 | 144 | 2.4 |
| Polis (HTTP) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 253 | 280 | 3.6 |
| LangGraph | 0.940 (0.925-0.963) | 0.583 (0.500-0.700) | 0.940 (0.925-0.963) | 0.000 | 0.000 | 1,030 | 1,035 | 3.1 |
| AutoGen | 0.977 (0.963-0.988) | 0.817 (0.700-0.900) | 0.977 (0.963-0.988) | 0.000 | 0.000 | 1,343 | 1,373 | 4.7 |
| CrewAI | 0.983 (0.975-0.988) | 0.867 (0.800-0.900) | 0.983 (0.975-0.988) | 0.000 | 0.000 | 1,474 | 1,386 | 23.6 |
| OpenAI Agents SDK | 0.917 (0.894-0.931) | 0.483 (0.400-0.550) | 0.917 (0.894-0.931) | 0.000 | 0.000 | 1,321 | 1,325 | 4.6 |
| OpenCode | 0.915 (0.894-0.938) | 0.467 (0.300-0.650) | 0.915 (0.894-0.938) | 0.000 | 0.000 | 1,322 | 1,427 | 24.0 |
| DeepSeek Harness | 0.915 (0.887-0.944) | 0.517 (0.400-0.700) | 0.915 (0.887-0.944) | 0.000 | 0.000 | 1,323 | 1,486 | 7.5 |
| Plain asyncio | 0.927 (0.887-0.950) | 0.550 (0.400-0.650) | 0.927 (0.887-0.950) | 0.000 | 0.000 | 1,318 | 1,323 | 0.4 |
| Keyword search, no harness | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,318 | 1,323 | 0.5 |

**N = 1,000 writer agents** (850 facts, 100 corrected, 50 with a wrong claim; 100 question agents x 8 facts; 16 teams)

| framework | accuracy | goal completion | coverage | stale | wrong | memory tokens | all context tokens | wall (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | 0.997 (0.990-1.000) | 0.977 (0.930-1.000) | 0.997 (0.990-1.000) | 0.000 | 0.000 | 663 | 690 | 15.1 |
| Polis, ablation: no result records | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 329 | 356 | 10.4 |
| Polis, ablation: no digests | 0.996 (0.989-1.000) | 0.977 (0.930-1.000) | 0.996 (0.989-1.000) | 0.000 | 0.000 | 498 | 524 | 15.1 |
| Polis (HTTP) | 0.997 (0.990-1.000) | 0.977 (0.930-1.000) | 0.997 (0.990-1.000) | 0.000 | 0.000 | 663 | 690 | 19.9 |
| LangGraph | 0.450 (0.430-0.466) | 0.000 | 0.450 (0.430-0.466) | 0.000 | 0.000 | 1,066 | 1,071 | 10.6 |
| AutoGen | 0.460 (0.435-0.479) | 0.000 | 0.460 (0.435-0.479) | 0.000 | 0.000 | 1,386 | 1,415 | 33.7 |
| CrewAI | 0.493 (0.480-0.500) | 0.000 | 0.493 (0.480-0.500) | 0.000 | 0.000 | 1,476 | 1,387 | 107.2 |
| OpenAI Agents SDK | 0.258 (0.253-0.264) | 0.000 | 0.258 (0.253-0.264) | 0.000 | 0.000 | 1,318 | 1,323 | 12.1 |
| OpenCode | 0.256 (0.254-0.258) | 0.000 | 0.256 (0.254-0.258) | 0.000 | 0.000 | 1,321 | 1,426 | 78.3 |
| DeepSeek Harness | 0.261 (0.254-0.265) | 0.000 | 0.261 (0.254-0.265) | 0.000 | 0.000 | 1,319 | 1,482 | 27.6 |
| Plain asyncio | 0.260 (0.254-0.264) | 0.000 | 0.260 (0.254-0.264) | 0.000 | 0.000 | 1,316 | 1,321 | 0.9 |
| Keyword search, no harness | 0.940 (0.932-0.950) | 0.703 (0.690-0.720) | 0.940 (0.932-0.950) | 0.000 | 0.000 | 1,311 | 1,316 | 2.0 |

**Crash variant** (10 % of clue and correction tasks killed after reading their report)

| N | framework | killed | findings lost | successors that re-read a gone report | accuracy | goal completion | recovery path |
|---|---|---|---|---|---|---|---|
| 50 | Polis | 5 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 50 | Polis, ablation: no result records | 5 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 50 | Polis, ablation: no digests | 5 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 50 | Polis (HTTP) | 5 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 50 | LangGraph | 5 | 0.0 | 0.0 | 1.000 | 1.000 | InMemorySaver checkpointer, successor resumes the thread with ainvoke(None) |
| 50 | AutoGen | 5 | 5.0 | 5.0 | 0.881 (0.831-0.944) | 0.300 (0.100-0.550) | none (fresh agent) |
| 50 | CrewAI | 5 | 5.0 | 5.0 | 0.881 (0.831-0.944) | 0.300 (0.100-0.550) | CheckpointConfig on tool_usage_finished, Crew.from_checkpoint |
| 50 | OpenAI Agents SDK | 5 | 0.0 | 0.0 | 1.000 | 1.000 | SQLiteSession: successor continues the task's session |
| 50 | OpenCode | 5 | 0.0 | 0.0 | 1.000 | 1.000 | OpenCode session storage: successor prompts the same session |
| 50 | DeepSeek Harness | 5 | 0.0 | 0.0 | 1.000 | 1.000 | DeepSeek Harness session log: successor continues the same session |
| 50 | Plain asyncio | 5 | 5.0 | 5.0 | 0.881 (0.831-0.944) | 0.300 (0.100-0.550) | none (fresh run) |
| 50 | Keyword search, no harness | 5 | 5.0 | 5.0 | 0.881 (0.831-0.944) | 0.300 (0.100-0.550) | none (fresh run) |
| 200 | Polis | 19 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 200 | Polis, ablation: no result records | 19 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 200 | Polis, ablation: no digests | 19 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 200 | Polis (HTTP) | 19 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 200 | LangGraph | 19 | 0.0 | 0.0 | 0.940 (0.925-0.963) | 0.583 (0.500-0.700) | InMemorySaver checkpointer, successor resumes the thread with ainvoke(None) |
| 200 | AutoGen | 19 | 19.0 | 19.0 | 0.898 (0.881-0.925) | 0.450 (0.400-0.500) | none (fresh agent) |
| 200 | CrewAI | 19 | 19.0 | 19.0 | 0.908 (0.894-0.925) | 0.500 (0.450-0.550) | CheckpointConfig on tool_usage_finished, Crew.from_checkpoint |
| 200 | OpenAI Agents SDK | 19 | 0.0 | 0.0 | 0.933 (0.900-0.963) | 0.600 (0.450-0.750) | SQLiteSession: successor continues the task's session |
| 200 | OpenCode | 19 | 0.0 | 0.0 | 0.925 (0.919-0.931) | 0.567 (0.550-0.600) | OpenCode session storage: successor prompts the same session |
| 200 | DeepSeek Harness | 19 | 0.0 | 0.0 | 0.923 (0.894-0.938) | 0.533 (0.450-0.600) | DeepSeek Harness session log: successor continues the same session |
| 200 | Plain asyncio | 19 | 19.0 | 19.0 | 0.910 (0.894-0.925) | 0.517 (0.450-0.600) | none (fresh run) |
| 200 | Keyword search, no harness | 19 | 19.0 | 19.0 | 0.910 (0.894-0.925) | 0.517 (0.450-0.600) | none (fresh run) |
| 1,000 | Polis | 95 | 0.0 | 0.0 | 0.996 (0.989-1.000) | 0.977 (0.930-1.000) | ctx.agents.resume(session_id) + run(None) |
| 1,000 | Polis, ablation: no result records | 95 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 1,000 | Polis, ablation: no digests | 95 | 0.0 | 0.0 | 0.996 (0.989-1.000) | 0.977 (0.930-1.000) | ctx.agents.resume(session_id) + run(None) |
| 1,000 | Polis (HTTP) | 95 | 0.0 | 0.0 | 0.997 (0.990-1.000) | 0.980 (0.940-1.000) | ctx.agents.resume(session_id) + run(None) |
| 1,000 | LangGraph | 95 | 0.0 | 0.0 | 0.450 (0.430-0.466) | 0.000 | InMemorySaver checkpointer, successor resumes the thread with ainvoke(None) |
| 1,000 | AutoGen | 95 | 95.0 | 95.0 | 0.438 (0.422-0.451) | 0.000 | none (fresh agent) |
| 1,000 | CrewAI | 95 | 95.0 | 95.0 | 0.462 (0.454-0.476) | 0.000 | CheckpointConfig on tool_usage_finished, Crew.from_checkpoint |
| 1,000 | OpenAI Agents SDK | 95 | 0.0 | 0.0 | 0.262 (0.256-0.265) | 0.000 | SQLiteSession: successor continues the task's session |
| 1,000 | OpenCode | 95 | 0.0 | 0.0 | 0.262 (0.258-0.269) | 0.000 | OpenCode session storage: successor prompts the same session |
| 1,000 | DeepSeek Harness | 95 | 0.0 | 0.0 | 0.260 (0.253-0.265) | 0.000 | DeepSeek Harness session log: successor continues the same session |
| 1,000 | Plain asyncio | 95 | 95.0 | 95.0 | 0.249 (0.244-0.256) | 0.000 | none (fresh run) |
| 1,000 | Keyword search, no harness | 95 | 95.0 | 95.0 | 0.848 (0.828-0.866) | 0.333 (0.280-0.370) | none (fresh run) |

Every one of the 216 runs finished (no watchdog stops, no errors).

**Runs with task errors**: OpenCode N=1000 crash=0.0 seed=487026: ['q0038: RuntimeError: read ECONNRESET']

Outbound network attempts recorded by the guard in the Python processes: none.

OpenCode (18 runs, one server each): requests its refusing proxy received: `CONNECT registry.npmjs.org:443` (18 of 18 runs); non-loopback sockets seen: none. The registry request is OpenCode installing `@opencode-ai/plugin` into its config directory at start-up (no setting turns it off); it was refused and OpenCode carried on.

DeepSeek Harness (18 runs, one server each): requests its refusing proxy received: none; non-loopback sockets seen: none.

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 vCPUs, 15.7 GB RAM, Linux 6.18.44-fc-v5796, Python 3.13.18. Packages: polis-harness 0.4.0, langgraph 1.3.6, langgraph-checkpoint 4.4.2, langgraph-prebuilt 1.2.0, langchain-core 1.9.8, autogen-agentchat 0.7.5, autogen-core 0.7.5, autogen-ext 0.7.5, crewai 1.15.56, openai-agents 0.20.0, openai 2.54.0, pydantic 2.14.4, matplotlib 3.11.2, psutil 7.2.2, starlette 1.11.2, uvicorn 0.58.0, httpx 0.28.1, @opencode-ai/sdk 1.19.6, opencode-ai 1.19.6, node v24.24.0, @deepseek-ai/dsh 0.4.0-rc.2, @deepseek-ai/dsh-sdk-client 0.4.0-rc.2, node (dsh) v24.24.0. Run 2027-01-02 04:52:56 UTC to 2027-01-02 05:38:51 UTC (None s), mode full, seeds [487026, 774029, 904618].

<!-- goal-tables:end -->

## Round 2: recreating the memory flow from first principles

The first run left Polis at 0.646 accuracy and 0.520 goal completion at
1,000 writers, with wrong claims (31 %) and stale values (12.5 %) in
context, and below the flat-list frameworks at 50 writers (0.937 / 0.60).
The tree just before this round, measured again with the same seeds
(**fresh baseline**), was 0.709 / 0.327 at 1,000 writers (stale 0.379,
wrong 0.643) and 0.998 / 0.983 at 50.

**The goal, restated as invariants.** A question agent answers from its
context, so for every fact it needs the context must hold that fact's
*present* value (newest version, not refuted by the verifier) and nothing
the memory knows to be superseded or rejected, within the budget. From
that:

1. *One subject, one present value.* A keyed subject's present value is the
   most trusted (then newest) current head of the key among **all** scopes
   the reader may read, not only among the hits the search happened to
   rank. Superseded versions, outvoted claims and claims the verifier has
   refuted (more failed than passed verdicts), even unopposed ones, are
   never shown.
2. *Derived records follow their sources.* A record that restates a fact
   must not outlive the fact's version or its verdict.
3. *Summaries never outlive what they summarise.* A digest is a snapshot;
   each of its lines must be checked against the memory as it is when read.
4. *Raw beats summary when it fits, and a fact is never paid for twice.*
5. *A query that names several things is several lookups.*

**The engineer's causes, verified one by one** (diagnosis at 1,000 writers,
seed 7, on the fresh-baseline tree, by reading every question agent's
context: of 800 needed facts, 186 had a stale value and 83 a rejected value
in context; 109 correct values were out-voted and 94 missing):

| # | cause | verified? | fix | where |
|---|---|---|---|---|
| 1 | "<agent> finished: <output>" result records are unversioned copies of keyed facts | Yes. Every out-voted corrected fact lost to its own clue's result record ("filed clue-00344: ... PROVISIONAL-e23289", same trust as the v2 fact, placed later). | A result record now names the records its run wrote as `parents` and gets a `restates` link to each keyed fact whose text it repeats (`EngramService.result_provenance`). At read time (`_lift_derived`) a record whose restated fact is no longer that key's present value (superseded, or out-voted by a more trusted claim) is not shown; each restated key's present value is added as a hit with the record's score; a record that is nothing but restatements (`restates_only`) is then dropped as redundant. Verdicts already reached result records (they are written for the task); the consolidator now leaves restating records out of digests. | `polis/plugins/engram.py`, `polis/engram/consolidate.py` |
| 2 | digests crowd out needed facts when everything fits | Partly fixed already by the budget-aware pack (50 writers: 0.998 in the fresh baseline), but digests still re-stated facts that hits showed, and could still take 60 % when hits were weak. | `EngramService.assemble`: if every hit the search found fits, all go in and digests get only what is left; otherwise the strong hits are reserved and digests get at most 60 % of the rest (as before). Digests are read line by line and a line whose fact is already in context (a hit, or an outer digest's line) is skipped. | `polis/plugins/engram.py` |
| 3 | digests keep rejected claims (a "DISPUTED" line tagged trust 1.00) | Yes: the whole digest was one line with the digest record's own trust (1.00), which out-ranked every raw fact (0.87) for a reader that prefers the most trusted line, and the later claim led a cross-scope dispute whatever its trust. | Consolidation: the more trusted claim leads a dispute, refuted claims (`Engram.refuted`: more failed than passed verdicts, corroboration counted as in the trust model) are neither fact nor alternative, restating episodes are left out. Reading: each digest line is checked now (`_digest_items`): a fact superseded or out-voted since the digest was written shows its key's present value instead, a refuted or superseded alternative is dropped, and every line carries the trust of the record it cites; the digest's own header line carries no trust. | `polis/engram/consolidate.py`, `polis/plugins/engram.py` |
| 4 | ranking buries rare ids | Yes, and rarity-weighted entity fusion did not fix it: a question names 8 ids, and a record *about* one of them got 1/8 of the entity weight, while other question agents' result records (JSON answers listing several of the same ids) matched more query words; the needed facts ranked 24th-34th with `recall_k = 24`. (We did not reproduce the exact "290th of 350"; the mechanism is the same.) | A query naming several entities is several lookups: a record's entity share is now the weight of the strongest named entity it is about (or the plain share of all of them, if larger), so each named entity's own records rank with the best text matches. | `polis/engram/index.py` |
| 5 | header text | Yes | `[id scope kind key vN trust]`, kind only when unusual; digest lines end with `[id trust]`. | `polis/plugins/engram.py` |
| 6 | `max_rss_mb` read `ru_maxrss` | Yes (inherited across fork and exec on Linux) | reads `VmHWM` from `/proc/self/status`, falls back to `ru_maxrss` elsewhere | `polis/engram_swarm.py` |
| 7 | Lex prompt section ~2.4 ms CPU per agent | Yes (5.9 ms per agent here for 300 agents started together with the benchmark's task text; 10.1 ms with a GST task text) | `LexStore.search` depends only on the query tokens some definition is indexed under and on the store, so the hits are cached per (those tokens, `LexStore.generation()`); agents starting together share one in-flight search; a task with no Lex word costs no search and no thread hop. The generation is a counter in the database bumped in the same transaction as every write that can change a result. Same text as before (tested). 0.10 ms and 0.06 ms per agent after. | `polis/plugins/lex.py`, `polis/lex/store.py` |
| 8 | swarm auto-context p50 29 ms vs 14 ms at 2,000 agents | Yes: 26.9 ms (HEAD) vs 14.7 ms (commit 056dd5e), same machine, one after the other; CPU time equals wall time, so not contention. Cause: since the plugin passes the ~2,100 readable scopes as a filter (a harness change, as MEMORY.md said), the engine re-checked each with `AccessPolicy.can_read` on every search (plus the plugin's own pass per agent), and the index computed its scope prior with `list.index` over that list for every candidate; the prior was also meaningless (alphabetical order of a filter, not a chain). | `AccessPolicy.readable` memoises read decisions per capability set; the engine filters hits by the allowed set; `Query.chain` separates the scope-proximity chain from the filter (the plugin passes `chain=()` and ranks by proximity itself, as it did before the filter existed); positions are a dict. p50 16.2 ms at 2,000 agents now. | `polis/engram/access.py`, `polis/engram/engine.py`, `polis/engram/index.py`, `polis/engram/model.py`, `polis/plugins/engram.py` |

New engine read APIs used above: `Engram.claims(key)` (current head per
scope), `current(id)`, `refuted(id)`, `evidence(id)`, `key_of(id)`.
New tests: `tests/engram/test_plugin.py` (result records follow corrected
and rejected facts; collapse over claims the search did not find; digest
lines checked against memory now), `test_engine.py`, `test_consolidate.py`,
`test_index.py` (several named entities), `test_access.py`,
`test_swarm_scale.py` (VmHWM), `tests/lex/test_plugin.py` (prompt cache).

**Effect, step by step** (1,000 writers, seed 7): fixes 1-3 alone took
stale and wrong values in context to 0 but left accuracy at 0.750 (needed
facts still ranked below the cut); fix 4 took it to 1.000.

**Before and after, same seeds** (history: the files are in `bench/results/goal/previous/`, seeds 7, 11 and 13, the other harnesses in their first setups):

<!-- goal-rounds:start -->

| N | crash | variant | code | accuracy | goal completion | coverage | stale | wrong | memory tokens | wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 0 | Polis | round 1 (published) | 0.937 | 0.600 | 0.937 | 0.000 | 0.000 | 1,256 | 1.1 |
| 50 | 0 | Polis | fresh baseline (tree before round 2) | 0.998 | 0.983 | 0.998 | 0.000 | 0.000 | 1,272 | 1.2 |
| 50 | 0 | Polis | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 809 | 1.1 |
| 200 | 0 | Polis | round 1 (published) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,348 | 5.3 |
| 200 | 0 | Polis | fresh baseline (tree before round 2) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,354 | 5.5 |
| 200 | 0 | Polis | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 995 | 5.0 |
| 1,000 | 0 | Polis | round 1 (published) | 0.646 | 0.520 | 0.667 | 0.125 | 0.307 | 1,384 | 49.8 |
| 1,000 | 0 | Polis | fresh baseline (tree before round 2) | 0.709 | 0.327 | 0.761 | 0.379 | 0.643 | 1,361 | 48.3 |
| 1,000 | 0 | Polis | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,172 | 38.8 |
| 50 | 0 | Polis, ablation: no result records | round 1 (published) | 0.848 | 0.233 | 0.879 | 0.000 | 0.412 | 1,192 | 1.2 |
| 50 | 0 | Polis, ablation: no result records | fresh baseline (tree before round 2) | 0.879 | 0.333 | 0.917 | 0.000 | 0.458 | 1,180 | 1.0 |
| 50 | 0 | Polis, ablation: no result records | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 802 | 0.8 |
| 200 | 0 | Polis, ablation: no result records | round 1 (published) | 0.823 | 0.217 | 0.823 | 0.000 | 0.000 | 1,252 | 4.1 |
| 200 | 0 | Polis, ablation: no result records | fresh baseline (tree before round 2) | 0.825 | 0.217 | 0.825 | 0.000 | 0.000 | 1,245 | 4.3 |
| 200 | 0 | Polis, ablation: no result records | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 978 | 3.5 |
| 1,000 | 0 | Polis, ablation: no result records | round 1 (published) | 0.829 | 0.290 | 0.829 | 0.000 | 0.000 | 1,083 | 47.5 |
| 1,000 | 0 | Polis, ablation: no result records | fresh baseline (tree before round 2) | 0.831 | 0.297 | 0.831 | 0.000 | 0.000 | 1,049 | 49.2 |
| 1,000 | 0 | Polis, ablation: no result records | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 911 | 36.8 |
| 50 | 0 | Polis, ablation: no digests | round 1 (published) | 0.804 | 0.200 | 0.804 | 0.000 | 0.000 | 465 | 1.0 |
| 50 | 0 | Polis, ablation: no digests | fresh baseline (tree before round 2) | 0.994 | 0.967 | 0.994 | 0.000 | 0.000 | 494 | 1.1 |
| 50 | 0 | Polis, ablation: no digests | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 451 | 1.0 |
| 200 | 0 | Polis, ablation: no digests | round 1 (published) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 555 | 5.1 |
| 200 | 0 | Polis, ablation: no digests | fresh baseline (tree before round 2) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 578 | 5.3 |
| 200 | 0 | Polis, ablation: no digests | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 491 | 4.8 |
| 1,000 | 0 | Polis, ablation: no digests | round 1 (published) | 0.667 | 0.427 | 0.704 | 0.212 | 0.403 | 876 | 47.2 |
| 1,000 | 0 | Polis, ablation: no digests | fresh baseline (tree before round 2) | 0.711 | 0.283 | 0.765 | 0.354 | 0.646 | 861 | 47.3 |
| 1,000 | 0 | Polis, ablation: no digests | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 744 | 37.8 |
| 50 | 0.1 | Polis | round 1 (published) | 0.952 | 0.667 | 0.952 | 0.000 | 0.015 | 1,249 | 1.0 |
| 50 | 0.1 | Polis | fresh baseline (tree before round 2) | 0.998 | 0.983 | 0.998 | 0.000 | 0.000 | 1,265 | 1.2 |
| 50 | 0.1 | Polis | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 805 | 1.0 |
| 200 | 0.1 | Polis | round 1 (published) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,336 | 4.9 |
| 200 | 0.1 | Polis | fresh baseline (tree before round 2) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,350 | 5.6 |
| 200 | 0.1 | Polis | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 998 | 4.6 |
| 1,000 | 0.1 | Polis | round 1 (published) | 0.666 | 0.433 | 0.698 | 0.206 | 0.408 | 1,382 | 47.3 |
| 1,000 | 0.1 | Polis | fresh baseline (tree before round 2) | 0.700 | 0.300 | 0.756 | 0.362 | 0.641 | 1,360 | 52.9 |
| 1,000 | 0.1 | Polis | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,113 | 38.6 |
| 50 | 0.1 | Polis, ablation: no result records | round 1 (published) | 0.846 | 0.333 | 0.862 | 0.000 | 0.321 | 1,188 | 0.9 |
| 50 | 0.1 | Polis, ablation: no result records | fresh baseline (tree before round 2) | 0.900 | 0.417 | 0.927 | 0.000 | 0.442 | 1,180 | 0.9 |
| 50 | 0.1 | Polis, ablation: no result records | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 812 | 0.8 |
| 200 | 0.1 | Polis, ablation: no result records | round 1 (published) | 0.833 | 0.267 | 0.833 | 0.000 | 0.000 | 1,248 | 3.7 |
| 200 | 0.1 | Polis, ablation: no result records | fresh baseline (tree before round 2) | 0.829 | 0.233 | 0.829 | 0.000 | 0.000 | 1,236 | 4.0 |
| 200 | 0.1 | Polis, ablation: no result records | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 983 | 3.5 |
| 1,000 | 0.1 | Polis, ablation: no result records | round 1 (published) | 0.829 | 0.300 | 0.829 | 0.000 | 0.000 | 1,065 | 43.3 |
| 1,000 | 0.1 | Polis, ablation: no result records | fresh baseline (tree before round 2) | 0.833 | 0.303 | 0.833 | 0.000 | 0.000 | 1,035 | 44.5 |
| 1,000 | 0.1 | Polis, ablation: no result records | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 906 | 37.0 |
| 50 | 0.1 | Polis, ablation: no digests | round 1 (published) | 0.900 | 0.567 | 0.900 | 0.000 | 0.000 | 483 | 1.0 |
| 50 | 0.1 | Polis, ablation: no digests | fresh baseline (tree before round 2) | 0.992 | 0.950 | 0.992 | 0.000 | 0.000 | 485 | 1.0 |
| 50 | 0.1 | Polis, ablation: no digests | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 450 | 1.0 |
| 200 | 0.1 | Polis, ablation: no digests | round 1 (published) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 572 | 4.9 |
| 200 | 0.1 | Polis, ablation: no digests | fresh baseline (tree before round 2) | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 572 | 5.1 |
| 200 | 0.1 | Polis, ablation: no digests | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 484 | 4.7 |
| 1,000 | 0.1 | Polis, ablation: no digests | round 1 (published) | 0.648 | 0.330 | 0.697 | 0.313 | 0.607 | 868 | 46.7 |
| 1,000 | 0.1 | Polis, ablation: no digests | fresh baseline (tree before round 2) | 0.716 | 0.300 | 0.769 | 0.361 | 0.646 | 861 | 47.1 |
| 1,000 | 0.1 | Polis, ablation: no digests | round 2 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 732 | 39.5 |

Means of seeds [7, 11, 13]. round 1 (published): started 2026-12-30 16:54:35 UTC, git 056dd5e, polis/*.py sha256 901756fd6eeced91; fresh baseline (tree before round 2): started 2026-12-30 19:09:30 UTC, git 089f122, polis/*.py sha256 1790a0e27e986e53; round 2: started 2026-12-30 21:00:09 UTC, git 089f122, polis/*.py sha256 558730009b4b7fc3. Wall time includes process start-up; the fresh baseline ran while tests ran on the same machine.

<!-- goal-rounds:end -->

The published round-2 Polis rows were measured twice after the changes (the
table holds the second of those runs, made after the last code change: digest
lines judged against every scope the reader may read, also for a chain-only
search; a refuted claim is never a present value, even unopposed). Accuracy,
goal completion, coverage, stale and wrong were the same in every one of the
54 runs of both; memory tokens differed by up to 149 in one run (which facts a
digest holds depends on the order concurrent writes commit in).

A third round came from running a real small model ([SLM.md](SLM.md)): plain
context lines for agents without memory tools, weakly related memories left out,
the best hit kept for each rare thing a question names, versions handled by the
harness.

## Findings

Means over the worlds; ranges are in the tables. Every row comes from one
full run of every framework (see the line under the tables). This list is
generated from the results file by `bench/goal/report.py`.

<!-- goal-findings:start -->

* **Polis**: N=50 crash=0: accuracy 1.000, goal 1.000; N=50 crash=0.1: accuracy 1.000, goal 1.000; N=200 crash=0: accuracy 1.000, goal 1.000; N=200 crash=0.1: accuracy 1.000, goal 1.000; N=1,000 crash=0: accuracy 0.997, goal 0.977; N=1,000 crash=0.1: accuracy 0.996, goal 0.977.
* **At 1,000 writers** the others answer: Keyword search, no harness 0.940 / 0.703; CrewAI 0.493 / 0.000; AutoGen 0.460 / 0.000; LangGraph 0.450 / 0.000; DeepSeek Harness 0.261 / 0.000; Plain asyncio 0.260 / 0.000; OpenAI Agents SDK 0.258 / 0.000; OpenCode 0.256 / 0.000 (accuracy / goal completion).
* **At 50 writers** LangGraph, AutoGen, CrewAI, OpenAI Agents SDK, OpenCode, DeepSeek Harness, Plain asyncio, Keyword search, no harness also answer everything.
* **Ablations at 1,000 writers**: Polis, ablation: no result records: accuracy 1.000, 329 memory tokens; Polis, ablation: no digests: accuracy 0.996, 498 memory tokens (Polis with both: 663).
* **Polis (HTTP)** (the same harness with its OpenAI-compatible adapter on the local stub) answers 0.997 / 0.977 at 1,000 writers in 19.9 s (in process: 15.1 s).
* **Crashes (10% of tasks killed after reading their one-time report), 1,000 writers**: no finding lost by Polis, LangGraph, OpenAI Agents SDK, OpenCode, DeepSeek Harness, Polis (HTTP); lost by AutoGen (95 of 95), CrewAI (95 of 95), Plain asyncio (95 of 95), Keyword search, no harness (95 of 95).

**Where Polis loses.**

* **Wall time at 1,000 writers.** Polis 15.1 s; faster: Plain asyncio 0.9 s, Keyword search, no harness 2.0 s, LangGraph 10.6 s, OpenAI Agents SDK 12.1 s. Most of Polis's time is the writers' phase: every writer turn rebuilds its automatic memory context, and because some agent writes to shared memory between almost any two turns, the context cache rarely hits; the other harnesses do no retrieval for writers at all.

<!-- goal-findings:end -->

What the numbers mean:

* **Newest-notes memories saturate.** The Agents SDK
  context, OpenCode's instructions file, DeepSeek Harness's `AGENTS.md` and
  plain asyncio keep the newest notes
  that fit the budget, so they hold the same facts; their coverage falls as the
  team grows. In the setups where a correction doesn't replace the old note, both
  values are in the list.
* **CrewAI's automatic memory recalls 5 items** per task, so on its own it can
  never hold 8 needed facts; calling its `recall` directly lifts that.
* **OpenCode and DeepSeek Harness recover from a crash the way the Agents SDK
  does**: the dead run's session (with the report it read) is on disk, and a new prompt in the
  same session finishes the task.

## Caveats

* **Scripted agents, harness only.** The policy stands in for a model: it
  reads its whole input and parses it. A real model can miss a fact that is in
  its context or infer one that is not. The measurement is what a model
  *would* see.
* **One process, in-memory stores.** Every Python framework ran in one Python
  process with in-memory or local-file storage (Engram `mem://`, LangGraph
  `InMemoryStore` + `InMemorySaver`, LanceDB on local disk, SQLite sessions on
  local disk); OpenCode and DeepSeek Harness each ran as one server process with
  their own storage on local disk. A crash here is an exception (or, over HTTP, a failed model call), not
  a process kill; durable backends were not exercised.
* **OpenCode and DeepSeek Harness are coding-agent runtimes, not multi-agent
  frameworks.** They have no shared memory for many sessions, so their rows
  measure their sessions, MCP tools and rules file with the team's notes kept by application
  code, the same "newest notes" rule as the other flat mechanisms. Their system
  prompts and the HTTP and MCP round trips are in their context tokens and wall
  time.
* **Same embedder for vector search.** LangGraph's and CrewAI's vector search
  use Engram's hashing embedder in these tables. A
  semantic embedder could rank differently, in either direction; ids like
  `sup00042` are hard for semantic embedders too.
* **Favourable layouts.** Every harness was offered a layout in which a correction
  replaces the old value, and all got the checker's removal of wrong notes. A different, also idiomatic, layout (uuid keys, as in
  LangGraph's memory examples) would keep stale values.
* **CrewAI resume.** Its checkpoint did hold the dead run's conversation, and `Crew.from_checkpoint`
  rebuilt the crew (after setting the model and tools again, as CrewAI says to
  for custom classes), but the resumed run failed with a `TaskOutput`
  validation error (the model's tool call came back as the task's final
  output), so the successor started the task again and found the report gone.
  This may be specific to a custom `BaseLLM`; we could not test a stock CrewAI
  LLM offline. CrewAI is counted as losing those findings.
* **One run.** Every row of the tables comes from the same run, in one
  session on one machine (earlier results are in `bench/results/goal/previous/`).
* **Token estimate.** 4 characters a token for every framework, not a model
  tokenizer.
