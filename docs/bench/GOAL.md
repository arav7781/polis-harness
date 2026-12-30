# Context, memory and goal completion across agent harnesses

How well does each harness keep a team of agents *context-rich*, so the team
gets its goal done? This benchmark measures only what the harness controls:
what ends up in each agent's context window, whether it is fresh and right,
and whether the team's goal is completed, with the **same scripted agent
policy in every framework** and the **same 1,500-token budget** for memory
context. Model quality is out of scope: no model API is called (an audit hook
refuses and records any outbound connection; none happened).

Code: `bench/goal/`. Raw results: `bench/results/goal/full.json` (every run,
including any failure). Re-run (about 40 minutes):

```bash
/home/claude/benchenv/bin/python -m bench.goal.run --full      # N = 50, 200, 1,000; seeds 7, 11, 13
/home/claude/benchenv/bin/python -m bench.goal.run --quick     # N = 50, 200; seed 7; about 2 minutes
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

**Metrics.** *Accuracy*: share of needed facts answered with the fresh value.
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
nothing to resume from.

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
minutes, 12 GB). Model latency 10 ms per call (`asyncio.sleep`), 64 agents at
a time.

## What each framework uses, and why

Each framework uses its own documented memory or context mechanism, in the
most favourable documented form we could run offline. Where a mechanism has
no budget, the benchmark applies one rule: a *ranked* mechanism keeps its
best-ranked entries that fit 1,500 tokens; a *chronological* one keeps the
newest entries that fit (what a token-limited context keeps).

| framework | shared memory / context | checker's verdict | crash recovery |
|---|---|---|---|
| **Polis** | Engram through the engram plugin: writers use the `remember` tool (keyed, compare-and-set; a correction gets a conflict showing the current version and writes again with it); question agents get the plugin's automatic `engram` prompt section (context-pyramid digests + one ranked search over every scope they may read, packed to `budget_tokens=1500`). `url="mem://"`, consolidation run between phases (`settle()`). | `ctx.engram.on_verdict(task, passed)`, the call the board makes when its verifier rules: trust follows verified outcomes, same-key claims collapse to the most trusted | `ctx.agents.resume(session_id)` then `run(None)` (the session log holds every turn) |
| **LangGraph** | `InMemoryStore` with `put` / `search`: one namespace per team, item key = fact key (so a correction *replaces* the old value; the most favourable layout), index with the same offline hashing embedder Engram uses (semantic search needs an embedding model; none runs offline here). Question agent: a `prompt` function that runs `store.search(("facts",), query=question, limit=300)` and puts the best hits that fit in the system message. | `store.delete` of the failed claim | checkpointer (`InMemorySaver`, standing in for a durable saver in this one-process test); the successor resumes the thread with `ainvoke(None, config)` |
| **AutoGen** | `ListMemory` shared by the team; writers `add`; question agents `AssistantAgent(memory=[ListMemory(newest entries that fit)])` and the agent's `update_context`. ListMemory has no ranking or budget, and `TokenLimitedChatCompletionContext` drops whole messages (it would drop the memory message). ChromaDB, Redis and Mem0 memories need an embedding model or a server (not installed). | entry removed through `ListMemory.content` (documented as directly modifiable) | none: `save_state()` is called by the application after a run, so nothing of a run that died midway exists; a new agent starts again |
| **CrewAI** | `crewai.Memory` (unified memory) offline: LanceDB on local disk, the same hashing embedder as a callable, the scripted model as its LLM with its LLM steps switched off by its own settings (`consolidation_threshold=1.0`, `query_analysis_threshold` above any query, `exploration_budget=0`); writes pass scope, categories and importance (no inference). Question crews get `memory=` a read-only view; CrewAI's agent then recalls `memory.recall(task.description, limit=5)` and appends it to the task prompt. The limit of 5 is in CrewAI's code, so at most 5 of 8 needed facts can be in context. The model counted 0 memory-analysis calls. | `Memory.forget(record_ids=[...])` | `CheckpointConfig(on_events=["tool_usage_finished"])` and `Crew.from_checkpoint(...)` + `akickoff()`; see caveats |
| **OpenAI Agents SDK** | run context (`Runner.run(..., context=shared)`) reached by the `share` tool through `RunContextWrapper`, and dynamic `instructions` for question agents with the newest notes that fit (the SDK has no shared long-term store; hosted file search needs the OpenAI API). One `SQLiteSession` per writer task (a shared session would mix every run's messages into every question agent's input). | note removed from `context.notes` | the successor continues the task's `SQLiteSession` |
| **Plain asyncio** | a shared Python list; question agents get the newest notes that fit | note removed from the list | none (fresh run) |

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
| Polis | 0.937 (0.887-0.981) | 0.600 (0.350-0.850) | 0.937 (0.887-0.981) | 0.000 | 0.000 | 1,256 | 1,550 | 1.1 |
| Polis, ablation: no result records | 0.848 (0.781-0.900) | 0.233 (0.000-0.350) | 0.879 (0.856-0.906) | 0.000 | 0.412 (0.235-0.545) | 1,192 | 1,488 | 1.2 |
| Polis, ablation: no digests | 0.804 (0.750-0.838) | 0.200 (0.150-0.250) | 0.804 (0.750-0.838) | 0.000 | 0.000 | 465 | 761 | 1.0 |
| LangGraph | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 376 | 381 | 1.8 |
| AutoGen | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 467 | 497 | 0.7 |
| CrewAI | 0.277 (0.244-0.331) | 0.000 | 0.302 (0.281-0.344) | 0.282 (0.156-0.375) | 0.000 | 186 | 252 | 8.2 |
| OpenAI Agents SDK | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 419 | 424 | 3.2 |
| Plain asyncio | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 416 | 421 | 0.2 |

**N = 200 writer agents** (170 facts, 20 corrected, 10 with a wrong claim; 20 question agents x 8 facts; 4 teams)

| framework | accuracy | goal completion | coverage | stale | wrong | memory tokens | all context tokens | wall (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1,348 | 1,641 | 5.3 |
| Polis, ablation: no result records | 0.823 (0.744-0.863) | 0.217 (0.100-0.350) | 0.823 (0.744-0.863) | 0.000 | 0.000 | 1,252 | 1,549 | 4.1 |
| Polis, ablation: no digests | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 555 | 851 | 5.1 |
| LangGraph | 0.985 (0.981-0.988) | 0.900 | 0.985 (0.981-0.988) | 0.000 | 0.000 | 1,320 | 1,324 | 2.9 |
| AutoGen | 0.854 (0.781-0.912) | 0.267 (0.050-0.500) | 0.854 (0.781-0.912) | 0.754 (0.725-0.778) | 0.000 | 1,488 | 1,518 | 1.1 |
| CrewAI | 0.158 (0.119-0.200) | 0.000 | 0.165 (0.125-0.206) | 0.131 (0.069-0.250) | 0.000 | 186 | 253 | 20.6 |
| OpenAI Agents SDK | 0.844 (0.794-0.875) | 0.283 (0.200-0.400) | 0.844 (0.794-0.875) | 0.795 (0.759-0.850) | 0.000 | 1,321 | 1,325 | 4.8 |
| Plain asyncio | 0.850 (0.806-0.881) | 0.267 (0.200-0.400) | 0.850 (0.806-0.881) | 0.765 (0.725-0.793) | 0.000 | 1,316 | 1,321 | 0.4 |

**N = 1,000 writer agents** (850 facts, 100 corrected, 50 with a wrong claim; 100 question agents x 8 facts; 16 teams)

| framework | accuracy | goal completion | coverage | stale | wrong | memory tokens | all context tokens | wall (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | 0.646 (0.642-0.654) | 0.520 (0.460-0.550) | 0.667 (0.656-0.685) | 0.125 (0.073-0.200) | 0.307 (0.180-0.512) | 1,384 | 1,678 | 49.8 |
| Polis, ablation: no result records | 0.829 (0.800-0.861) | 0.290 (0.240-0.360) | 0.829 (0.800-0.861) | 0.000 | 0.000 | 1,083 | 1,380 | 47.5 |
| Polis, ablation: no digests | 0.667 (0.662-0.671) | 0.427 (0.390-0.450) | 0.704 (0.694-0.715) | 0.212 (0.169-0.279) | 0.403 (0.331-0.519) | 876 | 1,172 | 47.2 |
| LangGraph | 0.490 (0.469-0.514) | 0.003 (0.000-0.010) | 0.490 (0.469-0.514) | 0.000 | 0.000 | 1,326 | 1,330 | 10.5 |
| AutoGen | 0.274 (0.265-0.281) | 0.000 | 0.274 (0.265-0.281) | 0.074 (0.034-0.135) | 0.000 | 1,487 | 1,516 | 3.6 |
| CrewAI | 0.063 (0.056-0.069) | 0.000 | 0.065 (0.058-0.070) | 0.052 (0.045-0.061) | 0.000 | 187 | 253 | 93.6 |
| OpenAI Agents SDK | 0.271 (0.263-0.278) | 0.000 | 0.271 (0.263-0.278) | 0.071 (0.022-0.135) | 0.000 | 1,320 | 1,325 | 13.0 |
| Plain asyncio | 0.273 (0.265-0.278) | 0.000 | 0.273 (0.265-0.278) | 0.071 (0.022-0.135) | 0.000 | 1,316 | 1,321 | 1.0 |

**Crash variant** (10 % of clue and correction tasks killed after reading their report)

| N | framework | killed | findings lost | successors that re-read a gone report | accuracy | goal completion | recovery path |
|---|---|---|---|---|---|---|---|
| 50 | Polis | 5 | 0.0 | 0.0 | 0.952 (0.925-0.994) | 0.667 (0.500-0.950) | ctx.agents.resume(session_id) + run(None) |
| 50 | Polis, ablation: no result records | 5 | 0.0 | 0.0 | 0.846 (0.812-0.869) | 0.333 (0.200-0.500) | ctx.agents.resume(session_id) + run(None) |
| 50 | Polis, ablation: no digests | 5 | 0.0 | 0.0 | 0.900 (0.850-1.000) | 0.567 (0.350-1.000) | ctx.agents.resume(session_id) + run(None) |
| 50 | LangGraph | 5 | 0.0 | 0.0 | 1.000 | 1.000 | InMemorySaver checkpointer, successor resumes the thread with ainvoke(None) |
| 50 | AutoGen | 5 | 5.0 | 5.0 | 0.892 (0.881-0.906) | 0.283 (0.150-0.450) | none (fresh agent) |
| 50 | CrewAI | 5 | 5.0 | 5.0 | 0.260 (0.212-0.312) | 0.000 | CheckpointConfig on tool_usage_finished, Crew.from_checkpoint |
| 50 | OpenAI Agents SDK | 5 | 0.0 | 0.0 | 1.000 | 1.000 | SQLiteSession: successor continues the task's session |
| 50 | Plain asyncio | 5 | 5.0 | 5.0 | 0.892 (0.881-0.906) | 0.283 (0.150-0.450) | none (fresh run) |
| 200 | Polis | 19 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 200 | Polis, ablation: no result records | 19 | 0.0 | 0.0 | 0.833 (0.775-0.869) | 0.267 (0.200-0.350) | ctx.agents.resume(session_id) + run(None) |
| 200 | Polis, ablation: no digests | 19 | 0.0 | 0.0 | 1.000 | 1.000 | ctx.agents.resume(session_id) + run(None) |
| 200 | LangGraph | 19 | 0.0 | 0.0 | 0.985 (0.981-0.988) | 0.900 | InMemorySaver checkpointer, successor resumes the thread with ainvoke(None) |
| 200 | AutoGen | 19 | 19.0 | 19.0 | 0.840 (0.806-0.887) | 0.183 (0.100-0.300) | none (fresh agent) |
| 200 | CrewAI | 19 | 19.0 | 19.0 | 0.152 (0.119-0.194) | 0.000 | CheckpointConfig on tool_usage_finished, Crew.from_checkpoint |
| 200 | OpenAI Agents SDK | 19 | 0.0 | 0.0 | 0.819 (0.769-0.856) | 0.217 (0.050-0.400) | SQLiteSession: successor continues the task's session |
| 200 | Plain asyncio | 19 | 19.0 | 19.0 | 0.842 (0.800-0.887) | 0.217 (0.100-0.300) | none (fresh run) |
| 1,000 | Polis | 95 | 0.0 | 0.0 | 0.666 (0.656-0.676) | 0.433 (0.420-0.450) | ctx.agents.resume(session_id) + run(None) |
| 1,000 | Polis, ablation: no result records | 95 | 0.0 | 0.0 | 0.829 (0.797-0.865) | 0.300 (0.240-0.390) | ctx.agents.resume(session_id) + run(None) |
| 1,000 | Polis, ablation: no digests | 95 | 0.0 | 0.0 | 0.648 (0.634-0.666) | 0.330 (0.270-0.370) | ctx.agents.resume(session_id) + run(None) |
| 1,000 | LangGraph | 95 | 0.0 | 0.0 | 0.490 (0.469-0.514) | 0.003 (0.000-0.010) | InMemorySaver checkpointer, successor resumes the thread with ainvoke(None) |
| 1,000 | AutoGen | 95 | 95.0 | 95.0 | 0.273 (0.265-0.280) | 0.000 | none (fresh agent) |
| 1,000 | CrewAI | 95 | 95.0 | 95.0 | 0.063 (0.056-0.066) | 0.000 | CheckpointConfig on tool_usage_finished, Crew.from_checkpoint |
| 1,000 | OpenAI Agents SDK | 95 | 0.0 | 0.0 | 0.272 (0.259-0.280) | 0.000 | SQLiteSession: successor continues the task's session |
| 1,000 | Plain asyncio | 95 | 95.0 | 95.0 | 0.272 (0.265-0.275) | 0.000 | none (fresh run) |

Every one of the 144 runs finished (no watchdog stops, no errors).

6 runs failed at start-up the first time (NameError: name 'threading' is not defined: an import error in the `polis` package while other work was editing it; the CrewAI adapter imports Engram's hashing embedder) and were run again with `--retry-failed` at 2026-12-30 17:29:00 UTC; the failed records are kept in the results file under `replaced_failures`.

Outbound network attempts recorded by the guard: none.

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 vCPUs, 15.7 GB RAM, Linux 6.18.44-fc-v5796, Python 3.13.18. Packages: polis-harness 0.4.0, langgraph 1.3.6, langgraph-checkpoint 4.4.2, langgraph-prebuilt 1.2.0, langchain-core 1.9.8, autogen-agentchat 0.7.5, autogen-core 0.7.5, autogen-ext 0.7.5, crewai 1.15.56, openai-agents 0.20.0, openai 2.54.0, pydantic 2.14.4, matplotlib 3.11.2, psutil 7.2.2. Run 2026-12-30 16:54:35 UTC to 2026-12-30 17:22:56 UTC (1700.9 s), mode full, seeds [7, 11, 13].

<!-- goal-tables:end -->

## Findings

Means of seeds 7, 11 and 13; ranges are in the tables.

* **No harness completes the goal at 1,000 writers.** Polis comes closest:
  0.646 accuracy and 0.52 of question agents with all 8 facts right, against
  LangGraph 0.490 / 0.003, AutoGen, the Agents SDK and plain asyncio 0.27 /
  0.00, CrewAI 0.063 / 0.00. At 200 writers Polis completes the goal in every
  seed (1.000 / 1.000; LangGraph 0.985 / 0.90; the newest-notes frameworks
  about 0.85 / 0.27). **At 50 writers only CrewAI does worse than Polis**
  (0.937 / 0.60) while LangGraph, AutoGen, the Agents SDK and plain asyncio
  answer everything: there, every fact fits in under 500 tokens and a flat
  list holds it all, but Engram spends its budget on digests and episodic
  records (1,256 tokens) and leaves some needed facts out.
* **Polis is the only system that shows wrong claims at scale.** At 1,000
  writers 31 % of the disputed facts have the rejected value in the question
  agent's context (stale: 12.5 %). The answers still pick the right value
  more often than not, because Engram tags each line with trust and the
  verified claim ranks higher, but the wrong value is there for a model to
  use. The other systems show none: the checker's verdict deletes the claim
  through their store APIs.
* **Where Polis's budget goes (the ablations).** Without the plugin's
  episodic result records (`record_results=False`), stale values in context
  drop to 0 at every size and wrong ones to 0 at 200 and 1,000 writers, and
  accuracy at 1,000 rises to 0.829; but accuracy at 50 and 200 falls (0.848
  and 0.823), wrong values at 50 rise to 0.41 (an org digest then lists the
  rejected claim as "DISPUTED vs ..." on a line tagged trust 1.00, as a diagnostic run showed), and goal
  completion at 1,000 falls to 0.29: each finished task's result record ("goal-writer finished:
  filed ...: <value>"; the scripted writer's final answer restates what it
  filed, in every framework, but only Polis stores final answers in memory)
  is a second, unversioned copy of the fact, which both
  helps recall and carries superseded and rejected values past the key's
  version chain and the dispute collapse. Without the context-pyramid digests
  for question agents, 50 writers get worse (0.804), 200 stay at 1.000, and
  1,000 are about the same (0.667) with fewer tokens used (876).
* **Crashes: three harnesses keep a dead agent's work.** With 10 % of tasks
  killed right after their one-time report was read, Polis
  (`agents.resume`), LangGraph (checkpointer) and the Agents SDK
  (`SQLiteSession`) lost no finding; AutoGen and plain asyncio lost every one
  (95 of 95 at 1,000), and so did CrewAI, whose checkpoint resume failed with
  our custom model class (see caveats).
* **Newest-notes memories saturate.** AutoGen's `ListMemory`, the Agents SDK
  context and plain asyncio give the same answers (they keep the same newest
  ~130 notes), and their coverage falls from 1.0 to 0.85 to 0.27 as the team
  grows; they also keep stale values (75-80 % at 200 writers).
* **CrewAI's automatic memory recalls 5 items** per task, so it can never
  hold 8 needed facts; with the hashing embedder its 5 are rarely the right
  ones (6-30 %).
* **Cost.** Polis is the slowest after CrewAI at 1,000 writers (50 s wall
  against LangGraph 10 s, the Agents SDK 13 s, AutoGen 3.6 s, CrewAI 94 s),
  and it sends the most context besides memory (about 300 tokens of system
  prompt on top of the 1,500-token memory budget).

What would make Polis win at every size (for the Engram work; not changed
here): pack the needed facts before digests when they fit (at 50 writers the
whole memory fits in the budget), make result records that restate a keyed
fact follow that key's versions and verdicts (or leave the value out), keep a
claim the verifier failed out of digests, and check why a needed fact whose
id is in the focused query can rank below hundreds of others at 1,000 writers
(seen while diagnosing; not in the tables).

## Caveats

* **Scripted agents, harness only.** The policy stands in for a model: it
  reads its whole input and parses it. A real model can miss a fact that is in
  its context or infer one that is not. The measurement is what a model
  *would* see.
* **One process, in-memory stores.** Every framework ran in one Python
  process with in-memory or local-file storage (Engram `mem://`, LangGraph
  `InMemoryStore` + `InMemorySaver`, LanceDB on local disk, SQLite sessions on
  local disk). A crash here is an exception, not a process kill; durable
  backends were not exercised.
* **Same embedder for vector search.** LangGraph's and CrewAI's vector search
  use Engram's hashing embedder (no embedding model runs offline here). A
  semantic embedder could rank differently, in either direction; ids like
  `sup00042` are hard for semantic embedders too.
* **Favourable layouts.** LangGraph got keyed items per team (a correction
  overwrites); AutoGen, the Agents SDK and plain asyncio got the checker's
  removal of wrong notes. A different, also idiomatic, layout (uuid keys, as in
  LangGraph's memory examples) would keep stale values.
* **CrewAI recall limit and resume.** CrewAI's automatic memory context
  recalls 5 memories per task (fixed in `Agent._retrieve_memory_context`). Its
  checkpoint did hold the dead run's conversation, and `Crew.from_checkpoint`
  rebuilt the crew (after setting the model and tools again, as CrewAI says to
  for custom classes), but the resumed run failed with a `TaskOutput`
  validation error (the model's tool call came back as the task's final
  output), so the successor started the task again and found the report gone.
  This may be specific to a custom `BaseLLM`; we could not test a stock CrewAI
  LLM offline. CrewAI is counted as losing those findings.
* **Polis code in flux.** Engram's internals were being changed by other work
  while this ran; `bench/results/goal/full.json` records the git HEAD and a
  hash of the `polis/*.py` that ran (`polis_source`). Re-run
  `python -m bench.goal.run --full --only polis polis-noresults polis-nodigests`
  after those changes land.
* **Token estimate.** 4 characters a token for every framework, not a model
  tokenizer.
