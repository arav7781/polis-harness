# Polis compared with other agent harnesses

This compares what a harness itself controls: how much time and memory it
adds per agent and per step, how far it scales in one process, how it fans
out to sub-agents, whether shared state survives many agents writing at
once, what a crash costs, and whether a frozen worker that wakes up late can
overwrite newer work. Model quality is out of scope: every framework is
driven by the same deterministic scripted model, and no model API was
called (an audit hook in every benchmark process refuses and records any
outbound connection; none was attempted in any run).

Code: `bench/harnesses/`. Raw results: `bench/results/harnesses/*.json`.
Re-run: `/home/claude/benchenv/bin/python -m bench.harnesses.run_all --full`
(about 35 minutes) or `--quick` (a few minutes).

## Method

**Same model behaviour everywhere.** The user message names a task. The
model answers with one tool call `work(task, i)`, then, after the tool
result, with the final text `done <task>: <tool result>`. Each framework
gets this through its own documented model extension point: a LangChain
`BaseChatModel` subclass for LangGraph, a `ChatCompletionClient` for
AutoGen, a `BaseLLM` subclass for CrewAI, an `agents.Model` for the OpenAI
Agents SDK, a policy on `polis.plugins.llm_scripted` for Polis, and a
function in the plain-asyncio baseline. Model latency is
`await asyncio.sleep(latency)` inside the model call (0 ms for overhead,
50 ms for scale and fan-out, 10 ms for contention, 50 ms for crash
recovery). Every answer is checked against the expected text.

**Each framework used the way its docs show.** Polis: `Polis(profile="test")`
(the full harness as shipped, with the scripted model instead of a network
model; agents via `ctx.agents.create(...).run()`). LangGraph:
`create_react_agent` (one compiled graph, many `ainvoke` calls). AutoGen:
`AssistantAgent` with `reflect_on_tool_use=True`, one per agent. CrewAI:
`Agent` + `Task` + `Crew`, `Crew.akickoff()`. Agents SDK: `Agent` +
`Runner.run`, tracing disabled. Concurrency is `asyncio.gather` in one
process for all of them.

**One process per measurement.** Each (framework, benchmark, size) runs in a
fresh Python process, so imports, caches and peak memory never carry over.
A watchdog stops a measurement after 10 minutes or 12 GB; a framework that
hits a limit is not run at larger sizes.

## Machine

* CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 vCPUs), RAM 15.7 GB, Linux 6.18.44-fc-v5796
* Python 3.13.18 (CPython), one virtualenv for all frameworks
* Run started 2026-12-30 15:37:32 UTC (benchmarks 1-4); crash and zombie re-run at 16:08 and 16:13 after a fix to the LangGraph crash job (full mode)
* Packages: polis-harness 0.4.0, langgraph 1.3.6, langgraph-checkpoint 4.4.2, langgraph-prebuilt 1.2.0, langchain-core 1.9.8, autogen-agentchat 0.7.5, autogen-core 0.7.5, autogen-ext 0.7.5, crewai 1.15.56, openai-agents 0.20.0, openai 2.54.0, pydantic 2.14.4, matplotlib 3.11.2, psutil 7.2.2

Another engineer's memory benchmarks were running on the same 4 vCPUs for most of this run (load average 2-4), so absolute times are noisy, by roughly 1.5x for Polis at N = 1,000 between a quiet quick run (8.4 s) and this run (12.9 s). Compare frameworks within one table rather than across runs.

## 1. Overhead per agent run and per step

![overhead](overhead.png)

| framework | agent run, median (ms) | agent run, p95 (ms) | per extra step (ms) | 10-tool run, median (ms) | wrong answers |
|---|---|---|---|---|---|
| Polis | 11.010 | 15.913 | 4.276 | 49.50 | 0 |
| Polis (core bundle only) | 1.328 | 2.091 | 0.912 | 9.53 | 0 |
| LangGraph | 4.701 | 5.532 | 2.903 | 30.83 | 0 |
| AutoGen | 1.574 | 2.471 | 0.910 | 9.76 | 0 |
| CrewAI | 31.342 | 39.905 | 3.749 | 65.08 | 0 |
| OpenAI Agents SDK | 2.988 | 3.693 | 2.090 | 21.79 | 0 |
| Plain asyncio | 0.013 | 0.021 | 0.008 | 0.08 | 0 |

300 sequential 1-tool runs and 100 10-tool runs per framework, after 10 warm-up runs, model latency 0 ms. An agent run is model call, tool call, model call. Per extra step = (median 10-tool run - median 1-tool run) / 9.

## 2. Scale: N concurrent agents

![scale wall time](scale_wall_time.png)

![scale memory](scale_memory.png)

Each agent: 2 model calls of 50 ms and 1 tool call; all N start at once.
With no overhead at all, N agents would take 0.1 s whatever N is; the
plain-asyncio row shows how close a bare event loop gets.

**Wall time (s)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 0.18 | 1.29 | 12.85 | 55.45 | 95.46 |
| LangGraph | 0.14 | 0.39 | 3.75 | 28.30 | 73.73 |
| AutoGen | 0.12 | 0.23 | 1.16 | 7.36 | 15.85 |
| CrewAI | 0.41 | 4.44 | 55.08 | stopped: over 10 min | not run |
| OpenAI Agents SDK | 0.12 | 0.31 | 2.59 | 20.20 | 44.55 |
| Plain asyncio | 0.10 | 0.10 | 0.13 | 0.20 | 0.32 |

**Throughput (agent runs per second)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 55 | 78 | 78 | 90 | 105 |
| LangGraph | 72 | 254 | 267 | 177 | 136 |
| AutoGen | 84 | 432 | 859 | 679 | 631 |
| CrewAI | 24 | 23 | 18 | stopped: over 10 min | not run |
| OpenAI Agents SDK | 81 | 318 | 386 | 248 | 224 |
| Plain asyncio | 99 | 968 | 7,941 | 25,327 | 31,453 |

**Peak RSS of the process (MB)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 49 | 55 | 112 | 316 | 564 |
| LangGraph | 82 | 88 | 144 | 403 | 721 |
| AutoGen | 52 | 54 | 81 | 206 | 359 |
| CrewAI | 119 | 133 | 271 | stopped: over 10 min | not run |
| OpenAI Agents SDK | 119 | 123 | 170 | 377 | 631 |
| Plain asyncio | 28 | 28 | 28 | 45 | 66 |

**Peak RSS growth per agent (KB)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 481.2 | 110.6 | 68.6 | 55.6 | 53.1 |
| LangGraph | 55.6 | 65.2 | 63.6 | 65.7 | 65.5 |
| AutoGen | -0.4 | 27.4 | 30.0 | 31.6 | 31.5 |
| CrewAI | 141.2 | 151.4 | 156.5 | stopped: over 10 min | not run |
| OpenAI Agents SDK | 34.0 | 52.2 | 53.6 | 53.0 | 52.5 |
| Plain asyncio | 381.6 | 38.3 | 4.2 | 4.4 | 4.3 |

Failed or wrong agent runs over every completed size and framework: 0.

## 3. Fan-out and fan-in

![fanout](fanout.png)

One parent: a planning turn, then K sub-agents (each 2 model calls of 50 ms
plus a tool call), then a merge turn. Idioms: Polis `fan_out` tool
(subagents service, concurrency set to K); LangGraph `Send` map-reduce with
an `operator.add` reducer; AutoGen parallel tool calls, each running a
child `AssistantAgent`; Agents SDK agents-as-tools (`Agent.as_tool`), K
calls in one turn; CrewAI `Crew.akickoff_for_each`; plain `asyncio.gather`.
Correct = all K expected child answers returned, nothing else.

| framework | K=10 | K=100 | K=1,000 |
|---|---|---|---|
| Polis | 0.28 s | 1.27 s | 18.38 s |
| LangGraph | 0.25 s | 0.63 s | 4.33 s |
| AutoGen | 0.22 s | 0.33 s | 1.34 s |
| CrewAI | 0.63 s | 4.90 s | 48.74 s |
| OpenAI Agents SDK | 0.24 s | 0.46 s | 3.51 s |
| Plain asyncio | 0.21 s | 0.20 s | 0.22 s |

## 4. Shared state under contention

![lost updates](lost_updates.png)

N agents each add 1 to a shared counter and append their id to a shared
list. "naive": read tool, a model turn (10 ms), write tool, which is how an
agent would do it if nothing stopped it. All N start at once, so naive
read-modify-write loses almost everything; that is the worst case. Other
modes use the framework's best primitive for this:

* Polis: Engram compare-and-set key without retry (`cas_noretry`, the
  default for keyed writes; conflicting writes are refused and the agent is
  told), with retry (`cas_retry`), CRDT counter + set (`crdt`), and the
  board's SQLite memory with CAS + retry (`board_cas`). `naive` uses an
  Engram LWW key, which an agent has to opt into. CAS with retry costs
  N(N-1)/2 conflicts when all N collide, so it ran at N = 100 only.
* LangGraph: `naive` = separate agent runs doing get/put on a shared
  `InMemoryStore`; `lastvalue` = one graph, N parallel `Send` branches all
  writing a plain state key (LangGraph raises `InvalidUpdateError` instead
  of losing updates); `reducer` = the same graph with `operator.add`
  reducers.
* AutoGen: `naive` = a shared Python object; `memory` = `ListMemory.add`
  (append-only), counter = number of entries.
* CrewAI, Agents SDK, plain asyncio: no shared-state primitive for
  concurrent agents, so the best is an application lock inside one tool
  (`threading.Lock` for CrewAI, `asyncio.Lock` for the others). That row
  measures the application's lock, not the framework.

| framework | mode | shared state used | N | final counter | lost updates | writes refused (agent told) | wall time / note |
|---|---|---|---|---|---|---|---|
| Polis | naive | Engram LWW key (blind write) | 100 | 1 | 99 | 0 | 1.0 s |
| Polis | naive | Engram LWW key (blind write) | 1,000 | 1 | 999 | 0 | 11.5 s |
| Polis | cas_noretry | Engram CAS key, no retry | 100 | 1 | 99 | 99 | 0.7 s |
| Polis | cas_noretry | Engram CAS key, no retry | 1,000 | 1 | 999 | 999 | 7.2 s |
| Polis | crdt | Engram CRDT counter + set | 100 | 100 | 0 | 0 | 1.1 s |
| Polis | crdt | Engram CRDT counter + set | 1,000 | 1,000 | 0 | 0 | 12.1 s |
| Polis | cas_retry | Engram CAS key + retry on conflict | 100 | 100 | 0 | 4,950 | 49.3 s |
| Polis | board_cas | board memory CAS + retry | 100 | 100 | 0 | 406 | 3.5 s |
| LangGraph | naive | InMemoryStore get/put (no CAS) | 100 | 1 | 99 | - | 0.6 s |
| LangGraph | naive | InMemoryStore get/put (no CAS) | 1,000 | 1 | 999 | - | 5.8 s |
| LangGraph | lastvalue | LastValue channels (default) | 100 | - | error raised | - | InvalidUpdateError: At key 'counter': Can receive only one value per s |
| LangGraph | lastvalue | LastValue channels (default) | 1,000 | - | error raised | - | InvalidUpdateError: At key 'counter': Can receive only one value per s |
| LangGraph | reducer | state reducers (operator.add) on Send branches | 100 | 100 | 0 | - | 0.0 s |
| LangGraph | reducer | state reducers (operator.add) on Send branches | 1,000 | 1,000 | 0 | - | 0.3 s |
| AutoGen | naive | shared Python object | 100 | 1 | 99 | - | 0.4 s |
| AutoGen | naive | shared Python object | 1,000 | 1 | 999 | - | 3.3 s |
| AutoGen | memory | ListMemory.add (append-only) | 100 | 100 | 0 | - | 0.2 s |
| AutoGen | memory | ListMemory.add (append-only) | 1,000 | 1,000 | 0 | - | 1.9 s |
| CrewAI | naive | shared dict | 100 | 1 | 99 | - | 3.3 s |
| CrewAI | naive | shared dict | 1,000 | 1 | 999 | - | 43.7 s |
| CrewAI | lock | threading.Lock (application code) | 100 | 100 | 0 | - | 2.8 s |
| CrewAI | lock | threading.Lock (application code) | 1,000 | 1,000 | 0 | - | 36.2 s |
| OpenAI Agents SDK | naive | shared run context | 100 | 1 | 99 | - | 0.4 s |
| OpenAI Agents SDK | naive | shared run context | 1,000 | 1 | 999 | - | 4.6 s |
| OpenAI Agents SDK | lock | asyncio.Lock (application code) | 100 | 100 | 0 | - | 0.2 s |
| OpenAI Agents SDK | lock | asyncio.Lock (application code) | 1,000 | 1,000 | 0 | - | 2.9 s |
| Plain asyncio | naive | none (dict) | 100 | 1 | 99 | - | 0.0 s |
| Plain asyncio | naive | none (dict) | 1,000 | 1 | 999 | - | 0.1 s |
| Plain asyncio | lock | asyncio.Lock (application code) | 100 | 100 | 0 | - | 0.0 s |
| Plain asyncio | lock | asyncio.Lock (application code) | 1,000 | 1,000 | 0 | - | 0.0 s |

## 5. Crash recovery

![crash recovery](crash_recovery.png)

A 200-task job (each task one agent run whose tool writes one fsynced line
to a side-effect log) runs in its own process; it is killed with SIGKILL
when 100 side effects are logged, then the same command is started again.
"Done twice" counts tasks whose side effect ran more than once (a real
agent would have, say, sent the e-mail twice). Recovery used:

* Polis: the board (SQLite in the job's workspace) with leases (2 s TTL
  here; the default is 30 s, sized for real model calls), fencing and the
  verifier gate; 4 worker identities claim tasks and run a Polis agent each
  under `keep_alive` heartbeats. On restart, tasks already done stay done
  and the dead process's leases expire and are reclaimed.
* LangGraph: a durable checkpointer with one thread per task. On restart a
  finished thread is skipped, an interrupted one resumed with
  `ainvoke(None, config)`, others started. LangGraph's docs recommend
  `SqliteSaver` for this, but it is in the separate package
  `langgraph-checkpoint-sqlite`, which was not on this benchmark's install
  list; we used a small file-backed `InMemorySaver` (`lg_filesaver.py`,
  every checkpoint fsynced before LangGraph continues). Resume semantics are
  LangGraph's own; the storage is ours.
* AutoGen, CrewAI, Agents SDK, plain: no built-in durable execution for a
  job of many tasks (AutoGen's `save_state` and the Agents SDK's Sessions
  persist one conversation; CrewAI 1.15 has crew checkpoints, which we did
  not test), so the restart runs the whole job again.

| framework | recovery used | no-crash run (s) | side effects at kill | tasks lost | tasks done twice | all answers right | restart to finish (s) | total with crash (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | board + leases (SQLite), lease_ttl 2 s | 6.4 (6.3-6.4) | 100 | 0 | 3.3 (3.0-4.0) | 3/3 | 3.4 (3.4-3.4) | 6.6 (6.6-6.7) |
| LangGraph | checkpointer, one thread per task (file-backed InMemorySaver, see lg_filesaver.py) | 6.7 (6.6-6.7) | 100 | 0 | 0.0 | 3/3 | 3.9 (3.9-4.0) | 7.5 (7.5-7.6) |
| AutoGen | none built in for a job (save_state/load_state is per agent conversation): rerun | 5.7 (5.7-5.7) | 100 | 0 | 100.0 | 3/3 | 5.7 (5.7-5.7) | 8.7 (8.6-8.7) |
| CrewAI | none used (crew checkpoints exist in 1.15 but were not tested here): rerun | 9.0 (8.9-9.1) | 100 | 0 | 100.0 | 3/3 | 9.3 (9.1-9.5) | 14.7 (14.2-15.2) |
| OpenAI Agents SDK | none built in for a job (Sessions keep conversation history): rerun | 8.2 (7.8-8.8) | 100 | 0 | 100.0 | 3/3 | 8.0 (7.8-8.1) | 12.7 (12.3-13.4) |
| Plain asyncio | none: rerun | 5.3 (5.2-5.3) | 100 | 0 | 100.0 | 3/3 | 5.3 (5.2-5.3) | 7.9 (7.9-7.9) |

200 tasks, 4 at a time, model latency 50 ms, 3 repetitions; mean, with (min-max) when the repetitions differ.

## 6. Zombie worker

| system | stale result accepted | stale memory write accepted | what happened (first run) |
|---|---|---|---|
| Polis (board server, leases, fencing) | 0/3 | 0/3 | zombie submit: refused (fenced); zombie memory write: refused (fenced); final result by wB |
| Polis with fencing off (control) | 3/3 | 3/3 | zombie submit: accepted; zombie memory write: accepted; final result by wA |
| LangGraph (checkpointer, same thread id) | 3/3 | n/a | both runs wrote checkpoints; final answer from the zombie; 2 finished checkpoints in the thread history |
| Plain asyncio (app results file) | 3/3 | n/a | last write to the results file wins |

Worker A is frozen (SIGSTOP) inside its tool call; the tool holds 4 s; Polis leases are 1 s. Not measured, and why:

* AutoGen: no shared task ownership or durable task store; an app behaves like the plain baseline.
* CrewAI: no shared task ownership across processes; an app behaves like the plain baseline.
* OpenAI Agents SDK: no shared task ownership or durable task store; an app behaves like the plain baseline.

## Caveats

* **Harness only.** The model is a script, so the numbers are what each
  framework adds around model calls. With real models (hundreds of ms to
  seconds per call) these overheads matter less for one agent and more for
  thousands of agents sharing one machine.
* **One process, one event loop.** The other frameworks are not designed
  for 5,000 or 10,000 agents in one Python process; they scale out with
  more processes or a server (for example LangGraph Platform or AutoGen's
  distributed runtime), which we did not test. The scale numbers say what
  one process does, nothing more.
* **Polis is measured with its full default stack** (`profile="test"`: a
  durable JSONL session log per agent, Engram memory and its per-turn
  context section, approvals, guard, compaction, telemetry). LangGraph runs
  without a checkpointer in benchmarks 1-4 (its default), so Polis does
  durable work per step that LangGraph skips. The "Polis (core bundle
  only)" row in benchmark 1 shows the agent loop without the Polis bundle.
* **CrewAI's throughput stayed near 20 agent runs per second at every N**
  (its agents barely overlap under `asyncio.gather` with `Crew.akickoff`),
  and its time grew faster than N: N = 5,000 did not finish in 10 minutes,
  so N = 10,000 was not run. We did not profile why. CrewAI also logs a
  token-count notice per call, which we silenced.
* **Polis fan-out needed explicit identity budgets.** With the default
  (each child gets half of the parent's remaining budget), our first try
  ended `budget_exceeded`; the adapter gives each child a fixed budget.
* **LangGraph's crash recovery is per thread** and used our file-backed
  checkpointer, not `SqliteSaver`. A LangGraph job also needs the
  application to decide which threads to resume, which we wrote (about ten
  lines in `crashjob.py`). Our first version treated a thread with
  `state.next == ()` as finished; one run then reported a wrong answer,
  because a step whose writes were saved but whose next checkpoint was not
  also shows `next == ()` (with the pending task in `state.tasks`). That was
  our bug, not LangGraph's; the published numbers are from the fixed
  version, and resuming such a thread gives the right answer without
  redoing the tool.
* **Polis's restart time includes waiting for the dead process's leases**
  (2 s here). Tasks a dead worker had started but not submitted are redone,
  so their side effects can happen twice, as the table shows; Polis's task
  journal can checkpoint work to avoid redoing it (polis.worker does), and
  this job does not use it.
* **The contention test starts all agents at the same instant**, the worst
  case for naive read-modify-write. With staggered arrivals fewer updates
  would be lost, but any overlap loses some.
* **The zombie test for LangGraph** uses two processes on one thread id.
  The open-source library has no notion of a worker owning a thread, so
  nothing refuses the late writer. We did not test LangGraph Platform,
  which adds a server in front of the checkpointer.
* **Fairness of idioms.** Where a framework had more than one way, we chose
  the parallel one its docs show (e.g. `akickoff_for_each` for CrewAI
  fan-out; a first version with K tool calls ran them one after another and
  was dropped). Corrections are welcome: every adapter is one short file in
  `bench/harnesses/fw_*.py`.
