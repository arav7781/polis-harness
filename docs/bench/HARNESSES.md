# Polis compared with other agent harnesses

_The authors' own runs, 30 and 31 December 2026. An independent run of the frozen code is
pending._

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
(about 35 minutes) or `--quick` (a few minutes); add `--frameworks polis` to
re-run one framework and keep the others' results.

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
* Run started 2026-12-30 17:32:59 UTC (full mode); 1-minute load average 2.7 at the start, 1.2 at the end
* Packages: polis-harness 0.4.0, langgraph 1.3.6, langgraph-checkpoint 4.4.2, langgraph-prebuilt 1.2.0, langchain-core 1.9.8, autogen-agentchat 0.7.5, autogen-core 0.7.5, autogen-ext 0.7.5, crewai 1.15.56, openai-agents 0.20.0, openai 2.54.0, pydantic 2.14.4, matplotlib 3.11.2, psutil 7.2.2
* Re-run of polis only, started 2026-12-30 20:13:15 UTC; 1-minute load average 0.9 at the start

Other engineers' benchmarks shared the 4 vCPUs during this run (1-minute load average 2.7 at the start and 1.2 at the end, before our own worker is counted), so absolute times are noisy; compare frameworks within one table rather than across runs.

## 1. Overhead per agent run and per step

![overhead](overhead.png)

| framework | agent run, median (ms) | agent run, p95 (ms) | per extra step (ms) | 10-tool run, median (ms) | wrong answers |
|---|---|---|---|---|---|
| Polis | 4.170 | 5.542 | 1.231 | 15.25 | 0 |
| Polis (core bundle only) | 1.257 | 1.693 | 0.893 | 9.29 | 0 |
| LangGraph | 4.645 | 5.337 | 2.871 | 30.48 | 0 |
| AutoGen | 1.283 | 2.029 | 0.958 | 9.91 | 0 |
| CrewAI | 31.304 | 38.735 | 3.879 | 66.21 | 0 |
| OpenAI Agents SDK | 2.794 | 3.547 | 2.108 | 21.77 | 0 |
| Plain asyncio | 0.014 | 0.018 | 0.008 | 0.08 | 0 |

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
| Polis | 0.14 | 0.40 | 3.35 | 16.14 | 34.58 |
| LangGraph | 0.14 | 0.40 | 3.76 | 27.43 | 59.98 |
| AutoGen | 0.11 | 0.18 | 0.97 | 6.07 | 13.59 |
| CrewAI | 0.33 | 3.18 | 43.26 | 568.92 | stopped: over 10 min |
| OpenAI Agents SDK | 0.14 | 0.31 | 2.79 | 23.98 | 51.33 |
| Plain asyncio | 0.10 | 0.10 | 0.12 | 0.20 | 0.33 |

**Throughput (agent runs per second)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 71 | 252 | 298 | 310 | 289 |
| LangGraph | 73 | 252 | 266 | 182 | 167 |
| AutoGen | 88 | 563 | 1,027 | 824 | 736 |
| CrewAI | 30 | 31 | 23 | 9 | stopped: over 10 min |
| OpenAI Agents SDK | 73 | 320 | 359 | 208 | 195 |
| Plain asyncio | 99 | 966 | 8,456 | 25,006 | 29,954 |

**Peak RSS of the process (MB)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 46 | 52 | 105 | 342 | 629 |
| LangGraph | 82 | 88 | 144 | 402 | 710 |
| AutoGen | 52 | 55 | 81 | 206 | 359 |
| CrewAI | 119 | 133 | 271 | 870 | stopped: over 10 min |
| OpenAI Agents SDK | 118 | 123 | 170 | 377 | 630 |
| Plain asyncio | 28 | 28 | 28 | 45 | 66 |

**Peak RSS growth per agent (KB)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 78.4 | 72.2 | 61.5 | 60.8 | 59.7 |
| LangGraph | 45.6 | 62.6 | 63.4 | 65.5 | 64.3 |
| AutoGen | 8.8 | 28.8 | 29.6 | 31.7 | 31.4 |
| CrewAI | 141.6 | 155.7 | 156.0 | 153.8 | stopped: over 10 min |
| OpenAI Agents SDK | 24.8 | 51.7 | 53.3 | 53.0 | 52.5 |
| Plain asyncio | 372.8 | 37.0 | 4.2 | 4.4 | 4.3 |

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
| Polis | 0.26 s | 0.51 s | 3.56 s |
| LangGraph | 0.25 s | 0.65 s | 4.87 s |
| AutoGen | 0.22 s | 0.30 s | 1.46 s |
| CrewAI | 0.49 s | 3.86 s | 50.43 s |
| OpenAI Agents SDK | 0.24 s | 0.50 s | 4.25 s |
| Plain asyncio | 0.20 s | 0.21 s | 0.23 s |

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
| Polis | naive | Engram LWW key (blind write) | 100 | 1 | 99 | 0 | 0.4 s |
| Polis | naive | Engram LWW key (blind write) | 1,000 | 1 | 999 | 0 | 4.2 s |
| Polis | cas_noretry | Engram CAS key, no retry | 100 | 1 | 99 | 99 | 0.4 s |
| Polis | cas_noretry | Engram CAS key, no retry | 1,000 | 1 | 999 | 999 | 3.6 s |
| Polis | crdt | Engram CRDT counter + set | 100 | 100 | 0 | 0 | 0.5 s |
| Polis | crdt | Engram CRDT counter + set | 1,000 | 1,000 | 0 | 0 | 6.7 s |
| Polis | cas_retry | Engram CAS key + retry on conflict | 100 | 100 | 0 | 4,950 | 37.0 s |
| Polis | board_cas | board memory CAS + retry | 100 | 100 | 0 | 2,404 | 14.4 s |
| LangGraph | naive | InMemoryStore get/put (no CAS) | 100 | 1 | 99 | - | 0.7 s |
| LangGraph | naive | InMemoryStore get/put (no CAS) | 1,000 | 1 | 999 | - | 7.7 s |
| LangGraph | lastvalue | LastValue channels (default) | 100 | - | error raised | - | InvalidUpdateError: At key 'counter': Can receive only one value per s |
| LangGraph | lastvalue | LastValue channels (default) | 1,000 | - | error raised | - | InvalidUpdateError: At key 'counter': Can receive only one value per s |
| LangGraph | reducer | state reducers (operator.add) on Send branches | 100 | 100 | 0 | - | 0.0 s |
| LangGraph | reducer | state reducers (operator.add) on Send branches | 1,000 | 1,000 | 0 | - | 0.3 s |
| AutoGen | naive | shared Python object | 100 | 1 | 99 | - | 0.5 s |
| AutoGen | naive | shared Python object | 1,000 | 1 | 999 | - | 4.1 s |
| AutoGen | memory | ListMemory.add (append-only) | 100 | 100 | 0 | - | 0.2 s |
| AutoGen | memory | ListMemory.add (append-only) | 1,000 | 1,000 | 0 | - | 2.2 s |
| CrewAI | naive | shared dict | 100 | 1 | 99 | - | 4.4 s |
| CrewAI | naive | shared dict | 1,000 | 1 | 999 | - | 57.6 s |
| CrewAI | lock | threading.Lock (application code) | 100 | 100 | 0 | - | 3.8 s |
| CrewAI | lock | threading.Lock (application code) | 1,000 | 1,000 | 0 | - | 50.5 s |
| OpenAI Agents SDK | naive | shared run context | 100 | 1 | 99 | - | 0.4 s |
| OpenAI Agents SDK | naive | shared run context | 1,000 | 1 | 999 | - | 5.8 s |
| OpenAI Agents SDK | lock | asyncio.Lock (application code) | 100 | 100 | 0 | - | 0.2 s |
| OpenAI Agents SDK | lock | asyncio.Lock (application code) | 1,000 | 1,000 | 0 | - | 3.5 s |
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
  under `keep_alive` heartbeats, through `polis.run_task`, which records
  each run's session in the task's journal. On restart, tasks already done
  stay done, the dead process's leases expire and are reclaimed, and the
  new holder continues the dead holder's transcript from the durable
  session log, so a tool whose result was logged is not called again.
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
| Polis | board + leases (SQLite), lease_ttl 2 s; run_task resumes the dead holder's session log | 6.9 (6.8-6.9) | 100 | 0 | 0.0 | 3/3 | 3.4 (3.3-3.4) | 6.7 (6.6-6.8) |
| LangGraph | checkpointer, one thread per task (file-backed InMemorySaver, see lg_filesaver.py) | 7.2 (7.0-7.3) | 100 | 0 | 0.0 | 3/3 | 4.2 (4.1-4.3) | 8.0 (7.8-8.3) |
| AutoGen | none built in for a job (save_state/load_state is per agent conversation): rerun | 5.8 (5.8-5.8) | 100 | 0 | 100.0 | 3/3 | 5.8 (5.8-5.8) | 8.8 (8.7-8.8) |
| CrewAI | none used (crew checkpoints exist in 1.15 but were not tested here): rerun | 10.0 (9.7-10.2) | 100 | 0 | 100.0 | 3/3 | 10.2 (10.1-10.4) | 15.9 (15.3-16.6) |
| OpenAI Agents SDK | none built in for a job (Sessions keep conversation history): rerun | 8.0 (7.7-8.1) | 100 | 0 | 100.0 | 3/3 | 7.9 (7.7-8.0) | 13.0 (12.4-14.1) |
| Plain asyncio | none: rerun | 5.3 (5.2-5.3) | 100 | 0 | 100.0 | 3/3 | 5.2 (5.2-5.3) | 7.8 (7.8-7.9) |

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

## What we changed in Polis, and why

| Polis, full stack | first published run | old code, paired | new code, paired | change (paired) | this run (tables below) | change vs first run |
|---|---|---|---|---|---|---|
| agent run, median (ms) | 11.01 | 12.48 | 5.65 | 2.2x faster | 4.17 | 2.6x faster |
| per extra step (ms) | 4.28 | 4.22 | 1.43 | 2.9x faster | 1.23 | 3.5x faster |
| 10-tool run, median (ms) | 49.5 | 50.5 | 18.5 | 2.7x faster | 15.2 | 3.2x faster |
| 1,000 agents at once (s) | 12.85 | 12.63 | 9.10 | 1.4x faster | 3.35 | 3.8x faster |
| 5,000 agents at once (s) | 55.45 | 59.34 | 41.88 | 1.4x faster | 16.14 | 3.4x faster |
| 10,000 agents at once (s) | 95.46 | 124.51 | 84.76 | 1.5x faster | 34.58 | 2.8x faster |
| peak RSS, 10,000 agents (MB) | 564 | 618 | 672 | +9% | 629 | +12% |
| fan-out K=100 (s) | 1.27 | 1.24 | 0.95 | 1.3x faster | 0.51 | 2.5x faster |
| fan-out K=1,000 (s) | 18.38 | 16.77 | 8.11 | 2.1x faster | 3.56 | 5.2x faster |
| crash: tasks done twice | 3.3 | 3.3 | 0.3 | -3.0 | 0.0 | -3.3 |
| crash: restart to finish (s) | 3.4 | 3.5 | 3.4 | 1.0x faster | 3.4 | 1.0x faster |

For reference, the core bundle alone (agent loop, session log, tools, no Polis bundle) takes 1.26 ms per agent run in this run.

"Paired": the old code (commit 056dd5e, extracted with `git archive` into a scratch directory, same virtualenv) and the new code measured one after the other, measurement by measurement, at 2026-12-30 18:12:28 UTC (1-minute load average 1.2 at the start, 1.9 at the end), by `bench/harnesses/rerun_baseline.py`, each with its own benchmark worker. Other jobs share this machine and come and go, so the paired columns are the fair before/after; the first published run and this run each had their own share of that noise. "New" is the working tree, which also holds Engram engine changes made at the same time by another engineer (its group commit no longer delays a lone writer, among others); the changes listed below are the harness side.

In the first published run Polis's full stack was slower than LangGraph,
AutoGen and the Agents SDK on every timing, while doing more durable work
per step than any of them. We profiled the default run path (cProfile, a
wall-clock stack sampler, and `perf_counter` wrappers around every plugin
hook, at 0 ms and 50 ms model latency, 1,000 to 10,000 agents) and asked
of each cost whether the guarantee it pays for needs it. The guarantees
stayed: every session event is in the OS before it is published, writes
are fenced, identities are signed and durable before use, leases and the
verifier gate are unchanged, and telemetry and the per-turn memory section
produce the same output as before. Each change has a test in
`tests/plugins/test_fast_paths.py`.

* **Engram's per-turn context is reused until something the agent may read
  changes.** It was rebuilt (a hybrid search over all of memory) on every
  turn. The plugin now keeps change counters fed by Engram's change feed:
  one for every scope agents may share, one per private agent scope, and it
  also counts ttl expiries and feed overflow. A turn whose counters, query,
  pushed records and scope chain match the last one gets the same text
  without a search. This is most of the drop in the cost per extra step.
* **The wide context search leaves out other agents' private scopes.** The
  engine dropped records an agent may not read after scoring them; in a
  swarm, other agents' private records are most of the index (each finished
  agent leaves one), so every first turn scored thousands of records only
  to throw them away, and they could crowd readable ones out of the
  over-fetched candidates. The plugin now passes the readable scopes (its
  own agent scope plus every shared scope the access policy lets it read).
  With a capability that reaches other agents' scopes, or an open policy,
  it searches everything as before.
* **The end-of-run memory write no longer blocks the event loop.** The
  episode each finished agent writes waited for Engram's group commit
  (about 2 ms) on the loop thread, one agent after another. It now runs on
  a writer thread; `run()` still returns only once it is committed, and
  concurrent agents share commits.
* **Identities are group-committed.** `identity_for` took one asyncio lock
  and two fsync'd SQLite transactions per agent (about 11 ms under load), so
  a fan-out of 1,000 subagents spent most of its time making identities one
  at a time. Requests that arrive together are now made in one transaction
  (a savepoint each, so one refused request does not undo the others), and
  a batch of new subagents is written with a few multi-row statements; the
  rows, keys and events are the same as one-by-one spawns (tested).
* **The guard's per-step identity-budget check reads from memory.** It was
  a SQLite read on the event loop before every step. The registry now
  versions each identity's budget columns (bumped after commit by every
  creation, spawn reservation, charge and retire in the process) and
  re-reads the row when the version moved, or at least every 5 s for
  changes made by another process.
* **The session log stays one write per event, but cheaper.** With other
  threads busy, `FileIO.write` (which releases the GIL) took about 0.5 ms
  per 300-byte append instead of 1 us, waiting to get the GIL back. Small
  appends now call libc `write()` through `ctypes.PyDLL`, which keeps the
  GIL for the syscall (fsync mode and large lines use the old path). A new
  session file is created with one `O_EXCL` open instead of a stat plus an
  open; the handle cache is half the open-files limit instead of 128, so
  thousands of concurrent sessions keep their handles; and the log line is
  encoded without `dataclasses.asdict`'s deep copy. The bytes on disk are
  the same.
* **Telemetry encodes plain payloads once.** Each trace line walked its
  payload in Python to cut long strings and mask secrets. Plain JSON that
  needs neither is now encoded once and checked on its text (same output,
  checked against the old code on random payloads), and session events
  reuse the session log's encoding.
* **Smaller ones.** Ids come from a pooled `os.urandom` (the same 48
  random bits each; reset after `fork`); an unchanged system prompt is not
  hashed again (`sha256` releases the GIL above 2 KiB); a workspace with no
  `POLIS.md`/`AGENTS.md`/`CLAUDE.md` costs one directory stat per turn
  instead of three.
* **Crash recovery resumes transcripts.** `polis.run_task` (also used by
  the orchestrator's workers) records each run's session in the task
  journal, fenced; a worker that takes over a task copies the dead
  holder's transcript into a new session and continues it, instead of
  starting again. Work the verifier rejected is never resumed.

Costs: peak memory at 10,000 agents is about 9% higher in the paired run.
The session handle cache now keeps one open file per live session (about
1 KB of Python objects each, plus the kernel's file entry) instead of
reopening files, and agents progress faster, so more of them are in
flight at once; the memory each finished agent leaves behind is the same
as before (measured with `tracemalloc` at 2,000 agents: 30 KB per agent
old, 31 KB new).

What we did not change, and why: the Lex prompt section (another
engineer's area) searches the GST definitions pack on a worker thread on
every agent's first turn, about 2.4 ms of CPU per agent here, the largest
single cost left; caching it per query and Lex version would remove most
of it. Engram's engine (also another engineer's area) spends about 1 ms of
CPU per finished agent on its episode record (hashing, signing, indexing).
We kept one durable write per session event rather than deferring writes
past the point where listeners see the event. Everything runs in one
Python process, so all of this CPU is serialised by the GIL; more
processes (the board server already supports them) is the way past it.

## Round 2: the Lex prompt cache, cheaper access checks

The Polis rows in the tables above are from a re-run of the Polis
benchmarks after a second improvement round (`run_all --full --frameworks
polis`, 2026-12-30 20:13 UTC, load average 0.9; the other frameworks' rows
are kept from the full run). That round was about the memory layer (see
[GOAL.md](GOAL.md), "Round 2"), but two of its changes are on the harness
path every agent takes:

* **The Lex prompt section no longer searches on every agent's first turn**
  (the "largest single cost left" above). `LexStore.search` depends only on
  the query tokens that some definition is indexed under, and on the store.
  The section now keeps its hits per (those tokens, `LexStore.generation()`),
  a counter in the database moved in the same transaction as every write
  that can change a search result (a definition, a state, feedback, a
  verdict on a task that used a definition), in this process or another.
  Agents whose tasks differ only in ids and numbers share one search, agents
  that start together wait for the same in-flight search, and a task with
  no word Lex knows costs no search and no hop to a worker thread. The text
  is the same as a direct render (tested). Measured on the section alone,
  300 agents started together: 5.9 ms of CPU per agent before, 0.10 ms
  after (10.1 and 0.06 ms with a GST task text).
* **Engram's read filter is a dictionary lookup per scope.** The automatic
  context passes the scopes an agent may read as a search filter; the engine
  re-checked each one with `AccessPolicy.can_read` (a capability match) on
  every search, and the index looked each candidate's scope up in that list
  with `list.index`. `AccessPolicy.readable` now memoises read decisions
  per capability set, the engine filters hits by the allowed set, and the
  filter no longer doubles as the index's scope-proximity chain
  (`Query.chain`).

**Paired before/after** (`bench/results/harnesses/polis_round2_paired.json`):
the tree before round 2 and the current tree, each with its own benchmark
workers, interleaved measurement by measurement (two repetitions each, in
alternating order), 2026-12-30 20:18 to 20:25 UTC; the memory benchmarks
ran on the same machine at the same time (load average 0.5 at the start,
2.5 at the end), so read the ratios rather than the absolute times.

| Polis, full stack | before round 2 | after round 2 | change |
|---|---|---|---|
| agent run, median (ms) | 5.04 | 3.77 | 1.3x faster |
| 10-tool run, median (ms) | 15.52 | 14.35 | 1.1x faster |
| 1,000 agents at once (s) | 7.97 | 3.24 | 2.5x faster |
| 5,000 agents at once (s) | 37.51 | 16.12 | 2.3x faster |
| 10,000 agents at once (s) | 77.62 | 33.09 | 2.3x faster |
| peak RSS, 10,000 agents (MB) | 672 | 621 | -8% |
| fan-out K=100 (s) | 0.92 | 0.53 | 1.7x faster |
| fan-out K=1,000 (s) | 7.65 | 3.63 | 2.1x faster |

Attribution: the tree before round 2 with only the two Lex files of round 2
swapped in (`polis/plugins/lex.py`, `polis/lex/store.py`) ran 1,000 agents
in 3.0 s (twice) and fan-out K = 1,000 in 3.5 s, so the Lex cache accounts
for the scale and fan-out gains; the Engram changes matter for agents that
search a large memory (see MEMORY.md). The paragraph above that says the
Lex prompt section was not changed describes the first round. This section
is written by hand: `bench/harnesses/report.py` regenerates this file from
its template, which does not hold it.

**Where Polis still loses.** In the tables above (Polis re-run at load 0.9,
the other frameworks from the full run, whose machine was busier, so
compare with care): AutoGen is faster at every scale (13.6 s against 34.6 s
for 10,000 agents) and fan-out size (1.46 s against 3.56 s for K = 1,000)
and uses about half the memory; AutoGen and the Agents SDK are faster per
agent run (1.28 and 2.79 ms against 4.17 ms) and AutoGen per extra step
(0.96 against 1.23 ms). Polis does more durable work per step than any of
them (a session log line per event, signed identities, leases, Engram's
episode per finished agent, the per-turn memory section), all on one event
loop.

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
  (2 s here). A task whose tool was still running when the process died
  (its side effect written, its result not yet in the session log) is
  still done twice: the successor sees a tool call without a result, gives
  it an `interrupted` result, the scripted model answers with that, the
  verifier rejects it and the task is redone. Only a tool that is
  idempotent (or reports what it already did) can close that window; no
  harness can from the outside. The first published run did not resume
  transcripts at all and redid every in-flight task (3.3 per crash).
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
