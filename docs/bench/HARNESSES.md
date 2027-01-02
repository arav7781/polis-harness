# Polis compared with other agent harnesses

This compares what a harness itself controls: how much time and memory it
adds per agent and per step, how far it scales, how it fans out to
sub-agents, whether shared state survives many agents writing at once, what a
crash costs, and whether a frozen worker that wakes up late can overwrite
newer work. Model quality is out of scope: every framework is driven by the
same deterministic scripted model, and no model API was called (an audit hook
in every Python benchmark process refuses and records any outbound
connection, and the processes of OpenCode and DeepSeek Harness run behind a
refusing, logging proxy;
see "Network" below).

Systems: Polis, LangGraph, AutoGen, CrewAI, the OpenAI Agents SDK, OpenCode and
DeepSeek Harness (the last two driven through their official SDKs), with a
plain-asyncio loop as the floor.

This benchmark was designed by Polis's own authors, who wrote every adapter. The tables come from an independent
run ([INDEPENDENT_TEST.md](INDEPENDENT_TEST.md)). Every adapter is one
short file in `bench/harnesses/`, and corrections are welcome.

Code: `bench/harnesses/`. Raw results: `bench/results/harnesses/*.json` (the
previous run's files are kept in `bench/results/harnesses/previous/`).
Re-run: `/home/claude/benchenv/bin/python -m bench.harnesses.run_all --full`
(about an hour) or `--quick` (a few minutes); add `--frameworks opencode` to
re-run one framework and keep the others' results.

## Method

**Same model behaviour everywhere.** The user message names a task. The
model answers with one tool call `work(task, i)`, then, after the tool
result, with the final text `done <task>: <tool result>`. Each Python
framework gets this through its own documented model extension point: a
LangChain `BaseChatModel` subclass for LangGraph, a `ChatCompletionClient`
for AutoGen, a `BaseLLM` subclass for CrewAI, an `agents.Model` for the
OpenAI Agents SDK, a policy on `polis.plugins.llm_scripted` for Polis, and a
function in the plain-asyncio baseline. Model latency is
`await asyncio.sleep(latency)` inside the model call (0 ms for overhead,
50 ms for scale and fan-out, 10 ms for contention, 50 ms for crash
recovery). Every answer is checked against the expected text.

**Harnesses that need HTTP.** OpenCode and DeepSeek Harness are TypeScript
programs: they reach a model over HTTP and outside tools over MCP. They get the same behaviour from a scripted
OpenAI-compatible server on 127.0.0.1 (`http_stub.py`: the same `decide`
function, the same latency per call, plain JSON or server-sent events) and
the `work` tool from an MCP server on the same stub. So that this is not
compared only with in-process models, **Polis is also run through the same
stub** ("Polis (HTTP)": the same `Polis(profile="test")` with its
OpenAI-compatible adapter `polis.plugins.llm_openai` instead of the scripted
plugin; its tools stay in process) for overhead, scale and fan-out. The stub
is a separate process; neither its CPU nor its memory is counted for anyone.
One fix was needed on the way: the stub's listening socket at first lacked
`TCP_NODELAY` on accepted connections, which added about 40 ms to every
response whose headers and body went out separately (Nagle plus delayed
ACK); every number here is from the fixed stub.

**Each framework used the way its docs show.** Polis: `Polis(profile="test")`
(the full harness as shipped, with the scripted model instead of a network
model; agents via `ctx.agents.create(...).run()`). LangGraph:
`create_react_agent` (one compiled graph, many `ainvoke` calls). AutoGen:
`AssistantAgent` with `reflect_on_tool_use=True`, one per agent. CrewAI:
`Agent` + `Task` + `Crew`, `Crew.akickoff()`. Agents SDK: `Agent` +
`Runner.run`, tracing disabled. OpenCode: `createOpencodeServer` +
`createOpencodeClient` of `@opencode-ai/sdk` (Node, `opencode/driver.mjs`),
agents defined in the config with every built-in tool off and only the
benchmark tools on, one `session.create` + `session.prompt` per agent run.
DeepSeek Harness: `DeepSeekHarness.session().run()` of
`@deepseek-ai/dsh-sdk-client` on a new session per agent run
(`dsh/driver.mjs`), profile `sdk-minimal` (the one its own `BENCHMARK.md`
names) with its built-in tools off and only the benchmark tools on.
Concurrency is `asyncio.gather` in one Python process for the Python
frameworks; for OpenCode and DeepSeek Harness the Python worker sends the runs
to the SDK driver, and the sessions run concurrently in the one server
(runtime) process.

**One process per measurement.** Each (framework, benchmark, size) runs in a
fresh process (with its own server, runtime and stub where used), so
imports, caches and peak memory never carry over. A watchdog stops a
measurement after 10 minutes or 12 GB (counting every process the
measurement started); a framework that hits a limit is not run at larger
sizes.

## Machine and run

* CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 vCPUs), RAM 15.7 GB, Linux 6.18.44-fc-v5796
* Python 3.13.18 (CPython), one virtualenv for all frameworks
* Run started 2027-01-02 08:20:29 UTC (full mode); 1-minute load average 0.8 at the start, 0.5 at the end
* Packages: polis-harness 0.4.0, langgraph 1.3.6, langgraph-checkpoint 4.4.2, langgraph-prebuilt 1.2.0, langchain-core 1.9.8, autogen-agentchat 0.7.5, autogen-core 0.7.5, autogen-ext 0.7.5, crewai 1.15.56, openai-agents 0.20.0, openai 2.54.0, pydantic 2.14.4, matplotlib 3.11.2, psutil 7.2.2, starlette 1.11.2, uvicorn 0.58.0, httpx 0.28.1, @opencode-ai/sdk 1.19.6, opencode-ai 1.19.6, node v24.24.0, @deepseek-ai/dsh 0.4.0-rc.2, @deepseek-ai/dsh-sdk-client 0.4.0-rc.2, node (dsh) v24.24.0

One measurement after the other, with nothing else running on the machine. (A paused process of the tester held 0.6 GB of memory.)

## 1. Overhead per agent run and per step

![overhead](overhead.png)

| framework | agent run, median (ms) | agent run, p95 (ms) | per extra step (ms) | 10-tool run, median (ms) | wrong answers |
|---|---|---|---|---|---|
| Polis | 3.494 | 4.513 | 1.215 | 14.43 | 0 |
| Polis (core bundle only) | 1.183 | 1.455 | 0.780 | 8.20 | 0 |
| Polis (HTTP) | 6.465 | 8.204 | 2.834 | 31.97 | 0 |
| LangGraph | 4.692 | 5.880 | 2.929 | 31.05 | 0 |
| AutoGen | 1.176 | 1.509 | 0.810 | 8.47 | 0 |
| CrewAI | 25.309 | 29.115 | 3.842 | 59.89 | 0 |
| OpenAI Agents SDK | 2.709 | 2.919 | 2.026 | 20.94 | 0 |
| OpenCode | 48.605 | 70.644 | 19.120 | 220.68 | 0 |
| DeepSeek Harness | 25.306 | 32.405 | 9.398 | 109.88 | 0 |
| Plain asyncio | 0.014 | 0.019 | 0.008 | 0.08 | 0 |

300 sequential 1-tool runs and 100 10-tool runs per framework, after 10 warm-up runs, model latency 0 ms. An agent run is model call, tool call, model call. Per extra step = (median 10-tool run - median 1-tool run) / 9.

## 2. Scale: N concurrent agents

![scale wall time](scale_wall_time.png)

![scale memory](scale_memory.png)

Each agent: 2 model calls of 50 ms and 1 tool call; all N start at once.
With no overhead at all, N agents would take 0.1 s whatever N is; the
plain-asyncio row shows how close a bare event loop gets. Peak RSS is the
Python process for the Python frameworks, and the server (runtime) plus its
SDK driver for OpenCode and DeepSeek Harness.

**Wall time (s): median of the passes, fastest and slowest in brackets**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 0.13 (0.13-0.15) | 0.40 (0.35-0.45) | 3.31 (2.95-3.79) | 16.10 (15.14-18.21) | 33.22 (33.09-36.71) |
| Polis (HTTP) | 0.15 (0.15-0.16) | 0.57 (0.56-0.62) | 5.23 (4.66-5.45) | 23.60 (22.25-26.59) | 50.21 (47.11-55.28) |
| LangGraph | 0.14 (0.14-0.15) | 0.44 (0.43-0.45) | 3.76 (3.70-4.19) | 28.36 (27.53-29.51) | 61.15 (59.49-63.95) |
| AutoGen | 0.11 (0.11-0.11) | 0.18 (0.18-0.20) | 1.01 (0.95-1.35) | 6.39 (5.81-7.70) | 14.52 (13.51-15.51) |
| CrewAI | 0.39 (0.33-0.45) | 3.73 (3.27-4.07) | 51.33 (44.70-52.74) | 574.45 | stopped: over 10 min |
| OpenAI Agents SDK | 0.13 (0.13-0.13) | 0.31 (0.29-0.33) | 2.87 (2.58-3.52) | 24.68 (20.88-27.90) | 50.02 (47.47-50.12) |
| OpenCode | 1.60 (1.11-2.56) | 11.73 (10.45-11.86) | 51.17 (50.48-53.26) | 195.84 (185.53-202.45) (0 failed, 3993 wrong) | 337.13 (323.15-408.21) (2134 failed, 7777 wrong) |
| DeepSeek Harness | 0.32 (0.30-0.38) | 1.94 (1.88-1.96) | 15.22 (15.19-17.68) | 132.67 (130.74-154.70) | 488.82 (474.76-495.58) (4520 failed, 1581 wrong) |
| Plain asyncio | 0.10 (0.10-0.10) | 0.10 (0.10-0.10) | 0.12 (0.12-0.12) | 0.19 (0.19-0.20) | 0.34 (0.31-0.42) |

**Throughput (agent runs per second)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 74 | 253 | 302 | 311 | 301 |
| Polis (HTTP) | 65 | 177 | 191 | 212 | 199 |
| LangGraph | 69 | 225 | 266 | 176 | 164 |
| AutoGen | 88 | 545 | 993 | 783 | 688 |
| CrewAI | 26 | 27 | 19 | 9 | stopped: over 10 min |
| OpenAI Agents SDK | 77 | 323 | 348 | 203 | 200 |
| OpenCode | 6 | 9 | 20 | 26 (0 failed, 3993 wrong) | 30 (2134 failed, 7777 wrong) |
| DeepSeek Harness | 31 | 52 | 66 | 38 | 20 (4520 failed, 1581 wrong) |
| Plain asyncio | 99 | 960 | 8,187 | 26,239 | 29,685 |

**Peak RSS of the process (MB)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 47 | 53 | 99 | 293 | 532 |
| Polis (HTTP) | 52 | 60 | 109 | 318 | 577 |
| LangGraph | 83 | 88 | 144 | 401 | 726 |
| AutoGen | 52 | 55 | 81 | 207 | 358 |
| CrewAI | 126 | 139 | 276 | 874 | stopped: over 10 min |
| OpenAI Agents SDK | 118 | 123 | 170 | 374 | 631 |
| OpenCode | 651 | 764 | 1,796 | 6,783 (0 failed, 3993 wrong) | 10,904 (2134 failed, 7777 wrong) |
| DeepSeek Harness | 242 | 347 | 864 | 2,410 | 3,153 (4520 failed, 1581 wrong) |
| Plain asyncio | 28 | 28 | 28 | 45 | 66 |

**Peak RSS growth per agent (KB)**

| framework | N=10 | N=100 | N=1,000 | N=5,000 | N=10,000 |
|---|---|---|---|---|---|
| Polis | 53.6 | 67.9 | 53.9 | 50.6 | 49.8 |
| Polis (HTTP) | 106.4 | 91.2 | 58.7 | 54.8 | 53.9 |
| LangGraph | 54.8 | 62.1 | 63.6 | 65.3 | 65.9 |
| AutoGen | 22.8 | 28.4 | 29.7 | 31.6 | 31.3 |
| CrewAI | 104.8 | 155.2 | 156.5 | 153.5 | stopped: over 10 min |
| OpenAI Agents SDK | 32.0 | 50.5 | 53.4 | 52.6 | 52.5 |
| OpenCode | 6,868.8 | 1,970.1 | 1,287.0 | 1,273.9 (0 failed, 3993 wrong) | 1,062.7 (2134 failed, 7777 wrong) |
| DeepSeek Harness | 2,846.4 | 1,332.7 | 662.5 | 449.2 | 300.6 (4520 failed, 1581 wrong) |
| Plain asyncio | 385.6 | 40.1 | 4.2 | 4.4 | 4.3 |

Failed or wrong agent runs over every completed size and framework: 20005.

## 3. Fan-out and fan-in

![fanout](fanout.png)

One parent: a planning turn, then K sub-agents (each 2 model calls of 50 ms
plus a tool call), then a merge turn. Idioms: Polis `fan_out` tool
(subagents service, concurrency set to K); LangGraph `Send` map-reduce with
an `operator.add` reducer; AutoGen parallel tool calls, each running a
child `AssistantAgent`; Agents SDK agents-as-tools (`Agent.as_tool`), K
calls in one turn; CrewAI `Crew.akickoff_for_each`; OpenCode's `task` tool
(K calls in one turn, each a child session of a `mode: subagent` agent);
DeepSeek Harness's `subagent` tool (K calls in one turn; it returns at once and
each finished child reports back in a message, which starts another parent
turn; `maxActiveSubagents` raised from 8 to K); plain `asyncio.gather`. Correct = all K expected child answers returned,
nothing else.

| framework | K=10 | K=100 | K=1,000 |
|---|---|---|---|
| Polis | 0.26 s (0.26-0.26) | 0.58 s (0.56-0.63) | 3.98 s (3.85-4.11) |
| Polis (HTTP) | 0.29 s (0.28-0.29) | 0.76 s (0.74-0.81) | 6.12 s (6.01-6.42) |
| LangGraph | 0.26 s (0.26-0.27) | 0.67 s (0.65-0.74) | 5.12 s (4.84-5.56) |
| AutoGen | 0.22 s (0.22-0.22) | 0.34 s (0.31-0.35) | 1.56 s (1.40-1.57) |
| CrewAI | 0.63 s (0.60-0.64) | 4.23 s (3.82-4.24) | 54.63 s (53.99-55.30) |
| OpenAI Agents SDK | 0.25 s (0.25-0.26) | 0.48 s (0.45-0.53) | 4.01 s (3.66-4.03) |
| OpenCode | 1.80 s (1.68-1.81) | 12.78 s (12.62-13.96) | 65.80 s (61.68-67.41) |
| DeepSeek Harness | 0.61 s (0.55-0.68) | 2.95 s (2.89-3.12) | failed: RuntimeError: dsh: pi-ai detected context overflow |
| Plain asyncio | 0.20 s (0.20-0.20) | 0.20 s (0.20-0.21) | 0.23 s (0.22-0.23) |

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
* CrewAI, Agents SDK, OpenCode, DeepSeek Harness, plain asyncio: no shared-state primitive for
  concurrent agents, so the best is an application lock inside one tool
  (`threading.Lock` for CrewAI, `asyncio.Lock` for the others; the tools of
  OpenCode and DeepSeek Harness are the MCP tools of the stub, which hold the
  value and the lock).
  That row measures the application's lock, not the framework.

| framework | mode | shared state used | N | final counter | lost updates | writes refused (agent told) | wall time / note |
|---|---|---|---|---|---|---|---|
| Polis | naive | Engram LWW key (blind write) | 100 | 1 | 99 | 0 | 0.5 s |
| Polis | naive | Engram LWW key (blind write) | 1,000 | 1 | 999 | 0 | 4.7 s |
| Polis | cas_noretry | Engram CAS key, no retry | 100 | 1 | 99 | 99 | 0.4 s |
| Polis | cas_noretry | Engram CAS key, no retry | 1,000 | 1 | 999 | 999 | 4.4 s |
| Polis | crdt | Engram CRDT counter + set | 100 | 100 | 0 | 0 | 0.6 s |
| Polis | crdt | Engram CRDT counter + set | 1,000 | 1,000 | 0 | 0 | 7.8 s |
| Polis | cas_retry | Engram CAS key + retry on conflict | 100 | 100 | 0 | 4,950 | 38.1 s |
| Polis | board_cas | board memory CAS + retry | 100 | 100 | 0 | 2,424 | 17.6 s |
| LangGraph | naive | InMemoryStore get/put (no CAS) | 100 | 1 | 99 | - | 0.7 s |
| LangGraph | naive | InMemoryStore get/put (no CAS) | 1,000 | 1 | 999 | - | 6.7 s |
| LangGraph | lastvalue | LastValue channels (default) | 100 | - | error raised | - | InvalidUpdateError: At key 'counter': Can receive only one value per s |
| LangGraph | lastvalue | LastValue channels (default) | 1,000 | - | error raised | - | InvalidUpdateError: At key 'counter': Can receive only one value per s |
| LangGraph | reducer | state reducers (operator.add) on Send branches | 100 | 100 | 0 | - | 0.0 s |
| LangGraph | reducer | state reducers (operator.add) on Send branches | 1,000 | 1,000 | 0 | - | 0.3 s |
| AutoGen | naive | shared Python object | 100 | 1 | 99 | - | 0.4 s |
| AutoGen | naive | shared Python object | 1,000 | 1 | 999 | - | 3.8 s |
| AutoGen | memory | ListMemory.add (append-only) | 100 | 100 | 0 | - | 0.3 s |
| AutoGen | memory | ListMemory.add (append-only) | 1,000 | 1,000 | 0 | - | 1.9 s |
| CrewAI | naive | shared dict | 100 | 1 | 99 | - | 3.7 s |
| CrewAI | naive | shared dict | 1,000 | 1 | 999 | - | 52.7 s |
| CrewAI | lock | threading.Lock (application code) | 100 | 100 | 0 | - | 3.1 s |
| CrewAI | lock | threading.Lock (application code) | 1,000 | 1,000 | 0 | - | 43.7 s |
| OpenAI Agents SDK | naive | shared run context | 100 | 1 | 99 | - | 0.4 s |
| OpenAI Agents SDK | naive | shared run context | 1,000 | 1 | 999 | - | 5.0 s |
| OpenAI Agents SDK | lock | asyncio.Lock (application code) | 100 | 100 | 0 | - | 0.2 s |
| OpenAI Agents SDK | lock | asyncio.Lock (application code) | 1,000 | 1,000 | 0 | - | 3.2 s |
| OpenCode | naive | MCP tool on a shared value (no lock) | 100 | 7 | 93 | - | 16.0 s |
| OpenCode | naive |  | 1000 | failed | RuntimeError: opencode: Internal Server Error: Internal Serv |  |  |
| OpenCode | lock | asyncio.Lock in the MCP tool (application code) | 100 | 100 | 0 | - | 14.0 s |
| OpenCode | lock | asyncio.Lock in the MCP tool (application code) | 1,000 | 1,000 | 0 | - | 60.1 s |
| DeepSeek Harness | naive | MCP tool on a shared value (no lock) | 100 | 1 | 99 | - | 2.8 s |
| DeepSeek Harness | naive | MCP tool on a shared value (no lock) | 1,000 | 1 | 999 | - | 24.1 s |
| DeepSeek Harness | lock | asyncio.Lock in the MCP tool (application code) | 100 | 100 | 0 | - | 2.2 s |
| DeepSeek Harness | lock | asyncio.Lock in the MCP tool (application code) | 1,000 | 1,000 | 0 | - | 17.1 s |
| Plain asyncio | naive | none (dict) | 100 | 1 | 99 | - | 0.0 s |
| Plain asyncio | naive | none (dict) | 1,000 | 1 | 999 | - | 0.1 s |
| Plain asyncio | lock | asyncio.Lock (application code) | 100 | 100 | 0 | - | 0.0 s |
| Plain asyncio | lock | asyncio.Lock (application code) | 1,000 | 1,000 | 0 | - | 0.0 s |

## 5. Crash recovery

![crash recovery](crash_recovery.png)

A 200-task job (each task one agent run whose tool writes one fsynced line
to a side-effect log) runs in its own process group; the whole group (the
job and anything it started) is killed with SIGKILL when 100 side effects
are logged, then the same command is started again. "Done twice" counts
tasks whose side effect ran more than once (a real agent would have, say,
sent the e-mail twice). Recovery used:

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
* OpenCode: its own session storage on disk (every message, tool call and
  tool result). It has no notion of a job, so, as for LangGraph, the job
  decides per task on restart (`crashjob.opencode_job`): a session whose
  last assistant message finished with text is done; one whose tool call
  completed but has no answer is continued with a new prompt in the same
  session; anything else is started again in a new session.
* DeepSeek Harness: its own session files (JSONL, the profile's default). Same
  rule as OpenCode (`crashjob.dsh_job`): a session whose file ends in a final
  answer is done; one whose tool result is on disk but has no answer is resumed
  with the SDK's `resumeSession` and a new prompt; anything else starts again.
* AutoGen, CrewAI, Agents SDK, plain: no built-in durable execution for a
  job of many tasks (AutoGen's `save_state` and the Agents SDK's Sessions
  persist one conversation; CrewAI 1.15 has crew checkpoints, which we did
  not test), so the restart runs the whole job again.

| framework | recovery used | no-crash run (s) | side effects at kill | tasks lost | tasks done twice | all answers right | restart to finish (s) | total with crash (s) |
|---|---|---|---|---|---|---|---|---|
| Polis | board + leases (SQLite), lease_ttl 2 s; run_task resumes the dead holder's session log | 6.6 (6.5-6.6) | 100 | 0 | 0.3 (0.0-1.0) | 3/3 | 3.4 (3.3-3.5) | 6.6 (6.6-6.8) |
| LangGraph | checkpointer, one thread per task (file-backed InMemorySaver, see lg_filesaver.py) | 7.2 (6.9-7.5) | 100 | 0 | 0.3 (0.0-1.0) | 3/3 | 4.2 (4.1-4.5) | 8.1 (7.8-8.5) |
| AutoGen | none built in for a job (save_state/load_state is per agent conversation): rerun | 5.9 (5.8-5.9) | 100 | 0 | 100.0 | 3/3 | 5.8 (5.8-5.9) | 8.9 (8.8-8.9) |
| CrewAI | none used (crew checkpoints exist in 1.15 but were not tested here): rerun | 9.7 (9.2-9.9) | 100 | 0 | 100.0 | 3/3 | 9.6 (9.5-9.8) | 15.1 (14.6-15.9) |
| OpenAI Agents SDK | none built in for a job (Sessions keep conversation history): rerun | 7.9 (7.7-8.1) | 100 | 0 | 100.0 | 3/3 | 8.1 (7.8-8.5) | 13.0 (12.6-13.4) |
| OpenCode | OpenCode's session storage (on disk); app resumes each task's session (continue, or start again) | 22.5 (21.8-23.0) | 100 | 0 | 3.0 | 3/3 | 13.6 (12.9-14.3) | 27.0 (26.3-27.4) |
| DeepSeek Harness | DeepSeek Harness's session logs (JSONL on disk); app resumes each task's session (continue, or start again) | 11.5 (11.5-11.5) | 100 | 0 | 2.0 (1.0-4.0) | 3/3 | 7.2 (7.0-7.4) | 13.3 (12.9-13.6) |
| Plain asyncio | none: rerun | 5.3 (5.2-5.3) | 100 | 0 | 100.0 | 3/3 | 5.3 (5.2-5.3) | 7.9 (7.8-7.9) |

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
* OpenCode: no task ownership across workers (one server owns its sessions; two clients prompting the same session are not fenced); an app behaves like the plain baseline.
* DeepSeek Harness: no task ownership across workers (a session belongs to one runtime process and has a lock file, but a task has no lease or fencing); an app behaves like the plain baseline.

## 7. Model over HTTP: Polis, OpenCode and DeepSeek Harness on the same stub

The rows that matter for comparing these harnesses, side by side (all from the
tables above):

| system | agent run, median (ms) | per extra step (ms) | 1,000 agents (s) | 10,000 agents (s) | peak RSS at 1,000 (MB) | fan-out K=1,000 (s) |
|---|---|---|---|---|---|---|
| Polis | 3.49 | 1.22 | 3.31 | 33.22 | 99 | 3.98 |
| Polis (HTTP) | 6.46 | 2.83 | 5.23 | 50.21 | 109 | 6.12 |
| OpenCode | 48.61 | 19.12 | 51.17 | 337.13 | 1,796 | 65.80 |
| DeepSeek Harness | 25.31 | 9.40 | 15.22 | 488.82 | 864 | - |

Requests the stub answered in the 1,000-agent run: Polis (HTTP): 2,002 model requests for 1,000 agents (one warm-up agent included); OpenCode: 2,002 model requests, 1,001 MCP tool calls for 1,000 agents (one warm-up agent included); DeepSeek Harness: 2,002 model requests, 1,001 MCP tool calls for 1,000 agents (one warm-up agent included).

## Network

* Python processes (every framework, the stub): outbound connections refused by the audit hook: none attempted.
* OpenCode (server and SDK driver, 15 starts recorded): requests the refusing proxy received: `CONNECT registry.npmjs.org:443` (15 of 15 starts). Non-loopback sockets seen by the sampler: none.
  The registry request is OpenCode installing `@opencode-ai/plugin` into its config directory when it loads its config ("background dependency install" in its log); no setting turns it off in 1.19.6. It was refused, OpenCode logged the failure and carried on.
* DeepSeek Harness (server and SDK driver, 15 starts recorded): requests the refusing proxy received: none. Non-loopback sockets seen by the sampler: none.

## What we changed in Polis, and why

| Polis, full stack | first published run | old code, paired | new code, paired | change (paired) | this run (tables above) | change vs first run |
|---|---|---|---|---|---|---|
| agent run, median (ms) | 11.01 | 12.48 | 5.65 | 2.2x faster | 3.49 | 3.2x faster |
| per extra step (ms) | 4.28 | 4.22 | 1.43 | 2.9x faster | 1.22 | 3.5x faster |
| 10-tool run, median (ms) | 49.5 | 50.5 | 18.5 | 2.7x faster | 14.4 | 3.4x faster |
| 1,000 agents at once (s) | 12.85 | 12.63 | 9.10 | 1.4x faster | 3.31 | 3.9x faster |
| 5,000 agents at once (s) | 55.45 | 59.34 | 41.88 | 1.4x faster | 16.10 | 3.4x faster |
| 10,000 agents at once (s) | 95.46 | 124.51 | 84.76 | 1.5x faster | 33.22 | 2.9x faster |
| peak RSS, 10,000 agents (MB) | 564 | 618 | 672 | +9% | 532 | -6% |
| fan-out K=100 (s) | 1.27 | 1.24 | 0.95 | 1.3x faster | 0.58 | 2.2x faster |
| fan-out K=1,000 (s) | 18.38 | 16.77 | 8.11 | 2.1x faster | 3.98 | 4.6x faster |
| crash: tasks done twice | 3.3 | 3.3 | 0.3 | -3.0 | 0.3 | -3.0 |
| crash: restart to finish (s) | 3.4 | 3.5 | 3.4 | 1.0x faster | 3.4 | 1.0x faster |

For reference, the core bundle alone (agent loop, session log, tools, no Polis bundle) takes 1.18 ms per agent run in this run.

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

Costs of round 1: peak memory at 10,000 agents was about 9% higher in its
paired run. The session handle cache keeps one open file per live session
(about 1 KB of Python objects each, plus the kernel's file entry) instead of
reopening files, and agents progress faster, so more of them are in flight
at once; the memory each finished agent leaves behind is the same as before
(measured with `tracemalloc` at 2,000 agents: 30 KB per agent old, 31 KB
new).

What round 1 did not change: the Lex prompt section, then the largest
single cost left (round 2 below), and Engram's engine, which spends about
1 ms of CPU per finished agent on its episode record (hashing, signing,
indexing). We kept one durable write per session event rather than
deferring writes past the point where listeners see the event. Everything
runs in one Python process, so all of this CPU is serialised by the GIL;
more processes (the board server already supports them) is the way past it.

## Round 2: the Lex prompt cache, cheaper access checks

Round 2 was about the memory layer (see [GOAL.md](GOAL.md), "Round 2"), but
two of its changes are on the harness path every agent takes:

* **The Lex prompt section no longer searches on every agent's first turn.**
  `LexStore.search` depends only on the query tokens that some definition is
  indexed under, and on the store. The section now keeps its hits per
  (those tokens, `LexStore.generation()`), a counter in the database moved
  in the same transaction as every write that can change a search result (a
  definition, a state, feedback, a verdict on a task that used a
  definition), in this process or another. Agents whose tasks differ only in
  ids and numbers share one search, agents that start together wait for the
  same in-flight search, and a task with no word Lex knows costs no search
  and no hop to a worker thread. The text is the same as a direct render
  (tested). Measured on the section alone, 300 agents started together:
  5.9 ms of CPU per agent before, 0.10 ms after (10.1 and 0.06 ms with a GST
  task text).
* **Engram's read filter is a dictionary lookup per scope.** The automatic
  context passes the scopes an agent may read as a search filter; the engine
  re-checked each one with `AccessPolicy.can_read` (a capability match) on
  every search, and the index looked each candidate's scope up in that list
  with `list.index`. `AccessPolicy.readable` now memoises read decisions
  per capability set, the engine filters hits by the allowed set, and the
  filter no longer doubles as the index's scope-proximity chain
  (`Query.chain`).

**Paired before/after** (`bench/results/harnesses/polis_round2_paired.json`:
the tree before round 2 and the tree after it, each with its own benchmark
workers, interleaved measurement by measurement, two repetitions each in
alternating order):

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

Measured 2026-12-30 20:18:51 UTC to 2026-12-30 20:25:38 UTC; 1-minute load average 0.5 at the start and 2.5 at the end (the memory benchmarks shared the machine), so read the ratios rather than the absolute times.

Attribution: the tree before round 2 with only the two Lex files of round 2
swapped in (`polis/plugins/lex.py`, `polis/lex/store.py`) ran 1,000 agents
in 3.0 s (twice) and fan-out K = 1,000 in 3.5 s, so the Lex cache accounts
for the scale and fan-out gains; the Engram changes matter for agents that
search a large memory (see MEMORY.md).

## Where Polis loses in this run

Generated from the results files of this run:

* **agent run, median**: Polis 3.49 ms; faster: AutoGen 1.18 ms, OpenAI Agents SDK 2.71 ms.
* **per extra step**: Polis 1.22 ms; faster: AutoGen 0.81 ms.
* **1,000 agents at once**: Polis 3.31 s; faster: AutoGen 1.01 s, OpenAI Agents SDK 2.87 s.
* **5,000 agents at once**: Polis 16.10 s; faster: AutoGen 6.39 s.
* **10,000 agents at once**: Polis 33.22 s; faster: AutoGen 14.52 s.
* **peak memory, 10,000 agents**: Polis 532 MB; less: AutoGen 358 MB.
* **fan-out K=100**: Polis 0.58 s; faster: AutoGen 0.34 s, OpenAI Agents SDK 0.48 s.
* **fan-out K=1,000**: Polis 3.98 s; faster: AutoGen 1.56 s.

The plain-asyncio baseline (no framework) is faster than every harness on every timing and is left out of this list. Polis does more durable work per step than any of the others (a session log line per event, signed identities, leases, Engram's episode per finished agent, the per-turn memory section), all on one event loop.

## Which "DeepSeek Harness" this is

The rows are the official project, deepseek-ai/deepseek-harness (GitHub search API: owner deepseek-ai, an Organization; language TypeScript; licence MIT; homepage https://deepseek.com/harness): the npm packages `@deepseek-ai/dsh` 0.4.0-rc.2 (repository git+https://github.com/deepseek-ai/deepseek-harness.git (apps/cli)) and `@deepseek-ai/dsh-sdk-client` 0.4.0-rc.2, pinned in `bench/harnesses/dsh/`. They need Node `^24.22.3 || >=26.13.1`; we ran them on v24.24.0.

**PyPI's `deepseek-harness` 0.3.1 is something else**: its URLs point to `https://github.com/HenryZ838978/deepseek-harness` (a personal account, not the `deepseek-ai` organisation) and it describes itself as "Protocol-aware client for DeepSeek V4-Pro / V4-Flash / Vision. Survives the 16 documented quirks; ships the cache discount; multimodal contract per spec/07.", a client for the DeepSeek API. It was not installed.

## Caveats

* **Harness only.** The model is a script, so the numbers are what each
  framework adds around model calls. With real models (hundreds of ms to
  seconds per call) these overheads matter less for one agent and more for
  thousands of agents sharing one machine.
* **One process, one event loop.** The Python frameworks are not designed
  for 5,000 or 10,000 agents in one Python process; they scale out with
  more processes or a server (for example LangGraph Platform or AutoGen's
  distributed runtime), which we did not test. OpenCode and DeepSeek Harness ran as one server process each. The scale numbers say what one process does, nothing more.
* **OpenCode and DeepSeek Harness are coding-agent runtimes, not multi-agent
  frameworks**, and neither was built for thousands of concurrent sessions in
  one process. OpenCode is built for a person (or a program) working in a repository through a few
  sessions: its system prompt, its session storage (every message part
  persisted), its file watcher and its tools are for coding. We measured
  what it can do here (sessions, prompts, tool calls through MCP, many
  concurrent sessions, sub-agents through `task`, its session storage for
  crash recovery) through its official SDK; it has no shared-state primitive
  and no task ownership. The rows of both include the HTTP and MCP round trips
  (every tool call is an MCP request) that the in-process rows do not pay;
  "Polis (HTTP)" shows what the model hop alone costs Polis. The run time
  also includes the hop from the Python worker to the SDK driver (one line
  on a pipe each way). DeepSeek Harness is a release candidate (0.4.0-rc.2),
  with every tool of its own turned off here.
  Packages: `@opencode-ai/sdk` 1.19.6 (maintainers adamelmore, thdxr) and `opencode-ai` 1.19.6 (maintainer thdxr; published by GitHub Actions (npm trusted publishing, OIDC)). Neither declares a repository on npm, so we checked the source: GitHub: anomalyco/opencode, 'The open source coding agent', homepage https://opencode.ai, MIT (the project's current organisation; the brief's github.com/sst/opencode could not be fetched through this machine's proxy); anomalyco/opencode tag v1.19.6: packages/sdk/js/package.json is @opencode-ai/sdk 1.19.6 and packages/opencode/package.json is opencode 1.19.6 (bin opencode); the same npm account thdxr maintains @opencode/sdk and @opencode/cli 2.7.0, whose repository field is git+https://github.com/anomalyco/opencode.git. The project's dev branch now publishes @opencode/sdk and @opencode/cli (2.7.0); the brief named @opencode-ai/sdk and opencode-ai, whose latest is 1.19.6 (2026-11-17), so those were used.
* **Polis is measured with its full default stack** (`profile="test"`: a
  durable JSONL session log per agent, Engram memory and its per-turn
  context section, approvals, guard, compaction, telemetry). LangGraph runs
  without a checkpointer in benchmarks 1-4 (its default), so Polis does
  durable work per step that LangGraph skips. The "Polis (core bundle
  only)" row in benchmark 1 shows the agent loop without the Polis bundle.
* **Polis (HTTP) raises one setting**: `llm_openai`'s `max_concurrency`
  (the size of its request thread pool, default 64) is 512, so 10,000
  agents are not held to 64 requests in flight; the HTTP clients of OpenCode and
  DeepSeek Harness have no such limit.
* **CrewAI's throughput stays low at every N** (its agents barely overlap
  under `asyncio.gather` with `Crew.akickoff`), and its time grows faster
  than N. We did not profile why. CrewAI also logs a token-count notice per
  call, which we silenced.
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
  harness can from the outside. OpenCode has the same window (the job
  starts such a task again, since its tool call never completed).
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
