# Engram context-richness benchmark

What this measures: when knowledge is spread over thousands of agents, how
much of what one agent needs is inside its context window, under a fixed
token budget, fresh (not superseded) and not wrong (not a claim the verifier
failed). The experiment is `polis/engram_swarm.py`; the design it tests is
docs/ENGRAM.md; the harness side is the `engram` plugin
(`polis/plugins/engram.py`).

## Commands

```
python -m polis.engram_swarm --agents 1000 --json     # also run by tests/engram/test_swarm_scale.py
python -m polis.engram_swarm --agents 2000 --json
python -m polis.engram_swarm --agents 5000 --json
python -m polis.engram_swarm --agents 2000 --latency 0.25 --json   # 250 ms simulated model time per call
python -m polis.engram_crash_demo                     # crash handoff (capsule restore)
```

Defaults: seed 7, budget 1,500 tokens, K = 8 needed facts per question,
concurrency 256, teams = agents / 250 (2 to 16), questions = agents / 20,
5 % of the writers correct an earlier fact, 2 % make a wrong claim, and
min(100, agents / 20) writers increment one shared compare-and-set counter.

Machine: Intel Xeon @ 2.10 GHz, 4 vCPUs, 16 GB RAM, Linux x86_64,
CPython 3.13.18, standard library + `cryptography` only. One process, one
event loop; Engram on `mem://` with 64 shards (the plugin default for a
workspace is the local-disk store); the Polis board on SQLite in the
workspace.

## The experiment

* **Clue agents** (N): each holds one fact only its task text shows
  (a supplier's GSTIN status, a part's price, a service's dependency, an
  invoice's due date; values are random tokens such as `CACHE-b4642e`).
  Agents are split into teams; each team is one `ctx.orchestrator.run` on
  the Polis board (leases, fencing tokens, heartbeats, verifier gate, CVs).
  A clue agent calls `remember(content, key, entities)`; the fact lands in
  its run scope, versioned and compare-and-set.
* **Corrections**: 5 % of facts are corrected later by *another* agent of the
  same team (a task that depends on the original). It writes without knowing
  the version, gets the conflict with the current head, and writes again with
  that version: the old value is now stale.
* **Wrong claims**: 2 % of facts get a wrong value from an agent of *another*
  team. The verifier fails those tasks; the plugin turns the verdict into
  `record_outcome(..., passed=False)` on what the task wrote.
* **Question agents** (Q per condition): each needs K = 8 facts, all held by
  other teams, and always including at least one corrected and one wrongly
  claimed fact. The answer is read from the system prompt the agent actually
  received; we score that prompt, not a separate retrieval call.
* **Conditions** (same budget, same agents, same data):
  * `engram`: the plugin's automatic context: digests of the agent's chain
    (org > team > run > task), the best memories for its task text from
    every scope it may read (its own chain ranked higher), the records its
    interests pushed to it (it registered one interest per needed subject
    *before* any fact existed), claims about one key from several scopes
    collapsed to the most trusted, superseded versions never shown;
  * `engram_no_push`: the same without interests (pull only);
  * `engram_chain`: only the agent's own chain (digests + chain search),
    no wide search, no interests: what a strictly hierarchical memory gives;
  * `engram_no_trust`: no trust filter and no dispute collapse;
  * `flat`: one shared append-only notes list of every fact filed, the newest
    lines that fit the budget (what most multi-agent frameworks do);
  * `flat_search`: the same notes ranked by BM25 against the task text and
    packed under the budget (plain RAG over a shared log);
  * `none`: no shared memory.

Metrics: **coverage** = needed facts whose fresh value is in the context;
**stale** = of needed facts that were corrected, the share whose old value is
in the context; **wrong** = of needed facts with a failed wrong claim, the
share whose wrong value is in the context; **accuracy** = the question
agent's answers (it takes, per key, the value cited with the highest trust,
then the latest line). Context tokens: characters / 4 of the memory part of
the prompt.

## Results

<!-- swarm-bench:start -->

### Context richness (budget 1,500 tokens, K = 8)

Cells: coverage / stale / wrong / accuracy.

| condition | 1,000 agents | 2,000 agents | 5,000 agents |
|---|---|---|---|
| **engram** | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 |
| engram_no_push | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 |
| engram_chain | 0.020 / 0.000 / 0.000 / 0.020 | 0.005 / 0.000 / 0.000 / 0.005 | 0.004 / 0.000 / 0.000 / 0.004 |
| engram_no_trust | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 |
| flat (newest notes) | 0.083 / 0.000 / 0.125 / 0.083 | 0.054 / 0.022 / 0.018 / 0.054 | 0.019 / 0.021 / 0.000 / 0.019 |
| flat_search (BM25) | 1.000 / 1.000 / 1.000 / 0.757 | 1.000 / 1.000 / 1.000 / 0.752 | 0.488 / 0.449 / 0.462 / 0.399 |
| none | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |

Sample sizes (needed facts / corrected / wrongly claimed): 400 / 62 / 56 at 1,000 agents, 800 / 135 / 110 at 2,000 agents, 2,000 / 330 / 286 at 5,000 agents. Average memory context used by `engram`: 1,046, 1,086, 1,104 tokens.

### Throughput and correctness

| | 1,000 | 2,000 | 5,000 |
|---|---|---|---|
| agent runs in the harness (1) | 1,450 | 2,900 | 7,250 |
| wall time, total (s) | 50.7 | 105.4 | 351.6 |
| &nbsp;&nbsp;write phase / consolidation / answer (s) | 44.7 / 2.2 / 3.4 | 89.3 / 6.0 / 9.5 | 279.6 / 30.7 / 36.5 |
| agent runs per second | 28.6 | 27.5 | 20.6 |
| Engram records in the write phase | 4,094 | 8,188 | 20,185 |
| Engram records per second (write phase) | 92 | 92 | 72 |
| digests written by consolidation | 1,110 | 2,218 | 5,534 |
| peak agents in flight: writing / answering | 128 / 256 | 71 / 256 | 52 / 256 |
| auto-context (recall) latency p50 / p95 (ms) | 9.8 / 19.5 | 14.9 / 18.3 | 19.0 / 42.0 |
| board: tasks done / failed (= the wrong claims) | 980 / 20 | 1,960 / 40 | 4,900 / 100 |
| lost leases / stale rejections | 0 / 0 | 0 / 0 | 0 / 0 |
| CAS counter: increments = final = versions | 50 | 100 | 100 |
| CAS conflicts retried | 464 | 801 | 417 |
| peak RSS (MB) | 238 | 409 | 999 |

Run 2026-12-30T20:54:30Z on Intel(R) Xeon(R) Processor @ 2.10GHz; raw results: `bench/results/memory/swarm.json`, `swarm_latency.json`.

<!-- swarm-bench:end -->

(1) Every clue agent runs once; question agents run once per condition, and
twice in the two conditions that register interests first (distinct agents:
1,350, 2,700 and 6,750).

The CAS counter's history is exactly 1, 2, ..., n in every run: no lost and
no doubled increment, under hundreds to thousands of conflicts. Records per
second is the whole harness's rate (agents, board, verifier and memory share
one event loop), not the engine's raw write rate. Recall latency is the cost
of building one agent's automatic context (one search over every readable
scope, digests, pushes, collapse and packing), measured on the question turn.

Determinism: the data, the tasks and every policy are seeded; scheduling is
not (worker threads, the board's SQLite). Two runs of 1,000 agents with seed 7
gave the same `engram`, `engram_no_push` and `engram_no_trust` numbers, the
same CAS outcome (50 = 50 = 50) and the same board result. Where order
matters the numbers move a little: `engram_chain` coverage 0.020 vs 0.015
(which records are newest within the chain) and `flat` 0.098 vs 0.138 (which
notes are the newest), and the CAS conflict count (269 vs 256).

### Crash handoff

`python -m polis.engram_crash_demo`: a worker records steps 1 to 3 of a board
task in Engram and loses its lease (expired on the board, agent cancelled).
The plugin had checkpointed a capsule after each step that wrote and saved
one more on cancel. A second identity claims the task (fence 2); its agent's
prompt contains `restore_context(capsule)` byte for byte, the capsule's hash
is intact and its Ed25519 signature verifies against the predecessor's
session key; the successor records steps 4 and 5 only (each step exactly
once), and the predecessor's next write is refused as fenced.

## Reading the numbers

* **Cross-team knowledge is the whole problem.** `engram_chain` (an agent's
  own task, run, team and org digests plus its own chain) reaches 0.3 to 2 %
  of what it needs, because every needed fact was found by another team. A
  400-token org digest cannot hold thousands of facts; the pyramid gives the
  big picture, not the specifics.
* **Retrieval alone finds the facts but not the truth.** `flat_search`
  (BM25 over the shared log) puts the needed values in context at 1,000 and
  2,000 agents, but always next to the stale and the wrong ones (stale and
  wrong rates 1.0), so an agent picking a value is right about 78 % of the
  time. At 5,000 agents the duplicates no longer fit the budget and coverage
  falls to 47 %. Engram shows one value per key: the head of its version
  chain (corrections supersede) and, across scopes, the most trusted claim
  (failed claims lose).
* **Trust is what removes wrong claims.** Without the trust filter and the
  dispute collapse (`engram_no_trust`), every wrong claim is back in the
  context. The scripted question agent still answers correctly because the
  citation shows the lower trust (0.53 against 0.87) and it picks the more
  trusted value; a model may or may not do that, which is why the collapse is
  on by default.
* **Interests did not add coverage here.** `engram_no_push` equals `engram`:
  the wide search already finds all eight facts within the budget. Pushes
  matter when the pull misses (more needs than fit, a query that does not
  name the subject, facts that arrive while the agent works); this experiment
  does not stress that, so we report no gain.
* **Newest-notes memory collapses with scale**: 10 % at 1,000 agents, 2 % at
  5,000, as the tail that fits in 1,500 tokens becomes a smaller share of
  the log.

## Caveats (honest)

* **Scripted models.** Every agent is a real harness agent (session, tools,
  approvals, identity, board lease, verifier), but its policy is a scripted
  function. "In context" means "placed in the system prompt the agent
  received"; whether a real model uses it well is not measured here. Accuracy
  is the scripted reader's. A small real model reads Polis's and other
  harnesses' contexts in [bench/SLM.md](bench/SLM.md).
* **Hashing embedder.** Vectors come from `HashingEmbedder` (word forms, not
  meaning). The facts carry rare identifiers that lexical and entity search
  find reliably; paraphrased needs ("who supplies our packaging?") would need
  a semantic embedder, which plugs in through `CallableEmbedder`.
* **A synthetic, easy shape.** Each needed fact has a unique subject id named
  in the question. Real needs are vaguer and facts overlap; expect lower
  coverage there for every condition.
* **Single process.** The write phase is CPU-bound in one event loop (peak
  42 to 133 writing agents in flight although 256 workers exist). With real
  model latency (seconds per call) far more agents overlap; the 250 ms run
  shows the direction. The hot CAS key then limits throughput to about one
  increment per model round trip, which is inherent to compare-and-set (use
  a `counter` CRDT key for counts).
* **Benchmark settings.** The experiment disables the `lex`, `gst` and
  `telemetry` plugins (domain packs and trace files, unrelated to memory),
  raises the board lease TTL to 120 s (thousands of scripted turns share one
  loop and a small thread pool, so heartbeats can queue), sets
  `guard.max_concurrent_requests` to the concurrency, and gives each team its
  own task type (see the orchestrator note below). Consolidation runs as
  explicit ticks between phases for determinism; the plugin's background
  loop is tested separately.
* **Superlinear cost.** Write-phase time grows faster than N (36 s, 116 s,
  290 s): every search scores all vectors exactly below the index's ANN
  threshold (20,000 records), consolidating a scope scans its shard, and the
  hot counter key sees more conflicts. Consolidation of 5,000 task scopes
  took 47 s.

## Fixes made in other modules for this to scale

* `polis/engram/engine.py`: `search` passes the index a lazy trust view
  instead of `trust_map()`, which computed the trust of every record with an
  outcome on every search (linear in the number of verified records).
* `polis/engram/index.py`: `MemoryIndex.doc_freq(term)`, so the plugin can
  reduce a long task text to its rare terms before searching.
* `polis/board.py`: `Board.tasks(prefix=...)`; `polis/plugins/orchestrator.py`
  reads only its own run's rows each verifier round (it read every task on
  the board, so N concurrent runs cost N x board size per round).
* Not fixed, reported: when an orchestrator run finishes it cancels its busy
  workers after `drain_seconds`; a worker that claimed *another* run's task
  of the same type is cancelled mid-task and that task waits for its lease
  to expire. The experiment avoids it with one task type per team.
