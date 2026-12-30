# Testing Polis

Polis promises that many agents can share a board and a memory without
losing or corrupting work, through crashes, freezes and restarts. Example
tests alone cannot back that promise up, so the suite has five layers:

| layer | where | what it checks | runs |
|---|---|---|---|
| unit and integration | `tests/` (outside `property/`, `chaos/`) | every module's documented behaviour, one example at a time | every `pytest` |
| property-based | `tests/property/` | laws that must hold for *any* input (CRDT merges, HLC order, recall budgets, Lex safety, flow ordering, the vault) | every `pytest` (small), CI with 500 examples |
| model-based | `tests/property/test_storage_props.py`, `test_engine_model.py`, `test_board_props.py` | random sequences of operations, crashes and restarts compared step by step with a small reference model | as above |
| chaos | `tests/chaos/` | real processes killed with SIGKILL, frozen with SIGSTOP and restarted, then audited | only on request (`-m chaos`), nightly in CI |
| scale | `tests/engram/test_swarm_scale.py`, `tests/studio/test_executor.py`, `tests/studio/test_api.py` | 1,000 agents sharing Engram; 2,000-item swarms with bounded concurrency | every `pytest` |

No test makes a network call outside localhost or calls a paid model: model
calls are stubbed (`polis.gst.reconcile`, the fake providers in the Studio
tests).

## Running the tests

```bash
pip install -e ".[dev,studio]"

pytest                                   # the default suite: unit, integration, scale, property (small)
pytest --cov=polis --cov-branch          # the same, with branch coverage
HYPOTHESIS_PROFILE=ci pytest tests/property      # 500 examples per property / state machine
HYPOTHESIS_PROFILE=deep pytest tests/property    # 2,000 examples, a long local soak
pytest -m chaos tests/chaos              # chaos, 10 seeds per test
POLIS_CHAOS_SEEDS=50 POLIS_CHAOS_REPORT=chaos.jsonl pytest -m chaos tests/chaos -n 2
python -m tests.chaos.report chaos.jsonl # summary of a chaos run
```

Hypothesis profiles live in `tests/property/conftest.py`: `default` (100
examples, 40 steps per state-machine run), `ci` (500 / 50) and `deep`
(2,000 / 80). When a property fails, hypothesis prints the shrunk failing
case and a `@reproduce_failure` line to replay it.

Chaos tests are skipped unless `-m chaos` is given (or `POLIS_CHAOS=1`), so
a plain `pytest` never starts worker processes. `POLIS_CHAOS_SEEDS` sets the
seeds per test (default 10) and `POLIS_CHAOS_STALL` how many seconds a month
of work may take before the board test calls it stuck (default 120).

Timings on a 4-core Linux VM, Python 3.13: the default suite (1,098 tests)
takes 2 min 40 s, or 4 min 20 s with branch coverage; the property suite
with the `ci` profile 2 min; 50 chaos seeds per test with `-n 2` 4 min 40 s.

## Property and model-based tests

**Engram storage** (`test_storage_props.py`). A state machine drives a
`ShardedLogStore` (2 shards, memtable flush every 5 records, compaction into
4-record segments) over a `MemoryBackend` with appends of 1-3 record
batches, flushes, syncs, compactions with and without a drop predicate,
clean reopens, crashes (`MemoryBackend.crash`, keeping 0-64 bytes of the
unsynced tail to simulate torn writes) and random garbage after a WAL's
last frame. It runs once per durability mode and checks after every step:

* `sync` and `group`: every acknowledged record survives every crash;
* `none`: a crash keeps the durable records plus a whole-batch prefix of the
  rest, so a batch is atomic and no torn or invented record is ever visible;
* seqs are assigned gap-free, never reused (not even after compaction drops
  the newest record), and `last_seq` stays the highest acknowledged seq;
* `scan`, `scan(since)`, `get` and `by_key` chains agree with the model, and
  every segment passes its CRC check after compaction.

The same operations (without crashes) also run on `LocalBackend` and on
`ObjectBackend` over `FakeObjectClient` with a fresh cache directory after
every reopen, and the frame reader is fuzzed with truncated and bit-flipped
WAL bytes: it never returns a frame that was not written.

**Engram engine** (`test_engine_model.py`). A state machine runs
compare-and-set writes (with correct and stale `expected`), LWW, counter
and observed-remove-set writes, unkeyed fenced writes for two tasks,
working memory with a TTL, `forget`, clock advances, `compact`, clean
reopens and crashes against an `Engram` and against a reference model
written from docs/ENGRAM.md. After every step `head`, `head(as_of_hlc)`,
`value`, `value(as_of_hlc)`, `history`, `fence_of`, the `Conflict` /
`Fenced` / merge-mode errors and the OR-set `observed` lists must agree,
and on every reopen the rebuilt catalog's counters (`stats`, `scopes`) must
equal the live ones.

**CRDTs and the clock** (`test_crdt_hlc_props.py`). For LWW, counter and
OR-set values: merge (union of record sets) is commutative, associative and
idempotent; any delivery order gives the same value; an add the remover
never observed survives. HLC: under any mix of ticks (with the wall clock
jumping backwards) and observed remote timestamps, every timestamp is later
than the previous one and than everything observed, and string order equals
clock order. Whole replicas: records written on two nodes and ingested into
two more in different orders, with duplicates, give identical values.

**Recall packing** (`test_recall_props.py`). For any candidates, digests,
budget, MMR lambda, trim length and digest share: tokens never exceed the
budget, the context is at most 4 characters per token, digests come first
in the order given, no record appears twice and `dropped` counts the rest.

**Board leases and fencing** (`test_board_props.py`). Three workers claim,
heartbeat and submit with current and stale leases (including leases from
an epoch that died when the identity was woken again), time advances across
lease boundaries (4.9 s, exactly 5 s, 5.1 s for a 5 s TTL), the reaper runs
and the verifier settles tasks as passed or failed, in any order. A model
predicts every outcome. Invariants: at most one live holder per task; every
claim raises the fence by exactly one; a stale fence, an expired lease or a
dead epoch is never accepted; accepted fences only go up; the stored result
is the one committed under the last accepted fence; at the end every task
is done exactly once. A second property checks that routing never starves
a task on an agent that does not claim it.

**Lex expressions** (`test_lex_expr_props.py`). Expressions generated from
a grammar that mixes the safe subset with attack shapes (dunder names and
fields, method calls, lambdas, f-strings, walrus, star-unpacking, huge
powers and repetitions, catastrophic regexes), known sandbox escapes and
random text: `parse` and `evaluate` raise nothing but `ExprError`, return
only plain data, never mutate the environment and never touch a Python
attribute of an object in it.

**Studio** (`test_studio_props.py`). Random DAGs of valid steps (in random
node order) validate and `order` is a topological order; adding any cycle
is always rejected with a loop error; `render` raises only `TemplateError`
on random templates and contexts and keeps the shape of dicts and lists.
The vault round-trips any secrets, a wrong key never decrypts, the
ciphertext (base64 or raw) and the file never hold a secret in the clear,
an entry moved under another name does not decrypt (the name is the AEAD
associated data) and key rotation keeps the secrets and drops the old key.

**Board server** (`test_server_props.py`). Random JSON, garbage lines,
envelopes with any one field tampered and bad wake tickets get `ok: false`
from a real socket server, which keeps running and leaves the board alone;
the real client round-trips a claim, heartbeat, submit and duplicate submit,
and a second wake of the identity kills the first session's epoch.

## Chaos tests

**Board under kill -9 and SIGSTOP** (`tests/chaos/test_board_chaos.py`).
Per seed: a board server, the verifier and router loop of `polis.demo`, and
6 worker processes (`polis.worker`, lease 0.5 s, 0.2 s of stubbed "model"
time per task) reconciling 16 suppliers x 2 months of synthetic GST data
(`polis.gst`). A driver wakes every 30-250 ms and picks a random live
worker to SIGKILL (restarted in a new process, a new epoch, up to 1 s
later), SIGSTOP (for up to 2 s, or, one time in five, until the end of the
run), or start a second copy of (the first copy's epoch dies). After both
months are done it wakes every zombie and gives them time to send their
stale commits and memory writes. Then `polis.audit` plus the test's own
queries check: every task done, with exactly one passing verdict; every
done task's result was committed under its last claim's fence; no stale
commit or stale memory write accepted; every supplier's remembered facts
correct (`gst.memory_errors`); every journal chain verifies.

A control runs the same chaos on plain locks (no fencing, no memory
compare-and-set) and must break an invariant, so a pass above means
something.

**Engram writer under kill -9** (`tests/chaos/test_engram_chaos.py`). Per
seed and durability mode (`sync`, `group`): a writer process
(`tests/chaos/engram_writer.py`) appends 1-4 record batches from four
threads to a 4-shard store on disk with tiny memtables (segment flushes and
MANIFEST rewrites all the time) and occasional compactions, and writes an
acknowledgement line for each record only after `append` returned. The test
SIGKILLs it after a random 20-800 ms, reopens the store and checks: every
acknowledged record present at the seq it was acknowledged at; every
record's content is the function of its id the writer used (nothing torn
or invented); every batch all-or-nothing; seqs per shard strictly
increasing and gap-free; every segment's CRCs valid. Then it restarts the
writer on the same store, three kill rounds per seed.

### Results (2026-12-30, 50 seeds per test, after the fixes below)

| test | seeds | faults injected | outcome |
|---|---|---|---|
| board, Polis (fencing + CAS) | 50 | 429 SIGKILL, 420 SIGSTOP, 531 restarts or second copies | 1,600 / 1,600 tasks done exactly once; 468 reclaims; 360 stale commits or memory writes rejected; **0 accepted**; 0 suppliers with corrupted memory; 0 broken journals |
| board, plain locks (control) | 1 (stops at the first violation) | 10 SIGKILL, 11 SIGSTOP, 11 restarts | **7 stale commits accepted**: the invariants break, as they should |
| Engram kill -9, `sync` | 50 | 150 SIGKILL | 545,062 acknowledged records, all present; 0 torn; 0 partial batches |
| Engram kill -9, `group` | 50 | 150 SIGKILL | 410,132 acknowledged records, all present; 0 torn; 0 partial batches |

Before the routing fix, 5 of 50 board seeds stalled (see bug 4 below).
The deep hypothesis soak (`HYPOTHESIS_PROFILE=deep`, 2,000 examples) of the
storage and engine state machines passes in 6.5 min.

## Bugs these tests found

Each is fixed with the smallest change and kept as a regression test.

1. **A stale fence was accepted again after compaction and a restart**
   (`polis/engram/engine.py`). `compact()` dropped expired working memory
   even when that record carried the task's highest accepted fence; the
   catalog rebuilds fences from the log on open, so after a restart a lower
   fence was accepted. Fenced records are now kept by compaction (they stay
   invisible once expired), and the catalog's record counts are adjusted by
   exactly what compaction dropped. Found by `TestEngramModel` (ci
   profile); regression `test_fence_survives_compaction_and_restart`.
2. **HLC timestamps sorted out of order past 999,999 events in one
   millisecond** (`polis/engram/model.py`). The counter is formatted with
   six digits, so `...000.1000000.n0` sorted *before* `...000.999999.n0`,
   and an LWW key could pick an older write. The counter now carries into
   the millisecond part. Found by
   `test_hlc_is_monotonic_and_after_everything_it_observed`; regression
   `test_hlc_counter_overflow_keeps_string_order`.
3. **Counter CRDT values depended on delivery order for float deltas**
   (`polis/engram/crdt.py`). Float addition is not associative, so replicas
   that got the same deltas in a different order disagreed in the last
   bits. Float deltas are now summed with `math.fsum` (exact). Found by
   `test_any_delivery_order_converges[counter]`; regression
   `test_counter_sum_is_order_independent_for_floats`.
4. **A frozen or dead agent could hold a task forever** (`polis/cv.py`,
   `Router.assign`). The router re-reserved an open task for the same idle
   agent on every pass, before the reservation could lapse, so an agent
   with the best CV that had died or frozen kept the task from everyone
   (`Board.assign` promises that a reservation lapses so a dead agent
   cannot block a task). The router now never renews a live reservation
   and does not give the same task to an agent that just let its
   reservation lapse. Found by `test_board_survives_random_kills_and_freezes`
   (5 of 50 seeds stalled with one task `open` and `assigned_to` a frozen
   worker); regression
   `test_router_never_starves_a_task_on_an_agent_that_does_not_claim`.
5. **A long chain of steps into a loop crashed flow validation**
   (`polis/studio/flows.py`). The cycle finder was a recursive DFS, so
   about 1,000 steps into a loop raised `RecursionError` instead of the
   "these steps form a loop" error. It is iterative now. Regression
   `test_long_chain_into_a_cycle_is_rejected_without_crashing`.
6. **A digest listed twice went into the context twice**
   (`polis/engram/recall.py`, `pack`). Found by `test_pack_invariants`;
   regression `test_a_digest_listed_twice_goes_in_once`.
7. **The board server printed a traceback for every killed worker**
   (`polis/server.py`). A connection reset while reading a request escaped
   the handler. It is now treated as the client going away. Found by the
   board chaos test's output.

## Coverage

Branch coverage of the default suite (`pytest --cov=polis --cov-branch`),
2026-12-30. "Before" is the same suite before the property tests were added.

| package | statements | branches | lines | branches | lines + branches (before) |
|---|---:|---:|---:|---:|---:|
| `polis` (top-level modules) | 4,977 | 1,520 | 89.0% | 82.0% | 87.4% (86.8%) |
| `polis.engram` | 3,138 | 1,272 | 94.9% | 88.4% | 93.0% (92.5%) |
| `polis.engram.storage` | 1,253 | 332 | 89.5% | 81.3% | 87.8% (87.4%) |
| `polis.kernel` | 522 | 94 | 96.2% | 83.0% | 94.2% (94.2%) |
| `polis.lex` | 1,913 | 784 | 90.6% | 86.2% | 89.4% (88.3%) |
| `polis.lex.packs` | 187 | 50 | 96.3% | 94.0% | 95.8% (95.8%) |
| `polis.plugins` | 12,512 | 4,254 | 87.5% | 77.6% | 84.9% (85.0%) |
| `polis.studio` | 3,785 | 1,238 | 89.6% | 79.5% | 87.1% (87.0%) |
| **total** | **28,287** | **9,544** | **89.4%** | **80.9%** | **87.2% (87.0%)** |

Modules that moved most: `polis/server.py` 65% -> 89%, `polis/lex/expr.py`
90% -> 92%, `polis/engram/engine.py` 90% -> 91%, `polis/engram/recall.py`
92% -> 94%. `polis/worker.py` shows 0% because it only runs as a separate
process: the chaos tests exercise it (hundreds of worker processes per run),
but coverage of subprocesses is not collected.

## Continuous integration

`.github/workflows/ci.yml`, on every push to `main` and every pull request:

* **tests** - Python 3.11, 3.12 and 3.13: `pip install -e ".[dev,studio]"`,
  the default suite with branch coverage; `coverage.xml` and `junit.xml`
  are uploaded as the `coverage-py3.x` artifacts.
* **property** - Python 3.13, the property and model-based tests with the
  `ci` hypothesis profile (500 examples) and hypothesis statistics.
* **web** - Node 22: `npm ci`, `npx tsc --noEmit` and `npm run build` in
  `studio/`, then the deployment planner checks
  (`node --experimental-strip-types --no-warnings studio/scripts/check-deploy.mjs`).

`.github/workflows/chaos.yml`, nightly at 02:17 UTC and on manual dispatch
(with a seed count, default 50): the chaos tests with `-n 2`; the JSON-lines
report and its summary are uploaded as the `chaos-report` artifact.

No workflow needs a secret.
