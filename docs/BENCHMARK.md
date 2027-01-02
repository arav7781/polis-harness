# Benchmark: what fencing and the CV actually buy

`python -m polis.bench` measures two claims from [SPEC.md](SPEC.md):

* **Part A.** Leases with fencing numbers and compare-and-set memory stop
  crashed, frozen and duplicated agents from losing or corrupting work.
  The baseline is the same board run as plain locks with last-write-wins.
* **Part B.** Routing tasks by the verifier-written CV gives fewer failed
  attempts and lower cost per verified task than routing at random.

Everything below was measured on one 4-core Linux VM, Python 3.13, with the
SQLite files in the system temp directory on disk. Other jobs were running
on the same machine at the same time, so treat absolute throughput as noisy.

**The independent run** (January 2, 2027, frozen code, same command, nothing else running) came out the same way. Fenced: 0 tasks lost, 0 stale commits
accepted and 0 corrupted suppliers at 8, 16, 32 and 64 workers. Plain locks: 11.3, 39.3, 42.7 and 81.7 stale commits accepted per run, 1 to 4.7
suppliers corrupted. First-try pass rate with CV routing 0.99 at 16 workers and 0.97 at 32, at random 0.93 and 0.84. The tables below are the authors' earlier run.

## Setup

### Part A: coordination under faults

* **Work.** Synthetic GST reconciliation from `polis.gst`: 50 suppliers x 4
  months = 200 tasks, one task per supplier-month. A supplier's months are
  chained through shared memory: each month reads the supplier's pending
  late-filed invoices and writes the updated set back. A planner loop posts
  month m+1 only after month m is verified.
* **Agents.** N worker threads in one process. Each thread has its own
  `Store` handle and its own identity (woken once, epoch 1). The agent is a
  deterministic stub: `gst.reconcile` plus 5–20 ms of sleep, with a heartbeat
  every TTL/3 while it "works". Workers are trusting, like `polis.worker`:
  a refused heartbeat does not stop them.
* **Lease TTL** 0.2 s. A verifier thread runs `Verifier.run_once` in a loop
  with `gst.make_check`.
* **Faults.** Each attempt draws a fault with probability 0.1, picked evenly
  from:
  * `crash`: the thread drops the task silently and moves on. Half the
    crashes happen before any work, half after the memory write and journal
    checkpoint but before the commit. The lease is never released.
  * `pause`: the thread finishes the work, then sleeps 2.5 x TTL (0.5 s)
    before writing memory and committing. This is a zombie.
  * `duplicate`: the commit is sent twice.
  * `slow`: the work takes twice as long.
* **Modes.** `fenced` is `Board(fencing=True)` with `Memory(cas=True)`.
  `naive` is `Board(fencing=False)` with `Memory(cas=False)`: any former
  holder may commit, and memory is last-write-wins.
* **End of a run.** A run ends when all 200 tasks are verified, or when no
  task has been verified for 5 s (25 x TTL). Then claims stop, in-flight
  attempts finish (zombies included), and the verifier settles whatever they
  sent.

What each column means:

| column | meaning |
|---|---|
| lost | tasks not `done` at the end (includes later months never posted because an earlier month never passed) |
| stale commits acc | board events `stale_accepted`: commits let through although the fence was old or the task no longer claimed |
| stale mem acc | memory writes under a fence older than a later claim, landing after that claim (the SQL in `polis/audit.py`) |
| stale rejected | commits and memory writes the board refused as stale (fenced, expired or not holder) |
| done twice | tasks that passed verification more than once |
| wrong acc | `done` tasks whose final result fails the check |
| corrupt suppliers | suppliers whose remembered pending set is wrong after the last month (`gst.memory_errors`), out of 50 |
| tasks/s | verified tasks per second, up to the last task verified |
| redone attempts | claims up to the last task verified, minus tasks done |
| failed checks | verifier `fail` verdicts |
| resumed | attempts that committed a dead holder's checkpoint instead of redoing the work |

### Part B: routing by CV vs random

* A pool of 16 or 32 worker threads, with 25% of them sloppy:
  `gst.reconcile(error_rate=0.6)`, which mislabels each invoice with
  probability 0.6, so a sloppy result almost never passes.
* 200 independent one-month tasks. They arrive at half the pool's capacity
  (at most W/2 tasks posted and not yet done), so the router has a choice.
* Workers claim only tasks the router reserved for them (a board gate:
  `assigned_to == me`, plus the CV probation gate). The verifier thread runs
  `Verifier.run_once`, `board.reap()` and then `Router.assign` for the idle
  workers every 3 ms.
* `cv` uses `Router(board, cv)`. `random` uses
  `Router(board, cv, random_routing=True)`.
* CV settings: probation 1 task, retirement below a 0.3 pass rate after at
  least 5 checked results. These are the same in both modes.
* Simulated cost per attempt is 50 x (register rows + GSTR-2B rows), as in
  `polis.worker`. Cost per pass is the cost of every attempt divided by the
  number of verified tasks.

## Results

Command:

```
python -m polis.bench --workers 8 16 32 64 --fault-rate 0.1 --tasks 200 \
    --seeds 3 --routing-workers 16 32 --csv out.csv
```

The whole command took 127 s. Each cell is the mean over 3 seeds, with
(min-max) when the seeds differ. Each run had 13–40 injected faults (more in naive runs that kept retrying a task that could never pass),
and 0–9 of them were zombies.

### Part A

```
run         tasks             done       lost  stale commits acc  stale mem acc  stale rejected    done twice  wrong acc  corrupt suppliers              tasks/s  redone attempts  failed checks    resumed
----------  -----  ---------------  ---------  -----------------  -------------  --------------  ------------  ---------  -----------------  -------------------  ---------------  -------------  ---------
fenced x8     200              200          0                  0              0      7.7 (4-11)             0          0                  0  128.9 (119.7-139.2)      11.7 (8-14)              0  2.3 (2-3)
fenced x16    200              200          0                  0              0      9.7 (8-12)             0          0                  0  145.8 (125.8-157.0)     15.7 (12-18)              0    3 (2-5)
fenced x32    200              200          0                  0              0    23.3 (22-24)             0          0                  0  123.5 (108.1-135.6)     28.7 (28-30)              0    2 (1-3)
fenced x64    200              200          0                  0              0      27 (23-35)             0          0                  0   101.4 (97.8-104.4)       34 (29-42)              0  2.7 (1-6)
naive x8      200              200          0         8.7 (7-12)       8 (7-10)               0     7.3 (6-9)          0          1.3 (1-2)  128.3 (108.9-146.5)     13.3 (11-17)              0          3
naive x16     200              200          0          10 (8-13)     8.7 (6-12)               0    7.7 (4-11)          0          3.7 (3-5)  158.9 (150.1-164.3)       14 (10-20)              0  2.3 (0-4)
naive x32     200  197.3 (197-198)  2.7 (2-3)         47 (44-50)   35.3 (34-38)               0  18.7 (15-25)          0         6.7 (4-11)  118.7 (111.4-125.2)     45.7 (37-57)  140 (100-172)  6.3 (4-8)
naive x64     200  199.3 (198-200)  0.7 (0-2)      58.3 (24-103)   44.7 (19-81)               0   18.3 (7-27)          0          2.7 (2-4)    87.0 (43.1-112.1)    59.3 (27-101)     50 (0-150)    5 (2-7)
```

The naive numbers vary a lot from one invocation to the next, because they
depend on thread timing. An earlier invocation of the same command lost
tasks at every size: on average 0.7 (x8), 1.7 (x16), 2.3 (x32) and 1.7
(x64), with 2–4.7 corrupt suppliers. Its fenced rows were again all zero for
lost tasks, stale commits accepted, stale memory writes accepted, tasks done
twice and corrupt suppliers. That makes 24 fenced runs in all, with none of
these failures in any of them.

### Part B

```
routing                tasks         1st-try pass    attempts/verified        cost/pass         sloppy share  sloppy retired  good retired  done
---------------------  -----  -------------------  -------------------  ---------------  -------------------  --------------  ------------  ----
cv x16 (4 sloppy)        200  0.990 (0.980-1.000)  1.010 (1.000-1.020)  499.3 (478-518)  0.010 (0.000-0.020)               0             0   200
cv x32 (8 sloppy)        200  0.972 (0.965-0.975)  1.028 (1.025-1.035)    509 (490-526)  0.028 (0.024-0.034)               0             0   200
random x16 (4 sloppy)    200  0.923 (0.920-0.925)  1.102 (1.100-1.105)    542 (524-564)  0.092 (0.091-0.095)               4             0   200
random x32 (8 sloppy)    200  0.855 (0.845-0.870)  1.190 (1.185-1.195)    588 (564-614)  0.165 (0.164-0.167)       7.3 (7-8)             0   200
```

"Sloppy share" is the fraction of all checked attempts that sloppy agents made.

## What the numbers say

**Fencing prevents all four failures it was built for.** No fenced run
accepted a stale commit or a stale memory write, lost a task, verified a
task twice or corrupted memory. The "stale rejected" column counts the
refusals. Some came from zombies, and some came from honest workers whose
lease ran out while they waited for the database lock. That second kind
grows with the worker count.

**Without fencing, zombies corrupt memory, and the damage is often silent.**
A zombie wakes holding a month-old view of a supplier and writes it last, so
it wins. That rolls back the supplier's remembered late filings. This
happened to 1–11 of 50 suppliers in every naive run. There are two outcomes:

* *Silent.* If the rolled-back invoices were already settled, the later
  checks still pass. All 200 tasks end up `done`, yet the memory going into
  next month is wrong. The naive x8 and x16 rows above are like this.
* *Livelock.* If the rollback drops an invoice that arrives next month, that
  month's check fails on every retry, because every retry reads the same
  corrupted memory. The task is lost, and so are the supplier's later
  months, which are never posted. See the "failed checks" column for naive
  x32: 100–172 failed verdicts were spent on 2–3 tasks that could never pass.

Zombie commits also reopen tasks that were already `done`, so those tasks
get verified a second time ("done twice": 7–19 per run). The naive count of
stale commits accepted is higher than the number of zombies. That is because
once a zombie has moved a task to `submitted`, the board's naive check also
flags the legitimate holder's later commit.

**The verifier, not fencing, keeps wrong results out.** "wrong acc" is 0 in
both modes, because every result is checked against ground truth before it
counts. Fencing protects the shared state that later work builds on, and the
check cannot see that state. Duplicate commits are no-ops in both modes,
because idempotence comes from the result hash and not from the fence.

**Fencing costs no measurable throughput.** Fenced and naive throughput are
within noise of each other. Throughput peaks around 16 workers and drops at
32 and 64, for three reasons:

* There is one SQLite writer.
* All threads share the Python GIL.
* Idle workers poll `claim`, and every claim is a write transaction.

Redone attempts also grow with the worker count, for the same reason: lock
waits make some 0.2 s leases expire.

**CV routing cuts wasted attempts, but by starving sloppy agents rather than
retiring them.** With 16 workers, CV routing lifts the first-try pass rate
from 0.92 to 0.99 and cuts cost per verified task by about 8%. With 32
workers it lifts the rate from 0.86 to 0.97 and cuts cost by about 13%.

Every agent starts with the same score of 0.5. After one failure, a sloppy
agent's score drops below every agent that has passed, so the router stops
choosing it. It never reaches the 5 checked results that retirement needs,
so 0 sloppy agents were retired. Random routing keeps feeding sloppy agents
until each has failed 5 times, and then retires them. Both modes produce
only correct final results, because the verifier rejects the sloppy ones.

Starving instead of retiring works here because the good agents can carry
the load. If the load were higher than the good agents' capacity, the
router would have to use the sloppy agents again, so the retirement rule
still matters.

## Limits

* **Threads, not processes.** All agents share one Python process and its
  GIL. A pause is a `sleep`, not a `SIGSTOP`, and a crash is a thread
  abandoning its lease, not `kill -9`. The process-level version of these
  faults is in `polis.demo` and `tests/test_faults.py`. The threads also
  open the store directly instead of going through the board server.
* **Stub agents.** The work is a 5–20 ms sleep plus a deterministic
  reconciler. Real model calls take seconds, which would make lease
  contention matter far less and zombie windows far longer.
* **SQLite single writer.** Every operation is a `BEGIN IMMEDIATE`
  transaction on one file. The throughput curve shows that limit, not a
  limit of the protocol. Sharding the board is future work (SPEC §8).
* **Small scale.** 200 tasks and at most 64 workers. That is not the
  1,000+ agent stage.
* **Naive accounting.** `stale_accepted` is the board's own count of
  commits it let through. It includes legitimate commits that came after a
  zombie's, as explained above.
* **Timing-dependent.** Thread timing is not seeded, so repeated runs of
  the same seed differ, and the naive rows differ most. The 5 s stall rule
  decides when a naive livelock counts as lost.

## Reproduce

```
python -m polis.bench                                  # both parts, defaults as above
python -m polis.bench --part A --workers 8 16 --seeds 1 --modes fenced naive
python -m polis.bench --part B --routing-workers 16 32 --routing cv random
python -m polis.bench --csv out.csv                    # also write every run as a CSV row
python -m pytest -q tests/test_bench.py                # tiny run: fenced accepts 0 stale, loses 0 tasks
```

Other options: `--fault-rate`, `--tasks`, `--months`, `--lease-ttl`,
`--sloppy-frac`, `--error-rate`, `--seeds`, and `--db-dir` (where the
per-run SQLite files go; put them on a tmpfs to take disk fsync out of the
picture). The CSV also holds fields that the tables leave out:
`attempts_total` (claims including the stall window), `work_units`,
`zombies`, `faults`, `reclaimed` and `duplicate_ignored`.
