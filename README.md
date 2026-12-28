# Polis

A harness where many agents coordinate on one business problem **without
losing or corrupting work**, and **remember across crashes, restarts and
months of data**. Every agent has a lasting identity and a CV of checked work
that decides who gets the next task.

> Agent frameworks borrowed the company org chart but not the reliability
> engineering. Polis brings leases, fencing tokens and write-ahead journals to
> agent fleets, and measures what they prevent.

The design is in [docs/SPEC.md](docs/SPEC.md). This is v0.1: the
coordination core and memory, tested on a fleet of real OS processes with
stubbed agents (no model API needed).

## The founding rule

No agent's context window is ever the source of truth. Everything that
matters lives in four durable records, so any agent can die at any instant
and its replacement continues where it stopped.

| Record | Holds | Guarantee |
|---|---|---|
| Task board | tasks, leases, fencing numbers, results | a commit under an old fence is rejected |
| Task journal | every step and message of one task | hash-chained, append-only, replayable |
| Shared memory | versioned facts with their sources | compare-and-set, never silently overwritten |
| CV log | checked results per agent | written only by the verifier, signed |

## How coordination works

```
claim      -> lease (task, fence=7), expires in 1s unless heartbeats arrive
heartbeat  -> extends the lease, refused if the task is no longer yours
submit     -> accepted only if fence is current, lease alive, epoch current
            same result + same fence again: a no-op (idempotent)
freeze     -> lease expires -> next claim gets fence=8
wake up    -> the frozen agent's commit at fence 7 is REJECTED (fenced)
```

* **Wake-up epochs.** Each time a process starts acting for an identity, the
  identity's epoch rises and the process makes a fresh Ed25519 key. A second
  copy, or an old copy coming back, is rejected everywhere.
* **Spawning only narrows.** A child's capabilities, budget, depth and
  deadline are within its parent's; orphans are reaped.
* **Signed, typed messages.** Workers never open the database. They send
  signed envelopes to the board server over a socket, so a frozen worker can
  never hold a database lock.
* **The CV.** The verifier checks every result before it counts, and writes
  pass, fail, stale-commit and over-budget entries to the agent's CV. New
  agents start on probation; the router gives tasks to the best record for
  the task type; agents below the bar are retired.

## The first business problem: GST reconciliation (synthetic)

One task is one supplier for one month of GSTR-2B input tax credit
reconciliation: match the purchase register against what the supplier
reported, handle typos, amount and tax-head mismatches, and remember invoices
the supplier filed late so the credit is picked up next month. All data is
generated; never put real taxpayer data in this harness.

## Run it

From the repository root (Python 3.10+; the only dependency is `cryptography`):

```bash
pip install cryptography pytest     # or: pip install -e '.[dev]'
pytest                              # 42 tests, about 15 seconds
python -m polis.demo                # Polis: 16 worker processes, faults injected
python -m polis.demo --naive        # the same run on plain locks
```

The demo starts 16 worker processes on 48 suppliers for two months, then:

1. kills one worker with `kill -9` mid-task and restarts its identity in a
   new process (new epoch);
2. freezes another with `SIGSTOP` mid-task and keeps it frozen until both
   months are done, then sends `SIGCONT`. It wakes holding a month-old view
   and tries to write memory and commit;
3. has one worker die right after checkpointing, before committing; its
   successor commits from the journal without redoing the work;
4. has one worker send every commit twice;
5. includes one sloppy worker that gets most answers wrong.

Result of one run on a 4-core machine (numbers vary a little per run):

| | Polis | Plain locks |
|---|---|---|
| Tasks verified done | 96 / 96 | 96 / 96 |
| Tasks lost | 0 | 0 |
| Stale commits accepted | **0** | 1 |
| Stale memory writes accepted | **0** | 1 |
| Suppliers with corrupted memory | **0** | 1 |
| Tasks resumed from a dead agent's checkpoint | 1 | 1 |
| Duplicate commits ignored | 8 | 6 |
| Sloppy worker | retired by its CV | retired by its CV |

On plain locks every task still reports as verified, yet one supplier's
remembered late filings were silently rolled back by the zombie. That is the
failure Polis is built to prevent: it would surface only next month, as
credit claimed twice or never.

## Layout

```
polis/
  store.py      SQLite (WAL) store: one transaction per operation
  identity.py   identities, wake-up epochs, narrowing spawn, orphan reaping
  board.py      leases, fencing, idempotent commits, backpressure, plain-lock mode
  journal.py    hash-chained per-task journals and resume
  memory.py     versioned facts, compare-and-set, fenced writes
  protocol.py   signed typed envelopes and the bus
  server.py     the board server; workers talk to it over TCP
  cv.py         the CV, probation, retirement, CV routing
  verifier.py   the verification gate, the only CV writer
  gst.py        synthetic GSTR-2B data, the stub agent and its check
  worker.py     a worker process
  demo.py       the crash and freeze demo
  audit.py      checks a run against the invariants
docs/SPEC.md    the spec
```

## Next

* Benchmark: lock files vs Polis at 8 to 64 workers with a fault rate, and
  CV routing vs random routing on pass rate and cost per passed task.
* Months two and three on the same memory, with month-three accuracy as the
  gate.
* Stage memory writes until the verifier passes the task (today a retry
  recomputes them idempotently).
* Real model calls behind the stub, with a spending cap per run.
* Shard the board by supplier group, then 100,000 to 1 million sleeping
  identities with stub agents.
