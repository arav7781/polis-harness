# Polis spec v0.1: coordination, memory and the agent CV

Polis is a harness for very many LLM agents working on one business problem.
This spec covers the two things the first version must get right:
**coordination between agents** and **memory that persists**. Identity,
the message protocol and spawning are specified only as far as those two need.

## 0. The founding rule

No agent's context window is ever the source of truth. Everything that
matters lives in four durable records:

| Record        | What it holds                                        | Written by            |
|---------------|------------------------------------------------------|-----------------------|
| Task board    | tasks, claims (leases), fencing numbers, results     | board operations      |
| Task journal  | every step, message and result for one task          | the agent on the task |
| Shared memory | versioned business facts, each with its source       | agents, via fenced writes |
| CV log        | checked results per agent                            | the verifier only     |

An agent can be killed at any instant. Its replacement reads the board and the
journal and continues from the last recorded step. Nothing is lost because
nothing important was only in memory.

In v0.1 all four records live in one SQLite database in WAL mode. Every
operation below is one SQLite transaction (`BEGIN IMMEDIATE`), so each is
atomic across processes on one machine. Sharding the board is a later stage.

## 1. Identity (only what coordination needs)

An **identity** is a lasting record, not a process:
`agent_id, parent_id, role, capabilities, budget, spent, depth, deadline,
public_key, epoch, status`.

* **Wake-up epoch.** Each time an identity is woken (a process starts acting
  for it) its `epoch` increases by one and the new process gets a fresh
  signing key. Only the newest epoch may claim, heartbeat, commit or write
  memory. A crashed process that comes back, or a second copy started by
  mistake, holds an old epoch and is rejected everywhere. This is the
  *one live copy* rule.
* **Spawning only narrows.** A child's capabilities are a subset of its
  parent's, its budget is carved out of the parent's unspent budget, its depth
  is parent depth + 1 (bounded by `max_depth`) and its deadline is no later than
  the parent's. Children can never add up to more than the parent.
* **Orphans are reaped.** When an identity passes its deadline or is retired,
  its descendants are retired and their leases released.

## 2. Coordination: the task board

A task: `task_id, type, payload, parent_task, state, attempts, fence,
holder, holder_epoch, lease_expires, result_hash`.

States: `open -> claimed -> submitted -> done`, with `claimed -> open` when a
lease expires and `submitted -> open` when the verifier rejects.

**Claim.** `claim(agent, epoch, types)` picks an open task (or one whose lease
has expired), increments the task's `fence`, sets the holder and
`lease_expires = now + lease_ttl`, and returns a **lease** `(task_id, fence)`.
The fence only ever rises, so every claim of a task has a unique, larger
number than all earlier ones.

**Heartbeat.** `heartbeat(lease)` extends `lease_expires`. It succeeds only if
the task is still held under that exact fence by the current epoch of the
holder. A false return means "you have lost this task; stop".

**Commit (submit).** `submit(lease, result)` moves the task to `submitted`
only if all hold, in one transaction:

1. the lease's fence equals the task's current fence,
2. the lease has not expired,
3. the submitting epoch is the identity's current epoch.

Otherwise the commit is **rejected as fenced** and recorded as a board event.
The verifier copies each such event into the agent's CV as a stale attempt,
since only the verifier writes CVs. A zombie that wakes after
its lease was reassigned therefore cannot overwrite newer work.

**Idempotence.** Submitting the same result (same SHA-256) under the same
fence twice is a no-op that returns success, so a retried network call or a
duplicated message changes nothing.

**Backpressure.** The board refuses new claims while
`claimed + submitted >= max_in_flight`, so a slow verifier is not flooded.

**Reaping.** `reap()` returns expired claims to `open` and counts them.
Claims also reclaim expired tasks directly, so reaping is an optimisation,
not a correctness requirement.

**Comparison mode.** The board can run with `fencing=False`, which behaves like
a plain lock with last-write-wins: any former holder may submit. This exists
only so the benchmark can measure what fencing prevents.

## 3. Memory

Three tiers:

1. **Working context** — whatever is in an agent's prompt. Disposable.
2. **Task journal** — append-only, per task. Each entry:
   `seq, task_id, agent_id, epoch, fence, kind, body, prev_hash, hash`, where
   `hash = sha256(prev_hash || canonical(entry))`. A broken chain is detected
   on read. `resume(task_id)` returns the entries a successor needs: the last
   checkpoint and every step after it.
3. **Shared memory** — versioned facts keyed by name (for example
   `gst/27ABCDE1234F1Z5/2026-11/status`). Every version keeps
   `value, version, writer, epoch, task_id, source, written_at`. Nothing is
   overwritten; reads return the latest version unless a version is asked for.

**Writes are compare-and-set and fenced.** `put(key, value, expected_version,
lease, source)` succeeds only if the key's latest version equals
`expected_version` (0 for a new key) *and* the lease is current under the board
rules above. On a version mismatch the caller gets the current version back and
must re-read and decide; there is no silent last-write-wins. Every fact must
name its `source` (a document, a task result, or another fact's key and
version).

**Conflict rule.** When two writers race, the first committed version wins
and the second receives a conflict. Merging is the writer's job, done with the
current value in hand, and recorded as a new version that cites both.

Because memory lives in the database, it survives every agent crash, every
restart of the harness, and runs that span months of business data.

**Writes before the verdict.** In v0.1 a task's memory write lands before the
verifier has checked the task. Task writes are therefore required to be
idempotent per task: a retry first undoes what earlier attempts of the same
task wrote, so a failed or crashed attempt leaves no lasting mark once the
task passes. Staging writes until the verdict is planned.

## 4. Protocol (only what coordination and memory need)

Agents never chat freely. Every message is a typed envelope:
`msg_id, kind, sender, epoch, task_id, in_reply_to, body, sig`.
`kind` is one of `claim, heartbeat, submit, verdict, memory_put, handoff,
spawn, note`. `sig` is an Ed25519 signature by the sender's current-epoch key
over the canonical JSON of the other fields. The bus rejects a message whose
signature fails, whose epoch is not the sender's current one, or whose kind the
sender's capabilities do not allow. Accepted messages that concern a task are
appended to that task's journal, so the journal is also a replayable record of
the conversation. Large results are passed by reference (a memory key and
version), never copied.

**Transport.** Workers never open the store. They send envelopes to the
board server, one JSON object per line over TCP, and the server is the only
process that runs transactions. A worker frozen or killed at any point can
therefore never be holding a database lock. Waking is the one unsigned
request: the worker sends the public key it just made, with a wake ticket
(an HMAC of the agent id under the server's secret) from the process that
launched it.

## 5. The agent CV

Each identity has a CV that **only the verifier writes**. The CV log is
append-only and each entry is signed by the verifier:
`agent_id, task_id, task_type, outcome (pass|fail|stale|over_budget), cost,
verifier_id, verifier_epoch, at`. Every wake-up key is kept in `epoch_keys`, so
entries signed by an earlier verifier epoch can still be checked.

Derived per agent and task type: attempted, passed, pass rate, cost per passed
task, rejected (stale) commits, budget overruns.

**Routing.** When an agent asks for work, or when the planner assigns, the
task goes to the agent with the best score for that type:
`score = (passed + 1) / (attempted + 2)` (a smoothed pass rate), ties broken
by lower cost per passed task.

**Probation.** An agent with fewer than `probation_tasks` checked results is
on probation: it may hold only one task at a time and only of types marked
`probation_ok`.

**Retirement.** An agent whose pass rate for every type it works falls below
`retire_below` after at least `min_attempts` is retired; its leases are
released.

## 6. Verification gate

A result counts only after a verifier has checked it. The verifier reads
`submitted` tasks, runs the task's check (for GST reconciliation: totals must
tie out and every match must be justified by the source records), and calls
`verdict(task, fence, pass|fail)`. Pass moves the task to `done` and writes
the CV; fail reopens the task and writes the CV.

## 7. Invariants the tests enforce

1. No task is lost: every posted task ends `done` or is still recoverable
   (`open`/`claimed`/`submitted`), even after any agent is killed.
2. No stale commit is accepted: a submit or memory write under an old fence
   or an old epoch is always rejected.
3. At most one live copy: after a wake, every operation by an earlier epoch
   of the same identity fails.
4. Memory is never silently overwritten: every accepted write cites the
   version it replaced.
5. Journals are tamper-evident: altering any entry breaks the chain.
6. Spawning never widens: a child's capabilities and budget are within its
   parent's, and sibling budgets sum to at most the parent's.
7. Only the verifier writes CVs.

## 8. What v0.1 leaves out

Sharding the board across machines, real model calls, A2A and MCP at the
edge, the planner tree, and the 1,000+ agent stage. Each is planned after
the invariants above hold under fault injection.
