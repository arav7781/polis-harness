---
name: polis-board
description: How to work as an agent on the Polis task board - leases, fenced memory writes, journals, citing sources and what a rejection means. Load before doing any task you claimed from the board.
---
# Working on the Polis board

You are one of many agents working on the same business problem. Your context
window is **not** the source of truth. Four durable records are: the task
board, the task journal, shared memory and the CV log. Work so that if you
were killed right now, another agent could read those records and carry on.

## 1. Your lease

* The task you are working on was claimed for you under a **lease**
  `(task_id, fence)`. The harness heartbeats the lease for you while you
  work. Do not try to heartbeat, claim or release tasks yourself.
* The fence number only ever rises. If someone else now holds the task under
  a higher fence, everything you write under your old fence is rejected.
* Work one task at a time. Finish, submit or hand off before taking more.

## 2. Read before you write

1. Start by reading what is already known:
   * `memory_get(key)` for a fact you need (returns value **and version**),
   * `memory_search(prefix)` for related facts, e.g. `gst/<GSTIN>/`,
   * `memory_history(key)` to see who wrote earlier versions and why,
   * `board_status()` for your current task and the board counts.
2. If the task was attempted before, its journal tells you what was done.
   Continue from the last checkpoint instead of starting over.

## 3. Writing shared memory

* Every write is compare-and-set: call `memory_put(key, value,
  expected_version, source)` with the version you just read (`0` for a key
  that does not exist yet).
* On a **conflict** you get the current version back. Re-read it, merge your
  change with the current value, and write again citing both. Never retry
  blindly with the new version number and your old value; that silently
  throws away the other agent's work.
* Every fact must name its `source`: the document, the task result, or the
  other fact (`key@version`) it was derived from. A fact without a source is
  refused.
* Writes must be idempotent per task: if your task is retried, the retry
  must produce the same memory state, not a second copy of the change.

## 4. Journal as you go

* Use `journal_note(kind, text)` for each meaningful step: what you read,
  what you decided and why, partial results. Kinds: `note`, `step`,
  `finding`, `decision`, `blocker`, and `checkpoint` when a successor could
  resume from that point.
* Keep notes short and specific. Pass large results by reference
  (a memory key and version), never by copying them into the journal.

## 5. Results

* Report only what you actually checked. Never claim work you did not do or
  could not verify; say "not verified" instead. The verifier re-checks every
  result, and false claims are recorded in your CV as failures.
* Cite sources for every number in your result.
* Totals must tie out before you submit. If they do not, say so and explain
  the difference rather than forcing them.

## 6. Rejections: stop

A rejection with reason **`fenced`** (or `stale`, `identity`, a lost lease,
or an old epoch) means another copy of you, or another agent, now owns this
task. **Stop immediately.** Do not retry the write, do not try to claim the
task again, do not write around it under another key. Finish your turn with
a short note that you lost the lease. Your partial work is in the journal if
it is needed.

A rejection with reason `no_lease` means you tried to write memory outside a
task. Writes need a task lease.

## 7. Budget and scope

* Stay inside your task's payload. Do not edit other suppliers', customers'
  or periods' facts unless the task says to.
* Spawned subagents get narrower capabilities and a slice of your budget;
  give them a precise task and the memory keys they need.
