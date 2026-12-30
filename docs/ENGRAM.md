# Engram: shared memory for thousands of agents

Engram is the memory layer of Polis. It replaces the SQLite-backed
`polis.memory` for agent memory (the board keeps its own store). Its one goal:

> Every agent, at every step, has the most decision-relevant knowledge of the
> whole collective inside its context window, with correct provenance, and
> nothing is lost when an agent crashes, is replaced or the run spans months.

## First principles

Start from the constraints, not from existing memory products.

1. **Context windows are fixed, collective knowledge is not.** N agents each
   see at most W tokens. Knowledge grows roughly with N x time. So no agent
   can read "everything"; the system must *compress* and *select*.
2. **Broadcast does not scale.** If every agent tells every other agent what
   it learned, traffic grows with N^2. Knowledge must flow along the shape of
   the work (task tree, team, run, org), and only what matches a reader's need.
3. **Agents die.** A crashed or replaced agent must not take its context with
   it. Its successor has to resume with the same working set.
4. **Agents race.** Thousands of writers touch shared facts. Some updates
   commute (counts, sets, "seen") and can merge; others must not silently
   overwrite (a supplier's status). Zombie copies must not write at all.
5. **Agents are wrong.** A memory is a claim with a source. Its trust should
   rise or fall with evidence: did the tasks that relied on it pass the
   verifier? Do other agents agree?
6. **The past matters.** Audits, debugging and month-on-month work need
   "what did we know at 10:42 last Tuesday, and who wrote it?"

## The design, derived from those constraints

| Constraint | Mechanism |
|---|---|
| 6, 3 | **An immutable, content-addressed log is the source of truth.** Every memory is a record whose id is the hash of its content. Heads, indexes and digests are views rebuilt from the log. Time travel and audit are free. |
| 1, 2 | **Scopes form a hierarchy** `agent:<id>` < `task:<id>` < `run:<id>` < `team:<name>` < `org`. Reads cascade outward; writes stay where they are made until promoted. |
| 1 | **The context pyramid.** Each scope keeps a rolling *digest*: a short, cited summary consolidated from the records below it. A fresh agent reads `org` digest, then `run`, then `task`, then the freshest raw records, so it gets the whole picture in roughly O(log N) tokens. |
| 1 | **Recall is a budget problem, not top-k.** `recall(query, budget_tokens)` fuses lexical, vector, entity-graph, recency, importance and trust signals, removes near-duplicates (MMR), and packs the best set of records under the token budget, each with a citation. |
| 2 | **Interests (standing queries).** An agent can register what it cares about. A new record that matches is pushed to that agent's inbox. Matching uses an inverted index over interests, so cost grows with matches, not with agents. |
| 4 | **Three write modes per key.** `cas` (compare-and-set on the key's head; conflicts carry the current head), `crdt` (`lww` register with hybrid logical clocks, `counter`, `set`), and unkeyed appends (episodes, notes). |
| 4 | **Fences.** A write made for a board task carries the lease's fencing token. For each task, Engram refuses a fence lower than the highest it has accepted, so a zombie is stopped even if the board check raced. |
| 5 | **Provenance DAG and trust.** Records name their `parents` (what they were derived from), `source`, writer identity and epoch, and are signed with the writer's Ed25519 session key. Confidence moves with verifier verdicts on tasks that used a record and with agreement from independent writers. Contradictions on the same subject are surfaced, not resolved silently. |
| 3 | **Capsules.** A signed snapshot of an agent's or a task's working set (digest, open items, the records it pinned). A successor restores it and continues with identical context. |
| 1, 2 | **Sharding by scope.** Records of one scope live in one shard, so a scope's CAS needs only that shard's lock; shards scale out independently. |
| 6 | **Pluggable durable backends.** Local disk (segments plus write-ahead log), in-memory (tests), and S3-compatible object storage, where immutable segments ship to the bucket so many readers can mount them. No SQLite. |

## Storage engine

Per shard:

* **WAL** `shard-XX/wal.log`: framed records `[u32 length][u32 crc32][json]`.
  A commit appends and fsyncs (`durability="sync"`), or batches fsyncs within
  a few milliseconds (`"group"`, default), or skips them (`"none"`, tests).
* **Memtable**: recent records in memory, indexed by id and by (scope, key).
* **Segments** `shard-XX/seg-<first>-<last>.eng`: immutable files written when
  the memtable passes a size; records sorted by seq, with a footer holding an
  id index, a (scope, key) index and a bloom filter of ids.
* **MANIFEST** `shard-XX/MANIFEST`: atomically replaced JSON listing live
  segments and the last durable sequence number.
* **Recovery**: read the manifest, replay the WAL from the last segment's end,
  truncate a torn final frame (bad length or CRC).
* **Compaction**: merges small segments; drops expired working memory, but
  keeps tombstones so an id is never resurrected.

## Records

See `polis/engram/model.py`. The hashed part of a record is its content and
provenance (`scope, kind, key, content, parents, links, entities, writer,
epoch, task_id, fence, source, hlc, merge, tombstone`); the engine adds
`seq`, `version`, `replaces`, `shard` and the signature outside the hash.

Kinds follow how people remember:

* `working`: scratch for one task; expires with it.
* `episodic`: what happened (a step, an observation, a tool result).
* `semantic`: what is true (facts, usually keyed: `supplier/27AAB.../status`).
* `procedural`: how to do something that worked (a recipe, a prompt, a fix).
* `social`: what one agent knows about another (reliability, skills), fed by CVs.
* `digest`: a consolidated summary of a scope (the context pyramid).

## Why this is ahead

Existing memory layers (Mem0, Letta/MemGPT, Zep/Graphiti, LangMem, Cognee) were
designed for one assistant talking to one user. They store memories in a
database row and retrieve top-k. Engram is designed for a *society* of agents:
scoped, hierarchical context; push as well as pull; commutative merges plus
compare-and-set; fencing against zombies; signed provenance; trust learned
from verified outcomes; capsules for crash handoff; and an immutable log that
replicates to object storage.

## Tests that matter

* Crash and torn-write recovery of the log, at every byte offset of the tail.
* Thousands of concurrent writers: no lost acknowledged write, CAS never
  silently overwrites, CRDT keys converge, zombie fences refused.
* **Context richness**: thousands of agents each discover one clue; a final
  agent must answer questions that need clues from many others. Measured as
  the share of needed clues inside its context, with Engram (digests + recall
  + interests) against flat shared notes and against no shared memory.

## In the harness

`polis/plugins/engram.py` puts Engram in every profile. Each agent turn gets a
prompt section with its scope chain's digests (outermost first), the memories
that fit its task, and anything its interests pushed to it, within a token
budget (1,200 by default). Agents also get `recall`, `remember`, `pin`,
`open_item`, `close_item`, `inbox` and `interest` tools. Writes made for a
board task carry the lease's fence; a lost lease saves a capsule that the next
claimant restores. Measured results are in [ENGRAM_BENCH.md](ENGRAM_BENCH.md).
