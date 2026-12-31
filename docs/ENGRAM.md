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
| 1 | **Recall is a budget problem, not top-k.** `recall(query, budget_tokens)` fuses lexical, vector, entity-graph, temporal, recency, importance and trust signals, removes near-duplicates (MMR), and packs the best set of records under the token budget, each with a short citation. Digests never take the room of the hits that matched the query decisively (see below). |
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
  A commit appends and fsyncs (`durability="sync"`), or shares one fsync
  with every append that arrived while the previous one ran (`"group"`,
  default; when the last fsync covered several appends the flusher first
  waits `group_ms` so more can join, a lone writer never waits), or skips
  them (`"none"`, tests).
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

### Write path, group commit and visibility

A write is *sequenced* under its shard's lock and made *durable* outside it:

1. Under the shard lock: check compare-and-set against the key's head (the
   head as writers see it, including writes still in flight), check the
   fence, build and sign the record, and `append_nowait` it: the store fixes
   its `seq` and writes the WAL frame but does not wait for the fsync. The
   record joins the catalog as *in flight*. The lock is released.
2. Outside any lock: wait for the store's ticket (the group fsync).
3. Under the shard's *apply* lock, in seq order: every in-flight record of
   the shard that is now durable becomes visible, its trust effects apply,
   it is indexed (consecutive unkeyed records in one batch) and published
   on the change feed. `remember` returns after this, so a writer always
   reads its own write in `head`, `scan` and `search`.

Holding the lock only while sequencing is what lets concurrent writers of
one shard share an fsync. Before this, the lock was held across the fsync,
so `group` cost one fsync and a whole group window per record; on a disk
with a 2 ms fsync, 64 writers on one scope now commit about 6x as many
records per second as with `sync` (see docs/bench/MEMORY.md).

Guarantees kept:

* **CAS stays exact.** A write is checked against in-flight writes too, so
  two writers can never both win `expected=n`. A `Conflict` whose head is
  still in flight waits for it to land, so the head it carries is readable.
* **No reader sees a record before it is durable** (`head`, `value`,
  `history`, `scan`, `search`, trust, the change feed). In-flight records
  exist only in the writers' sequencing view.
* **Fences are enforced from the moment of sequencing**: a lower fence is
  refused even while the higher one is in flight (refusing early is the
  safe side).
* **An fsync failure** makes the shard refuse every later write (sticky, as
  before); the records it covered stay invisible.

### Index snapshots

The search index is a view of the log. Rebuilding it on open meant
re-tokenising and re-embedding every record (91 s for 200,000 records).
The engine now writes an **index snapshot** (`index/snapshot.idx` in the
store's backend: postings, document lengths, quantised vectors, IVF
centroids and lists, which records are heads) at `close`, after
`compact`, on `checkpoint()`, and geometrically while it runs (when the
records indexed since the last snapshot reach `max(snapshot_every,
records in that snapshot)`, default 50,000, so snapshotting costs O(1)
amortised per write and a crash's tail is at most about half the index).
A snapshot records the last seq per shard it covers; `open` loads it and
indexes only the log written after it (tombstones, superseded heads and
expired working memory included). It is ignored, and the log fully
re-indexed, if it is damaged (CRC), covers seqs the log does not have, or
was written with another index fingerprint (tokenizer, term weights,
embedder and its version). Tests check that a snapshot plus its tail
gives exactly the index state of a full re-index. A `CallableEmbedder`
takes part only when given a `fingerprint` (its model name), since the
index cannot tell two embedding functions apart otherwise. In-memory stores
(`mem://`) are not snapshotted automatically.

## Recall under a budget

What an agent's context should maximise is the expected number of facts it
needs per token. Two consequences:

* **Digests yield to strong hits.** A digest is the same for every query;
  a hit that scored at least half of the best hit matched this query
  decisively. `pack` first reserves the room those strong hits need, and
  digests get at most `digest_share` (60 %) of what is left, trimmed to fit.
  At 1,500 tokens this changes nothing (strong hits take a small part); at
  500 tokens it stops the digest from crowding out the facts (in the swarm
  experiment, coverage at 500 tokens went from 0.635 to 1.0).
* **Short citations.** A line starts `[ab12cd run:r1 supplier/27AAB/status v3
  trust 0.92]`: the 6-hex short id that `pin` resolves, scope, kind only
  when it is not the usual one (semantic for keyed, episodic for unkeyed),
  key and version, trust. About 5 tokens shorter than the earlier
  `[m_ab12.. | scope | kind | key vN | trust x]`.

* **An agent with no memory tools gets plain lines.** A citation is useful to
  an agent that can `pin` or `recall` it. To one that cannot, it is noise, and
  a small model copies noise into its answer. Such an agent sees `sup27 status:
  cancelled`, with a warning only when the fact is doubtful (trust under 0.6).
  `context_style` forces either form (`cited`, `plain`; default `auto`).
* **The budget is a ceiling, not a target.** Hits that score under 15 % of the
  best one (`min_relevance`) matched only common words and are left out, except the best
  hit for each rare term of the question that nothing else covers. When
  the hits already cover every rare term of the question, digests add only
  their open items and how-to.

The last two rules came from running a real 1.5B model
([bench/SLM.md](bench/SLM.md)): the first version of this section filled its
budget with well-cited context that a scripted reader handled perfectly and a
small model did not.

Search fuses its channels as described in `polis/engram/index.py`. In short:
BM25 (IDF over the records being ranked when a scope filter names them) and
an IDF-weighted hashing vector channel, plus a temporal cue (a month or year
named in the query matches `valid_from`); an entity named in the query
*re-ranks* what the text matched, by its information content among the
ranked records (a speaker who said half a conversation barely counts, a
supplier id on three records counts a lot), instead of adding a fixed bonus
that let the wrong speaker's lines outrank a better match.

## The compiled core

Python is a good language for the rules above and a slow one for arithmetic
over every record. Profiling the goal benchmark with 1,000 writers showed about
two thirds of the CPU time inside the index's search. So that part has a second
implementation in Rust (`rust/polis-core`), and Python keeps the rules.

It is PySpark's arrangement, a Python API in front of a compiled engine that
holds the data, with one difference: PySpark talks to its JVM over a socket and
pays for every value that crosses it, while this core is loaded into the Python
process (PyO3), so a call costs about a microsecond. Its long loops run with
Python's global lock released, on every CPU.

| in Rust | in Python |
|---|---|
| postings and BM25, vectors and dot products, the IVF lists and k-means distances, status / scope / kind filters, the hashing embedder | tokenizing, stems, weights, fusion, priors, trust, versions, key chains, the link graph, snapshots, everything in the engine and the plugin |

* **Same answers, to the last bit.** Vectors are integers, BM25 adds the same
  64-bit floats in the same order, ties break the same way.
  `tests/engram/test_core.py` runs random histories (adds, removals, revivals,
  supersessions) and queries through both and compares ids, order, scores and
  each score's parts with `==`. Snapshots written by one load in the other.
* **Optional.** `pip install ./rust/polis-core` (needs a Rust toolchain) and
  Engram uses it; without it the Python index runs as before. `POLIS_CORE=python`
  forces the Python one, `POLIS_CORE=rust` fails if the core is missing.
* **Where it stops.** The agent loop was profiled too (2,000 agents at once): no
  single part of it takes more than about an eighth of the time (JSON, the session log,
  telemetry), so rewriting any one of them would gain little. It stays in Python.

<!-- core:start -->
<!-- core:end -->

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

## What it is built for

Most memory layers (Mem0, Letta/MemGPT, Zep/Graphiti, LangMem, Cognee) start
from an assistant that should remember its user, and many now support several
agents. Engram starts from the other end, a large team of agents working on one
problem, and that decides its features: scoped, hierarchical context; push as
well as pull; commutative merges plus compare-and-set; fencing against zombies;
signed provenance; trust learned from verified outcomes; capsules for crash
handoff; and an immutable log that replicates to object storage. We have not
benchmarked it against those products.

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
budget (1,200 by default); an agent without memory tools gets them as plain
lines. Agents also get `recall`, `remember`, `pin`,
`open_item`, `close_item`, `inbox` and `interest` tools. A keyed `remember` that
meets a newer version shows the agent the current value; sending the same write
again replaces exactly that version, and if somebody else wrote in between, the
agent is shown the new value instead, so versions are the harness's bookkeeping
and not the model's. Writes made for a
board task carry the lease's fence; a lost lease saves a capsule that the next
claimant restores. Measured results are in [ENGRAM_BENCH.md](ENGRAM_BENCH.md).
