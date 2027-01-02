# Memory benchmarks: Engram on LoCoMo, multi-agent context at scale, engine micro-benchmarks

Three questions, each measured by a script in `bench/memory/` with the raw
results kept as JSON in `bench/results/memory/`:

1. **Does Engram find what a long-lived agent needs?** Retrieval on the
   public LoCoMo long-conversation benchmark, against BM25, recency and
   random, plus ablations of Engram's own channels.
2. **Does a collective memory keep thousands of agents informed, fresh and
   correct?** Our multi-agent experiment (`polis/engram_swarm.py`) swept from
   100 to 5,000 agents and over context budgets.
3. **What does the engine cost?** Write throughput by durability mode and
   thread count (also on a slow disk), search/recall latency by memory
   size, crash recovery and cold-start time.

The first run of these benchmarks found five weaknesses. The first
improvement round fixed each one from first principles and measured again;
a second round ("Round 2", next) came from the cross-harness goal benchmark. **What we changed and
why** (round 1) has its before/after numbers; the numbered sections after
it hold the full results of the latest run (round 2 for LoCoMo and the
swarm; round 1 for the engine micro-benchmarks). The first run's JSON is kept
in `bench/results/memory/before/` (code at commit `056dd5e`).

The tables in the numbered sections after "What we changed" are from the independent run of January 2, 2027 on the frozen code
([INDEPENDENT_TEST.md](INDEPENDENT_TEST.md)), with nothing else running on the machine. The before/after tables, and the text around them, are the authors' own
earlier measurements; where the two differ, the independent run counts.

No model API is called anywhere. Every number below comes from the runs
recorded in `bench/results/memory/` (machine, date, load average and
arguments are in each file).

```
python3 -m venv memenv && memenv/bin/pip install -e . -r bench/memory/requirements.txt
POLIS_BENCHDATA=/path/outside/the/repo memenv/bin/python -m bench.memory.run_all --full --fresh   # ~55 min
memenv/bin/python -m bench.memory.run_all --quick       # ~5 min smoke run, writes *_quick.json only
memenv/bin/python -m bench.memory.run_all --charts      # redraw charts from the JSON
memenv/bin/python -m bench.memory.tables                # print the tables below from the JSON
memenv/bin/python -m bench.memory.compare               # the before/after tables
git archive 056dd5e polis | tar -x -C /tmp/oldtree      # the code before, for the write-path A/B:
memenv/bin/python -m bench.memory.write_ab /tmp/oldtree
```

Machine: Intel Xeon @ 2.10 GHz, 4 vCPUs, 15.7 GB RAM, Linux x86_64,
CPython 3.13.18, local virtual disk. The machine was **shared** with other
benchmark suites. The full run (`--full --fresh`, 54 minutes: LoCoMo 16,
micro-benchmarks 18, swarm 21; `run_all.json`) saw a 1-minute load average
of 1.0 to 2.5 on 4 vCPUs; the write-path A/B (`write_ab.json`) ran
afterwards at 0.4 to 1.3. Quality metrics (recall, coverage) do not depend
on load; timings do, and are best read as relative (one setting against
another in the same run). The first run's micro-benchmarks were measured at
a load of 1.2 to 1.4 and this run's at about 2.2, so throughput is compared
across versions only through the A/B, which ran both side by side.

---

## Round 2: present values only, cheaper reads

A second round, driven by the cross-harness goal benchmark
([GOAL.md](GOAL.md), "Round 2"), where Polis showed rejected and stale
values in context and buried needed facts at 1,000 writers. The changes
to the memory layer, each from one invariant ("for every fact a reader
needs, its context holds the present value and nothing the memory knows
to be superseded or rejected"):

* **One subject, one present value**: a keyed claim is shown only if it is
  the most trusted current head of its key among every scope the reader may
  read (`Engram.claims`, `current`, `refuted`, `key_of`; the plugin's
  `_Judge`), and never if the verifier refuted it, even unopposed.
* **Derived records follow their sources**: a task's result record links
  the keyed facts it restates; it is hidden when one of them is no longer
  the present value, and those facts' present values are shown instead.
* **Digests are checked line by line when read**: a line shows its key's
  present value and the trust of the record it cites (not the digest's
  1.00); refuted claims never enter a digest; a line repeating a fact
  already in context is skipped; when every raw hit fits, the hits go first.
* **A query naming several entities is several lookups** (index: a
  record's entity share is the weight of the strongest named entity it is
  about).
* **Reads filter scopes by dictionary lookup**: `AccessPolicy.readable`
  memoises read decisions per capability set, the engine filters hits by
  the allowed set, and `Query.chain` keeps the scope-proximity prior apart
  from a filter (the plugin's filter of ~2,100 readable scopes had made each
  search do thousands of capability matches and a `list.index` per
  candidate; that, not the memory layer, was the swarm slowdown recorded
  under "What did not improve").
* `engram_swarm` reports peak memory from `VmHWM`.

**Swarm, before and after** (seed 7, 1,500 tokens unless noted; before =
round 1's run, kept in `bench/results/memory/before_round2/swarm.json`;
after = this run, `swarm.json`; same machine, quieter now):

| agents | Engram coverage / accuracy | Engram context tokens | auto-context p50 / p95 (ms) | experiment wall (s) | peak RSS (MB) |
|---|---|---|---|---|---|
| 100 | 1.000 / 1.000 (same) | 1,227 -> 889 | 11.8 / 14.8 -> 10.6 / 11.0 | 4.7 -> 4.0 | 80 -> 80 |
| 500 | 1.000 / 1.000 (same) | 1,302 -> 966 | 10.8 / 14.7 -> 7.7 / 12.9 | 29.6 -> 26.3 | 144 -> 146 |
| 1,000 | 1.000 / 1.000 (same) | 1,288 -> 1,046 | 14.1 / 20.5 -> 9.8 / 19.5 | 63.3 -> 50.7 | 229 -> 238 |
| 2,000 | 1.000 / 1.000 (same) | 1,290 -> 1,086 | 28.9 / 39.3 -> 14.9 / 18.3 | 142.6 -> 105.4 | 405 -> 409 |
| 5,000 | 1.000 / 1.000 (same) | 1,303 -> 1,104 | 50.8 / 75.0 -> 19.0 / 42.0 | 489.5 -> 351.6 | 1,013 -> 999 |
| 2,000 at 500 tokens | 1.000 / 1.000 (same) | 498 -> 492 | 28.2 / 37.3 -> 15.1 / 19.7 | 128.7 -> 110.7 | 405 -> 398 |

Engram already answered everything in the swarm, so quality could only
stay; it did, with 15 to 28 % fewer context tokens (a fact is no longer
shown twice, once raw and once in a digest). The own-chain ablation no
longer shows wrong claims (0.41 -> 0 at 1,000 agents). Auto-context latency
at 2,000 agents is back to the first run's (14.7 ms there, measured again
on this machine; 26.9 ms for the tree before round 2, one run after the
other; CPU time equals wall time, so it was work, not contention).

**LoCoMo** was run again because the index's entity scoring changed (only
for queries naming more than one entity). Every LoCoMo number moved by at
most 0.003: answerable R@10 0.612 and MRR 0.480 (unchanged), evidence in
context at 1,000 / 2,000 / 4,000 tokens 0.5475 / 0.6318 / 0.7030 before
and 0.5470 / 0.6322 / 0.7025 after (`before_round2/locomo.json`,
`locomo.json`); the tables in section 1 are this run's.
LoCoMo questions name at most the conversation's two speakers, whose
information content is low, so the change barely touches them.

**Not re-run**: the engine micro-benchmarks (section 3). The write path now
also records two dictionary entries per keyed record (key -> scopes,
record -> key), and scope-filtered searches are cheaper; neither was
measured on its own.

---

## Round 1: what we changed and why

### 1. Group commit now groups (the write path)

**Finding.** `Engram.remember` held its per-shard lock across
`store.append`, which in `group` mode waits for the fsync, so no second
writer of that shard could join the batch: one fsync per record, and
`group` (317 records/s with one writer) was slower than `sync` (2,132).

**First principles.** Compare-and-set only needs the lock while a write is
*ordered* against its key's head. Durability can be waited for outside it,
as long as nothing is shown to a reader before it is durable and nothing
ordered after a write that fails can survive it.

**Change.** The store gained `append_nowait` (fix the seq, write the WAL
frame, return a ticket) and `wait_durable(ticket)`. The engine sequences
under the shard lock (CAS and fence checks see in-flight writes too),
releases it, waits for the group fsync, and then, under a separate apply
lock and in seq order, makes every durable in-flight record visible,
indexes it (consecutive unkeyed records in one batch) and publishes it.
`remember` returns only after that, so a writer reads its own write. A
`Conflict` against a head still in flight waits for that head, so the head
it carries is readable. After a failed fsync the shard refuses writes and
the in-flight records never become visible (a later write of the same
shard is in the same WAL after it, so it cannot be durable either). The
group flusher no longer waits `group_ms` for company when the last fsync
covered a single append (a lone writer paid a 2 ms window per record). New
tests in `tests/engram/test_group_commit.py`: readers never see a
non-durable record; an exact CAS counter under 16 threads with shared
fsyncs; conflicts against in-flight heads; fsync failure; change-feed
replay while writes are in flight. The model-based and property tests pass
unchanged.

![write path before and after](engram_group_commit_before_after.png)

Full engine (catalog, hybrid index, change feed), 16 shards, records/s
before (`056dd5e`) → after, on the same machine with points alternating
(`write_ab.json`); WAL fsyncs per record in brackets:

| disk | durability | 1 thread | 8 threads | 64 threads | 256 threads |
|---|---|---|---|---|---|
| local (fsync ~0.13 ms), a scope per thread | group | 331 (1.00) → **1,990** (1.00) | 772 (1.00) → **1,505** (0.63) | 1,316 (1.00) → **1,306** (0.62) | 1,156 (1.00) → **1,316** (0.71) |
| local (fsync ~0.13 ms), a scope per thread | sync | 1,821 → 1,796 | 1,584 → 1,493 | 1,659 → 1,500 | 1,554 → 1,493 |
| local (fsync ~0.13 ms), a scope per thread | none | 3,992 → 3,806 | 2,382 → 2,373 | 1,706 → 1,559 | 1,614 → 1,584 |
| slow (+2 ms per fsync), one hot scope | group | 192 (1.00) → **319** (1.00) | 182 (1.00) → **1,112** (0.13) | 184 (1.00) → **1,960** (0.07) | 179 (1.00) → **1,563** (0.08) |
| slow (+2 ms per fsync), one hot scope | sync | 325 → 316 | 307 → 304 | 287 → 289 | 320 → 322 |

* **On a slow disk the redesign is the difference between 180 and 2,000
  records/s.** With every fsync 2 ms slower (a disk without a write cache, a
  network volume) and many agents writing one scope, `group` before was
  pinned at one fsync plus one window per record (about 180/s whatever the
  thread count, below `sync`). After, 64 writers share each fsync (0.07
  fsyncs per record) and commit 1,960 records/s, 6.8 times `sync`.
* **On this machine's cheap disk** (fsync about 0.13 ms) `group` with one
  writer went from 331 to 1,990 records/s and is now level with `sync`;
  with 8 to 256 writers it batches 0.6 to 0.7 fsyncs per record and is
  level with `sync` too (here the fsync is not what limits it).
* **The next bottleneck is the index, and it is CPU, not locking.** With
  durability `none` the full engine commits 1,600 to 4,000 records/s and
  the log alone 4,000 to 12,000 (section 3): every record is tokenised,
  stemmed and feature-hashed in pure Python under the GIL, so more threads
  cannot help and `group` cannot go faster than `none`. Indexing in batches
  (one lock, one embedding call per batch) is in. An asynchronous index
  would hide the cost from the writer but not raise sustained throughput in
  one process, and would break read-your-writes for `search`, so we did not
  build it.
* `sync` and `none` lost 0 to 10 % in the A/B: the second (apply) lock
  round trip per write.

### 2. Cold start: index snapshots

**Finding.** `Engram.open` re-tokenised and re-embedded every record (28 s
at 100,000 records, 91 s at 200,000), because the search index is a view
rebuilt from the log.

**Change.** The engine persists an **index snapshot** through the store's
backend (`index/snapshot.idx`: postings, lengths, quantised vectors, IVF
centroids and lists, head flags; CRC-protected, tagged with the index's
fingerprint and the last seq per shard it covers). It is written at
`close`, after `compact`, on `checkpoint()`, and geometrically while the
engine runs: when the records indexed since the last snapshot reach
`max(50,000, size of the last snapshot)`, so the cost is O(1) amortised per
write and a crash's tail is at most about half the index. `open` loads it
and indexes only the log written after it; a damaged, foreign (other
tokenizer, weights or embedder) or too-new snapshot is ignored and the log
fully re-indexed.

**Equal to a full re-index.** `tests/engram/test_snapshot.py` checks that a
snapshot plus a tail of CAS and LWW updates, forgets and expiring working
memory gives exactly the index state of a full re-index
(`MemoryIndex.canonical_state()`: present and head records, postings,
lengths, vectors, entity and scope indexes) and the same search results,
on memory and on local disk, and that a damaged snapshot, another embedder
or `snapshots=False` fall back to re-indexing. The benchmark checks the
same at 10,000 and 50,000 records (state and results equal) and the search
results at every size.

![cold start](engram_cold_start.png)

| records | first run: `Engram.open` (re-index) | now, no snapshot (re-index) | **now, snapshot** | now, snapshot + 5 % tail after a crash |
|---|---|---|---|---|
| 10,000 | 2.041 s | 2.23 s | **0.54 s** | 0.65 s |
| 50,000 | 14.546 s | 17.11 s | **2.5 s** | 3.35 s |
| 100,000 | 28.187 s | 36.54 s | **5.65 s** | 6.97 s |
| 200,000 | 91.453 s | 116.92 s | **11.46 s** | 15.25 s |

(The first run's column is its crash benchmark, which re-indexed from a
WAL; this run's re-index column reads segments. Both are full re-indexes.)

* At 200,000 records a clean restart takes 11.5 s instead of 117 s (10x),
  and a restart after a crash with 10,000 records written since the
  snapshot 15.3 s. About 3 s of the 11.5 is the catalog replay (reading and
  parsing every record), the rest loading the snapshot.
* Above 20,000 records the vector channel is an IVF. A snapshot keeps the
  IVF it was written with while a re-index trains a new one, so the
  approximate vector neighbours, and rarely the fused top 10, can differ
  between the two, as between any two IVF trainings. At 200,000 records
  with a tail, the 50 probe queries did not all return identical top-10
  lists for that reason. Below the IVF threshold the state is identical.
* The crash benchmark of section 3 still shows 95 s at 200,000 records:
  its writer runs without an index and dies before any snapshot exists,
  the worst case.

### 3. Tight budgets: digests yield to strong hits; shorter citations

**Finding.** At 500 tokens the context pyramid's digest took up to 60 % of
the budget and every line carried a 12-token citation, so the swarm's
question agents saw 0.635 of the facts they needed, and BM25 over flat
notes (accuracy 0.767) beat Engram (0.635).

**First principles.** The context should maximise the expected number of
needed facts per token. A digest is the same for every query; a hit that
scores at least half of the best hit matched *this* query decisively (a
rare id, most of its words). So `pack` reserves the strong hits' room first
and digests get at most 60 % of what is left, trimmed to fit; at a generous
budget the strong hits take a small part and nothing changes. And each
line's citation went from `[m_ab12.. | run:r1 | semantic | key v3 | trust
0.92]` to `[ab12cd run:r1 key v3 trust 0.92]` (kind shown only when it is
not the usual one), about 5 tokens less; `pin` resolves the 6-hex id.

| swarm, 2,000 agents | 500 tokens | 1,000 | 1,500 | 3,000 |
|---|---|---|---|---|
| Engram coverage / accuracy, before | 0.635 / 0.635 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| **Engram coverage / accuracy, after** | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** | **1.000 / 1.000** |
| Flat notes + BM25 accuracy (this run) | 0.750 | 0.765 | 0.780 | 0.762 |

Engram now keeps every needed fact, fresh and never stale or wrong, at
every budget from 500 tokens up (in 498 tokens of context at 500). On
LoCoMo the shorter citations alone are worth about a point of evidence in
context (the previous fusion with the new packing puts 0.543 of the
evidence in 1,000 tokens, against 0.534 in the first run), and with digests
on, evidence at 1,000 tokens rose from 0.495 to 0.510. Digests still cost
3.7 points there (see "What did not improve").

### 4. Retrieval on LoCoMo: the speaker prior, IDF, the vector channel, time

**Findings.** The speaker-entity bonus cost adversarial questions (false
premise: the wrong speaker named) a lot (0.392 vs 0.628 without it); the
hashing vector channel added nothing; the lexical channel carried the lead.

**First principles, one per change** (all query-time, in `MemoryIndex.search`):

* **A name in the query re-ranks; it does not add.** Before, every line by
  the named speaker got +0.6 relevance, enough to lift any of them over a
  better content match by the other speaker. Now the entity multiplies
  what the text matched (`content x (1 + 4.0 E)`, plus a floor of `0.6 E`
  so that past the content matches the entity's other records come before
  unrelated ones), and `E` weighs each entity by its **information
  content** among the records being ranked, `log(N / n_e) / log(N)`: a
  speaker who said half of a conversation counts 0.11, a supplier id on
  three records of a million close to 1.
* **IDF over the records being ranked.** When a scope filter names the
  candidates (one conversation, a scope chain), BM25's IDF and average
  length are computed over them, not the whole store: a speaker's name is
  rare in the store but in half of this conversation's lines.
* **IDF-weighted query vectors.** The hashing vector channel weighed "what"
  and "did" like any other word. The query's words are now weighted by IDF
  (records stay unweighted), so the channel matches rare words and their
  inflections and misspellings through shared 3-grams. Vector-only R@10
  rose from 0.300 to 0.384; fused, it still adds little, and its weight
  fell from 0.35 to 0.1.
* **Temporal cue.** A month or year named in the query ("in May 2023")
  adds 0.3 to records whose `valid_from` falls in it (`may` and `march`
  count as months only next to a number).

**Tuning protocol, stated plainly.** The weights 4.0 (entity multiplier),
0.6 (entity floor), 0.1 (hashing vector weight) and 0.3 (time) were chosen
by small grid searches on **three** LoCoMo conversations (`conv-26`,
`conv-30`, `conv-41`; 383 answerable and 112 adversarial questions) and
then fixed. Grids: entity multiplier 0.5 to 8, floor 0 to 1, vector weight
0 to 1, time weight 0 to 0.8; the choice maximised answerable recall@10
and MRR without giving up adversarial recall or evidence in a 1,000- and
4,000-token context. The other **seven** conversations (1,153 answerable
questions) were not looked at while tuning. The structural changes
(information-weighted entities, scoped IDF, IDF-weighted query vectors)
come from the reasoning above; they too were only checked on the tune
split before this run. `bench/memory/locomo.py` reports both splits
(`splits` in `locomo.json`):

| split | system | answerable R@10 | MRR | adversarial R@10 | in context at 1,000 tokens | at 4,000 |
|---|---|---|---|---|---|---|
| **held out (7 conversations)** | **Engram (after)** | **0.617** | **0.480** | **0.644** | **0.539** | **0.693** |
| held out | Engram, previous fusion | 0.583 | 0.458 | 0.400 | 0.533 | 0.690 |
| held out | BM25 | 0.534 | 0.390 | 0.575 | 0.495 | 0.648 |
| tune (3 conversations) | Engram (after) | 0.597 | 0.478 | 0.683 | 0.578 | 0.740 |
| tune | Engram, previous fusion | 0.570 | 0.453 | 0.370 | 0.578 | 0.740 |
| all 10 | Engram (after) | 0.612 | 0.480 | 0.654 | 0.547 | 0.703 |
| all 10 | Engram, first run | 0.580 | 0.456 | 0.392 | 0.534 | 0.695 |

On the held-out conversations answerable recall@10 rose by 3.4 points and
MRR by 2.2, and adversarial recall@10 by 24 points, to above BM25 (0.644 vs
0.575) and within 5 points of the entity-free ablation (0.695 on all 10).
The evidence that fits in a fixed budget moved little (+0.6 point at 1,000
tokens): there, packing limits more than ranking does.

### 5. Peak memory of the swarm

`engram_swarm` reported `ru_maxrss`, which Linux carries over a fork and
exec from the parent, so every point showed the driver's footprint (2.3 GB
in the first run, 3.9 GB in this one). The sweep now runs each point
through `bench/memory/swarm_child.py`, which reads the child's own
high-water mark (`VmHWM` in `/proc/self/status`): 80 MB at 100 agents,
405 MB at 2,000, 1,013 MB at 5,000 in that run (section 2 has round 2's).
Since round 2 `engram_swarm` itself reports `VmHWM` too.

### What did not improve, or got worse

* **Digests still cost pinpoint recall** on LoCoMo (0.510 vs 0.547 at 1,000
  tokens): a conversation digest is general, and the strong-hit
  reservation only protects hits scoring at least half the best. Ranking
  the digest's lines by the query would be the next step.
* **Engram's own packing still trails its ranking packed plainly** (0.547 vs
  0.565 at 1,000 tokens): citations still cost about 2 points.
* **Open-domain** recall@10 fell from 0.301 to 0.280 (92 questions, so 2
  questions) and multi-hop stayed at 0.296.
* **IVF recall of the vector channel** at 100,000 records fell from 0.82 to
  0.50 (vector top 10 shared with exact vector search). IDF-weighted
  queries concentrate on rare features, whose neighbours are spread across
  the IVF's clusters; picking lists with the unweighted query was worse
  (0.36 at 60,000 records). The lexical and entity channels are exact and
  carry the fused ranking.
* **The swarm's automatic context got slower** than in the first run (p50
  29 ms vs 15 ms at 2,000 agents). That is not the memory layer: on the same
  machine, today's tree with the *first run's* `polis/engram` measures
  27.8 ms and the first run's tree 14.3 ms. This round's memory changes
  add about 1.5 ms. *(Found and fixed in round 2: 15 ms again.)*
* `sync` and `none` write throughput fell by up to 10 % (the apply lock).

---

## 1. LoCoMo: long-term conversational memory, retrieval only

**Dataset.** LoCoMo (Maharana, Lee, Tulyakov, Bansal, Barbieri, Fang,
*Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL 2024;
<https://github.com/snap-research/locomo>), file `data/locomo10.json`:
10 conversations between two people, 19 to 32 sessions each, 5,882 turns
(15,000 to 30,000 tokens per conversation as we render it, 25,500 on
average), 1,986 QA items. Each
QA item names its `evidence` turns (`D<session>:<turn>`). License: **CC BY-NC
4.0** (the repo's LICENSE.txt). We do not redistribute the data: the script
downloads it to `$POLIS_BENCHDATA/locomo/` and refuses it unless its SHA-256
is `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`; it is
parsed with `json` only.

**Categories.** The paper lists single-hop, multi-hop, temporal,
open-domain and adversarial, but the numbers in the file follow the repo's
evaluation code (`task_eval/evaluation.py`, which scores category 1 by
splitting sub-answers, i.e. multi-hop, and category 5 as adversarial):
**1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial**.
The evidence counts agree (category 1 averages 3.1 evidence turns per
question; 2 and 4 average 1.1 to 1.2). Other write-ups use other mappings;
check before comparing per-category numbers.

**Items scored.** 1,982 of 1,986. Four category-3 items have no evidence and
are excluded. Nine malformed evidence ids were repaired where unambiguous
(`D8:6; D9:17` split in two, `D:11:26` -> `D11:26`, `D30:05` -> `D30:5`);
three that name turns that do not exist were dropped. Adversarial items
(446, category 5) *do* carry evidence in this file: it points at the turn
where the *other* speaker said the thing the question wrongly attributes.
We report them separately and leave them out of the headline numbers
(1,536 answerable questions, categories 1 to 4, 2,360 evidence turns),
because retrieving that turn is a different task (it lets a reader say "that
was not her").

**What is measured.** Memory layers are responsible for *retrieval*; answer
quality also depends on the reading model, which we do not call. So for
each question we search the conversation's memory with the question text
and score where the evidence turns land:

* **ranking**: evidence recall@k (k = 1, 5, 10, 20), MRR (first evidence
  within the top 100) and nDCG@10 (binary relevance), macro-averaged over
  questions, at the turn level and at the session level (sessions ranked by
  their first retrieved turn);
* **evidence inside a fixed context budget**: the share of evidence turns
  that end up inside the packed context an agent would receive, at 1,000,
  2,000 and 4,000 tokens (pooled over evidence turns; in brackets, the share
  of questions with *all* their evidence inside).

**Systems.** Every turn is rendered the same way for every system,
`[8 May 2023] Caroline: <text>` plus ` [shares a photo: <caption>]` when
the turn shares an image.

| system | what it is |
|---|---|
| **Engram** | one engine (`mem://`, 16 shards) holding all 10 conversations; each turn is an `episodic` record in scope `run:<conversation>` with the speaker as entity (`person:<name>`) and the session date as `valid_from`; ranked by `engine.search` (hybrid: BM25 with light stems, hashing-embedder vectors, entities, priors), packed by `polis.engram.recall` (MMR, near-duplicate drop, one short citation per line) with k = max(40, budget / 10) |
| Engram + digests | the same, after `Consolidator` wrote a 400-token digest of each `run:<conversation>`; recall puts the digest first (up to 60 % of what the strong hits leave) and a turn counts as in context if a packed digest line cites it |
| Engram, previous fusion (0.4.0) | the same records and packing, with the index's fusion settings as they were before this round (fixed additive speaker bonus, IDF over the whole store, unweighted vector query, vector weight 0.35): the before/after inside one run |
| Engram, no speaker entities | ablation: a second engine with the same records but no entities |
| Engram lexical / vector only | ablations: `MemoryIndex.lexical_search` / `vector_search` alone |
| Engram ranking, plain packing | Engram's ranking packed like the baselines (isolates the cost of Engram's citations) |
| BM25 | `rank_bm25.BM25Okapi` (k1 = 1.5, b = 0.75), one index per conversation, same tokenizer as Engram |
| Recency | the newest turns first (what a sliding window keeps) |
| Random | uniform random order, mean of 5 seeds (sanity floor) |

Baselines pack greedily in rank order: line `[D<s>:<t>] <turn>`, cost
`ceil((len + 1) / 4)` tokens, skipping a turn that does not fit. Engram's
`recall` trims an item to 400 characters; 52 of the 5,882 turns are longer,
and a trimmed turn still counts as in context.

**Not comparable to published LoCoMo scores.** Memory products report
LoCoMo as answer accuracy (F1 or an LLM judge) with an LLM reading
retrieved memories through learned embeddings. These numbers are retrieval
recall with **no LLM and no learned embeddings**: Engram's vectors come from
its `HashingEmbedder` (feature hashing of words, bigrams and character
3-grams, no model; the query side IDF-weighted), so we compare it like with
like against lexical baselines. A learned embedder plugs in through `CallableEmbedder`; none was
used.

![recall at k](locomo_recall_at_k.png)

Turn level, 1536 answerable questions (categories 1-4), 2360 evidence turns:

| system | R@1 | R@5 | R@10 | R@20 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| **Engram** | 0.339 | 0.531 | 0.612 | 0.671 | 0.480 | 0.485 |
| Engram, previous fusion (0.4.0) | 0.315 | 0.509 | 0.580 | 0.653 | 0.456 | 0.460 |
| Engram, no speaker entities | 0.289 | 0.506 | 0.581 | 0.651 | 0.434 | 0.446 |
| Engram lexical only | 0.295 | 0.508 | 0.585 | 0.653 | 0.440 | 0.451 |
| Engram vector only | 0.167 | 0.313 | 0.384 | 0.464 | 0.272 | 0.277 |
| BM25 | 0.252 | 0.454 | 0.532 | 0.603 | 0.385 | 0.398 |
| Recency | 0.000 | 0.002 | 0.010 | 0.025 | 0.007 | 0.004 |
| Random | 0.002 | 0.009 | 0.016 | 0.036 | 0.013 | 0.008 |

Session level (sessions ranked by their first retrieved turn):

| system | R@1 | R@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| Engram | 0.584 | 0.824 | 0.749 | 0.769 |
| Engram, previous fusion (0.4.0) | 0.533 | 0.795 | 0.707 | 0.731 |
| Engram, no speaker entities | 0.587 | 0.826 | 0.754 | 0.770 |
| Engram lexical only | 0.585 | 0.820 | 0.751 | 0.768 |
| Engram vector only | 0.388 | 0.665 | 0.567 | 0.597 |
| BM25 | 0.534 | 0.787 | 0.703 | 0.724 |
| Recency | 0.027 | 0.199 | 0.157 | 0.178 |
| Random | 0.039 | 0.198 | 0.176 | 0.191 |

(Session recall@10 and @20 are left out: with 19 to 32 sessions per
conversation, random order already reaches 0.39 and 0.74 there.)

![by category](locomo_by_category.png)

Recall@10 (turn level) by category:

| category | n | Engram | Engram, previous fusion (0.4.0) | Engram, no speaker entities | Engram lexical only | Engram vector only | BM25 | Recency | Random |
|---|---|---|---|---|---|---|---|---|---|
| multi-hop | 282 | 0.296 | 0.296 | 0.264 | 0.276 | 0.138 | 0.207 | 0.004 | 0.019 |
| temporal | 321 | 0.707 | 0.669 | 0.679 | 0.680 | 0.446 | 0.615 | 0.009 | 0.017 |
| open-domain | 92 | 0.280 | 0.301 | 0.275 | 0.274 | 0.122 | 0.265 | 0.014 | 0.019 |
| single-hop | 841 | 0.718 | 0.671 | 0.684 | 0.686 | 0.472 | 0.638 | 0.012 | 0.015 |
| adversarial | 446 | 0.654 | 0.392 | 0.695 | 0.680 | 0.394 | 0.591 | 0.011 | 0.014 |

![budget](locomo_budget.png)

Evidence inside a fixed context budget (share of evidence turns in the packed context; in brackets: share of questions with all their evidence in context):

| system | 1,000 tokens | 2,000 tokens | 4,000 tokens |
|---|---|---|---|
| **Engram** | 0.547 (0.60) | 0.632 (0.67) | 0.703 (0.73) |
| Engram + digests | 0.510 (0.57) | 0.614 (0.65) | 0.694 (0.72) |
| Engram, previous fusion (0.4.0) | 0.543 (0.58) | 0.623 (0.65) | 0.700 (0.71) |
| Engram, no speaker entities | 0.528 (0.58) | 0.607 (0.65) | 0.675 (0.70) |
| Engram ranking, plain packing | 0.565 (0.61) | 0.650 (0.68) | 0.722 (0.74) |
| Engram lexical only | 0.543 (0.59) | 0.625 (0.66) | 0.698 (0.72) |
| Engram vector only | 0.385 (0.43) | 0.477 (0.52) | 0.588 (0.61) |
| BM25 | 0.508 (0.57) | 0.583 (0.63) | 0.654 (0.68) |
| Recency | 0.024 (0.03) | 0.066 (0.07) | 0.136 (0.13) |
| Random | 0.039 (0.03) | 0.079 (0.06) | 0.153 (0.12) |

Held-out split (the 7 conversations not used for tuning) vs tune split (conv-26, conv-30, conv-41):

| split | system | answerable R@10 | MRR | adversarial R@10 | 1,000 tok | 4,000 tok |
|---|---|---|---|---|---|---|
| heldout (1153 q) | Engram | 0.617 | 0.480 | 0.644 | 0.539 | 0.692 |
| heldout (1153 q) | Engram, previous fusion (0.4.0) | 0.583 | 0.458 | 0.400 | 0.533 | 0.689 |
| heldout (1153 q) | BM25 | 0.534 | 0.390 | 0.575 | 0.495 | 0.648 |
| tune (383 q) | Engram | 0.597 | 0.478 | 0.683 | 0.576 | 0.740 |
| tune (383 q) | Engram, previous fusion (0.4.0) | 0.570 | 0.453 | 0.370 | 0.578 | 0.740 |
| tune (383 q) | BM25 | 0.527 | 0.372 | 0.638 | 0.553 | 0.674 |

Latency on this run (one thread, machine shared, load about 2): Engram
search with k = 100 over one conversation p50 13.9 ms / p95 16.6 ms; recall
and pack p50 18.1 / 26.8 / 53.7 ms at 1,000 / 2,000 / 4,000 tokens;
rank_bm25 scoring one conversation p50 1.6 ms. Ingesting the 5,882 turns
took 2.1 s.

### Reading the LoCoMo numbers

* **Engram beats BM25 on every category**, now including adversarial:
  recall@10 0.612 vs 0.532 on answerable questions, recall@1 0.339 vs
  0.252, MRR 0.480 vs 0.385, adversarial 0.654 vs 0.591. Inside a fixed
  budget it puts 0.547 / 0.632 / 0.703 of the evidence in context against
  BM25's 0.508 / 0.583 / 0.654.
* **The fusion now adds to the lexical channel instead of tying with it.**
  In the first run lexical-only matched the full engine (R@10 0.589 vs
  0.580); now the engine leads it by 2.7 points (0.612 vs 0.585), most on
  single-hop (0.718 vs 0.686) and temporal (0.707 vs 0.680) questions.
* **The speaker prior is much less double-edged**: answerable R@10 with
  speaker entities 0.612 vs 0.581 without; adversarial 0.654 with vs 0.695
  without (first run: 0.580 vs 0.561 and 0.392 vs 0.628).
* **Citations cost context**: Engram's ranking packed plainly reaches 0.565
  / 0.650 / 0.722; Engram's own packing, with citations an agent can quote
  and the verifier can trace, 0.547 / 0.632 / 0.703.
* **Digests do not help pinpoint recall here** (0.510 vs 0.547 at 1,000
  tokens; the gap closes by 4,000). The pyramid is built for agents that
  need the big picture of a team's work (section 2).
* **Recency is useless for long-term memory**: the newest 4,000 tokens hold
  14 % of the evidence, below random order (15 %).

---

## 2. Multi-agent context at scale

**Experiment.** `polis/engram_swarm.py`, documented in
[docs/ENGRAM_BENCH.md](../ENGRAM_BENCH.md), driven here by
`bench/memory/swarm.py`: one fresh process per point
(`python -m bench.memory.swarm_child --agents N --budget B --seed S`, which
calls `engram_swarm.run_experiment` and adds the process's own peak RSS),
raw reports in `bench/results/memory/swarm.json`. N clue agents (real
harness agents on the Polis board, scripted policies, no model) each learn
one fact; 5 % of facts are later corrected by another agent, 2 % get a
wrong claim from another team that the verifier fails. Question agents
(N / 20) each need K = 8 facts held by other teams. We score what is placed
in each question agent's system prompt under the same token budget:

| condition | what the agent gets |
|---|---|
| **engram** | the Engram plugin's automatic context: digests of its scope chain, the best memories for its task from every scope it may read, records pushed by its interests, one value per key (version heads, the most trusted claim across scopes) |
| flat (newest) | one shared append-only notes list, the newest lines that fit (what most multi-agent frameworks do) |
| flat_search (flat + BM25) | the same notes ranked by BM25 against the task and packed (plain RAG over a shared log) |
| none | no shared memory |
| engram_no_push / engram_chain / engram_no_trust | ablations: no interests; only the agent's own chain; no trust filter or dispute collapse |

Metrics: **coverage** = needed facts whose fresh value is in context;
**stale** = of corrected facts, share whose old value is in context;
**wrong** = of wrongly claimed facts, share whose wrong value is in context;
**accuracy** = the scripted reader's answers (it takes the most trusted cited
value, else the latest line).

![coverage vs agents](swarm_coverage_vs_agents.png)

![accuracy vs agents](swarm_accuracy_vs_agents.png)

Budget 1,500 tokens, seed 7; cells: coverage / stale / wrong / accuracy:

| condition | 100 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| engram | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 |
| engram_no_push | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 |
| engram_chain | 0.194 / 0.000 / 0.000 / 0.194 | 0.065 / 0.000 / 0.000 / 0.065 | 0.028 / 0.000 / 0.000 / 0.028 | 0.015 / 0.000 / 0.000 / 0.015 | 0.004 / 0.000 / 0.000 / 0.004 |
| engram_no_trust | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 |
| flat | 0.881 / 0.792 / 1.000 / 0.812 | 0.250 / 0.000 / 0.200 / 0.250 | 0.122 / 0.032 / 0.125 / 0.122 | 0.051 / 0.022 / 0.045 / 0.051 | 0.025 / 0.000 / 0.014 / 0.025 |
| flat_search | 1.000 / 1.000 / 1.000 / 0.850 | 1.000 / 1.000 / 1.000 / 0.775 | 1.000 / 1.000 / 1.000 / 0.765 | 1.000 / 1.000 / 1.000 / 0.754 | 0.480 / 0.391 / 0.552 / 0.402 |
| none | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |

| run | 100 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| questions x K needed | 20 x 8 | 25 x 8 | 50 x 8 | 100 x 8 | 250 x 8 |
| needed / corrected / wrongly claimed | 160 / 24 / 11 | 200 / 31 / 30 | 400 / 62 / 56 | 800 / 135 / 110 | 2000 / 330 / 286 |
| Engram context tokens (avg) | 732 | 764 | 848 | 880 | 905 |
| agent runs | 280 | 725 | 1,450 | 2,900 | 7,250 |
| experiment wall time (s) | 2.7 | 12.4 | 26.8 | 67.0 | 221.8 |
| auto-context latency p50 / p95 (ms) | 2.548 / 3.114 | 3.528 / 5.14 | 4.758 / 7.116 | 9.031 / 12.34 | 13.584 / 16.783 |
| CAS counter exact | True | True | True | True | True |
| peak RSS (MB, VmHWM) | 73 | 118 | 178 | 298 | 715 |
| board done / failed / lost leases | 98 / 2 / 0 | 490 / 10 / 0 | 980 / 20 / 0 | 1960 / 40 / 0 | 4900 / 100 / 0 |

![peak memory](swarm_memory.png)

![quality at 5,000 agents](swarm_quality.png)

![coverage vs budget](swarm_budget.png)

Budget sweep at 2,000 agents (coverage / stale / wrong):

| condition | 500 | 1,000 | 1,500 | 3,000 |
|---|---|---|---|---|
| engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| engram_no_push | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| engram_chain | 0.014 / 0.000 / 0.000 | 0.006 / 0.000 / 0.000 | 0.015 / 0.000 / 0.000 | 0.021 / 0.000 / 0.000 |
| engram_no_trust | 1.000 / 0.000 / 1.000 | 1.000 / 0.000 / 1.000 | 1.000 / 0.000 / 1.000 | 1.000 / 0.000 / 1.000 |
| flat | 0.011 / 0.000 / 0.018 | 0.022 / 0.000 / 0.018 | 0.051 / 0.022 / 0.045 | 0.099 / 0.030 / 0.064 |
| flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| none | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| flat_search accuracy | 0.749 | 0.754 | 0.754 | 0.741 |
| Engram accuracy | 1.000 | 1.000 | 1.000 | 1.000 |
| Engram context tokens | 492 | 886 | 880 | 880 |

Second seed (11) vs seed 7, coverage / stale / wrong:

| agents | condition | seed 7 | seed 11 |
|---|---|---|---|
| 100 | engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| 100 | flat | 0.881 / 0.792 / 1.000 | 0.950 / 0.815 / 0.583 |
| 100 | flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| 500 | engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| 500 | flat | 0.250 / 0.000 / 0.200 | 0.195 / 0.033 / 0.259 |
| 500 | flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| 1,000 | engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| 1,000 | flat | 0.122 / 0.032 / 0.125 | 0.135 / 0.000 / 0.056 |
| 1,000 | flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

### Reading the swarm numbers

* **Engram keeps every question agent fully and correctly informed from 100
  to 5,000 agents and from 500 to 3,000 tokens**: coverage 1.000 with no
  stale and no wrong value shown, accuracy 1.000. At 500 tokens this is new
  (0.635 in the first run).
* **Shared notes with search find the facts but not the truth.** Up to 2,000
  agents BM25 over a shared log puts every needed value in context, but
  always next to its superseded and its wrong versions (stale and wrong
  rates 1.0), so a reader picking a value is right 75 to 82 % of the time.
  At 5,000 agents the duplicates no longer fit and coverage halves (0.488,
  accuracy 0.399).
* **Newest-notes memory collapses with scale**: 0.90 coverage at 100
  agents, 0.25 at 500, 0.02 at 5,000 (the flat baselines move a few points
  from run to run: which notes are newest depends on how the concurrent
  writers interleave).
* **A strictly hierarchical memory is not enough**: the agent's own chain
  (`engram_chain`) reaches 0.4 to 21 % of what it needs, because every needed
  fact was found by another team. Since round 2 it shows no wrong value
  either: a claim the verifier refuted is not shown even when, in the
  reader's own chain, nothing opposes it.
* **Trust is what removes wrong claims**: without it (`engram_no_trust`)
  every wrong claim is back in the context (wrong rate 1.0).
* **Interests (push) add nothing measurable here** (`engram_no_push` equals
  `engram` everywhere in this run): the pull already finds the eight facts.
* **Memory**: the whole experiment process (harness, board, every agent of
  seven conditions, the engine) peaks at 80 MB for 100 agents, 409 MB for
  2,000 and 999 MB for 5,000.
* **Cost.** Wall time grows faster than N (51 s at 1,000 agents, 352 s at
  5,000) because the write phase runs thousands of scripted agents, the
  board and the verifier in one event loop; the automatic context costs a
  p50 of 8 to 19 ms per agent turn (round 2; it was 11 to 51 ms before, see
  "Round 2").

---

## 3. Engine micro-benchmarks

`bench/memory/micro.py`, raw results in `bench/results/memory/micro.json`
(load average about 2.2 during this run). Each point is a single run; the
run-to-run spread to assume is about 20 %.

### Write throughput

Fresh local-disk store per point, 16 shards, each thread writing unkeyed
episodic records (~110 characters) to its own scope. Three paths: the full
**engine** (catalog, hybrid index, change feed), the **log only**
(`Engram(store)` without an index: catalog and storage) and the **store
alone** (threads calling `ShardedLogStore.append` directly, no engine).

![write throughput](engram_write_throughput.png)

Records per second (fsyncs per record in brackets):

| path | durability | 1 thr | 8 thr | 64 thr | 256 thr |
|---|---|---|---|---|---|
| engine | none | 3,982 (0.00) | 2,216 (0.00) | 1,555 (0.00) | 1,612 (0.00) |
| engine | group | 1,875 (1.00) | 1,693 (0.63) | 1,711 (0.51) | 1,489 (0.47) |
| engine | sync | 2,552 (1.00) | 1,636 (1.00) | 1,420 (1.00) | 1,510 (1.00) |
| log only | none | 11,797 (0.00) | 8,584 (0.00) | 4,666 (0.00) | 3,493 (0.00) |
| log only | group | 2,875 (1.00) | 2,357 (0.63) | 3,418 (0.42) | 2,618 (0.47) |
| log only | sync | 4,715 (1.00) | 3,750 (1.00) | 4,259 (1.00) | 4,054 (1.00) |
| store alone | group | 4,016 (1.00) | 6,638 (1.00) | 7,974 (0.25) | 7,413 (0.07) |
| store alone | sync | 7,250 (1.00) | 12,012 (1.00) | 9,134 (1.00) | 8,324 (1.00) |

* **Group commit groups through the engine**: 0.5 to 0.7 fsyncs per record
  with 8 to 256 writers (1.00 at every thread count in the first run), and
  a lone writer is no longer delayed (1,830 vs 317 records/s).
* **Indexing is the write bottleneck**: durability `none` with the index
  1,550 to 3,750 records/s, without it 4,100 to 11,800. More threads do not
  help: the work is pure Python under the GIL.
* The store alone, with group commit, does 9,000+ records/s at 64 and 256
  threads with 0.26 and 0.07 fsyncs per record.

### Group commit on a slow disk

The full engine with every WAL fsync made 2 ms slower (a sleep, which
releases the GIL like a real fsync): a disk without a write cache or a
network volume. Solid: all threads write **one scope** (so one shard: many
agents writing their team's scope); dashed: a scope per thread.

![slow disk](engram_group_commit_slow_disk.png)

Full engine, every WAL fsync +2.0 ms (records/s, fsyncs per record):

| durability | 1 thr | 8 thr | 64 thr | 256 thr |
|---|---|---|---|---|
| group | 336 (1.00) | 1,092 (0.13) | 1,944 (0.07) | 1,718 (0.07) |
| sync | 342 (1.00) | 315 (1.00) | 309 (1.00) | 310 (1.00) |

With one hot scope `sync` is capped at one fsync per record (about 330/s
whatever the thread count); `group` shares each fsync among up to 16
records (0.06 to 0.07 fsyncs per record) and commits 2,000 to 2,200/s,
about what the engine does with no fsync at all. With a scope per thread
the 16 shards fsync in parallel, the engine is CPU-bound and the two modes
are level.

### Search and recall latency vs memory size

One engine on `mem://`, 16 shards; 1k / 10k / 100k synthetic records
(Zipf-distributed vocabulary of 5,000 words, 12 to 22 words each, 100 run
scopes, one entity per record); 200 queries of 5 words taken from a random
record; one thread.

![latency](engram_recall_latency.png)

| records | build (rec/s) | IVF | vector R@10 vs exact | search all p50 / p95 | search one scope p50 / p95 | recall 1,500 p50 / p95 |
|---|---|---|---|---|---|---|
| 1,000 | 4,549 | False | 1.0 | 0.99 / 1.14 | 0.14 / 0.19 | 0.47 / 0.81 |
| 10,000 | 5,233 | False | 1.0 | 2.29 / 2.94 | 0.69 / 0.99 | 3.5 / 5.33 |
| 100,000 | 3,687 | True | 0.501 | 6.35 / 10.26 | 2.48 / 4.13 | 8.24 / 13.8 |

* Searching every scope of 100,000 records takes about 24 ms (p95 50 ms)
  in pure Python, a scoped recall that packs 1,500 tokens about 23 ms. The
  all-scope numbers at 1,000 and 10,000 records are higher than in the
  first run (8.9 vs 4.8 ms) because of load: the first run's index and this
  one measure the same (4.9 and 4.8 ms at 1,000 records) when run back to
  back.
* The IVF's vector top 10 shares 50 % with exact vector search at 100k
  records (82 % in the first run): see "What did not improve".

### Cold start and crash recovery

Cold start: a store with N records in segments, reopened (a) with no
snapshot (full re-index), (b) with the snapshot written at close, (c)
after a crash: a child process reopened it, wrote 5 % more records and
died with `os._exit` (snapshot plus tail). "re-index of the same" re-indexes
(c) from scratch; "results equal" compares 50 queries' top 10 for (b) vs
(a) and (c) vs its re-index, "index state equal" the whole index (only up
to 50,000 records, where vectors are exact).

| records | snapshot (MB) | full re-index open (s) | snapshot open (s) | snapshot + 5% tail (s) | re-index of the same (s) | close incl. snapshot (s) | results equal | index state equal |
|---|---|---|---|---|---|---|---|---|
| 10,000 | 5.3 | 0.71 | 0.38 | 0.36 | 0.76 | 0.24 | True / True | True / True |
| 50,000 | 25.9 | 4.29 | 1.63 | 1.9 | 4.04 | 1.37 | True / True | True / True |
| 100,000 | 51.5 | 7.65 | 3.28 | 4.31 | 9.43 | 2.7 | True / True | - |
| 200,000 | 102.9 | 17.09 | 7.04 | 7.5 | 19.34 | 5.95 | True / False | - |

Crash recovery: a child process writes N records with a memtable large
enough that nothing leaves the WAL, then dies with `os._exit` (no close, no
segment flush). On copies of the directory we time the log store's
recovery (WAL replay) and a full `Engram.open`, and on a third copy we
append a torn half frame to one WAL first. The child writes without an
index, so there is no snapshot: the worst case for `Engram.open`.

![recovery](engram_recovery.png)

| records | WAL (MB) | log recovery (s) | replay MB/s | Engram.open (s) | recovered | torn tail: recovered |
|---|---|---|---|---|---|---|
| 1,000 | 0.57 | 0.03 | 19.0 | 0.122 | 1,000 | 1,000 |
| 10,000 | 5.68 | 0.198 | 28.7 | 0.764 | 10,000 | 10,000 |
| 50,000 | 28.49 | 1.03 | 27.7 | 4.0 | 50,000 | 50,000 |
| 100,000 | 57.03 | 2.212 | 25.8 | 8.461 | 100,000 | 100,000 |
| 200,000 | 114.24 | 5.475 | 20.9 | 19.349 | 200,000 | 200,000 |

* **No acknowledged record was lost**, with or without a torn tail.
* **WAL replay is linear and cheap** (about 25 MB/s, 5 s for 200,000
  records). With a snapshot, a restart costs the catalog replay, the
  snapshot load and the tail (see "What we changed", 2).

---

## Caveats, plainly

* **No model in the loop.** LoCoMo numbers are retrieval, not answers; the
  swarm's question agents are scripted readers of their real system
  prompts. Neither says how well a given LLM would use the context.
* **Hashing embedder only.** Every Engram number uses its model-free
  `HashingEmbedder`. Learned embeddings might raise the vector-only and
  fused numbers on LoCoMo; we did not measure that, so we make no claim about
  it.
* **Four retrieval weights were tuned on LoCoMo** (three conversations);
  the held-out seven are reported separately above, and the all-10 numbers
  include the tune split.
* **Published LoCoMo results are a different metric** (LLM answer accuracy
  with learned retrieval) and must not be compared with these recall numbers.
* **BM25 is rank_bm25 with default parameters** and our tokenizer, without
  stemming or stop words; Engram's lexical channel adds light stemming,
  entity-name weighting and scoped IDF. A tuned BM25 may narrow the gap.
* **One machine, shared, single runs** for throughput and latency; see the
  load averages in the JSON. The slow-disk numbers use a simulated fsync
  delay, not a real slow disk. Swarm quality numbers were checked with a
  second seed for N <= 1,000.
* **Synthetic swarm world.** Facts have unique subject ids that the question
  names; real needs are vaguer. See docs/ENGRAM_BENCH.md for the full list.
* **Code measured.** The working tree on 2026-12-30 (17:35 to 18:29 UTC for
  the full run, 18:31 to 18:38 for the write A/B): commit `056dd5e` plus
  this round's changes to `polis/engram/` and `bench/memory/`, and, in
  parallel, other engineers' uncommitted changes elsewhere in `polis/`
  (plugins, kernel, board), which the swarm exercises.
