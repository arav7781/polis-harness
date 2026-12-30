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
   thread count, search/recall latency by memory size, crash recovery time
   by WAL size.

No model API is called anywhere. Every number below comes from the run
recorded in `bench/results/memory/` (machine, date, load average and
arguments are in each file).

```
python3 -m venv memenv && memenv/bin/pip install -e . -r bench/memory/requirements.txt
POLIS_BENCHDATA=/path/outside/the/repo memenv/bin/python -m bench.memory.run_all --full    # ~40 min
memenv/bin/python -m bench.memory.run_all --quick       # ~4 min smoke run, writes *_quick.json only
memenv/bin/python -m bench.memory.run_all --charts      # redraw charts from the JSON
memenv/bin/python -m bench.memory.tables                # print the tables below from the JSON
```

Machine: Intel Xeon @ 2.10 GHz, 4 vCPUs, 15.7 GB RAM, Linux x86_64,
CPython 3.13.18, local virtual disk. The machine was **shared**: two other
benchmark suites (harness comparisons and chaos tests) ran at the same time.
The full run (`--full`, 38 minutes: LoCoMo 12, micro-benchmarks 8, swarm
18; `run_all.json`) saw a 1-minute load average of about 4 on 4 vCPUs
during LoCoMo and the swarm; the micro-benchmarks were then re-run alone
(`python -m bench.memory.micro`, load 1.2 to 1.4) and those are the numbers
shown. Quality metrics (recall, coverage) do not depend on load; timings
do, and are best read as relative (one setting against another in the same
run).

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
| **Engram** | one engine (`mem://`, 16 shards) holding all 10 conversations; each turn is an `episodic` record in scope `run:<conversation>` with the speaker as entity (`person:<name>`) and the session date as `valid_from`; ranked by `engine.search` (hybrid: BM25 with light stems, hashing-embedder vectors, entities, priors), packed by `polis.engram.recall` (MMR, near-duplicate drop, one citation per line) with k = max(40, budget / 10) |
| Engram + digests | the same, after `Consolidator` wrote a 400-token digest of each `run:<conversation>`; recall puts the digest first (up to 60 % of the budget) and a turn counts as in context if a packed digest line cites it |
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
3-grams, no model), so we compare it like with like against lexical
baselines. A learned embedder plugs in through `CallableEmbedder`; it was not
used because embedding models are downloaded from a hub this machine cannot
reach.

### Results

![recall at k](locomo_recall_at_k.png)

Turn level, 1,536 answerable questions, 2,360 evidence turns:

| system | R@1 | R@5 | R@10 | R@20 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| **Engram** | **0.315** | **0.509** | **0.580** | **0.653** | **0.456** | **0.460** |
| Engram, no speaker entities | 0.277 | 0.488 | 0.561 | 0.632 | 0.422 | 0.431 |
| Engram lexical only | 0.319 | 0.516 | 0.589 | 0.658 | 0.459 | 0.465 |
| Engram vector only | 0.117 | 0.231 | 0.300 | 0.374 | 0.196 | 0.203 |
| BM25 | 0.252 | 0.454 | 0.532 | 0.603 | 0.385 | 0.398 |
| Recency | 0.000 | 0.002 | 0.010 | 0.025 | 0.007 | 0.004 |
| Random | 0.002 | 0.009 | 0.016 | 0.036 | 0.013 | 0.008 |

Session level (a session counts once its first turn is retrieved):

| system | R@1 | R@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| Engram | 0.533 | 0.795 | 0.707 | 0.731 |
| Engram, no speaker entities | 0.566 | 0.813 | 0.734 | 0.754 |
| Engram lexical only | 0.593 | 0.815 | 0.751 | 0.768 |
| Engram vector only | 0.294 | 0.556 | 0.467 | 0.501 |
| BM25 | 0.534 | 0.787 | 0.703 | 0.724 |
| Recency | 0.027 | 0.199 | 0.157 | 0.178 |
| Random | 0.039 | 0.198 | 0.176 | 0.191 |

(Session recall@10 and @20 are left out: with 19 to 32 sessions per
conversation, random order already reaches 0.39 and 0.74 there.)

![by category](locomo_by_category.png)

Recall@10 (turn level) by category:

| category | n | Engram | no speaker entities | lexical only | vector only | BM25 | Recency | Random |
|---|---|---|---|---|---|---|---|---|
| single-hop (4) | 841 | 0.671 | 0.663 | 0.688 | 0.387 | 0.638 | 0.012 | 0.015 |
| multi-hop (1) | 282 | 0.296 | 0.256 | 0.299 | 0.080 | 0.207 | 0.004 | 0.019 |
| temporal (2) | 321 | 0.669 | 0.644 | 0.666 | 0.329 | 0.615 | 0.009 | 0.017 |
| open-domain (3) | 92 | 0.301 | 0.276 | 0.302 | 0.082 | 0.265 | 0.014 | 0.019 |
| adversarial (5) | 446 | 0.392 | 0.628 | 0.603 | 0.306 | 0.591 | 0.011 | 0.014 |

![budget](locomo_budget.png)

Evidence inside a fixed context budget (share of evidence turns; in brackets
the share of questions with all their evidence inside):

| system | 1,000 tokens | 2,000 tokens | 4,000 tokens |
|---|---|---|---|
| **Engram** | **0.534** (0.58) | **0.615** (0.64) | **0.695** (0.71) |
| Engram + digests | 0.495 (0.54) | 0.600 (0.63) | 0.683 (0.70) |
| Engram, no speaker entities | 0.513 (0.56) | 0.592 (0.63) | 0.663 (0.68) |
| Engram ranking, plain packing | 0.563 (0.60) | 0.641 (0.67) | 0.718 (0.73) |
| Engram lexical only (plain packing) | 0.569 (0.61) | 0.639 (0.67) | 0.719 (0.73) |
| Engram vector only (plain packing) | 0.316 (0.36) | 0.410 (0.45) | 0.528 (0.55) |
| BM25 | 0.508 (0.57) | 0.583 (0.63) | 0.654 (0.68) |
| Recency | 0.024 (0.03) | 0.066 (0.07) | 0.136 (0.13) |
| Random | 0.039 (0.03) | 0.079 (0.06) | 0.153 (0.12) |

Latency on this run (one thread, machine shared, load about 4): Engram search with k = 100
over one conversation p50 13.9 ms / p95 25.3 ms; recall and pack p50 17.9 /
25.9 / 53.6 ms at 1,000 / 2,000 / 4,000 tokens; rank_bm25 scoring one
conversation p50 1.7 ms. Ingesting the 5,882 turns took 2.1 s.

### Reading the LoCoMo numbers

* **Engram beats BM25 on every answerable category** at the turn level:
  recall@10 0.580 vs 0.532, recall@1 0.315 vs 0.252, MRR 0.456 vs 0.385; the
  largest gain is on multi-hop (0.296 vs 0.207). Inside a fixed budget it puts
  0.534 / 0.615 / 0.695 of the evidence in context against BM25's 0.508 /
  0.583 / 0.654. At the session level the two are tied.
* **Almost all of that comes from Engram's lexical channel**, not from its
  vectors. Lexical only (BM25 with light stemming and double-weighted entity
  names, IDF over the whole store) is as good as the full engine (R@10 0.589
  vs 0.580); the hashing-embedder vectors alone reach 0.300. With a hashing
  embedder the vector channel is a word-form channel and does not add
  meaning, which is exactly where LoCoMo's paraphrased questions need help.
  This is the clearest place where a learned embedder would pay off.
* **The speaker entity is a double-edged prior.** Tagging each turn with its
  speaker helps answerable questions (R@10 0.580 vs 0.561 without, multi-hop
  0.296 vs 0.256) but costs a lot on adversarial questions (0.392 vs 0.628),
  which by construction name the wrong speaker: the entity boost pulls that
  speaker's turns up and pushes the evidence (the other speaker's turn) down.
  At the session level the entity-free engine is better too. Whether a
  memory should trust names in the query is a real design choice; for an
  agent that must also notice false premises, entities should re-rank less.
* **Citations cost context.** Engram's packed lines carry a citation
  (`[m_ab12.. | run:conv-26 | episodic | trust 1.00]`, about 12 tokens,
  against 2 for the baselines' `[D1:3]`), so fewer turns fit: the same ranking packed plainly reaches 0.563 / 0.641 /
  0.718. The citation is what lets an agent quote its source and the
  verifier trace it; the price is about 2.5 points of evidence at these
  budgets.
* **Digests do not help retrieval here.** A conversation digest is the same
  for every question; at 1,000 tokens it takes budget from turns that match
  the question (0.495 vs 0.534) and the gap closes as the budget grows (0.683
  vs 0.695 at 4,000). The pyramid is built for agents that need the big
  picture of a team's work (section 2), not for pinpoint recall in one
  dialogue.
* **Recency is useless for long-term memory**: the newest 4,000 tokens hold
  14 % of the evidence, below random order (15 %), because questions are
  spread over months of sessions.

---

## 2. Multi-agent context at scale

**Experiment.** `polis/engram_swarm.py`, documented in
[docs/ENGRAM_BENCH.md](../ENGRAM_BENCH.md), driven here by
`bench/memory/swarm.py`: one fresh process per point (`python -m
polis.engram_swarm --agents N --budget B --seed S --json`), raw reports in
`bench/results/memory/swarm.json`. N clue agents (real harness agents on the
Polis board, scripted policies, no model) each learn one fact; 5 % of facts
are later corrected by another agent, 2 % get a wrong claim from another
team that the verifier fails. Question agents (N / 20) each need K = 8 facts
held by other teams. We score what is placed in each question agent's
system prompt under the same token budget:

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

Budget 1,500 tokens, seed 7. Cells: coverage / stale / wrong / accuracy.

| condition | 100 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| **engram** | **1.000 / 0.000 / 0.000 / 1.000** | **1.000 / 0.000 / 0.000 / 1.000** | **1.000 / 0.000 / 0.000 / 1.000** | **1.000 / 0.000 / 0.000 / 1.000** | **1.000 / 0.000 / 0.000 / 1.000** |
| engram_no_push | 0.969 / 0.000 / 0.000 / 0.969 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 | 1.000 / 0.000 / 0.000 / 1.000 |
| engram_chain | 0.163 / 0.000 / 1.000 / 0.163 | 0.045 / 0.000 / 1.000 / 0.045 | 0.020 / 0.000 / 0.411 / 0.020 | 0.011 / 0.000 / 0.091 / 0.011 | 0.004 / 0.000 / 0.080 / 0.004 |
| engram_no_trust | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 | 1.000 / 0.000 / 1.000 / 1.000 |
| flat (newest) | 0.881 / 0.792 / 1.000 / 0.812 | 0.235 / 0.000 / 0.200 / 0.235 | 0.138 / 0.000 / 0.179 / 0.138 | 0.049 / 0.022 / 0.064 / 0.049 | 0.027 / 0.003 / 0.014 / 0.027 |
| flat_search (flat + BM25) | 1.000 / 1.000 / 1.000 / 0.850 | 1.000 / 1.000 / 1.000 / 0.775 | 1.000 / 1.000 / 1.000 / 0.765 | 1.000 / 1.000 / 1.000 / 0.764 | 0.500 / 0.391 / 0.563 / 0.404 |
| none | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

| run | 100 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| questions x K needed | 20 x 8 | 25 x 8 | 50 x 8 | 100 x 8 | 250 x 8 |
| needed / corrected / wrongly claimed facts | 160 / 24 / 11 | 200 / 31 / 30 | 400 / 62 / 56 | 800 / 135 / 110 | 2,000 / 330 / 286 |
| Engram memory context used (tokens, avg) | 1,331 | 1,376 | 1,382 | 1,376 | 1,386 |
| agent runs in the harness | 280 | 725 | 1,450 | 2,900 | 7,250 |
| experiment wall time (s) | 5.2 | 23.3 | 54.4 | 151.2 | 376.2 |
| auto-context latency p50 / p95 (ms) | 4.9 / 8.1 | 9.3 / 13.4 | 10.1 / 21.5 | 14.9 / 22.6 | 12.6 / 26.3 |
| shared CAS counter exact (increments = final = versions) | yes | yes | yes | yes | yes |
| board tasks done / failed (= the wrong claims) / lost leases | 98 / 2 / 0 | 490 / 10 / 0 | 980 / 20 / 0 | 1,960 / 40 / 0 | 4,900 / 100 / 0 |

![quality at 5,000 agents](swarm_quality.png)

![coverage vs budget](swarm_budget.png)

Budget sweep at 2,000 agents, seed 7 (coverage / stale / wrong):

| condition | 500 tokens | 1,000 | 1,500 | 3,000 |
|---|---|---|---|---|
| **engram** | 0.635 / 0.000 / 0.000 | **1.000 / 0.000 / 0.000** | **1.000 / 0.000 / 0.000** | **1.000 / 0.000 / 0.000** |
| engram_no_push | 0.645 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| engram_chain | 0.005 / 0.000 / 0.091 | 0.009 / 0.000 / 0.091 | 0.011 / 0.000 / 0.091 | 0.007 / 0.000 / 0.091 |
| engram_no_trust | 0.593 / 0.000 / 0.318 | 0.995 / 0.000 / 0.964 | 1.000 / 0.000 / 1.000 | 1.000 / 0.000 / 1.000 |
| flat (newest) | 0.026 / 0.000 / 0.000 | 0.034 / 0.015 / 0.064 | 0.049 / 0.022 / 0.064 | 0.124 / 0.059 / 0.045 |
| flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| none | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| accuracy: engram / flat_search | 0.635 / 0.767 | 1.000 / 0.750 | 1.000 / 0.764 | 1.000 / 0.761 |
| Engram memory context used (tokens) | 483 | 993 | 1,376 | 1,381 |

Run-to-run check, second seed (11) against seed 7 (coverage / stale / wrong):

| agents | condition | seed 7 | seed 11 |
|---|---|---|---|
| 100 | engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| 100 | flat | 0.881 / 0.792 / 1.000 | 0.894 / 1.000 / 1.000 |
| 100 | flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| 500 | engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| 500 | flat | 0.235 / 0.000 / 0.200 | 0.170 / 0.100 / 0.148 |
| 500 | flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| 1,000 | engram | 1.000 / 0.000 / 0.000 | 1.000 / 0.000 / 0.000 |
| 1,000 | flat | 0.138 / 0.000 / 0.179 | 0.117 / 0.092 / 0.056 |
| 1,000 | flat_search | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

### Reading the swarm numbers

* **Engram keeps every question agent fully and correctly informed from 100
  to 5,000 agents** at 1,500 tokens: coverage 1.000 with no stale and no wrong
  value shown, in about 1,380 tokens of memory context. These reruns match
  docs/ENGRAM_BENCH.md at 1,000 / 2,000 / 5,000 agents for every Engram
  condition; the flat baselines move a little with scheduling (e.g.
  flat_search coverage at 5,000 is 0.500 here, 0.475 there).
* **Shared notes with search find the facts but not the truth.** Up to 2,000
  agents BM25 over a shared log puts every needed value in context, but always
  next to its superseded and its wrong versions (stale and wrong rates 1.0),
  so a reader picking a value is right 76 to 85 % of the time. At 5,000
  agents the duplicates no longer fit and coverage halves (0.500, accuracy
  0.404).
* **Newest-notes memory collapses with scale**: 0.88 coverage at 100 agents,
  0.24 at 500, 0.03 at 5,000.
* **A strictly hierarchical memory is not enough**: the agent's own chain of
  digests and records (`engram_chain`) reaches 0.4 to 16 % of what it needs,
  because every needed fact was found by another team.
* **Trust is what removes wrong claims**: without it (`engram_no_trust`) every
  wrong claim is back in the context (wrong rate 1.0).
* **Tight budgets are Engram's weak spot.** At 500 tokens Engram's context
  holds 0.635 of the needed facts and flat_search 1.000; flat_search's
  accuracy (0.767, it still shows stale and wrong values) beats Engram's
  (0.635). The digest pyramid takes up to 60 % of the budget and each memory
  line carries a citation, so at 500 tokens too few specific facts fit. From
  1,000 tokens on, Engram is at 1.000. Making the digest share adapt to the
  budget would be the fix to try.
* **Interests (push) add little here** (`engram_no_push` 0.969 vs 1.000 at
  100 agents, equal elsewhere): the pull already finds the eight facts.
* **Cost.** The whole experiment's wall time grows faster than N (54 s at
  1,000 agents, 376 s at 5,000) because the write phase runs thousands of
  scripted agents, the board and the verifier in one event loop; the
  automatic context costs a p50 of 5 to 15 ms per agent turn.
* Peak RSS is not reported: `engram_swarm` reads `ru_maxrss`, which a child
  process inherits from its parent at fork on Linux, so with our driver it
  shows the driver's footprint (identical 2,340 MB for every point), not the
  experiment's.

---

## 3. Engine micro-benchmarks

`bench/memory/micro.py`, raw results in `bench/results/memory/micro.json`
(load average 1.2 to 1.4 during this run). An earlier pass of the write
sweep under heavier load (1-minute load about 4) is kept in
`micro_run1.json`; its numbers are within about 20 % of these, which is the
run-to-run spread to assume. Each point is a single run.

### Write throughput

Fresh local-disk store per point, 16 shards, each thread writing unkeyed
episodic records (~110 characters) to its own scope. Three paths: the full
**engine** (catalog, hybrid index, change feed), the **log only**
(`Engram(store)` without an index: catalog and storage) and the **store
alone** (threads calling `ShardedLogStore.append` directly, no engine).

![write throughput](engram_write_throughput.png)

Records per second (WAL fsyncs per record in brackets):

| path | durability | 1 thread | 8 threads | 64 threads | 256 threads |
|---|---|---|---|---|---|
| engine | none | 3,828 (0) | 2,544 (0) | 1,637 (0) | 1,726 (0) |
| engine | group | 317 (1.00) | 744 (1.00) | 1,242 (1.00) | 1,453 (1.00) |
| engine | sync | 2,132 (1.00) | 1,868 (1.00) | 1,805 (1.00) | 1,748 (1.00) |
| log only | none | 12,622 (0) | 8,996 (0) | 5,136 (0) | 4,729 (0) |
| log only | group | 374 (1.00) | 931 (1.00) | 3,032 (1.00) | 3,168 (1.00) |
| log only | sync | 4,507 (1.00) | 4,390 (1.00) | 4,602 (1.00) | 4,310 (1.00) |
| store alone | group | 390 (1.00) | 3,035 (1.00) | 10,348 (0.25) | 10,862 (0.07) |
| store alone | sync | 7,572 (1.00) | 14,650 (1.00) | 11,210 (1.00) | 10,845 (1.00) |

* **Indexing is the write bottleneck.** The full engine commits 1,600 to
  3,800 records/s; without the index the same path does 4,700 to 12,600
  (durability `none`). Every record is embedded (BLAKE2b feature hashing)
  and added to the BM25 postings under one index lock, in pure Python, so
  more threads do not help: throughput falls from 1 to 64 threads (GIL and
  lock contention) and stays flat after.
* **Finding: group commit never groups through the engine.** The store's
  group commit works on its own: at 64 and 256 threads one fsync covers 4
  and 15 appends (0.25 and 0.07 fsyncs per record), 10,000+ records/s. But
  through `Engram.remember` every record still costs one fsync (1.00 at
  every thread count), and `group` is *slower* than `sync` (317 vs 2,132
  records/s with one thread). The engine holds its per-shard lock across
  `store.append`, which in `group` mode waits up to `group_ms` (2 ms) for
  the flusher's fsync, so no second writer of that shard can join the
  batch. This is what makes compare-and-set simple, but it turns group
  commit into "sync plus a 2 ms wait". A fix would assign the sequence
  number and append under the lock, then wait for durability after
  releasing it (the store already hides a record from readers until it is
  durable). Not
  changed here: it is an engine design change, not a benchmark fix.
* **This disk's fsync is very cheap** (the store alone does 7,572 synced
  appends per second from one thread, about 0.13 ms each), which suggests a
  virtual disk with a write cache. On a disk where fsync costs milliseconds,
  `sync` would fall far below these numbers and the group-commit fix above
  would matter more.

### Search and recall latency vs memory size

One engine on `mem://`, 16 shards; 1k / 10k / 100k synthetic records
(Zipf-distributed vocabulary of 5,000 words, 12 to 22 words each, 100 run
scopes, one entity per record); 200 queries of 5 words taken from a random
record; one thread.

![latency](engram_recall_latency.png)

| records | build rate (rec/s) | vector index | vector recall@10 vs exact | search, all scopes p50 / p95 (ms) | search, one scope p50 / p95 | recall + pack 1,500 tokens p50 / p95 |
|---|---|---|---|---|---|---|
| 1,000 | 2,846 | exact | 1.000 | 4.8 / 5.1 | 0.36 / 0.41 | 0.67 / 1.02 |
| 10,000 | 3,141 | exact | 1.000 | 8.0 / 13.4 | 2.1 / 2.2 | 4.2 / 5.1 |
| 100,000 | 2,542 | IVF | 0.816 | 19.1 / 44.4 | 16.2 / 17.4 | 21.6 / 23.4 |

* Searching every scope of 100,000 records takes about 19 ms (p95 44 ms) in
  pure Python; a scoped recall that packs a 1,500-token context takes about
  22 ms. Growth from 10k to 100k is sublinear for the all-scope search (IVF
  probes about 15 % of the vectors) but close to linear for one scope,
  because a scope's share of the records grows with the store here (100,
  then 1,000 records per scope) and filtered candidates are scored one by
  one.
* The IVF costs recall: at 100k records, its vector top 10 shares 82 % with
  exact search. Lexical and entity channels are exact, so the fused search
  loses less than that, but we did not measure the fused loss.

### Crash recovery vs WAL size

A child process writes N records with a memtable large enough that nothing
leaves the WAL, then dies with `os._exit` (no close, no segment flush). On
copies of the directory we time the log store's recovery (WAL replay) and a
full `Engram.open` (replay, catalog rebuild and re-index), and on a third
copy we append a torn half frame to one WAL first.

![recovery](engram_recovery.png)

| records | WAL (MB) | log store recovery (s) | replay MB/s | Engram.open (s) | recovered | with a torn tail: recovered |
|---|---|---|---|---|---|---|
| 1,000 | 0.57 | 0.02 | 28.8 | 0.20 | 1,000 | 1,000 |
| 10,000 | 5.68 | 0.19 | 29.7 | 2.04 | 10,000 | 10,000 |
| 50,000 | 28.49 | 1.00 | 28.5 | 14.5 | 50,000 | 50,000 |
| 100,000 | 57.03 | 2.05 | 27.8 | 28.2 | 100,000 | 100,000 |
| 200,000 | 114.24 | 4.51 | 25.3 | 91.5 | 200,000 | 200,000 |

* **No acknowledged record was lost**, with or without a torn tail (the
  torn frame is cut and the WAL truncated).
* **WAL replay is linear and cheap** (about 28 MB/s, 4.5 s for 200,000
  records). In normal operation the memtable is flushed to a segment every
  4,096 records per shard, so the WAL a crash leaves is far smaller than
  these.
* **Re-indexing dominates a cold start**: `Engram.open` took 91 s for
  200,000 records, 20 times the replay, because the search index is a view
  rebuilt from the log on every open (every record re-embedded and
  re-tokenised), and the cost grows faster than linear (28 s at 100,000,
  91 s at 200,000). At millions of records a process restart would take
  many minutes; a persisted or lazily built index is the obvious next step.

---

## Caveats, plainly

* **No model in the loop.** LoCoMo numbers are retrieval, not answers; the
  swarm's question agents are scripted readers of their real system
  prompts. Neither says how well a given LLM would use the context.
* **Hashing embedder only.** Every Engram number uses its model-free
  `HashingEmbedder`. Learned embeddings might raise the vector-only and
  fused numbers on LoCoMo; we could not measure that here (the model hub is
  unreachable from this machine), so we make no claim about it.
* **Published LoCoMo results are a different metric** (LLM answer accuracy
  with learned retrieval) and must not be compared with these recall numbers.
* **BM25 is rank_bm25 with default parameters** and our tokenizer, without
  stemming or stop words; Engram's lexical channel adds light stemming and
  entity-name weighting, which probably explains part of its lead. A tuned
  BM25 (e.g. with a Porter stemmer) may narrow the gap; we did not run one.
* **One machine, shared, single runs** for throughput and latency (no
  repetitions); see the load averages in the JSON. Swarm quality numbers
  were checked with a second seed for N <= 1,000.
* **Synthetic swarm world.** Facts have unique subject ids that the question
  names; real needs are vaguer. See docs/ENGRAM_BENCH.md for the full list.
* **Code measured.** The working tree at 15:25 UTC on 2026-12-30: commit
  `dde8300` plus uncommitted changes made in parallel by the test work
  (Engram compaction keeps fenced records, the HLC counter carries over at
  999,999, `pack` drops a digest listed twice). We believe none of them
  changes what these benchmarks score (LoCoMo passes one digest per recall;
  the swarm's results match docs/ENGRAM_BENCH.md, measured before them). No
  change to `polis/` was made for these benchmarks.
