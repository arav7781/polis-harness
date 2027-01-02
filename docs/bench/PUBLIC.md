# Public benchmarks

Popular benchmarks for agent memory and tool use that can be run and scored here
without paying for a model, on official data with official scoring. Where a
benchmark needs a language model, it is a small one that runs on this machine
([SLM.md](SLM.md) says which and how).

**Read these numbers for what they are.** Each is a comparison of harnesses
under one small model, on the sample the chart states. None is comparable with
a leaderboard or with a published score, which use large models, whole
datasets and sometimes another metric.

**The same rules for everybody.** The runners and every adapter were written by
Polis's authors; the numbers come from an independent run of the frozen code
([TESTER.md](TESTER.md)). Every memory gets the same question and hands over its
best hits that fit 1,200 tokens. LangGraph, CrewAI and AutoGen use their own
stores with the same offline embedder as Polis; the tester ran them again with a learned one (all-MiniLM-L6-v2), and the
verdicts below compare Polis with the better of the two. The OpenAI Agents SDK has no
searchable memory, so its session carries everything, where that fits the model.
OpenCode and DeepSeek Harness have no such memory either and would only repeat
that row. "Keyword search, no harness" is about 20 lines around BM25.

| benchmark | what it asks | data used | model | official scoring |
|---|---|---|---|---|
| [LongMemEval](#longmemeval-finding-the-evidence) | does memory find the evidence among ~48 chat sessions? | all of LongMemEval_S that has evidence | none | yes, its retrieval metrics |
| [LoCoMo](#locomo-answering-from-long-conversations) | answers from conversations that span months | 100 questions, 3 of 10 conversations | small | yes, token F1 |
| [MemoryAgentBench](#memoryagentbench-facts-that-change) | facts that contradict each other; the newest wins | 50 of 100 questions per pool | small | yes, substring match |
| [Deep research](#deep-research-in-a-team) | a team looks things up step by step and answers from shared memory | HotpotQA, 16 questions per sample, all documents of its dev set | small | yes, answer F1 and exact match |
| [BFCL v3](#bfcl-calling-the-right-function) | the right function with the right arguments | 100 questions, 4 categories | small | yes, its AST checker |

## LongMemEval: finding the evidence

![LongMemEval retrieval](public_longmemeval.png)

[LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025)
hides the answer to a question in one or more of about 48 chat sessions. Its
retrieval evaluation asks whether memory brings that evidence up. It needs no
model and no judge, so it is the cleanest number on this page: every question
that can be scored, the official metrics, and no setting of Engram was tuned on
this data.

<!-- longmemeval:start -->

**Whole sessions indexed**

| system | any evidence @5 | all evidence @5 | nDCG@5 | any evidence @10 | all evidence @10 | nDCG@10 |
|---|---|---|---|---|---|---|
| **Polis (Engram)** | 0.955 | 0.845 | 0.881 | 0.974 | 0.916 | 0.896 |
| BM25, Engram's tokenizer | 0.948 | 0.831 | 0.867 | 0.967 | 0.897 | 0.882 |
| BM25, the benchmark's own baseline | 0.888 | 0.742 | 0.771 | 0.926 | 0.823 | 0.794 |
| LangGraph store, same embedder | 0.778 | 0.496 | 0.546 | 0.881 | 0.654 | 0.595 |
| Newest first | 0.251 | 0.055 | 0.102 | 0.434 | 0.127 | 0.147 |
| Random | 0.148 | 0.041 | 0.065 | 0.325 | 0.098 | 0.104 |

**Turns indexed, session found**

| system | any evidence @5 | all evidence @5 | nDCG@5 | any evidence @10 | all evidence @10 | nDCG@10 |
|---|---|---|---|---|---|---|
| **Polis (Engram)** | 0.890 | 0.726 | 0.697 | 0.919 | 0.804 | 0.718 |
| BM25, Engram's tokenizer | 0.864 | 0.685 | 0.665 | 0.904 | 0.773 | 0.688 |
| BM25, the benchmark's own baseline | 0.742 | 0.527 | 0.540 | 0.833 | 0.644 | 0.572 |
| LangGraph store, same embedder | 0.647 | 0.394 | 0.433 | 0.749 | 0.484 | 0.466 |
| Newest first | 0.174 | 0.033 | 0.033 | 0.394 | 0.103 | 0.062 |
| Random | 0.041 | 0.005 | 0.015 | 0.105 | 0.014 | 0.025 |

**Turns indexed, exact turn found**

| system | any evidence @5 | all evidence @5 | nDCG@5 | any evidence @10 | all evidence @10 | nDCG@10 |
|---|---|---|---|---|---|---|
| **Polis (Engram)** | 0.876 | 0.652 | 0.682 | 0.912 | 0.757 | 0.712 |
| BM25, Engram's tokenizer | 0.835 | 0.613 | 0.649 | 0.890 | 0.721 | 0.680 |
| BM25, the benchmark's own baseline | 0.716 | 0.489 | 0.531 | 0.804 | 0.592 | 0.564 |
| LangGraph store, same embedder | 0.618 | 0.358 | 0.423 | 0.699 | 0.444 | 0.455 |
| Newest first | 0.029 | 0.007 | 0.010 | 0.081 | 0.024 | 0.022 |
| Random | 0.041 | 0.005 | 0.015 | 0.096 | 0.009 | 0.024 |

**All evidence @5 by question type** (whole sessions indexed)

| type | questions | Polis (Engram) | BM25, same tokenizer | BM25, its own baseline | LangGraph store |
|---|---|---|---|---|---|
| knowledge-update | 72 | 0.972 | 0.972 | 0.958 | 0.681 |
| multi-session | 121 | 0.727 | 0.703 | 0.562 | 0.281 |
| single-session-assistant | 5 | 1.000 | 1.000 | 0.800 | 0.800 |
| single-session-preference | 30 | 0.800 | 0.700 | 0.700 | 0.367 |
| single-session-user | 64 | 1.000 | 1.000 | 0.938 | 0.781 |
| temporal-reasoning | 127 | 0.811 | 0.811 | 0.701 | 0.472 |

Left out, as the official script does: 30 abstention questions and 51 with no marked user turn. Index: rust. Run 2027-01-02T04:41:37Z.

<!-- longmemeval:end -->

How to read it. Engram is ahead of the benchmark's own BM25 baseline and of
LangGraph's store at every level. Most of that lead over the official BM25 is
better word splitting: BM25 with Engram's tokenizer comes close to Engram, and
at session level the two are within each other's interval. LangGraph's store
ranks by vectors alone, and here it gets the same offline hashing embedder that
Engram uses. A learned embedding model would lift it (and Engram); none was used.

## LoCoMo: answering from long conversations

![LoCoMo QA](public_locomo.png)

[LoCoMo](https://github.com/snap-research/locomo) (Maharana et al., ACL 2024),
question answering with the official prompts and token F1. The questions come
from three conversations (conv-42, conv-43, conv-47) of the seven that Engram's retrieval
settings were *not* tuned on.

<!-- locomo:start -->

| system | questions | F1 ± 95% | adversarial (26) | multi-hop (16) | open-domain (2) | single-hop (37) | temporal (19) | input tokens per question | errors |
|---|---|---|---|---|---|---|---|---|---|
| Polis | 100 | 0.239 ± 0.063 | 0.192 | 0.075 | 0.000 | 0.412 | 0.126 | 1,079 | 0 |
| LangGraph | 100 | 0.239 ± 0.065 | 0.385 | 0.073 | 0.000 | 0.244 | 0.196 | 1,417 | 0 |
| AutoGen | 100 | 0.214 ± 0.066 | 0.269 | 0.243 | 0.000 | 0.177 | 0.208 | 1,524 | 0 |
| OpenAI Agents SDK | 100 | 0.074 ± 0.037 | 0.077 | 0.045 | 0.000 | 0.112 | 0.026 | 12,656 | 61 |
| CrewAI | 100 | 0.262 ± 0.070 | 0.500 | 0.113 | 0.000 | 0.223 | 0.164 | 1,442 | 0 |
| Keyword search, no harness | 100 | 0.261 ± 0.068 | 0.192 | 0.104 | 0.000 | 0.431 | 0.183 | 1,416 | 0 |
| Full context, no harness | 100 | 0.197 ± 0.057 | 0.115 | 0.162 | 0.000 | 0.334 | 0.090 | 23,856 | 0 |
| No memory | 100 | 0.180 ± 0.068 | 0.538 | 0.004 | 0.000 | 0.100 | 0.015 | 82 | 0 |

<!-- locomo:end -->

**Nobody is clearly ahead.** Polis is too close to call with LangGraph (0.27 with a learned embedder), CrewAI, AutoGen, keyword search, the
full conversation and even no memory at all. With a model this small the test separates little: 26 of the 100 questions have no
answer in the conversation, and a model that sees nothing says so.

**Not a fair row:** the OpenAI Agents SDK carries the whole conversation in its session. Two of the three were too long for the model's 32k
window, so 61 questions got no answer and count as 0. On conv-42, which fits, it got 0.19, Polis 0.27 and keyword search 0.31 (39 questions).

The retrieval side of LoCoMo, on
all ten conversations, is in [MEMORY.md](MEMORY.md).

## MemoryAgentBench: facts that change

![MemoryAgentBench](public_memoryagentbench.png)

[MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (Hu et al.,
ICLR 2026), the conflict-resolution task with single-hop questions: a pool of
numbered facts contradicts itself, and the fact with the largest number is the
current one. Official prompt and metric. Two things are ours, the same for every
system: each fact is stored as one memory (the paper feeds larger chunks), and
every memory may hand over about 1,200 tokens.

<!-- mab:start -->

| system | 6k tokens (455 facts) | 32k tokens (2,310 facts) | 262k tokens (18,332 facts) | input tokens per question (first pool) | errors |
|---|---|---|---|---|---|
| Polis | 0.54 ± 0.14 | 0.64 ± 0.13 | 0.52 ± 0.14 | 491 | 0 |
| LangGraph | 0.48 ± 0.14 | 0.58 ± 0.14 | 0.38 ± 0.14 | 1,329 | 0 |
| AutoGen | 0.40 ± 0.14 | 0.38 ± 0.14 | 0.30 ± 0.13 | 1,624 | 0 |
| OpenAI Agents SDK | 0.36 ± 0.13 | does not fit | does not fit | 7,097 | 0 |
| CrewAI | 0.50 ± 0.14 | 0.56 ± 0.14 | 0.44 ± 0.14 | 1,353 | 0 |
| Keyword search, no harness | 0.40 ± 0.14 | 0.50 ± 0.14 | 0.42 ± 0.14 | 1,332 | 0 |
| Full context, no harness | 0.36 ± 0.13 | does not fit | does not fit | 7,092 | 0 |
| No memory | 0.14 ± 0.10 | 0.14 ± 0.10 | 0.16 ± 0.10 | 191 | 0 |

**Is the right answer in what memory hands over?** (all 100 questions per pool, no model)

| system | 6k tokens | 32k tokens | 262k tokens |
|---|---|---|---|
| Polis | 1.00 in 305 tokens | 1.00 in 353 tokens | 1.00 in 358 tokens |
| LangGraph | 0.96 in 1,135 tokens | 0.97 in 1,135 tokens | 0.88 in 1,135 tokens |
| AutoGen | 0.96 in 1,217 tokens | 0.94 in 1,216 tokens | 0.81 in 1,216 tokens |
| CrewAI | 0.96 in 1,170 tokens | 0.97 in 1,170 tokens | - |
| Keyword search, no harness | 1.00 in 1,133 tokens | 1.00 in 1,136 tokens | 1.00 in 1,134 tokens |

<!-- mab:end -->

Polis has the highest score in every pool. Compared question by question it is clearly ahead of AutoGen in the two larger pools, of keyword
search in the two smaller ones and of the OpenAI Agents SDK in the one that fits it. Against LangGraph and CrewAI it is too close to call in all three. With a learned
embedder CrewAI got 0.52, 0.60 and 0.44, LangGraph 0.46, 0.58 and 0.40, AutoGen 0.34, 0.38 and 0.36.

Polis and keyword search always had the right answer in what they handed over. The difference between them is the reading: Polis leaves out the
superseded facts and hands over about 350 tokens, keyword search 1,100.

CrewAI compares every new memory with every other one in the batch, so loading the 18,332 facts took it about two and a half hours.

## Deep research in a team

![Deep research](public_research.png)

Questions that no single document answers, with official answers and official
scoring: [HotpotQA](https://hotpotqa.github.io) (Yang et al., EMNLP 2018), two
documents per question.

A department works on 16 questions at once, with one shared memory. For each
question a lead decides what to look up first; researchers search once each and
share what they found, with its source; the lead decides again from what the harness puts in
front of it; researchers fill the gaps; the lead answers from memory. Every harness
gets the same search tool (BM25, three paragraphs a search, over every document of
the whole dev set, 66,635 of them), model, prompts, step limits, order of phases
and 1,500 tokens of memory. The harness decides one thing: which findings reach the
lead.

* **Answer F1, exactly right**: HotpotQA's own metrics.
* **Right evidence read**: gold documents that the question's researchers got to see.
* **Own findings at hand**: findings of the question's own team that were in the
  lead's context at the end. This is the memory measure.
* **Answers nobody read**: answers whose words are in no document the team saw.

<!-- research:start -->

**HotpotQA (2 steps): 3 samples of 16 questions, 66,635 documents**

| harness | answer F1 | exactly right | Polis is | right evidence read | memory: own findings at hand | right evidence at hand | Polis is | answers nobody read | context tokens |
|---|---|---|---|---|---|---|---|---|---|
| Polis | 0.14 (0.00-0.21) | 0.10 (0.00-0.19) |  | 0.65 (0.62-0.66) | 0.78 (0.66-0.89) | 0.54 (0.50-0.59) |  | 0.31 (0.25-0.33) | 297 |
| LangGraph | 0.32 (0.12-0.49) | 0.25 (0.12-0.38) | too close to call | 0.70 (0.62-0.75) | 0.99 (0.98-1.00) | 0.60 (0.56-0.62) | behind | 0.16 (0.08-0.25) | 1,456 |
| AutoGen | 0.17 (0.12-0.23) | 0.12 (0.06-0.19) | too close to call | 0.69 (0.59-0.75) | 1.00 (1.00-1.00) | 0.55 (0.53-0.59) | behind | 0.04 (0.00-0.11) | 1,862 |
| CrewAI | 0.29 (0.13-0.43) | 0.21 (0.06-0.38) | too close to call | 0.68 (0.66-0.72) | 0.99 (0.98-1.00) | 0.51 (0.44-0.59) | behind | 0.26 (0.07-0.55) | 1,509 |
| OpenAI Agents SDK | 0.18 (0.06-0.28) | 0.15 (0.06-0.19) | too close to call | 0.66 (0.62-0.72) | 0.76 (0.66-0.84) | 0.44 (0.38-0.50) | too close to call | 0.11 (0.00-0.20) | 1,452 |
| OpenCode | 0.20 (0.06-0.36) | 0.19 (0.06-0.31) | too close to call | 0.70 (0.62-0.81) | 0.81 (0.78-0.84) | 0.47 (0.41-0.53) | too close to call | 0.16 (0.09-0.30) | 1,555 |
| DeepSeek Harness | 0.18 (0.06-0.33) | 0.15 (0.06-0.25) | too close to call | 0.64 (0.56-0.69) | 0.92 (0.77-1.00) | 0.45 (0.41-0.53) | too close to call | 0.09 (0.00-0.20) | 1,607 |
| Plain asyncio | 0.15 (0.06-0.21) | 0.08 (0.06-0.12) | too close to call | 0.68 (0.66-0.69) | 0.81 (0.77-0.84) | 0.49 (0.47-0.50) | too close to call | 0.16 (0.08-0.27) | 1,448 |
| Keyword search, no harness | 0.27 (0.12-0.41) | 0.21 (0.12-0.31) | too close to call | 0.70 (0.62-0.78) | 0.99 (0.97-1.00) | 0.66 (0.62-0.72) | behind | 0.16 (0.08-0.27) | 1,454 |
| One search, one answer, no team | 0.29 (0.23-0.38) | 0.25 (0.12-0.38) |  | 0.55 (0.53-0.59) | - | - |  | 0.00 (0.00-0.00) | 379 |

Mean over the samples, lowest and highest in brackets. Runs that failed: 0. Agents that failed inside a finished run: 0.

<!-- research:end -->

**Polis did worst.** The table's "Polis is" compares the ranges of three samples, which says little. Compared question by question over all 48 questions, the
rule fixed before the run, Polis is **clearly behind** LangGraph (by 0.18, 95% interval 0.07 to 0.30), CrewAI, keyword search and the
single search without a team, and too close to call with AutoGen, the OpenAI Agents SDK, OpenCode, DeepSeek Harness and plain asyncio.

The reason shows in "own findings at hand": Polis put 78% of what the team had found in front of the lead, LangGraph, AutoGen, CrewAI and keyword search 99 to
100%. Its context leaves out what doesn't look related to the question, even with room to spare, and the second step of a search often doesn't.

"One search, one answer" is the same model with one search and no team. A harness
that does not beat it gains nothing from its team here, and none did clearly: the best, LangGraph, got 0.32 against 0.29.

The adapters use the setups chosen on the goal benchmark. **No harness was tuned on
this task, Polis included.** The authors tried it on development questions that
no other sample can contain.

## BFCL: calling the right function

![BFCL](public_bfcl.png)

The [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
v3, single-turn Python categories. This one measures the model more than the
harness; the question is whether a harness leaves the model as good at calling
functions as it is alone. The harness's first model call is scored with the
leaderboard's checker, and every harness hands over the same function schemas.

<!-- bfcl:start -->

| system | right ± 95% | simple (40) | multiple (20) | parallel (20) | irrelevance (20) | input tokens | errors |
|---|---|---|---|---|---|---|---|
| Polis | 0.84 ± 0.07 | 0.95 | 0.95 | 0.85 | 0.50 | 496 | 0 |
| LangGraph | 0.85 ± 0.07 | 0.95 | 0.95 | 0.75 | 0.65 | 355 | 0 |
| AutoGen | 0.85 ± 0.07 | 0.95 | 0.95 | 0.75 | 0.65 | 360 | 0 |
| OpenAI Agents SDK | 0.85 ± 0.07 | 0.95 | 0.95 | 0.75 | 0.65 | 355 | 0 |
| CrewAI | 0.83 ± 0.07 | 0.88 | 0.95 | 0.75 | 0.70 | 385 | 0 |
| Model alone, no harness | 0.85 ± 0.07 | 0.95 | 0.95 | 0.75 | 0.65 | 355 | 0 |

<!-- bfcl:end -->

No harness is clearly better or worse than the model alone. Polis does a little better where several calls are needed at once and a little worse at
leaving all functions alone when none fits (0.50 against 0.65).

## Popular benchmarks that did not run here

| benchmark | why not |
|---|---|
| LongMemEval, answers | scored by GPT-4o as the judge, a paid call |
| [BEAM](https://arxiv.org/abs/2510.27246) (memory over 1M to 10M tokens) | answers are scored by an LLM judge; a 1.5B model judging itself would mean nothing |
| [MultiAgentBench / MARBLE](https://arxiv.org/abs/2503.01935) | milestones, planning and communication are scored by an LLM |
| tau-bench, tau2-bench | needs a model that can hold a policy, 16 tools and a long dialogue, plus a second model playing the customer. The runner is built and works offline ([OFFICIAL.md](OFFICIAL.md)); with this model the score would only show that the model is too small |
| [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) (deep research over 100,000 fixed documents) | scored by an LLM judge (Qwen3-32B), and made to be hard for the largest models. Plan for a model of 30B or more, on a GPU |
| [FRAMES](https://huggingface.co/datasets/google/frames-benchmark) (multi-step questions over Wikipedia) | official scoring is an LLM rater; needs all the linked articles in a long context |
| [MuSiQue](https://github.com/StonyBrookNLP/musique) (research in two to four steps) | the runner has it (`python -m bench.research.run --sets musique`), but the 1.5B model got none of 8 development questions right, with a team or without. It needs a larger model; we have not measured which size is enough |
| SWE-bench, Terminal-Bench | need a container per task and a strong coding model |
| GAIA | the dataset is gated behind terms its reader must accept, and it needs open web access |
| WebArena, OSWorld | need hosted web sites or virtual machines |

The first four can run with your own model and key; see
[OFFICIAL.md](OFFICIAL.md) for the ones that are wired up.

## Running them

```bash
bench/slm/serve.sh build && bench/slm/serve.sh fetch       # once
PY=/path/to/benchenv/bin/python bench/slm/run_all.sh       # everything here and in SLM.md
python -m bench.memory.longmemeval                         # LongMemEval alone: two minutes, no model
```

Datasets are downloaded to `$POLIS_BENCHDATA` (default `~/benchdata`), outside
the repository, and checked against a recorded SHA-256. Raw results:
`bench/results/slm/` and `bench/results/memory/longmemeval.json`.
