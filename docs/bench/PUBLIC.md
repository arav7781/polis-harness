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
Polis's authors; the numbers are to come from an independent run of the frozen code
([TESTER.md](TESTER.md)). **That run is pending.** Only LongMemEval has numbers below, from
the authors' own run of 31 December 2026. Every memory gets the same question and hands over its
best hits that fit 1,200 tokens. LangGraph, CrewAI and AutoGen use their own
stores with the same offline embedder as Polis. The OpenAI Agents SDK has no
searchable memory, so its session carries everything, where that fits the model.
OpenCode and DeepSeek Harness have no such memory either and would only repeat
that row. "Keyword search, no harness" is about 20 lines around BM25.

| benchmark | what it asks | data used | model | official scoring |
|---|---|---|---|---|
| [LongMemEval](#longmemeval-finding-the-evidence) | does memory find the evidence among ~48 chat sessions? | all of LongMemEval_S that has evidence | none | yes, its retrieval metrics |
| [LoCoMo](#locomo-answering-from-long-conversations) | answers from conversations that span months | 100 questions, 2 of 10 conversations | small | yes, token F1 |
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

Left out, as the official script does: 30 abstention questions and 51 with no marked user turn. Index: rust. Run 2026-12-31T12:27:56Z.

<!-- longmemeval:end -->

How to read it. Engram is ahead of the benchmark's own BM25 baseline and of
LangGraph's store at every level. Most of that lead over the official BM25 is
better word splitting: BM25 with Engram's tokenizer comes close to Engram, and
at session level the two are within each other's interval. LangGraph's store
ranks by vectors alone, and here it gets the same offline hashing embedder that
Engram uses. A learned embedding model would lift it (and Engram); none was used.

## LoCoMo: answering from long conversations

_Pending._

<!-- ![LoCoMo QA](public_locomo.png) -->

[LoCoMo](https://github.com/snap-research/locomo) (Maharana et al., ACL 2024),
question answering with the official prompts and token F1. The questions come
from the two shortest conversations of the seven that Engram's retrieval
settings were *not* tuned on.

<!-- locomo:start -->
<!-- locomo:end -->

The retrieval side of LoCoMo, on
all ten conversations, is in [MEMORY.md](MEMORY.md).

## MemoryAgentBench: facts that change

_Pending._

<!-- ![MemoryAgentBench](public_memoryagentbench.png) -->

[MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (Hu et al.,
ICLR 2026), the conflict-resolution task with single-hop questions: a pool of
numbered facts contradicts itself, and the fact with the largest number is the
current one. Official prompt and metric. Two things are ours, the same for every
system: each fact is stored as one memory (the paper feeds larger chunks), and
every memory may hand over about 1,200 tokens.

<!-- mab:start -->
<!-- mab:end -->

## Deep research in a team

_Pending._

<!-- ![Deep research](public_research.png) -->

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
<!-- research:end -->

"One search, one answer" is the same model with one search and no team. A harness
that does not beat it gains nothing from its team here.

The adapters use the setups chosen on the goal benchmark. **No harness was tuned on
this task, Polis included.** The authors tried it on development questions that
no other sample can contain.

## BFCL: calling the right function

_Pending._

<!-- ![BFCL](public_bfcl.png) -->

The [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)
v3, single-turn Python categories. This one measures the model more than the
harness; the question is whether a harness leaves the model as good at calling
functions as it is alone. The harness's first model call is scored with the
leaderboard's checker, and every harness hands over the same function schemas.

<!-- bfcl:start -->
<!-- bfcl:end -->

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
