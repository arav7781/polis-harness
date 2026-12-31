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
stores with the same offline embedder as Polis. The OpenAI Agents SDK has no
searchable memory, so its session carries everything, where that fits the model.
OpenCode and DeepSeek Harness have no such memory either and would only repeat
that row. "Keyword search, no harness" is about 20 lines around BM25.

| benchmark | what it asks | data used | model | official scoring |
|---|---|---|---|---|
| [LongMemEval](#longmemeval-finding-the-evidence) | does memory find the evidence among ~48 chat sessions? | all of LongMemEval_S that has evidence | none | yes, its retrieval metrics |
| [LoCoMo](#locomo-answering-from-long-conversations) | answers from conversations that span months | 100 questions, 2 of 10 conversations | small | yes, token F1 |
| [MemoryAgentBench](#memoryagentbench-facts-that-change) | facts that contradict each other; the newest wins | 50 of 100 questions per pool | small | yes, substring match |
| [Deep research](#deep-research-in-a-team) | a team looks things up step by step and answers from shared memory | HotpotQA and MuSiQue, 16 questions per sample, all documents of both dev sets | small | yes, answer F1 and exact match |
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
from the two shortest conversations of the seven that Engram's retrieval
settings were *not* tuned on.

<!-- locomo:start -->
<!-- locomo:end -->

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
<!-- mab:end -->

## Deep research in a team

![Deep research](public_research.png)

Questions that no single document answers, from two public sets with official
answers and official scoring: [HotpotQA](https://hotpotqa.github.io) (Yang et al.,
EMNLP 2018; two documents per question) and
[MuSiQue](https://github.com/StonyBrookNLP/musique) (Trivedi et al., TACL 2022;
two to four steps, built so that steps can't be skipped).

A department works on 16 questions at once, with one shared memory. For each
question a lead decides what to look up first; researchers search once each and
share what they found, with its source; the lead decides again from what the harness puts in
front of it; researchers fill the gaps; the lead answers from memory. Every harness
gets the same search tool (BM25, three paragraphs a search, over every document of
the whole dev set: 66,635 and 21,100), model, prompts, step limits, order of phases
and 1,500 tokens of memory. The harness decides one thing: which findings reach the
lead.

* **Answer F1, exactly right**: the two projects' own metrics.
* **Right evidence read**: gold documents that the question's researchers got to see.
* **Own findings at hand**: findings of the question's own team that were in the
  lead's context at the end. This is the memory measure.
* **Answers nobody read**: answers whose words are in no document the team saw.

<!-- research:start -->
<!-- research:end -->

"One search, one answer" is the same model with one search and no team. A harness
that does not beat it gains nothing from its team here.

The adapters use the setups chosen on the goal benchmark. **No harness was tuned on
this task, Polis included.** The authors tried it on 24 development questions per
set, which no other sample can contain.

## BFCL: calling the right function

![BFCL](public_bfcl.png)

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
