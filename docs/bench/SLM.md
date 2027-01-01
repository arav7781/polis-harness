# A real small model on every harness

The harness benchmarks elsewhere in this folder drive every framework with a
script, so that only the harness is measured. This page puts a real, small
language model in the script's place. The question: does what a harness puts in
front of an agent still work when the reader is a weak model instead of a
perfect one?

* **Model**: Qwen2.5-1.5B-Instruct, Qwen's own GGUF file on Hugging Face
  (8-bit, SHA-256 checked, Apache 2.0). Temperature 0.
* **Server**: llama.cpp (commit `c5d32a13`), on this machine's 4 CPU cores. No
  GPU, no paid API, nothing sent anywhere.
* **Everyone gets the same**: model, temperature, output limits, tools, task
  text and questions.

These are small-model results. They say nothing about large models and are not
comparable with any leaderboard.

## The two measures

The same world as in [GOAL.md](GOAL.md): writer agents each find one fact
through a tool and must share it; some facts are later corrected, some claims
are wrong and get refuted; then question agents answer 8 facts each from
whatever their harness put in their context (at most 1,500 tokens of memory).
Here the model decides every tool call and writes every answer. 32 question
agents (256 answers) in every run, several worlds (seeds) per size, the
harnesses in a shuffled order in each.

![how well each harness manages memory](fair_memory.png)

![how many tasks get finished](fair_tasks.png)

* **Memory, found and clean**: needed facts whose current value was in front of
  the agent, with no outdated or refuted value of the same fact beside it. This is
  the harness's part.
* **Tasks finished**: question agents with all 8 answers right. This is harness
  and model together, and a 1.5B model gets one of eight wrong easily, so *answers
  right* is shown too, and *reports filed right* for the writers.

These numbers come from the independent test: unseen worlds, rules fixed in advance
([review](TEST_REVIEW.md), [rules](TEST_PROTOCOL.md)). The cloud machine was replaced
during the runs; each world at each size ran whole on one of the two
(`bench/results/slm/independent/hosts.json`), and the one run that was cut off by it was
set aside and repeated (`discarded.json` there).

<!-- slm-goal:start -->

**50 writer agents, 32 question agents, 4 worlds**

| harness | memory: found and clean | found | outdated value shown | refuted value shown | Polis is | tasks finished | answers right | reports filed right | Polis is | context tokens per question |
|---|---|---|---|---|---|---|---|---|---|---|
| Polis | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) |  | 0.59 (0.47-0.72) | 0.91 (0.86-0.95) | 0.99 (0.98-1.00) |  | 191 |
| LangGraph | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.21 (0.16-0.28) | 0.82 (0.78-0.85) | 0.99 (0.98-1.00) | ahead | 382 |
| AutoGen | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.20 (0.16-0.25) | 0.78 (0.75-0.80) | 0.99 (0.98-1.00) | ahead | 443 |
| CrewAI | 0.96 (0.90-1.00) | 0.96 (0.90-1.00) | 0.11 (0.00-0.23) | 0.00 (0.00-0.00) | too close to call | 0.09 (0.00-0.16) | 0.74 (0.70-0.79) | 0.96 (0.94-0.98) | ahead | 448 |
| OpenAI Agents SDK | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.09 (0.00-0.19) | 0.74 (0.68-0.80) | 0.99 (0.98-1.00) | ahead | 382 |
| OpenCode | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.07 (0.03-0.16) | 0.71 (0.66-0.75) | 0.99 (0.98-1.00) | ahead | 483 |
| DeepSeek Harness | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.03 (0.00-0.06) | 0.61 (0.58-0.66) | 0.99 (0.98-1.00) | ahead | 541 |
| Plain asyncio | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.13 (0.03-0.28) | 0.78 (0.73-0.81) | 0.99 (0.98-1.00) | ahead | 379 |
| Keyword search, no harness | 0.99 (0.97-1.00) | 0.99 (0.97-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.52 (0.38-0.66) | 0.89 (0.85-0.94) | 0.99 (0.98-1.00) | too close to call | 380 |

**200 writer agents, 32 question agents, 4 worlds**

| harness | memory: found and clean | found | outdated value shown | refuted value shown | Polis is | tasks finished | answers right | reports filed right | Polis is | context tokens per question |
|---|---|---|---|---|---|---|---|---|---|---|
| Polis | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 0.00 (0.00-0.02) | 0.00 (0.00-0.00) |  | 0.66 (0.62-0.69) | 0.94 (0.94-0.95) | 1.00 (0.99-1.00) |  | 141 |
| LangGraph | 0.94 (0.92-0.95) | 0.94 (0.92-0.95) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | ahead | 0.01 (0.00-0.03) | 0.59 (0.54-0.67) | 1.00 (0.99-1.00) | ahead | 1,040 |
| AutoGen | 0.97 (0.96-0.98) | 0.97 (0.96-0.98) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | ahead | 0.08 (0.06-0.12) | 0.63 (0.55-0.71) | 1.00 (0.99-1.00) | ahead | 1,377 |
| CrewAI | 0.96 (0.95-0.97) | 0.96 (0.95-0.97) | 0.05 (0.00-0.17) | 0.00 (0.00-0.00) | ahead | 0.03 (0.00-0.06) | 0.55 (0.49-0.61) | 0.96 (0.95-0.97) | ahead | 1,388 |
| OpenAI Agents SDK | 0.91 (0.88-0.93) | 0.91 (0.88-0.93) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | ahead | 0.01 (0.00-0.03) | 0.48 (0.41-0.58) | 1.00 (0.99-1.00) | ahead | 1,322 |
| OpenCode | 0.90 (0.88-0.92) | 0.90 (0.88-0.92) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | ahead | 0.00 (0.00-0.00) | 0.41 (0.36-0.45) | 1.00 (0.99-1.00) | ahead | 1,421 |
| DeepSeek Harness | 0.92 (0.91-0.94) | 0.92 (0.91-0.94) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | ahead | 0.02 (0.00-0.03) | 0.46 (0.38-0.53) | 1.00 (0.99-1.00) | ahead | 1,483 |
| Plain asyncio | 0.92 (0.88-0.95) | 0.92 (0.88-0.95) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | ahead | 0.00 (0.00-0.00) | 0.50 (0.46-0.53) | 1.00 (0.99-1.00) | ahead | 1,319 |
| Keyword search, no harness | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 0.00 (0.00-0.00) | 0.00 (0.00-0.00) | too close to call | 0.45 (0.31-0.66) | 0.89 (0.86-0.93) | 1.00 (0.99-1.00) | too close to call | 1,321 |

Mean over the worlds, lowest and highest in brackets. "Ahead" or "behind" only when the two ranges do not overlap. Runs that failed or were skipped: 0.

<!-- slm-goal:end -->

## With a learned embedder

LangGraph, AutoGen and CrewAI rank by vectors, and the adapters give them Polis's
offline hashing embedder. The tester called that the largest handicap in the setup
and ran the three again with all-MiniLM-L6-v2, a small learned model, on the same
worlds at 200 writers. All three found fewer of these exact-id facts with it, so the
tables above keep their better rows.

| harness | embedder | memory: found and clean | tasks finished | answers right |
|---|---|---|---|---|
| LangGraph | Polis's hashing embedder | 0.94 (0.92-0.95) | 0.01 (0.00-0.03) | 0.59 (0.54-0.67) |
| LangGraph | all-MiniLM-L6-v2 | 0.77 (0.76-0.78) | 0.00 (0.00-0.00) | 0.46 (0.46-0.47) |
| AutoGen | Polis's hashing embedder | 0.97 (0.96-0.98) | 0.08 (0.06-0.12) | 0.63 (0.55-0.71) |
| AutoGen | all-MiniLM-L6-v2 | 0.87 (0.85-0.89) | 0.02 (0.00-0.03) | 0.53 (0.44-0.62) |
| CrewAI | Polis's hashing embedder | 0.96 (0.95-0.97) | 0.03 (0.00-0.06) | 0.55 (0.49-0.61) |
| CrewAI | all-MiniLM-L6-v2 | 0.88 (0.84-0.91) | 0.00 (0.00-0.00) | 0.47 (0.45-0.51) |

Raw results: `bench/results/slm/independent/goal_learned.json`.

## The setups tried

_Development results, used only to choose the setups._

Every harness was tried in three setups on its own memory feature, with this
model, on one tuning world (seed 7, 200 writers), and keeps the one with the most
answers right. Polis ran at its defaults, but its *code* had been improved in
several rounds while looking at this kind of task (next section), which the
others can't have. That is an advantage for Polis that no protocol removes.

<!-- slm-setups:start -->

| harness | setup | found | answers right |  |
|---|---|---|---|---|
| Polis | Engram's automatic context, all settings at their defaults | 0.996 | 0.945 | **used** |
| LangGraph | Store, one item per team and key, semantic search; the best hits that fit the budget | 0.973 | 0.531 |  |
| LangGraph | the same, the 80 best hits | 0.789 | 0.551 |  |
| LangGraph | the same, the 120 best hits | 0.902 | 0.606 | **used** |
| AutoGen | ListMemory, every finding; the newest that fit the budget | 0.859 | 0.406 |  |
| AutoGen | ListMemory, a correction replaces the old entry of the same team and key; the newest that fit | 0.930 | 0.586 |  |
| AutoGen | ChromaDBVectorMemory (autogen-ext), a correction replaces the old entry; its 140 best hits, about what fits the budget | 0.953 | 0.613 | **used** |
| CrewAI | Memory, recalled by the agent itself (CrewAI fixes that at 5 memories) | 0.152 | 0.117 |  |
| CrewAI | Memory.recall(question, limit=300) put into the task's context, a correction replaces the old memory; the best hits that fit the budget | 0.914 | 0.551 | **used** |
| CrewAI | the same, the 80 best hits | 0.742 | 0.543 |  |
| OpenAI Agents SDK | notes in the shared run context, shown by dynamic instructions; the newest that fit the budget | 0.852 | 0.395 |  |
| OpenAI Agents SDK | the same, a correction replaces the old note of the same team and key | 0.945 | 0.516 | **used** |
| OpenAI Agents SDK | the same, only the 80 newest notes | 0.519 | 0.289 |  |
| OpenCode | an instructions file with the newest notes that fit the budget | 0.856 | 0.449 |  |
| OpenCode | the same, a correction replaces the old note of the same team and key | 0.914 | 0.465 | **used** |
| OpenCode | the same, only the 80 newest notes | 0.527 | 0.297 |  |
| DeepSeek Harness | AGENTS.md with the newest notes that fit the budget | 0.840 | 0.297 |  |
| DeepSeek Harness | the same, a correction replaces the old note of the same team and key | 0.918 | 0.406 | **used** |
| DeepSeek Harness | the same, only the 80 newest notes | 0.531 | 0.355 |  |
| Plain asyncio | a shared Python list; the newest notes that fit the budget | 0.863 | 0.375 |  |
| Plain asyncio | the same, a correction replaces the old note of the same team and key | 0.926 | 0.531 | **used** |
| Plain asyncio | the same, only the 80 newest notes | 0.535 | 0.309 |  |
| Keyword search, no harness | a shared Python list with one note per team and key, ranked by BM25 (rank_bm25); the best that fit | 0.996 | 0.906 | **used** |
| Keyword search, no harness | the same, the 40 best notes | 0.875 | 0.820 |  |
| Keyword search, no harness | the same, the 20 best notes | 0.875 | 0.805 |  |

One world (seed 7), 200 writers, 32 question agents, the small model. The setup with the most right answers runs from here on. Polis's row is its code after the last change; the setups of the others were chosen on the same world.

<!-- slm-setups:end -->

## How Polis changed while this was built

Polis lost this benchmark the first time. At 20 writers it answered 0.39 of the
questions right, against 0.89 for LangGraph and 0.88 for plain asyncio with a
shared list. The scripted benchmarks had not shown it: a script reads a crowded
context perfectly, a 1.5B model does not. Three things were in its way:

1. Every memory line carried a citation (`[ab12cd run:r1 key v3 trust 0.92]`),
   and the budget was filled to the brim with loosely related records.
2. The system prompt explained tools and sub-agents that a question agent does
   not have.
3. Correcting a fact meant quoting its version number back, which the model
   could not do reliably, so corrections got lost.

Now an agent without memory tools gets plain lines, weakly related memories are
left out, prompt sections about tools go only to agents that have them, and
versions are the harness's bookkeeping ([ENGRAM.md](../ENGRAM.md)).

The first run at 200 writers then showed a second problem. Polis answered 0.86
there, but 8 % of the needed facts were in memory and never reached the prompt,
with most of the budget unused: a fact whose other words are common ("unit
price of part ...") scored low next to better matches and was left out as weak.
Memory now keeps the best hit for each rare thing a question names, however low
it scores.

All development runs, from before and after each change, are in
`bench/results/slm/dev/`. They are not used for any published number.

## How it is wired

* `bench/goal/llm_policy.py` turns a real model into the benchmark's agent
  policy, the same in every framework: the same writer prompt, the same two
  tools (`observe`, `share`), the same answer format. Each adapter turns `share`
  into its framework's own memory.
* **Repairs, the same for everyone.** A turn that is not a valid tool call gets a
  short error and at most two more tries; both are counted in the tables.
* **One gateway in front of the model** (`bench/slm/gateway.py`). It keeps the
  model's first answer to each distinct request and gives the same answer to
  whoever sends that request again. Writers send identical requests in most
  frameworks, so their model behaves identically there; what a question agent
  sees differs per harness, so those answers are its own. It also stops
  generating after the first tool call of a turn, the only one the benchmark
  uses. **Times measured through it are not a speed comparison**, so none are
  shown.
* CrewAI adds its own text to every task, and Polis's tool results carry record
  ids, so some of their writers' requests differ and are answered separately.
* OpenCode and DeepSeek Harness reach the model through the same local bridge as
  in [HARNESSES.md](HARNESSES.md).

## Caveats

* The benchmark was designed by Polis's authors, who also wrote every adapter. Its
  tasks (facts spread over many agents, corrected and disputed) are the ones Polis
  is built for. [PUBLIC.md](PUBLIC.md) has benchmarks others designed.
* Every fact has an id that the question names. That suits memories that match
  words (Polis, keyword search) more than ones that match meaning.
* Polis's search was changed after seeing it miss facts on this kind of task (above).
  The others got three setups each, not code.
* Polis is told which thing a fact is about as a separate field; the others have it
  only in the text.
* OpenCode and DeepSeek Harness are coding agents without a shared memory store. Their
  rows measure a notes file cut to its newest 1,500 tokens.
* An application can beat its framework's plain memory with code of its own. One
  that split the question and searched the store once per item would find nearly
  everything in any harness; the adapters are not allowed to use the question's
  shape, and Polis's memory, which does this for any text, gets no other help.
* Temperature 0 on a batching CPU server is not bit-for-bit repeatable.
* The crash variant exists only with the scripted model.

## Running

```bash
bench/slm/serve.sh build        # llama.cpp at the pinned commit
bench/slm/serve.sh fetch        # the model, 1.9 GB, checked
PY=/path/to/benchenv/bin/python SEEDS=<a,b,c> bench/slm/run_all.sh
```

`SIZES=50` makes it short. Raw results, with every
sampled answer, model call count and failure: `bench/results/slm/`.
