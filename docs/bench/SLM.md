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

## Goal benchmark with a real model

The same world as in [GOAL.md](GOAL.md): writer agents each find one fact
through a tool and must share it; some facts are later corrected, some claims
are wrong and get rejected; then question agents answer 8 facts each from
whatever their harness put in their context (at most 1,500 tokens of memory).
Here the model decides every tool call and writes every answer. 32 question
agents (256 answers) at every size.

![accuracy with a real small model](slm_goal_accuracy.png)

<!-- slm-goal:start -->
<!-- slm-goal:end -->

*Accuracy*: answers that are the fresh, correct value. *Goal completion*: agents
with all 8 right. *Coverage*: needed facts whose fresh value was in the context,
which is the harness's part. *Stale*: corrected facts whose old value was in the
context too.

<!-- slm-notes -->

## Polis's first score was poor, and what we changed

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
versions are the harness's bookkeeping ([ENGRAM.md](../ENGRAM.md)). In the same
20-writer test Polis then scored 0.89, level with LangGraph.

The first run at 200 writers then showed a second problem. Polis scored 0.86
there, but 8 % of the needed facts were in memory and never reached the prompt,
with most of the budget unused: a fact whose other words are common ("unit
price of part ...") scored low next to better matches and was left out as weak.
Memory now keeps the best hit for each rare thing a question names, however low
it scores. Polis's rows in the first table are from after that change; every
other harness's rows did not need another run, since nothing of theirs changed.

**Those fixes were made while looking at this benchmark**, on seed 7, which the
tables above also use. So the fair test of it is on worlds nobody looked at
while tuning, with every harness on the same ones:

![held-out seeds](slm_heldout.png)

<!-- slm-heldout:start -->
<!-- slm-heldout:end -->

"Before the fix" is the same benchmark code with Polis as it was
(commit `42ef74e`).

<!-- heldout-notes -->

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
* CrewAI adds its own text to every task, so its writers' requests differ and
  are answered separately.
* OpenCode and DeepSeek Harness reach the model through the same local bridge as
  in [HARNESSES.md](HARNESSES.md).

## Caveats

* One seed at each size in the main table, two in the held-out one. With 256
  answers per run, differences of a few points are noise.
* Temperature 0 on a batching CPU server is not bit-for-bit repeatable.
* The benchmark was designed by Polis's authors. Its tasks (facts spread over
  many agents, corrected and disputed) are the ones Polis is built for.
* CrewAI's agent recalls 5 memories, fixed in its code, and a question needs 8.
* The crash variant exists only with the scripted model.

## Running

```bash
bench/slm/serve.sh build        # llama.cpp at the pinned commit
bench/slm/serve.sh fetch        # the model, 1.9 GB, checked
PY=/path/to/benchenv/bin/python bench/slm/run_all.sh
```

`SIZES=50 bench/slm/run_all.sh` is the short version. Raw results, with every
sampled answer, model call count and failure: `bench/results/slm/`.
