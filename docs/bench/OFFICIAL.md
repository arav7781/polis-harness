# Official benchmarks with real models: LoCoMo QA and tau-bench

This page explains the runners in `bench/official/`. They put Polis and four
other agent harnesses (LangGraph, AutoGen, the OpenAI Agents SDK, CrewAI)
through two published benchmarks with a real model, on the owner's key, under
a hard spending cap:

| benchmark | what it measures | metric |
|---|---|---|
| **LoCoMo QA** (Maharana et al., ACL 2024) | memory over very long conversations: can the agent answer questions about things said weeks and dozens of sessions ago, and how much context does its memory spend to get there | official token F1 by category; BLEU-1 and an LLM judge as labelled extras |
| **tau-bench** retail and airline (Yao et al., 2024) | goal completion: an agent follows a policy, uses tools on a database and talks to a simulated customer until the customer's goal is met | reward (database state and required answers), pass^k over k trials |

**Status: built and checked offline only.** Every runner, adapter, scorer, the
cost meter, resume and the report were run end to end with a scripted model
and no network (see [Checked offline](#checked-offline)). No real model has
been called, so there are **no results yet**:
[OFFICIAL_RESULTS.md](OFFICIAL_RESULTS.md) says so and shows only the
pipeline check. The numbers appear there after you run the commands below with
your own key.

## How the comparison is kept fair

* **One model client for every harness.** Each harness gets a small bridge
  into its own documented custom-model interface (a LangChain
  `BaseChatModel`, an AutoGen `ChatCompletionClient`, an Agents SDK `Model`, a
  CrewAI `BaseLLM`, the Polis `llm` service; `bench/official/bridges.py`).
  The bridge forwards each call to one client (`bench/official/llm.py`), so
  every harness uses the same provider, model, temperature (default 0) and
  output limit, and its tokens are counted and priced the same way. A
  harness's own temperature or max-token settings are ignored. What differs is
  only the harness: its agent loop, system prompt, memory, history handling and
  tool handling.
* **Each harness is used the way its documentation shows** (table below), with
  the same instructions text where the harness has a slot for it.
* **The same items for everyone.** LoCoMo questions are a seeded sample
  (`--seed`), and the category-5 option order is seeded per question. The
  report compares harnesses only on the items *all* of them finished and
  prints that count; a harness that errors on an item gets the item scored as
  a wrong answer (with the error recorded), and an item that was not run is
  listed as missing, not scored.
* **Uncertainty is shown.** Every score has a 95% interval over items. Small
  samples give wide intervals; a difference inside them is not a result.
* **Same embeddings.** Stores that need an embedding function (LangGraph's
  `InMemoryStore` index, CrewAI's memory) get the same local
  `HashingEmbedder(384)` that Engram uses internally, so no harness gets
  better embeddings than another and nothing is paid for embeddings. (A paid
  embedding API is not wired in: it would need its own price and cap.)

### How each harness is wired

| harness | LoCoMo QA: where the conversation lives and how it reaches the model | tau-bench: conversation and tools |
|---|---|---|
| Polis | Engram (`mem://`), every turn a record in scope `run:<conversation>` (kind episodic, speaker as entity, session date as `valid_from`); Engram's automatic context section puts the memories for the question into the system prompt, `budget_tokens = --memory-budget` (default 1,200, Engram's default) | one agent on one session, `agent.run` per user turn; tools registered as Polis tools |
| LangGraph | `InMemoryStore` with a vector index, one item per turn; a `prompt` function runs `store.search(namespace, query=question)` and adds the best hits that fit `--memory-budget` as a system message (LangGraph's documented long-term-memory pattern) | `create_react_agent` + `InMemorySaver` checkpointer, one `thread_id`; tools as `StructuredTool` |
| AutoGen | autogen-ext's `ChromaDBVectorMemory` holding every turn; the best hits of `query(question)` that fit `--memory-budget` go to `AssistantAgent(memory=[ListMemory])` | one `AssistantAgent` across turns, `reflect_on_tool_use=True`, `max_tool_iterations = --max-steps` |
| OpenAI Agents SDK | `SQLiteSession` holding the conversation (one item per LoCoMo session); the SDK replays the whole session as history | `Runner.run(..., session=SQLiteSession)`; tools as `FunctionTool` with the environment's JSON schema |
| CrewAI | CrewAI's unified `Memory` (LanceDB) with every turn; `memory.recall(question)`, as documented for direct use, and its best hits that fit `--memory-budget` go before the task (an agent's own recall is fixed at 5 memories); CrewAI may call the model to analyse a query, which is counted as `memory` calls and paid. The memory is set read-only after loading so one question's answer cannot leak into the next | `Agent.kickoff_async(messages)`, the previous turn's `messages` (tool calls included) carried into the next turn; CrewAI has no session object |
| full context (baseline, no harness) | the official non-RAG prompt: `CONV_START_PROMPT` + every session (`get_input_context`) + the question, one call | – |
| no memory (baseline, no harness) | the question prompt alone: the floor | – |

## LoCoMo QA

* **Paper**: A. Maharana, D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, Y. Fang,
  *Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL 2024.
* **Data**: `data/locomo10.json` from https://github.com/snap-research/locomo:
  10 conversations (19 to 32 sessions each), 1,986 questions. License
  **CC BY-NC 4.0** (non-commercial). The runner downloads it once to
  `$POLIS_BENCHDATA/locomo/` (default `~/benchdata/locomo/`, never inside the
  repo), checks its SHA-256 and parses it as JSON only. It is not
  redistributed: result rows hold the question's id (`conv-26#12`), its
  category, the model's answer and the scores, not the dataset's question or
  gold-answer text (`--keep-text` adds them for your own inspection; don't
  publish such files).
* **Protocol**, ported from the repo's `task_eval/gpt_utils.py`,
  `evaluate_qa.py` and `evaluation.py` (read as text; that code is not run):
  one question per call, temperature 0, at most **32** answer tokens; the
  question prompt `QA_PROMPT` (or `QA_PROMPT_CAT_5`) word for word; category 2
  gets *"Use DATE of CONVERSATION to answer with an approximate date."*;
  category 5 (adversarial) is asked as two options, one of them *"Not mentioned
  in the conversation"*, and a bare `a`/`(a)` answer is mapped back to the
  option text. Memory lines use the official RAG format
  `"<session date>: <speaker> said, \"<text>\""` (+ `" and shared <caption>"`).
  Two small deviations, both documented in the code: the official code orders
  the category-5 options with an unseeded `random`, we seed it per question so
  every harness gets the same order; and the full-context baseline counts
  tokens as characters / 4 instead of tiktoken (it only matters when a
  conversation does not fit `--context-tokens`, default 128,000; LoCoMo's
  conversations are about 14k-28k tokens, so they fit).
* **Metrics** (`bench/official/scoring.py`):
  * **F1, the official LoCoMo metric**: normalisation (lowercase, punctuation
    and commas dropped, `a an the and` dropped), Porter stemming, token F1.
    Multi-hop (category 1) splits prediction and gold on commas and averages
    the best match per gold part; open-domain (3) uses the gold answer before
    the first `;`; adversarial (5) scores 1 when the answer contains *no
    information available* or *not mentioned*. The stemmer is a port of
    NLTK's `PorterStemmer` (default mode), checked against NLTK's reference
    output for all 23,531 words of its test vocabulary. The headline is the
    mean F1 over categories 1-4 (what most later papers report); category 5 is
    shown separately.
  * **BLEU-1** (secondary, not in the LoCoMo repo; reported by later papers such
    as Mem0): clipped unigram precision times brevity penalty, simple regex
    tokens (not NLTK's `word_tokenize`), so it can differ slightly from papers.
  * **J, LLM judge** (secondary, off unless `--judge`; one extra call per
    question, categories 1-4): the CORRECT/WRONG prompt of Mem0's LoCoMo
    evaluation (Chhikara et al. 2025, *Mem0: Building Production-Ready AI
    Agents with Scalable Long-Term Memory*; `evaluation/metrics/llm_judge.py`
    in mem0ai/mem0). **That file could not be fetched while this runner was
    written** (that repository was not reachable from the build machine), so
    `JUDGE_PROMPT` in `scoring.py` is the published prompt as reproduced from
    memory. Before you publish J numbers, open that file and diff the prompt;
    fix `JUDGE_PROMPT` if they differ. F1 does not depend on it. Use a
    different judge model from the answering model where you can
    (`--judge-model`).

## tau-bench (retail, airline)

* **Paper**: S. Yao, N. Shinn, P. Razavi, K. Narasimhan, *τ-bench: A Benchmark for
  Tool-Agent-User Interaction in Real-World Domains*, 2024 (arXiv 2406.12045).
* **Code and data**: https://github.com/sierra-research/tau-bench, **MIT
  license**; retail has 115 test tasks, airline 50. The runner **imports the
  official package at run time on your machine**; it is not bundled and nothing
  of it was run while building this (its source was read as text to get the
  interface right).
* **What is official and what is not.** The environment is used unchanged:
  `tau_bench.envs.get_env` (database, tool implementations, policy wiki, tasks)
  and its reward (`calculate_reward`: the final database must hash to the
  ground truth's, and every required output string must appear in something
  the agent said). The *agent* is each harness's own loop instead of
  tau-bench's `ToolCallingAgent`: the wiki is the agent's instructions, every
  tool in `env.tools_info` becomes a harness tool whose call is
  `env.step(Action(name, kwargs))`, and every reply to the customer is
  `env.step(Action("respond", {"content": reply}))`, exactly the two kinds of
  step tau-bench's own agents take. The *user simulator* is tau-bench's
  `LLMUserSimulationEnv` behaviour with its own system prompt (taken from the
  installed package at run time), the same message flow and `###STOP###` to
  end; its calls go through the benchmark's metered client rather than
  litellm, so they count against the cap (the environment is built with
  `user_strategy="human"`, which makes no call, and its user is replaced).
* **Step limit**: tau-bench's `max_num_steps = 30` model calls per task
  (`--max-steps`), counted over the whole conversation for every harness.
  A harness's own internal extra calls that are not agent steps (Polis's
  context compaction, CrewAI's memory analysis) are paid but not counted as
  steps.
* **pass^k** exactly as `tau_bench.run.display_metrics`: for each task with c
  successes in n trials, C(c, k) / C(n, k), averaged over tasks. Use
  `--trials 3` or more for pass^2, pass^3. Only tasks with all trials count
  (a partly resumed task waits for the rest).
* **Differences from tau-bench's own agent that remain**: tau-bench's
  `ToolCallingAgent` executes only the first tool call of a message; harnesses
  that make several tool calls in one turn have them executed one after
  another, in order. User-simulator token usage is the provider's report,
  while tau-bench's own records litellm's cost estimate.

## MultiAgentBench / MARBLE: planned, not built

MARBLE (Zhu et al., 2025, *MultiAgentBench: Evaluating the Collaboration and
Competition of LLM agents*, https://github.com/ulab-uiuc/MARBLE) measures
multi-agent coordination (research, bargaining, coding, database, Minecraft,
Werewolf). It was not built in this round, for three reasons:

1. **MARBLE is itself the harness.** Its `Engine` creates every agent as
   `marble.agent.BaseAgent` and drives them through its own coordination
   modes (graph, star, chain, tree), calling `agent.act(task) ->
   (result, communication)`, `plan_task()`, `plan_tasks_for_children()` and
   `plan_next_agent()`. Comparing harnesses means replacing that agent class.
2. **Its scores are mostly LLM-judged** (task score, planning and
   communication 1-5, milestones), so every run also pays a judge model, and
   judge variance needs several runs.
3. **Environment**: Python 3.9-3.11 with poetry; the database scenario needs
   Docker, Minecraft a Java server.

The adapter, when built: a `BaseAgent` subclass per harness whose `act(task)`
runs that harness's conversation (`bench/official/harnesses.py`) with MARBLE's
environment actions (`env.action_handler_descriptions`) plus MARBLE's
`new_communication_session` tool as harness tools, returning MARBLE's
`(result, communication)` pair; installed by replacing `BaseAgent` in
`marble.engine.engine` before the engine starts; model calls through the same
metered client; MARBLE's own evaluator unchanged. Start with the `research`
and `bargaining` scenarios (no Docker), graph mode, 10 tasks.

## Run it with your key

### 1. Install (once, in a virtual environment)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[studio]'                          # Polis + the model router (httpx)
pip install -r bench/harnesses/requirements.txt     # LangGraph, AutoGen, Agents SDK, CrewAI, matplotlib
pip install git+https://github.com/sierra-research/tau-bench    # only for tau-retail / tau-airline
```

### 2. Your key and your prices

Put the provider's key in its usual environment variable; the runner reads it
there and nowhere else (it never asks for, stores, logs or writes a key):

```bash
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY, DEEPSEEK_API_KEY, GEMINI_API_KEY, MISTRAL_API_KEY, ...
```

`--model` is `<provider>/<model id>` with the provider ids of
`polis/studio/catalog.json` (openai, anthropic, gemini, deepseek, mistral,
groq, xai, together, fireworks, openrouter, qwen, ollama, ...); `--base-url`
points at a gateway or a local server.

Then open `bench/official/prices.json` and fill in the input and output price
per **1 million tokens** for every model you will use (agent, tau-bench user
simulator, judge), copied from your provider's pricing page on the day you
run. The file ships with every price set to `null`: no price in this repo is a
statement of current prices. A real run refuses to start for a model without a
price, because the cap cannot work without one (`--price-in`/`--price-out`
set the agent model's price on the command line instead).

### 3. Dry run, then estimate the cost

```bash
# no network, scripted model: proves the install and measures each harness's prompt sizes
python -m bench.official.run --bench locomo-qa --harness polis,langgraph,autogen,openai-agents,crewai,full-context,no-memory --dry-run --tasks 40
python -m bench.official.run --bench tau-retail --dry-run --tau-env official --tasks 10    # tau-bench installed: real wiki and tools
# estimate from those token counts and your prices
python -m bench.official.run --bench locomo-qa --harness polis,langgraph,autogen,openai-agents,crewai,full-context,no-memory \
    --model openai/gpt-4.1-mini --tasks 200 --estimate
python -m bench.official.run --bench tau-retail --model openai/gpt-4.1-mini --tasks 20 --trials 3 --estimate
```

The estimate multiplies, per harness, the mean tokens per item measured in
the dry run by your prices: **expected** (dry-run input, half the output limit
per call) and **ceiling** (input x 1.33 for tokenizer differences, the full
output limit on every call; for tau-bench also every task running to the step
limit). Dry-run input tokens are the real prompts each harness builds (system
prompt, memory, history, tool schemas), counted as characters / 4.

What the checked-in dry runs measured (`bench/results/official/*/dry-run/`),
for orientation; multiply by your own prices:

These costs were measured before AutoGen and CrewAI were moved to their
retrieval setups; AutoGen now sends far less than shown here.

| LoCoMo QA, per question | input tokens | calls |
|---|---:|---:|
| Polis (Engram, budget 1,200) | ~1,570 | 1 |
| LangGraph (store, k = 20) | ~1,140 | 1 |
| CrewAI (memory, limit 5) | ~2,060 | 1 agent + 2 memory |
| AutoGen (ListMemory: whole conversation) | ~27,700 | 1 |
| OpenAI Agents SDK (session: whole conversation) | ~27,500 | 1 |
| full context (baseline) | ~23,600 | 1 |
| no memory (baseline) | ~80 | 1 |

So for the full set (1,986 questions), the whole-conversation systems
(AutoGen, Agents SDK, full context) each send roughly 47-55 million input
tokens, the retrieval systems 2-4 million; output is at most 32 tokens per
call; the judge adds about 400 input tokens per question. For tau-bench the
toy environment's numbers do not transfer: the real retail and airline policy
wikis alone are about 1,400-1,500 tokens and every call also carries 14-16 tool
schemas and the conversation so far, and real models take more steps; run the
`--tau-env official` dry run and the estimate.

### 4. Run

```bash
python -m bench.official.run --bench locomo-qa \
    --harness polis,langgraph,autogen,openai-agents,crewai,full-context,no-memory \
    --model openai/gpt-4.1-mini --max-usd 20 --tasks 200 [--judge --judge-model openai/gpt-4o]

python -m bench.official.run --bench tau-retail \
    --harness polis,langgraph,autogen,openai-agents,crewai \
    --model openai/gpt-4.1-mini --user-model openai/gpt-4o --max-usd 20 --tasks 20 --trials 3

python -m bench.official.run --bench tau-airline ...same options...
python -m bench.official.report            # writes docs/bench/OFFICIAL_RESULTS.md and the charts
```

* **The cap** (`--max-usd`, required): before every call the meter reserves
  that call's worst case (input estimated pessimistically at 3 characters per
  token, plus the full output limit) and refuses the call if spent + in flight
  + worst case would pass the cap. Every call carries an output limit, so no
  answer can overrun its reservation. After the call the reservation is
  replaced by the provider's reported usage. When the cap is reached the run
  stops cleanly; items in flight are not written. The cap is **per
  invocation**; `bench/results/official/<bench>/<model>/runs.jsonl` records
  what each invocation spent, and every result row has its own cost.
* **Resume**: run the same command again (with a new cap). Finished items are
  skipped. Changing the model, temperature, output limit or the memory
  settings for an existing result file is refused; use `--results-dir` for a
  new set.
* **Order**: harnesses run one after another in the order given, so a cap that
  runs out part way leaves the last harnesses with fewer items; the report
  then compares everyone on the smaller common set. Use a cap large enough for
  the estimate's total, or run one harness per command.
* **Variance**: temperature 0 is not deterministic for most providers. For
  tau-bench, use `--trials 3` or more; for LoCoMo, at least a few hundred
  questions to get intervals of a few F1 points. Run all harnesses with the
  same model in the same period (providers change models behind a name).

### What gets written

* `bench/results/official/<bench>/<model>/<harness>.jsonl`: one line per item
  (question or task trial) with the prediction or the actions taken, the
  scores, tokens and cost by purpose (agent, user, judge, memory,
  compaction), latency, errors; `<harness>.meta.json` with the settings and
  package versions; `runs.jsonl` with each invocation's spending.
* `docs/bench/OFFICIAL_RESULTS.md` and `docs/bench/official_*.png`: tables
  (common item set, 95% intervals, cost) and charts (F1 by harness with logos,
  F1 against input tokens, F1 by category, pass^1 by harness with logos,
  pass^k). Dry runs are kept in `dry-run/` folders, never mixed with real
  results, and appear only in a separate, labelled "pipeline check" section
  (`--include-dry-run` also draws their charts, stamped DRY RUN).

## Caveats

* **LoCoMo is a memory benchmark run here at temperature 0 with a 32-token
  answer**, as the official code does. It rewards memories that put the right
  turn in front of the model; it does not test writing memories, forgetting,
  or many agents sharing one memory (that is what `bench/memory/` and
  [ENGRAM_BENCH.md](../ENGRAM_BENCH.md) test).
* Systems differ in how much context they spend: the Agents SDK session puts the
  whole conversation in every call, which is closer to the full-context baseline
  than to retrieval. That is its documented behaviour, so it is what it is
  measured with; the "F1 against input
  tokens" chart shows the trade-off.
* Every memory that ranks hands over its best hits that fit `--memory-budget`
  (default 1,200 tokens), the same for all. Another budget may favour another
  harness; sweeping it is a separate experiment.
* Polis's system prompt includes its harness sections (environment, tool and
  subagent rules, the Engram header) even when a question needs no tools; that
  overhead is part of what is measured.
* CrewAI's memory makes its own model calls (query analysis, memory
  extraction) on every question; they are paid and shown as `memory` usage,
  not as answer calls.
* tau-bench numbers depend on the user-simulator model; report it with the
  results (the report does). tau-bench's paper used GPT-4-class user models;
  `--user-model` defaults to the agent model to keep cost down.
* **Reasoning models** (o-series, GPT-5-class, DeepSeek-reasoner, Gemini
  thinking models) spend part of the output limit on hidden reasoning, and
  LoCoMo's official 32-token answer limit can then come back empty. For such
  models raise `--max-tokens` (and say so with the results: it departs from
  the official protocol), or use a non-reasoning model.
* Token counts for the cap and the dry-run estimates are characters / 4 (or
  / 3 for the cap); billing uses the provider's own counts, which the result
  rows record.
* LoCoMo's license is non-commercial (CC BY-NC 4.0); check that your use of
  the data fits it.

## Checked offline

Everything below ran on the build machine with the scripted model, the toy
tau environment and no network (a dry run refuses every non-loopback
connection):

* `tests/bench_official/` (106 tests): the LoCoMo scorer against hand-computed
  official-F1 values, the category rules, the option mapping, BLEU-1, the
  judge parser; the Porter stemmer against NLTK's reference output (a
  built-in sample, and all 23,531 words when `porter_test` from nltk_data is in
  `$POLIS_BENCHDATA/porter_test/`); the cost cap (refuses before sending, holds
  under 200 concurrent calls, the price table template has no prices); per-item
  step limits; message repair; the real request path through
  `polis.studio.router` against a fake transport (OpenAI and Anthropic request
  bodies, usage, cost, errors without the key), and all five harnesses
  completing toy tau tasks over that real wire path against a fake
  OpenAI-compatible server (tool calls, arguments and tool results
  round-trip with matching call ids); every LoCoMo system puts the
  evidence turn in front of the model; resume and the cap stopping a run
  without writing partial items, then resuming; pass^k against tau-bench's
  formula; the toy environment's reward; the metered user simulator; all five
  harnesses completing the toy tau tasks over 2 trials with the right tool
  order; the step limit; the CLI, the estimate and the report (dry runs never
  shown as results).
* Dry runs for every (benchmark, harness) pair: LoCoMo QA with all seven
  systems on 40 questions with the judge, tau-retail and tau-airline with all
  five harnesses on 4 toy tasks x 2 trials (`bench/results/official/*/dry-run/`,
  summarised in [OFFICIAL_RESULTS.md](OFFICIAL_RESULTS.md)).

Not checked, because it needs your key or packages not installed here: any
real provider response, the installed tau-bench package (its interface was
read from source), and the judge prompt against Mem0's file.
