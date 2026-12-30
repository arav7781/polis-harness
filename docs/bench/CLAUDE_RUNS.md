# Benchmarks on Claude Opus 5.6, Sonnet 5.6 and Haiku 5.5: plan, cost and commands

**Status: prepared and checked offline. Nothing paid has run, so there are no
results yet.** This page is for deciding whether to run it and how big. The
runner is in [`bench/claude/`](../../bench/claude/). You run it yourself, on
your machine, with your own Anthropic key.

## What it runs

| benchmark | what it measures | scale per model | systems compared |
|---|---|---|---|
| **Goal benchmark** ([GOAL.md](GOAL.md)), real-model path | whether a team of agents keeps every agent context-rich and gets the goal done: N writer agents each find one fact and share it; N/10 question agents must answer 8 facts found by other teams | N = 1,000, 2,000 and 5,000 writers, i.e. **1,100, 2,200 and 5,500 agents** per framework | Polis, LangGraph, AutoGen, OpenAI Agents SDK, CrewAI, plain asyncio (baseline) |
| **LoCoMo QA** ([OFFICIAL.md](OFFICIAL.md)) | memory over very long conversations, official token F1 | all 1,986 questions | the 5 harnesses + full-context and no-memory baselines |
| **tau-bench** retail + airline ([OFFICIAL.md](OFFICIAL.md)) | goal completion with tools, a policy and a simulated customer, pass^k | 115 + 50 tasks, 3 trials each (495 task runs) | the 5 harnesses |

In the goal benchmark every framework sends the model the same writer prompt,
tool schema and answer format (`bench/goal/llm_policy.py`); only what each
framework's memory puts in the question agents' context differs. That is what
the benchmark is meant to compare.

## Models and prices

From Anthropic's [pricing page](https://platform.claude.com/docs/en/about-claude/pricing),
read on 2026-12-30. USD per million tokens:

| model | id | input | output | cache write (5 min) | cache read | Batch API input / output |
|---|---|---:|---:|---:|---:|---:|
| Claude Opus 5.6 | `claude-opus-5-6` | 4.00 | 20.00 | 5.00 | 0.20 | 2.00 / 10.00 |
| Claude Sonnet 5.6 | `claude-sonnet-5-6` | 2.00 | 10.00 | 2.50 | 0.10 | 1.00 / 5.00 |
| Claude Haiku 5.5 | `claude-haiku-5-5` | 0.10 | 0.50 | 0.125 | 0.01 | 0.05 / 0.25 |

Haiku 5.5 costs more for prompts over 100,000 tokens ($0.50 / $2.50); no
request in these benchmarks gets near that (the largest are LoCoMo's
whole-conversation prompts, about 36,000 tokens). The page also says that
Claude 4.7 and later models count about 30% more tokens for the same text
than older tokenizers, so the estimates add 30% to measured sizes. Also from
the page: US-only inference (`inference_geo`) costs 1.1x (the runner doesn't
set it), and the tool-use system prompt adds 285 input tokens per request
that has tools. Prompts of 512 tokens or more can be cached
([prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)).
The prices live in [`bench/claude/models.json`](../../bench/claude/models.json):
check that page again on the day you run.

## What the runner does for these models

The benchmark client (`bench/official/llm.py`) sends every call through
`polis.studio.router` and `polis.plugins.llm_anthropic`, which were written
for older Claude models. `bench/claude/claude_compat.py` patches the request
in the runner's process only, so no shared code changes:

| problem | fix |
|---|---|
| The router puts the model ref `"<connection id>/<model id>"` in the request body's `model` field. **The Messages API would reject every call.** This was found while testing against a fake transport; the existing test doesn't check the field. It affects Studio's Anthropic connections too (see the note at the end). | sends the bare model id, for every Anthropic request |
| The benchmarks send `temperature: 0`, which these models reject with a 400 | sends no sampling parameters. These models don't take temperature 0, so this departs from the official protocol, the same way for every harness |
| Opus 5.6 and Sonnet 5.6 always think (`thinking: disabled` returns a 400), and thinking counts toward `max_tokens`. LoCoMo's official 32-token answer limit would come back empty | sends `output_config.effort` (default `medium`). Every call gets at least 1,024 output tokens on these two models, raised *before* the meter reserves the call, so the cap still holds. LoCoMo answers use 1,024 instead of the official 32. Like the reasoning-model caveat in OFFICIAL.md, this departs from the official protocol and is recorded in the result files |
| Haiku 5.5 can turn thinking off at effort high or below | `thinking: {type: "disabled"}`, so Haiku keeps the official limits: 32 for LoCoMo, 1,024 for tau-bench, 160 / 224 for goal writers and questions |
| Optional prompt caching | `--cache` adds top-level automatic caching (`cache_control: {type: "ephemeral"}`). The meter then prices uncached input at the cache-write rate, which keeps the cap on the safe side |
| The key | read from `ANTHROPIC_API_KEY` once, handed only to the benchmark's model client, and removed from the process environment before any agent framework starts, so no framework can make a paid call of its own. It is never printed, logged or written |
| The goal benchmark's real-model path only allows local models and blocks the network | `bench/claude/goal_worker.py` gives that path a capped Anthropic client. `--question-model` can put question agents on a different model (for example Haiku writers with Opus analysts) |

Thinking blocks from earlier turns are not sent back. The benchmark client
puts every harness's messages into one shape, so this is the same for every
harness, and the API accepts such requests.

## Cost estimate

Run `python -m bench.claude.estimate` to recompute everything below. It uses
no network and makes no calls.

**How it is built.** The input sizes are measured: the dry runs build the real
prompt of every harness for every request (counted as characters / 4, then
+30% for the tokenizer):

* **LoCoMo**: 40 questions for each of the 7 systems.
* **Goal benchmark**: N = 1,000 for each of the 6 frameworks, through the
  real-model path.
* **tau-bench**: the wiki, the 16 / 14 tool schemas and the test tasks come
  from tau-bench's own repository, read as data. Agent calls per task (13.7
  retail, 11.7 airline), the conversation each call sends and the user
  simulator's turns come from tau-bench's published Claude 3.5 Sonnet
  trajectories. Each harness's own per-call overhead comes from the toy dry
  runs (Polis +312 tokens a call, CrewAI +114, AutoGen +56, Agents SDK +20,
  over LangGraph). Source: [`measure_tau.py`](../../bench/claude/measure_tau.py)
  and `bench/claude/measured/tau_tokens.json`.

**What is assumed.** The thinking tokens per call of Opus and Sonnet: 60 at
effort low, 200 at medium. The visible answer is measured. Haiku runs without
thinking. "High" in brackets = input x 1.25 and thinking x 3. The pilot
(below) replaces the thinking guess with measured numbers
(`python -m bench.claude.estimate --from-pilot`).

### Effort `medium`, no prompt caching (the default settings)

**LoCoMo QA, full set (1,986 questions), per system**

| system | Claude Opus 5.6 | Claude Sonnet 5.6 | Claude Haiku 5.5 |
|---|---:|---:|---:|
| polis | $24.47 ($44.39) | $12.24 ($22.20) | $0.41 ($0.51) |
| langgraph | $20.09 ($38.92) | $10.05 ($19.46) | $0.30 ($0.38) |
| autogen | $295 ($382) | $147 ($191) | $7.17 ($8.96) |
| openai-agents | $293 ($380) | $146 ($190) | $7.12 ($8.90) |
| crewai | $56.52 ($112) | $28.26 ($56.03) | $0.82 ($1.01) |
| full-context | $252 ($329) | $126 ($165) | $6.11 ($7.63) |
| no-memory | $9.16 ($25.25) | $4.58 ($12.62) | $0.03 ($0.04) |
| **all 5 harnesses** | $688 | $344 | $15.82 |
| **5 harnesses + 2 baselines** | $950 | $475 | $21.96 |

**tau-bench, retail + airline, 3 trials each, per harness** (user simulator:
Sonnet 5.6 for every agent model)

| harness | Claude Opus 5.6 | Claude Sonnet 5.6 | Claude Haiku 5.5 |
|---|---:|---:|---:|
| polis | $270 ($388) | $142 ($209) | $20.15 ($36.35) |
| langgraph | $259 ($375) | $137 ($202) | $19.89 ($36.02) |
| autogen | $261 ($377) | $138 ($203) | $19.93 ($36.08) |
| openai-agents | $260 ($376) | $137 ($202) | $19.90 ($36.05) |
| crewai | $263 ($380) | $139 ($204) | $19.98 ($36.14) |
| **all 5 harnesses** | $1,313 | $692 | $99.85 |

For Haiku, about three quarters of its tau-bench cost is the Sonnet user
simulator.

**Goal benchmark, one seed, per framework** (every framework costs almost the
same, because writers send the same prompts everywhere)

| N writers (agents in all) | per framework: Opus 5.6 | Sonnet 5.6 | Haiku 5.5 | all 5 harnesses: Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---:|---:|---:|---:|---:|---:|
| 1,000 (1,100) | $25-26 ($52-54) | $12.4-13.0 ($26-27) | $0.31-0.33 | $126 | $62.88 | $1.58 |
| 2,000 (2,200) | $50-52 ($103-108) | $24.9-26.1 ($52-54) | $0.62-0.66 | $252 | $126 | $3.17 |
| 5,000 (5,500) | $124-130 ($258-269) | $62-65 ($129-135) | $1.56-1.66 | $629 | $314 | $7.92 |

The plain-asyncio baseline costs the same as one framework. The
per-framework rows are in `bench/claude/measured/estimate-medium.json`.

**Totals, everything above (5 harnesses + baselines, goal at all three sizes):**
Opus 5.6 **$3,468** (high $5,705), Sonnet 5.6 **$1,770** ($2,926), Haiku 5.5
**$137** ($226); all three models **$5,375**.

### Effort `low` with prompt caching (`--effort low --cache`)

Caching changes the numbers most where the same long prefix repeats. For
LoCoMo, the whole-conversation systems (AutoGen, Agents SDK, full context)
resend the same conversation for every question: their cost falls about 80%.
For tau-bench, each call resends the wiki, the tools and the conversation so
far: about 60% lower. Polis's and LangGraph's LoCoMo prompts are different for
every question, so caching makes them about 15% *dearer*: every prompt is
written to the cache at 1.25x and never read. With caching on, Polis's cost
advantage over whole-conversation systems on LoCoMo shrinks from about 12x to
about 2.5x. Its input-token advantage (1.6k vs 27.7k a question) is still in
the results.

| | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---:|---:|---:|
| LoCoMo, 5 harnesses + 2 baselines | $265 | $133 | $6.98 |
| tau-bench, 5 harnesses | $340 | $195 | $56.55 |
| goal, 5 harnesses + plain, N = 1,000 / 2,000 / 5,000 | $69 / $138 / $346 | $35 / $69 / $173 | $1.2 / $2.4 / $6.1 |
| **total** | **$1,159** (high $1,827) | **$604** ($952) | **$73** ($106) |

All three models: **$1,836** (high about $2,900).

### Options, cheapest first

| option | what runs | expected (high) |
|---|---|---:|
| **Pilot** (do this first) | goal N = 50 (Polis), LoCoMo 20 questions (Polis, LangGraph, no-memory), tau-retail 2 tasks x 1 trial (Polis, LangGraph), on all three models | ~$7 |
| Haiku only | everything on Haiku 5.5, low + cache | $73 ($106) |
| **Recommended** | Haiku 5.5 everything + Sonnet 5.6 everything + Opus 5.6 goal at N = 1,000, low + cache | **$747** ($1,180) |
| Recommended + Opus LoCoMo | same + LoCoMo on Opus, 400-question sample, all 7 systems | $800 ($1,254) |
| Full plan, low + cache | everything on all three models | $1,836 (~$2,900) |
| Full plan, defaults | effort medium, no caching | $5,375 (~$8,860) |

Other ways to save:

* **Haiku writers, stronger question agents** (goal; `--models haiku --question-model sonnet` or `opus`): all 5 harnesses at N = 1,000 / 2,000 / 5,000 cost $4.59 / $9.19 / $22.96 with Sonnet question agents, and $7.71 / $15.41 / $38.53 with Opus.
* **Fewer agents**: N = 1,000 only removes about 85% of the goal cost.
* **A LoCoMo sample**: `--locomo-tasks 400`, a seeded sample that is the same for every system; cost scales linearly. A few hundred questions still give intervals of a few F1 points.
* **Fewer tau-bench trials**: `--trials 1` costs a third, but you lose pass^2 and pass^3.
* **The same model as tau-bench user simulator** (`--user-model haiku` for Haiku runs): cuts Haiku's tau-bench cost by about 75%, but then results across agent models are no longer comparable.
* **Batch API (50% off)**: not used. These runners need the answer of each call before they make the next (agent loops, tool calls, user simulator). LoCoMo's single-call systems could be batched, but that needs a two-phase batch mode, which is not built.

## Rate limits, time and monthly spend caps

From Anthropic's [rate limits page](https://platform.claude.com/docs/en/api/rate-limits)
(2026-12-30). Limits are per model, and cache reads don't count toward
input tokens per minute.

| tier | requests/min | input tokens/min | output tokens/min | **monthly spend cap** |
|---|---:|---:|---:|---:|
| Start | 4,000 | 2,000,000 | 400,000 | **$500** |
| Build | 10,000 | 5,000,000 | 1,000,000 | **$1,000** |
| Scale | 13,000 | 10,000,000 | 2,000,000 | $200,000 |

* **The monthly cap decides what you can run this month.** At Start, usage
  stops at $500 until the 1st of the next month (429
  `enforced_spend_limit_reached`), so the recommended option ($747) needs Build
  or above, and the full plan needs Scale. The Console shows your tier.
* **Concurrency defaults:**
  * `--concurrency 8`: LoCoMo questions or tau tasks at once, per harness.
  * `--model-concurrency 32`: goal, requests in flight.
  * `--agents 64`: goal, agents running at once.

  A 5,000-writer goal run makes about 16,000 requests. At 32 in flight and
  about 3 s each, that is about 640 requests a minute, roughly 600,000 input
  tokens and 140,000 output tokens a minute on Sonnet, inside Start's limits.
* **The tightest limit** is LoCoMo's whole-conversation systems without
  caching. At 36,000 tokens a question, Start's 2M input tokens a minute allow
  about 55 questions a minute, so about 40 minutes per system per model. With
  `--cache`, cache reads don't count, so it goes much faster.
* **A sudden jump in traffic** can return 429 `ramp_limit_exceeded` even under
  the limits. The router retries 429s after the server's `retry-after` (up to 4
  times). If you see many, lower the concurrency.
* **Rough wall time per model:**
  * goal: N = 1,000 about 5 minutes per framework; N = 5,000 about 25 minutes.
  * LoCoMo: about 15 minutes per retrieval system, up to 40 per
    whole-conversation system without caching.
  * tau-bench: 495 task runs at 8 in parallel, about 1 hour per harness.

## Commands

```bash
# 1. once: the benchmark environment (as in OFFICIAL.md)
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[studio]'
pip install -r bench/harnesses/requirements.txt
pip install git+https://github.com/sierra-research/tau-bench      # for tau-retail / tau-airline

# 2. offline checks and measurements ($0, no key, no network)
python -m bench.claude.selftest
python -m bench.claude.run dry-run          # re-measures every request size into bench/claude/measured/
python -m bench.claude.estimate             # the tables above; --effort low --cache for the cheaper settings

# 3. your key, in this shell only
export ANTHROPIC_API_KEY=...

# 4. pilot (~$7): measures real thinking/output tokens, then a better estimate
python -m bench.claude.run pilot --models haiku,sonnet,opus --max-usd 15
python -m bench.claude.estimate --from-pilot --effort low --cache

# 5. the recommended option (~$750 expected, hard cap $900)
python -m bench.claude.run run --models haiku,sonnet --bench goal,locomo-qa,tau-retail,tau-airline \
    --effort low --cache --max-usd 800
python -m bench.claude.run run --models opus --bench goal --goal-sizes 1000 --effort low --cache --max-usd 100

# or the full plan on all three models (~$1,840 expected with low + cache)
python -m bench.claude.run run --models haiku,sonnet,opus --bench goal,locomo-qa,tau-retail,tau-airline \
    --effort low --cache --max-usd 2000

# 6. results
python -m bench.official.report             # LoCoMo + tau-bench tables and charts (docs/bench/OFFICIAL_RESULTS.md)
ls bench/results/claude/goal/               # one JSON per (model, framework, N, seed)
```

`run` and `pilot` print the plan and ask you to type `yes` (`--yes` skips the
question). Models run cheapest first. `--max-usd` is a hard cap for the whole
command: each step gets what is left. A call is refused before it is sent if
its worst case could pass the cap, and the run then stops cleanly. Run the
same command again to resume: finished questions, trials and goal runs are
skipped. Every step's spending is appended to
`bench/results/claude/ledger.jsonl`.

Other flags:

* `--harness`, `--frameworks`: choose systems.
* `--goal-sizes 1000,2000,5000`, `--seeds 7,11,13`: goal sizes and seeds.
* `--question-model opus`: a different model for question agents.
* `--judge`: LoCoMo's LLM judge (judge model `--judge-model sonnet`).
* `--locomo-tasks`, `--tau-tasks`, `--trials`: sample sizes.

## What you get

* **LoCoMo QA and tau-bench**: per-question / per-trial rows in
  `bench/results/official/<bench>/anthropic_claude-<model>/<harness>.jsonl`,
  each with its own tokens and cost. `python -m bench.official.report` turns
  them into tables (common item set, 95% intervals, cost) and charts with logos.
* **Goal benchmark**: `bench/results/claude/goal/<model>[+q-<model>]/<framework>-n<N>-s<seed>.json`,
  one per run. Each holds:
  * accuracy, goal completion, coverage, stale and wrong rates, memory tokens;
  * the model's tool-call behaviour: repairs, give-ups, unparsed answers;
  * latency and spending.

  `bench/goal/report.py` draws the scripted runs. Charts for these files
  aren't written yet; the numbers are in the files.

## Decisions for you

1. **How big**: the pilot first (about $7), then the recommended option (about
   $750), the full plan with low + cache (about $1,840), or the full plan with
   defaults (about $5,400).
2. **Your tier's monthly spend cap**: above $500 needs Build, above $1,000
   needs Scale.
3. **Effort**: `low` is cheaper; `medium` is the API's default for these models
   and the starting point Anthropic recommends. Use the same effort for every
   harness. The pilot shows what each level costs.
4. **Prompt caching**: on cuts the total about 3x, but makes Polis's LoCoMo
   cost advantage smaller (see above). Off reports what each harness costs
   without caching. Either way, report it with the results.
5. **tau-bench user simulator**: Sonnet 5.6 for every agent model (default;
   comparable across models) or each model simulating its own user (cheaper).
6. **Seeds**: one seed per goal size (the estimate) or three (3x the goal cost;
   needed for intervals over seeds).
7. **LoCoMo judge**: off (official F1 only) or on (+1 call per question, about
   $3 on Sonnet for the full set). Before you publish judge scores, diff
   `JUDGE_PROMPT` against Mem0's file (OFFICIAL.md).

## Checked offline

`python -m bench.claude.selftest` uses a fake Anthropic transport, so the real
request path runs end to end with no network and no key. All 21 checks pass:

* request bodies for each model: bare model id, no temperature, effort,
  thinking off only on Haiku, output floor before the meter, cache control,
  other models unchanged;
* costs from models.json;
* the cap refusing a call before anything is sent;
* the key taken out of the environment;
* LoCoMo QA through the official runner (3 questions, 2 systems, ledger
  written);
* the goal benchmark's real-model path with Haiku writers and Sonnet question
  agents (400 writers, 40 question agents, 1,280 requests, every finding
  reached Engram, $0.11 counted against a $1 cap).

`run.py dry-run` ran every dry run behind the network guard: LoCoMo with 7
systems on 40 questions, toy tau-bench with 5 harnesses, and the goal
benchmark at N = 1,000 for 6 frameworks. What was **not** checked: any real
Anthropic response (the thinking token counts are the main unknown), tau-bench
running in the official environment (it isn't installed here; its prompt
pieces were read from its source as data), and rate-limit behaviour at full
concurrency.

## Dependencies and known issues

* **The goal benchmark's real-model path** (`bench/goal/llm_policy.py`,
  `bench.goal.worker.run(..., model=...)`) was added by another engineer while
  this was built and is not committed yet. `goal_worker.py` relies on its
  `run(...)` signature and on the module constants `WRITER_MAX_TOKENS` /
  `QUESTION_MAX_TOKENS`. If those change, adjust `goal_worker.main`.
* **The router sends `"<connection id>/<model id>"` as the Anthropic model**
  (`polis/studio/router.py`, anthropic branch:
  `_anth.build_payload(req, cfg)`, where `req.model` is still the full ref).
  The benchmark runner works around it; Studio's own Anthropic connections
  would fail until the router passes the bare model, for example
  `dataclasses.replace(req, model=model)` before `build_payload`.
  `tests/bench_official/test_router_client.py::test_anthropic_request_shape`
  should also assert `body["model"]`.
* **`llm_anthropic` sends `temperature` when set and knows nothing about
  `output_config.effort`**: fine for older models, a 400 on these. The runner
  patches it. A real fix would let the plugin's config carry effort and drop
  sampling parameters for models that reject them.
