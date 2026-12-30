# Small language model runs (a model on this machine, no paid API)

The question: do the harness results hold up when every agent's model is a
real **small language model** (SLM) running on our own hardware, with no
paid API? Thousands of agents share one local model server.

## Status: not run yet, because no model weights could be downloaded here

**This page has no small-model results yet.** No benchmark has run with a
real model on this machine, so there are no tables or charts. None have been
estimated or made up. Everything needed to run is built and tested (below).
The only missing piece is the model weights. These are the steps we tried,
on 2026-12-30:

| step | result |
|---|---|
| Ollama server: the v0.40.26 `ollama-linux-amd64.tar.zst` release from github.com/ollama/ollama | **worked.** SHA-256 matched the release's `sha256sum.txt`. CPU build installed under `/home/claude/ollama` (not system-wide). The server started on 127.0.0.1:11434 and was stopped again. |
| model from Ollama's registry: `ollama pull qwen2.5:0.5b` | **refused by this machine's network policy.** `registry.ollama.ai` returns HTTP 403 from the egress proxy ("no rule or network setting allows this host"). `ollama.com` is blocked too. We did not try qwen2.5:1.5b, llama3.2:1b or qwen3, because they come from the same registry. |
| GGUF from GitHub releases of an official model publisher (the allowed fallback) | **none found.** The official QwenLM/Qwen2.5 and QwenLM/Qwen3 repositories have no release assets. No weights publisher we know of puts GGUF files in GitHub releases. So llama-cpp-python was not installed. |
| model files already on disk | none (searched for `*.gguf`, `*.safetensors` and `*.llamafile` larger than 10 MB) |
| Hugging Face, mirrors, other hosts | not tried, as instructed (huggingface.co is blocked here) |

**To run it**, do one of the following, then run the one command under
[Running](#running):

1. Allow `registry.ollama.ai` on this machine's network policy, plus the
   storage host that its model downloads redirect to (the proxy names that
   host when it refuses it). Then run `bench/slm/serve.sh pull qwen2.5:1.5b`
   and, optionally, `qwen2.5:0.5b`.
2. Or copy a GGUF file of a small instruction-tuned model that supports tool
   calling onto the machine, for example Qwen2.5-1.5B-Instruct Q4_K_M (about
   1 GB). Then run `bench/slm/serve.sh import qwen2.5:1.5b /path/to/file.gguf`.

## What is ready

| piece | file | what it does |
|---|---|---|
| local server | `bench/slm/serve.sh` | `install` gets the Ollama release from GitHub and checks its SHA-256; `start` serves on 127.0.0.1 only; `stop` stops it by pid; `pull` and `import` add a model. Settings: `OLLAMA_NUM_PARALLEL=$SLM_PARALLEL` (default 8), `OLLAMA_MAX_QUEUE=$SLM_MAX_QUEUE` (4,096), `OLLAMA_CONTEXT_LENGTH=$SLM_CTX` (8,192), `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_NO_CLOUD=1` (no calls to ollama.com). |
| free, loopback-only model client | `bench/official/llm.py` (`is_local_model`, `local_base_url`, `local_client`) | Local providers from the catalog (`ollama`, `lmstudio`) have price 0. The meter still counts calls and tokens. The server address must be loopback, anything else is refused. `python -m bench.official.run ... --model ollama/qwen2.5:1.5b --base-url http://127.0.0.1:11434/v1 --max-usd 0` also works. |
| model-backed agent policy | `bench/goal/llm_policy.py`; `--model` in `bench/goal/worker.py` | Puts a real model in place of the scripted policy in every framework of the goal benchmark (design below). Without `--model`, the scripted path is unchanged: Polis 1.000, LangGraph 0.988 and plain 0.863 accuracy at N = 200, seed 7, same as before. |
| load test | `bench/slm/loadtest.py` | Measures requests/s, input and output tokens/s, p50/p95 latency and the valid-tool-call rate. It uses the benchmark's own writer and question requests at 1, 2, 4, 8 and 16 requests in flight. |
| goal benchmark runner | `bench/slm/run_goal.py` | Runs every framework at N = 20, 50, 100 and 200, then Polis and plain asyncio at N = 500, 1,000 and 2,000 as far as time allows. One process per run. Each run stops at 30 min and the whole plan at 3 h. Before each run, its time is projected from the previous run's seconds per model call. A run that would not fit is skipped and the reason is recorded. |
| LoCoMo runner | `bench/slm/run_locomo.py` | The official LoCoMo QA code, prompts and F1, unchanged, on the first 2 conversations (304 questions). Systems: Polis/Engram, LangGraph store, full context (cut to 6,000 tokens) and no memory. |
| report | `bench/slm/report.py` | Charts `docs/bench/slm_*.png` (`bench/plotstyle.py`, with logos on the accuracy charts) and the tables on this page. It refuses results from the stub server. |
| plumbing test server | `bench/slm/stub_server.py` | A scripted stand-in served over OpenAI-compatible HTTP. It is not a model. It is used only to test the code path: framework, adapter, policy, metered client, HTTP, tool-call parsing, repair and report. Its results never go under `bench/results/slm/`. |
| tests | `tests/test_bench_slm.py` | Policy, repair, give-up, answer parsing and local-client rules, with a fake model (5 tests, passing). |

**Plumbing check (not model results).** With the stub server,
`run_goal --sizes 20,50 --scale-sizes 200` ran every framework end to end:
Polis, LangGraph, AutoGen, OpenAI Agents SDK, plain asyncio and CrewAI. All
runs finished, with 0 errors and 0 network attempts. The stub can also send
malformed turns (10 % of turns): format repair then ran in every framework,
and a writer that gave up left its fact unshared, which shows in the
results. `loadtest` and `run_locomo` (1 conversation, 20 questions, all four
systems) also ran through the HTTP path. These runs only show that the code
works. They say nothing about a model.

## Design: what is the same in every framework

The scripted policy stands in for a perfect model, so that only the harness
is measured ([GOAL.md](GOAL.md)). `bench/goal/llm_policy.py` puts a real
model in its place. Every agent of every framework calls the same server,
with the same prompts, the same tool schema, temperature 0 and the same
output limits:

* **Writers.** All writers get the same system prompt and the task prompt
  from `World.worker_prompt`. All get the same two tools, `observe(task)`
  and `share(key, text, expected_version?)`. The model's earlier calls and
  the framework's tool results are replayed to it as an OpenAI-style
  conversation. The adapter translates a `share` call into its framework's
  own memory, in the same way as for the scripted policy:
  * Polis: Engram's `remember`, with the key, the content and the entity the
    key names;
  * LangGraph: `store.put`;
  * AutoGen: `ListMemory.add`;
  * OpenAI Agents SDK: the run context;
  * plain asyncio: a list;
  * CrewAI: `Memory.remember`.
* **Question agents.** The model gets everything the harness put in the
  agent's input (the text the scripted policy reads), plus one fixed answer
  instruction: "one line `<id>: <value>` per item; `unknown` if the context
  has no value; skip REJECTED values". The answer is parsed per fact from
  the line that names the fact's id. Coverage, stale and wrong are scored
  from the context, as before, so they measure the harness. Accuracy and
  goal completion are scored from the model's answer, so they measure the
  harness and the model together.
* **Format repair, the same for every framework.** Small models often answer
  in text where a tool call is required, call a tool that does not exist, or
  leave out an argument. The policy checks each writer turn before the
  framework sees it. A bad turn gets a short error and the model is asked
  again, at most twice per turn and 8 model calls per writer. A tool call
  written as JSON text is accepted and counted. Every repair and give-up is
  counted. A writer whose finding never reached memory shows up under
  "writers unshared".
* **Polis keeps its default compare-and-set on keyed facts.** A correction
  writer gets Engram's conflict answer, "the current version is N ... write
  again with expected_version N". The model must read it and write again
  with that version. The scripted policy always did this. A weak model may
  not, and then the correction is lost and the old value stays in memory.
  This is a real effect of Polis's design with a weak model, and the results
  will show it.
* **One server for all agents.** Each run lets 64 agents run at once and
  keeps 8 model requests in flight (the server's `OLLAMA_NUM_PARALLEL`).
  Requests beyond that wait in the client, not in the server queue, so no
  request times out. Thousands of agents share the one model this way. The
  agent count is limited by CPU time, not by the harness.

Expected model calls per run (about 3.1 per writer + 1 per question agent,
from the benchmark world; to be replaced by measured counts):

| writer agents N | question agents | agents in all | expected model calls |
|---|---|---|---|
| 20 | 20 | 40 | 82 |
| 50 | 20 | 70 | 175 |
| 100 | 20 | 120 | 330 |
| 200 | 20 | 220 | 640 |
| 500 | 50 | 550 | 1,600 |
| 1,000 | 100 | 1,100 | 3,200 |
| 2,000 | 200 | 2,200 | 6,400 |

How far the agent count gets depends on the measured throughput. The load
test runs first, and its numbers go on this page. There is no guess here.

## Running

One command, after the model is in the server:

```bash
SLM_MODEL=ollama/qwen2.5:1.5b bench/slm/run_all.sh
```

It starts the server, runs the load test, the goal benchmark, LoCoMo and the
report, and stops the server, also on failure. Each step on its own:

```bash
bench/slm/serve.sh start
/home/claude/benchenv/bin/python -m bench.slm.loadtest   --model ollama/qwen2.5:1.5b
/home/claude/benchenv/bin/python -m bench.slm.run_goal   --model ollama/qwen2.5:1.5b
/home/claude/benchenv/bin/python -m bench.slm.run_locomo --model ollama/qwen2.5:1.5b
/home/claude/benchenv/bin/python -m bench.slm.report
bench/slm/serve.sh stop
```

Results go to `bench/results/slm/` (`loadtest.json`, `goal.json`,
`locomo/<model>/<system>.jsonl`, `locomo_summary.json`). Each result file
records the model, its parameter size, quantization and context length (from
Ollama's `/api/show`), the server version, the machine, the package versions
and every failure or skipped run.

## Results

<!-- slm-tables:start -->

No small-model results yet (see [Status](#status-not-run-yet-because-no-model-weights-could-be-downloaded-here)).
`python -m bench.slm.report` writes the tables here and the charts
`slm_throughput.png`, `slm_goal_accuracy.png`, `slm_goal_accuracy_vs_agents.png`,
`slm_goal_unshared.png` and `slm_locomo_f1.png`.

<!-- slm-tables:end -->

## Not covered

* **tau-bench** cannot run offline. Its package and its LLM user simulator
  are not installed here, and the simulator itself needs a model.
* **CrewAI** works here through its custom-LLM interface, the same bridge as
  the scripted runs, so it needs no separate OpenAI-compatible connection.
  CrewAI's agent recalls at most 5 memories (fixed in CrewAI's code), so at
  most 5 of the 8 facts a question needs can reach the model.
* **The crash variant** is for the scripted policy only. `--crash` is refused
  with `--model`.

## Caveats to keep with any result

* A 0.5B to 1.5B model fails tool calls often and copies values imperfectly.
  Results with such a model show the harness with a weak model. They are not
  frontier-model performance and not the scripted ceiling in
  [GOAL.md](GOAL.md).
* One seed. A run on a CPU shared by many agents is slow, and the 3-hour
  plan leaves no room for repeats. The results are from one run.
* Temperature 0 on llama.cpp with batched requests is not bit-for-bit
  deterministic: the same prompt can get a different answer when the batch
  is different.
* Full context on LoCoMo is cut to 6,000 tokens. A whole LoCoMo conversation
  (about 20,000 tokens) does not fit the server's 8,192-token window and
  would take minutes per question on 4 CPU cores. So the full-context row is
  a cut baseline, not the official non-RAG upper bound.
