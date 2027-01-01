# Guide for the independent tester

Polis's authors wrote this harness, the benchmark programs and every adapter. To
keep their hands off the result, they froze the code, and somebody else runs it
and reports what comes out. This page is all that person needs. Nothing here says
which worlds (seeds) to use: pick your own, and write them down before you start.

The frozen version is the tag `frozen-for-testing`. `git diff frozen-for-testing -- polis rust bench`
must show only files under `bench/results/` when you are done, and two report programs changed on
1 January (`bench/slm/report.py`: the chart caption names every seed; `bench/readme.py`: the word for
unfinished parts), and `polis/demo.py`, the crash demo's script, which could pick its victims too early and stop
with an error. No benchmark uses it.

## What is asked

Two headline measures, for every harness, on exactly the same tasks:

1. **Memory**: needed facts that were in front of the agent, up to date, with
   nothing outdated or refuted about them beside them (`clean`; its parts are
   `coverage`, `stale_rate` and `wrong_rate`).
2. **Tasks finished**: question agents with all 8 answers right
   (`goal_completion`), with single answers right (`accuracy`) and writers'
   reports filed right (`filed_right`) beside it.

Speed, crashes and races are secondary. A harness is ahead of another only when
its worst world beats the other's best one.

## Rules the code already follows

* Same model, temperature, output limits, tools, task text, retries, memory budget
  and time limit for every harness; one harness at a time on the machine.
* In every world the harnesses run in a shuffled order (seeded by the world).
* A run that fails or is stopped stays in the results. `--append` resumes after an
  interruption, keeps finished runs and repeats failed ones, and keeps the failed
  records under `replaced_failures`.
* No adapter may use the shape of the question. Every harness uses its own memory
  feature, in the best of three setups (below).

**If you change anything in `polis/`, `bench/goal/`, `bench/research/`, `bench/slm/` or
`bench/official/` after your first look at a result, throw the results away and
start again with new worlds.** A bug in an adapter is a reason to do that; please
report it.

## Used or seen during development: don't use these

| what | used for |
|---|---|
| goal benchmark, seeds 7, 11, 13 | changing Polis (scripted model); 7 also with the small model, and for choosing the other harnesses' setups |
| goal benchmark, seed 9 | quick checks with the scripted model, and one rehearsal with the small model at 20 writers |
| goal benchmark, seed 101 | a full small-model run at 50 writers was looked at; Polis did not change after it |
| goal benchmark, seed 102 | started, stopped before it was looked at |
| LoCoMo conversations conv-26, conv-30, conv-41 | tuning four retrieval weights of Polis |
| LoCoMo, retrieval on the other 7 conversations | looked at, not tuned on |
| LongMemEval_S, retrieval | run once in full and looked at; nothing was tuned on it. There is no unseen part left, so a new run only confirms it |
| MemoryAgentBench, single-hop conflict resolution | retrieval looked at for all systems on the 6k pool, for Polis on all pools; nothing was tuned on it. No model answers were looked at |
| BFCL v3 | only a scripted model that knows the answers, to test the scoring |
| deep research, seed `dev` (24 questions of each set) | writing the prompts, mostly with the no-harness baselines, and a look at all harnesses, during which the question was repeated after the context for everybody because DeepSeek Harness puts memory between the two. Other seeds can't draw these questions |
| swarm experiment, seeds 7 and 11 | changing Polis |

## Which memory each adapter uses

The setups and what they do are in `bench/goal/setups.py`; `CHOSEN` is what runs.
How they compared on the tuning world is in [SLM.md](SLM.md#the-setups-tried).

| harness | its own feature | file |
|---|---|---|
| Polis | Engram, automatic context, default settings | `bench/goal/fw_polis.py` |
| LangGraph | long-term `Store` with semantic search | `fw_langgraph.py` |
| AutoGen | `Memory`: `ListMemory` or `ChromaDBVectorMemory` | `fw_autogen.py` |
| CrewAI | unified `Memory` (LanceDB) | `fw_crewai.py` |
| OpenAI Agents SDK | shared run context and dynamic instructions; sessions per task | `fw_agents.py` |
| OpenCode | instructions file, session storage | `fw_opencode.py` |
| DeepSeek Harness | `AGENTS.md`, session files | `fw_dsh.py` |
| Plain asyncio, keyword search | no harness: a shared list; the same with BM25 | `fw_plain.py` |

Public benchmarks: `bench/official/locomo_qa.py` (LoCoMo and MemoryAgentBench) and
`bench/official/harnesses.py` (BFCL).

## Known weak spots of this test

* **Who wrote it.** We designed the goal benchmark around the problem Polis is
  built for. Give the public benchmarks more weight.
* **Unequal effort.** Polis's code changed in several rounds while its authors
  looked at this kind of task. The others got three setups each and no code
  changes.
* **The baseline that matters is keyword search.** On the tuning world (200 writers, small
  model) about 20 lines of BM25 over a shared list got 0.91 of the answers right, Polis
  0.95, the best other harness 0.61. Most of the distance between Polis and the other
  harnesses is word matching, not coordination. Report this row next to Polis in every
  headline, and don't write "ahead of everything" unless Polis clears it too.
* **Ids.** Every fact has an id that the question names. This suits memories that
  match words (Polis, keyword search). Real questions are vaguer.
* **Polis gets the entity.** Its `remember` takes the thing a fact is about, and the
  adapter reads that from the key the writer gives (`supplier/sup00042/...`). The
  others store the key and the text; none has a field for it.
* **Polis can miss the second step in deep research.** Its automatic context keeps only
  what is relevant to the question and leaves the rest of the budget empty. "X was born
  in Y" does not mention the film the question asks about, so it can be left out. On 8
  development questions Polis showed 0.76 of the team's own findings, every other harness
  all of them; its answers were in the middle. We saw this before the freeze and left it,
  because no other harness got changes for this task.
* **Deep research, no team.** One search and one answer by the same model did as well as
  the best team in our trial. Report that row.
* **Deep research, small teams.** While all findings fit 1,500 tokens, a plain list loses
  nothing. Raise `--projects` to see what happens when they don't.
* **One embedder.** LangGraph, CrewAI, AutoGen and Polis all get Polis's hashing
  embedder, which has no model behind it. A learned one would change the
  vector-only memories most.
* **The question is several lookups in one.** Polis's search treats a text that
  names several things as several lookups. An application could split the question
  itself and make any store find more; the adapters don't.
* **A tiny model.** 1.5B parameters. All 8 answers right is a hard bar for it.
* **Token counts are characters / 4** for the budget of every harness. Real tokens
  are about twice as many here, because the values are random hex.
* **The gateway** gives identical requests the same stored answer, so writers behave
  alike in most harnesses. CrewAI and Polis send slightly different requests. Start
  with an empty answer store.
* **Order of the prompt.** DeepSeek Harness puts its notes after the question, the
  others before it. That is how it works, and the small model reads it worse.
* **Not every harness is in every public benchmark.** OpenCode and DeepSeek Harness
  have no searchable memory, and the Agents SDK can only replay a whole session, so
  it is left out where that does not fit the model.
* **The scripted model** reads perfectly. Its results are an upper bound for every
  harness, not a forecast.

## Setting up

Linux, 4 cores, 16 GB, Python 3.13, Node 24, cmake and a C++ compiler; Rust for the
optional core. Do this next to the repository, not inside a checkout you will
commit from.

```bash
python3 -m venv benchenv && benchenv/bin/pip install -e . -r bench/harnesses/requirements.txt -r bench/memory/requirements.txt
benchenv/bin/pip install --target chromapkgs chromadb==1.5.9    # apart: it needs a newer protobuf than CrewAI
for h in opencode dsh; do mkdir -p ${h}env && cp bench/harnesses/$h/package*.json ${h}env/ && npm ci --prefix ${h}env; done
export BENCH_CHROMADB=$PWD/chromapkgs OPENCODE_ENV=$PWD/opencodeenv DSH_ENV=$PWD/dshenv DSH_NODE=$(command -v node)
benchenv/bin/pip install maturin && benchenv/bin/maturin build --release -m rust/polis-core/Cargo.toml -o wheels \
  && benchenv/bin/pip install wheels/polis_core-*.whl      # optional: the same results without it, slower
bench/slm/serve.sh build && bench/slm/serve.sh fetch       # llama.cpp at a pinned commit; the model, 1.9 GB, checked
```

Check it first: `python -m pytest -q` (all green) and
`python -m bench.goal.run --quick --seeds <a throwaway seed>` (every harness finishes). If AutoGen
fails with "No module named 'chromadb'", `BENCH_CHROMADB` is not set.

## Running

```bash
export PY=$PWD/benchenv/bin/python POLIS_BENCHDATA=/somewhere/outside/the/repo

# 1. the two headline measures with the real small model, then deep research and the public benchmarks (LoCoMo, MemoryAgentBench,
#    BFCL, LongMemEval). About 40 minutes per world at 50 writers and 80 at 200; deep research about 80 minutes per
#    seed (PROJECTS=16; RESEARCH_SEEDS to give it fewer); the other public ones 2 hours.
SEEDS=<your worlds, comma separated> SAMPLE=<a number for the question samples> bench/slm/run_all.sh

# 2. the same task with the scripted model, up to 1,000 writers, with and without crashes (1 to 2 hours)
$PY -m bench.goal.run --full --seeds <your worlds>

# 3. speed, scale, races, crashes: nothing else may run on the machine (3 to 4 hours)
$PY -m bench.harnesses.run_all --full

# 4. Polis's own memory measurements, its Rust core, plain locks (1 to 2 hours)
$PY -m bench.memory.run_all --full --fresh
$PY -m bench.memory.core
$PY -m polis.bench --workers 8 16 32 64 --fault-rate 0.1 --tasks 200 --seeds 3 --routing-workers 16 32

# 5. charts, tables, README
$PY -m bench.slm.report && $PY -m bench.memory.tables --write && $PY -m bench.readme && $PY -m pytest -q tests/test_readme_numbers.py
```

Raw results land in `bench/results/`. Commit all of them, failures included. The
text around the tables was written before your run: change every sentence your
numbers don't support, above all in `README.md`, `docs/bench/SLM.md`,
`docs/bench/PUBLIC.md` and `docs/bench/MEMORY.md`.
