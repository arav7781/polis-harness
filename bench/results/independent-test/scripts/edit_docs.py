"""Corrects the sentences that were written before the independent run. Every replacement must match exactly once."""
import os
from pathlib import Path
R = Path(os.environ["R"])
def edit(rel, pairs):
    p = R / rel; s = p.read_text()
    for a, b in pairs:
        if b in s: continue
        assert s.count(a) == 1, (rel, s.count(a), a[:70])
        s = s.replace(a, b)
    p.write_text(s)
edit("README.md", [
("""and [docs/ENGRAM_BENCH.md](docs/ENGRAM_BENCH.md).
""", """and [docs/ENGRAM_BENCH.md](docs/ENGRAM_BENCH.md). In tests designed by others it is
  mostly level with the other memories ([Benchmarks](#benchmarks)).
"""),
("""Two questions, asked of every harness on exactly the same tasks: **how well does
it manage memory**, and **how many tasks does it finish**. Speed, crash handling
and the rest come after that.
""", """Two questions, asked of every harness on exactly the same tasks: **how well does
it manage memory**, and **how many tasks does it finish**. Speed, crash handling
and the rest come after that.

**The result: Polis doesn't lead overall.** On the task its own authors designed it finishes far
more tasks than every other harness. With a small model it isn't clearly ahead of plain keyword search there; with 1,000
scripted agents it is. On
benchmarks designed by others it is mostly too close to call. On deep research it
scored lowest, clearly behind LangGraph and CrewAI.
[The independent report](docs/bench/INDEPENDENT_TEST.md).

<p align="center"><img src="docs/bench/independent_scorecard.png" alt="Polis against each other harness and keyword search, test by test: ahead, too close to call or behind" width="820"></p>
"""),
("""  at this kind of task. The others got three setups each, not changes to their
  code.
""", """  at this kind of task. The others got three setups each, not changes to their
  code. They also searched with Polis's simple embedder, so the tester ran them
  again with a learned one and compared Polis with the better run. That changed one
  verdict, from ahead to too close to call (LangGraph, MemoryAgentBench's largest pool).
"""),
("""± is a 95% interval. Samples under a 1.5B model, not comparable with any
leaderboard or published score.""", """± is a 95% interval. Samples under a 1.5B model, not comparable with any
leaderboard or published score. On LoCoMo and BFCL nobody is clearly ahead of anybody
worth naming: LoCoMo with no memory at all gets 0.18, and the model alone is as good at BFCL as with any harness.
MemoryAgentBench ran on three pools; Polis has the highest score on each, clearly ahead of AutoGen on two and of
keyword search on two, and too close to call with LangGraph and CrewAI on all three. The OpenAI Agents SDK's LoCoMo score is not a fair
one: 61 of its 100 questions didn't fit the small model's window."""),
("""Official answer scores. "Own findings at hand" is the memory measure: what the team
found that the harness put in front of the agent who answers.
""", """Official answer scores. "Own findings at hand" is the memory measure: what the team
found that the harness put in front of the agent who answers. **Polis did worst here.** Compared question by
question it is clearly behind LangGraph, CrewAI, keyword search and a single search without a team, and too close to
call with the rest. Its automatic context leaves out findings that don't look related to
the question, and the second step of a search often doesn't.
"""),
("""makes every tool call and writes every answer. We designed this one around the
problem Polis is built for, so weigh it accordingly. [Method and all
tables](docs/bench/SLM.md).
""", """makes every tool call and writes every answer. We designed this one around the
problem Polis is built for, so weigh it accordingly. [Method and all
tables](docs/bench/SLM.md).

<p align="center"><img src="docs/bench/fair_memory.png" alt="Memory: share of needed facts in front of the agent, up to date and clean, per harness" width="820"></p>
<p align="center"><img src="docs/bench/fair_tasks.png" alt="Tasks finished: share of question agents with all eight answers right, per harness" width="820"></p>

Polis finishes clearly more tasks than every other harness at both sizes, and its memory is clearly ahead at 200 writers and
level at 50. Against keyword search without a harness both measures are too close to call. Much of the lead
over the other harnesses comes from showing the small model less: about 140 tokens of memory at 200 writers, where most others show 1,000 to
1,500. A larger model would mind the longer text less.
"""),
])
edit("README.md", [
("""A script stands in for the model, so only the harness counts. [Method and every
table](docs/bench/GOAL.md).
""", """A script stands in for the model, so only the harness counts. This is the one test where Polis is clearly ahead of everything,
keyword search included. A script reads perfectly, and the task is ours. [Method and every
table](docs/bench/GOAL.md).
"""),
("""each). Polis keeps a durable session log,""", """each), the median of three passes. CrewAI finished 5,000 agents in one pass of the three. Polis keeps a durable session log,"""),
])
edit("docs/bench/SLM.md", [
("""<!-- slm-goal:end -->
""", """<!-- slm-goal:end -->

These numbers come from an independent run on worlds Polis's authors hadn't seen ([INDEPENDENT_TEST.md](INDEPENDENT_TEST.md)).

* **Against the other harnesses** Polis finishes clearly more tasks at both sizes. Its memory is clearly ahead at 200 writers and level at 50.
* **Against keyword search without a harness** nothing is settled: at 200 writers Polis finished 0.66 of the tasks and keyword
  search 0.45, but keyword search's best world (0.656) beat Polis's worst (0.625).
* **Why more tasks, when nearly everybody has the facts?** Polis shows the model about 140 tokens at 200 writers; most others show 1,000 to
  1,500. A 1.5B model makes more mistakes in the longer text. A larger model would make fewer.
* **With a learned embedder** (all-MiniLM-L6-v2) LangGraph, AutoGen and CrewAI did worse here than with the hashing one, because
  ids are hard for it. Those rows are in `bench/results/slm/learned/`.
"""),
("""  words (Polis, keyword search) more than ones that match meaning, and the only
  embedder here, the same for every harness, is a hashing one without a model.
""", """  words (Polis, keyword search) more than ones that match meaning. The
  embedder in these tables, the same for every harness, is a hashing one without a model; a learned one did not help (above).
"""),
])
edit("docs/bench/PUBLIC.md", [
("""best hits that fit 1,200 tokens. LangGraph, CrewAI and AutoGen use their own
stores with the same offline embedder as Polis.""", """best hits that fit 1,200 tokens. LangGraph, CrewAI and AutoGen use their own
stores with the same offline embedder as Polis; the tester ran them again with a learned one (all-MiniLM-L6-v2), and the
verdicts below compare Polis with the better of the two."""),
("""| 100 questions, 2 of 10 conversations |""", """| 100 questions, 3 of 10 conversations |"""),
("""question answering with the official prompts and token F1. The questions come
from the two shortest conversations of the seven that Engram's retrieval
settings were *not* tuned on.
""", """question answering with the official prompts and token F1. The questions come
from three conversations (conv-42, conv-43, conv-47) of the seven that Engram's retrieval
settings were *not* tuned on.
"""),
("""<!-- locomo:end -->
""", """<!-- locomo:end -->

**Nobody is clearly ahead.** Polis is too close to call with LangGraph (0.27 with a learned embedder), CrewAI, AutoGen, keyword search, the
full conversation and even no memory at all. With a model this small the test separates little: 26 of the 100 questions have no
answer in the conversation, and a model that sees nothing says so.

**Not a fair row:** the OpenAI Agents SDK carries the whole conversation in its session. Two of the three were too long for the model's 32k
window, so 61 questions got no answer and count as 0. On conv-42, which fits, it got 0.19, Polis 0.27 and keyword search 0.31 (39 questions).
"""),
("""<!-- mab:end -->
""", """<!-- mab:end -->

Polis has the highest score in every pool. Compared question by question it is clearly ahead of AutoGen in the two larger pools, of keyword
search in the two smaller ones and of the OpenAI Agents SDK in the one that fits it. Against LangGraph and CrewAI it is too close to call in all three. With a learned
embedder CrewAI got 0.52, 0.60 and 0.44, LangGraph 0.46, 0.58 and 0.40, AutoGen 0.34, 0.38 and 0.36.

Polis and keyword search always had the right answer in what they handed over. The difference between them is the reading: Polis leaves out the
superseded facts and hands over about 350 tokens, keyword search 1,100.

CrewAI compares every new memory with every other one in the batch, so loading the 18,332 facts took it about two and a half hours.
"""),
("""<!-- research:end -->
""", """<!-- research:end -->

**Polis did worst.** The table's "Polis is" compares the ranges of three samples, which says little. Compared question by question over all 48 questions, the
rule fixed before the run, Polis is **clearly behind** LangGraph (by 0.18, 95% interval 0.07 to 0.30), CrewAI, keyword search and the
single search without a team, and too close to call with AutoGen, the OpenAI Agents SDK, OpenCode, DeepSeek Harness and plain asyncio.

The reason shows in "own findings at hand": Polis put 78% of what the team had found in front of the lead, LangGraph, AutoGen, CrewAI and keyword search 99 to
100%. Its context leaves out what doesn't look related to the question, even with room to spare, and the second step of a search often doesn't.
"""),
(""""One search, one answer" is the same model with one search and no team. A harness
that does not beat it gains nothing from its team here.
""", """"One search, one answer" is the same model with one search and no team. A harness
that does not beat it gains nothing from its team here, and none did clearly: the best, LangGraph, got 0.32 against 0.29.
"""),
("""<!-- bfcl:end -->
""", """<!-- bfcl:end -->

No harness is clearly better or worse than the model alone. Polis does a little better where several calls are needed at once and a little worse at
leaving all functions alone when none fits (0.50 against 0.65).
"""),
])
edit("README.md", [
("""leaderboard or published score. On LoCoMo and BFCL nobody is clearly ahead of anybody
worth naming: LoCoMo with no memory at all gets 0.18, and the model alone is as good at BFCL as with any harness.
""", """leaderboard or published score. On LoCoMo and BFCL Polis is too close to call with everybody it can be compared with:
on LoCoMo even no memory at all gets 0.18, and the model alone is as good at BFCL as any harness.
"""),
("""Faster than Polis at all three sizes: AutoGen.

<!-- scale:end -->
""", """Faster than Polis at all three sizes: AutoGen.

<!-- scale:end -->

Two rows are faster than they should be, because many of their agents failed: OpenCode gave 3,993 wrong answers at 5,000 agents and failed or answered wrong
9,911 times at 10,000; DeepSeek Harness failed or answered wrong 6,101 times at 10,000 (it ran out of open files; the limit here was 20,000).
Everybody else answered everything right.
"""),
("""8, 16, 32 and 64 workers. Plain locks accepted on average 9 to 58 stale commits per run
and corrupted suppliers' memory in every configuration. CV routing raised the
first-try pass rate from 0.86 to 0.97 at 32 workers. Details and limits in
[docs/BENCHMARK.md](docs/BENCHMARK.md).
""", """8, 16, 32 and 64 workers. Plain locks accepted on average 11 to 82 stale commits per run
and corrupted suppliers' memory in every configuration. CV routing raised the
first-try pass rate from 0.84 to 0.97 at 32 workers. (The independent run; details, limits and an
earlier run in [docs/BENCHMARK.md](docs/BENCHMARK.md).)
"""),
])
edit("docs/bench/HARNESSES.md", [
("""This benchmark was designed and run by Polis's own authors. Every adapter is one
short file""", """This benchmark was designed by Polis's own authors, who wrote every adapter. The tables come from an independent
run ([INDEPENDENT_TEST.md](INDEPENDENT_TEST.md)). Every adapter is one
short file"""),
])
edit("docs/bench/GOAL.md", [
("(semantic search needs an embedding model; none runs offline here)", "(the independent tester also ran it with a learned one, all-MiniLM-L6-v2, with the small model: it did worse, see [SLM.md](SLM.md))"),
("""use Engram's hashing embedder (no embedding model runs offline here). A""", """use Engram's hashing embedder in these tables. A"""),
])
edit("docs/bench/MEMORY.md", [
("""No model API is called anywhere.""", """The tables in the numbered sections after "What we changed" are from the independent run of January 2, 2027 on the frozen code
([INDEPENDENT_TEST.md](INDEPENDENT_TEST.md)), with nothing else running on the machine. The before/after tables, and the text around them, are the authors' own
earlier measurements; where the two differ, the independent run counts.

No model API is called anywhere."""),
])
edit("docs/BENCHMARK.md", [
("""on the same machine at the same time, so treat absolute throughput as noisy.
""", """on the same machine at the same time, so treat absolute throughput as noisy.

**The independent run** (January 2, 2027, frozen code, same command, nothing else running) came out the same way. Fenced: 0 tasks lost, 0 stale commits
accepted and 0 corrupted suppliers at 8, 16, 32 and 64 workers. Plain locks: 11.3, 39.3, 42.7 and 81.7 stale commits accepted per run, 1 to 4.7
suppliers corrupted. First-try pass rate with CV routing 0.99 at 16 workers and 0.97 at 32, at random 0.93 and 0.84. The tables below are the authors' earlier run.
"""),
])
