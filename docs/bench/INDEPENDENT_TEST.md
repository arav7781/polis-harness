# Independent test of all harnesses

A session that had no part in building Polis ran every test on this page, on a frozen copy of the code
(`frozen-for-testing`, commit 308a83c). It picked its own unseen worlds and questions and wrote the rules for winning down before the first
scored run. Nothing in `polis/`, `rust/` or `bench/` was changed. Raw results, failures and set-aside runs
included: `bench/results/`.

## The result in short

**Polis is clearly ahead of every other harness on one task, the one its own authors designed. On tests designed by others
it is mostly level, and on deep research it is the weakest of all.**

![Where Polis is ahead, level and behind](independent_scorecard.png)

| test | who designed it | Polis | best other harness | keyword search, no harness | Polis is |
|---|---|---|---|---|---|
| Tasks finished, 200 agents | Polis's authors | **0.66** | 0.08 AutoGen | 0.45 | ahead of every harness; too close to call with keyword search |
| Tasks finished, 50 agents | Polis's authors | **0.59** | 0.21 LangGraph | 0.52 | ahead of every harness; too close to call with keyword search |
| Memory, 200 agents | Polis's authors | 0.999 | 0.971 AutoGen | 1.000 | ahead of every harness; level with keyword search |
| Memory, 50 agents | Polis's authors | 0.993 | 0.993 five of them | 0.993 | level |
| Tasks finished, 1,000 agents, a script instead of a model | Polis's authors | **0.98** | 0.00 | 0.70 | ahead of everything, keyword search included |
| Deep research, answer F1 | public data (HotpotQA), task by Polis's authors | 0.14 | **0.32** LangGraph | 0.27 | **behind** LangGraph, CrewAI, keyword search and a single search without a team; too close to call with the rest |
| LoCoMo, answer F1 | others | 0.24 | 0.27 LangGraph, learned embedder | 0.26 | too close to call with everybody |
| MemoryAgentBench, 455 facts | others | 0.54 | 0.52 CrewAI, learned embedder | 0.40 | ahead of OpenAI Agents SDK and keyword search; too close to call with LangGraph, CrewAI and AutoGen |
| MemoryAgentBench, 2,310 facts | others | 0.64 | 0.60 CrewAI, learned embedder | 0.50 | ahead of AutoGen and keyword search; too close to call with LangGraph and CrewAI |
| MemoryAgentBench, 18,332 facts | others | 0.52 | 0.44 CrewAI | 0.42 | ahead of AutoGen; too close to call with the rest |
| BFCL, right function call | others | 0.84 | 0.85 three of them | 0.85 (model alone) | level |
| LongMemEval, all evidence in the top 5 | others | 0.845 | 0.496 LangGraph | 0.742 (the benchmark's own); 0.831 with Polis's word splitting | confirmation run; ahead of LangGraph and of the benchmark's own keyword search, level with the better one |

"Too close to call" means that the ranges overlap (the goal benchmark) or that the 95 % interval of the difference includes zero
(the others). It does not mean equal: most samples here are small.

**What can be said about Polis.** In a large team whose agents share facts that get corrected and disputed, Polis gets far more
tasks finished than the six other harnesses, and at 1,000 agents, with a script that reads perfectly, also more than keyword search.
**What can't be said.** That Polis leads overall, or that it beats plain keyword search with a real model:
about 20 lines of BM25 over a shared list come close to it, and overlap with it, on both headline scores.

## Why it came out this way

* **Polis shows the model less.** At 200 agents nearly every harness has the right fact in front of the agent (0.90 to 1.00). Polis
  hands over about 140 tokens of it, the others 1,000 to 1,500. A 1.5B model finds eight values in a short text far
  better than in a long one. A larger model would read the long text better, so expect a smaller gap there.
* **The same habit costs Polis deep research.** It leaves out what looks unrelated to the question. In research the second step
  often looks unrelated: only 78 % of the team's own findings reached the lead, against 99 to 100 % in LangGraph, CrewAI, AutoGen and
  keyword search. It also gave the most answers that nobody had read (31 %). The authors knew of this weak spot and left it in, because
  no other harness got changes either.
* **Names and ids.** The goal benchmark's questions name exact ids. That suits word matching, which Polis and keyword search use.
  LoCoMo's questions are vaguer, and there the lead is gone.

## How far to trust it

**What favours Polis**

1. Its authors designed the goal benchmark, wrote the deep research task, and wrote every adapter, the other harnesses' included.
2. Its search code was changed after its authors saw it miss facts on this very kind of task. The other harnesses got three setups each, no code changes.
3. Its adapter tells it which thing a fact is about. No other harness has a field for that.
4. Question agents get one turn and no tools. Harnesses that are built to look things up by tool lose more by that than Polis does.
5. OpenCode and DeepSeek Harness are coding agents without a shared memory store. Their rows measure a notes file with the newest 1,500 tokens.
   That is a fair description of them, not a failure at something they promise.

**What I checked against.** I read every adapter against the other projects' own documentation before the first run and found no
scoring error and no broken adapter. The largest handicap I expected was that LangGraph, AutoGen and CrewAI search with Polis's
simple offline embedder, while their docs use learned ones. So they ran a second time with a learned one (all-MiniLM-L6-v2), and Polis is always
compared with the better of the two rows. It turned out to matter little: on the goal benchmark the learned rows did worse, elsewhere about the same. One
verdict changed, from ahead to too close to call (LangGraph, 18,332 facts).

| harness | embedder | memory, 200 agents | tasks finished, 200 agents | deep research F1 | LoCoMo F1 | MemoryAgentBench (455 / 2,310 / 18,332 facts) |
|---|---|---|---|---|---|---|
| LangGraph | Polis's hashing one | 0.936 | 0.008 | 0.323 | 0.239 | 0.48 / 0.58 / 0.38 |
| LangGraph | all-MiniLM-L6-v2 | 0.772 | 0.000 | 0.253 | 0.268 | 0.46 / 0.58 / 0.40 |
| AutoGen | Polis's hashing one | 0.971 | 0.078 | 0.173 | 0.214 | 0.40 / 0.38 / 0.30 |
| AutoGen | all-MiniLM-L6-v2 | 0.874 | 0.016 | 0.200 | 0.213 | 0.34 / 0.38 / 0.36 |
| CrewAI | Polis's hashing one | 0.963 | 0.031 | 0.286 | 0.262 | 0.50 / 0.56 / 0.44 |
| CrewAI | all-MiniLM-L6-v2 | 0.882 | 0.000 | 0.279 | 0.253 | 0.52 / 0.60 / 0.44 |

**Limits**

* One small model (Qwen2.5-1.5B) on a CPU. Nothing here says how a large model would do, and nothing is comparable with a leaderboard.
* Small samples: 4 worlds per size, 48 research questions, 100 LoCoMo questions, 50 questions per MemoryAgentBench pool, 100 of BFCL. Many
  "too close to call" would need more questions to settle.
* About 80 comparisons are judged at 95 %. Some of the narrow ones will be chance.
* LoCoMo hardly separates anything with this model: no memory at all gets 0.18, partly because the right answer to 26 of the 100 questions is that
  the conversation doesn't say.
* LongMemEval had been looked at before the code was frozen, so its run only confirms.

**What did not go to plan**

* The cloud computer was restarted several times, sometimes on another Xeon (`hosts.json` says which runs ran where). Every world of
  the goal benchmark at one size ran whole on one type of processor, apart from two extra rows. One finished run of a half-finished block was
  set aside and repeated; I had seen its score (`discarded.json`).
* Two of my three LoCoMo conversations don't fit the small model whole, which is how the OpenAI Agents SDK carries
  them. 61 of its 100 questions got no answer, so there is no verdict against it there. On the conversation that fits it got 0.19, Polis 0.27.
* I once restarted the model server while the OpenAI Agents SDK's LoCoMo row ran. Its 99 unanswered questions were my
  fault; the row was set aside and run again (`set-aside/`).
* No run failed in the goal benchmark (84 of 84) or in deep research (39 of 39).

## Without a model: size, speed, races and crashes

These runs use a script in the model's place, so only the harness is measured. The goal benchmark here is the one Polis's authors designed.

**The same task with up to 1,000 agents** (3 new worlds, 216 runs with and without crashes, none failed). A script reads perfectly, so these are upper bounds.

| tasks finished | 50 agents | 200 agents | 1,000 agents | 1,000 agents, 10% of them killed |
|---|---|---|---|---|
| **Polis** | 1.00 | 1.00 | **0.98** (0.93-1.00) | **0.98** (0.93-1.00) |
| Keyword search, no harness | 1.00 | 1.00 | 0.70 (0.69-0.72) | 0.33 (0.28-0.37) |
| AutoGen | 1.00 | 0.82 (0.70-0.90) | 0.00 | 0.00 |
| CrewAI | 1.00 | 0.87 (0.80-0.90) | 0.00 | 0.00 |
| LangGraph | 1.00 | 0.58 (0.50-0.70) | 0.00 | 0.00 |
| OpenAI Agents SDK | 1.00 | 0.48 (0.40-0.55) | 0.00 | 0.00 |
| DeepSeek Harness | 1.00 | 0.52 (0.40-0.70) | 0.00 | 0.00 |
| OpenCode | 1.00 | 0.47 (0.30-0.65) | 0.00 | 0.00 |

At 1,000 agents Polis is clearly ahead of everything here, keyword search included. It is the only test on this page where that is so. A task counts only when all eight facts are
right; the others still had 25 to 50% of the facts in front of the agent, keyword search 94%, Polis 99 to 100%.

**Speed.** Each agent makes two 50 ms model calls and one tool call; the median of three passes.

| seconds for all agents | 1,000 | 5,000 | 10,000 | memory at 10,000 |
|---|---|---|---|---|
| AutoGen | **1.0** | **6.4** | **14.5** | 358 MB |
| Polis | 3.3 | 16.1 | 33.2 | 532 MB |
| OpenAI Agents SDK | 2.9 | 24.7 | 50.0 | 631 MB |
| LangGraph | 3.8 | 28.4 | 61.1 | 726 MB |
| OpenCode | 51.2 | 195.8, 80% of the answers wrong | 337.1, 99% failed or wrong | 10,904 MB |
| DeepSeek Harness | 15.2 | 132.7 | 488.8, 61% failed or wrong | 3,153 MB |
| CrewAI | 51.3 | 574.5, in one pass of three | over 10 minutes | |

AutoGen is the fastest at every size, more than twice as fast as Polis. One agent alone costs Polis 3.5 ms, AutoGen 1.2, the OpenAI Agents SDK 2.7 and LangGraph 4.7.
OpenCode and DeepSeek Harness run as separate servers, and Polis over HTTP is slower too (50.2 s for 10,000). Both broke down at the largest sizes: OpenCode
lost connections, DeepSeek Harness ran out of open files (the limit on this machine was 20,000). They are coding agents, not built for thousands of sessions in one server.

**Races.** 1,000 agents that read a shared counter and write it back lose 999 updates in every harness, Polis included (OpenCode's run of this failed with a server error). With the safe way each framework brings, Polis,
LangGraph and AutoGen lose none. In the others the application has to bring its own lock.

**Crashes.** A job of 200 tasks is killed half way and started again, three times.

| | tasks lost | tasks done twice | restart to finish |
|---|---|---|---|
| Polis | 0 | 0.3 | 3.4 s |
| LangGraph | 0 | 0.3 | 4.2 s |
| DeepSeek Harness | 0 | 2.0 | 7.2 s |
| OpenCode | 0 | 3.0 | 13.6 s |
| AutoGen | 0 | 100 | 5.8 s |
| OpenAI Agents SDK | 0 | 100 | 8.1 s |
| CrewAI | 0 | 100 | 9.6 s |

Polis and LangGraph are level here. AutoGen, the OpenAI Agents SDK and CrewAI have no built-in way to resume a job of many tasks that was used here, so they start over. When a frozen worker wakes up after its task has
moved on, Polis refused its late result 3 times of 3 and LangGraph accepted it 3 times of 3; the others were not measured.

**Polis's own memory measurements.** On LoCoMo's seven conversations that were not used for tuning, Polis's memory finds 61.7% of the evidence in its first ten results, BM25 53.4%. With 5,000 scripted agents every
question agent had every fact it needed; BM25 over shared notes had 48%. On MemoryAgentBench's three pools the right answer was always in what Polis handed over, and always in what keyword
search handed over; LangGraph had it in 88 to 97% of the cases, CrewAI in 96 to 97% (the two smaller pools), AutoGen in 81 to 96%. CrewAI's largest pool was not repeated without a model, because loading it takes two and a half hours. The compiled Rust index makes the 1,000-agent task 2.6 times faster than the Python one. With
fencing no stale commit was accepted in 12 runs with faults; plain locks accepted 11 to 82 a run.


## Run it yourself

```bash
SEEDS=229505,288629,428366,700665 RESEARCH_SEEDS=71037,101748,585055 SAMPLE=963852 bench/slm/run_all.sh
```

That is everything with the small model except the extra rows with the learned embedder. LoCoMo's conversations need
`--conversations conv-42,conv-43,conv-47 --tasks 100`. The rest of the commands are in [TESTER.md](TESTER.md); the scripts that
restarted runs after an interruption, and the plan written before the first run, are in `bench/results/independent-test/`.
