# What will be run, and how a win is decided (fixed in advance)

Independent tester. Written 2026-12-31 21:21 UTC, before the first scored run. The numbers were drawn with Python's
`secrets`. None is in TESTER.md's list of used data. Nothing below changes after the first scored result. If something has to,
it is added at the end with the time and the reason, and the affected results are thrown away.

## Runs

| run | seeds | size |
|---|---|---|
| goal benchmark, small model | 229505, 288629, 428366, 700665 | 50 and 200 writers, 32 question agents, all 9 rows |
| the same, learned embedder (REVIEW.md, point 3) | the same 4, at 200 writers | LangGraph, AutoGen, CrewAI |
| deep research, HotpotQA | 71037, 101748, 585055 | 16 questions each, all 10 rows; learned embedder for the same three |
| LoCoMo | sample 963852 | 100 questions from conv-42, conv-43, conv-47 (drawn from the 7 not used for tuning; the builder had looked at retrieval on them, not at answers) |
| MemoryAgentBench | sample 963852 | 50 questions per pool (6k, 32k, 262k) |
| BFCL v3 | sample 963852 | 100 questions |
| LongMemEval | none: all 500 | **confirmation only**, the builder had seen this result |
| goal benchmark, scripted model | 487026, 774029, 904618 | 50, 200, 1,000 writers, with and without crashes |
| speed, scale, races, crashes; Polis's own memory measurements | the programs' own | as shipped |

LoCoMo and MemoryAgentBench also get the learned-embedder rows for LangGraph, AutoGen and CrewAI. The answer store of the
model gateway is empty at the first scored run. The trial runs used seed 9, which the builder had used.

## Headline measures

1. **Memory**: `clean`. 2. **Tasks finished**: `goal_completion`. Small model, at 50 and at 200 writers. Single answers right
(`accuracy`) and `filed_right` are shown beside them and decide nothing.

## How a win is decided

* **Goal benchmark:** at one size, A is ahead of B only when A's worst world beats B's best world. Otherwise it is a tie
  ("too close to call"). Each size is judged alone.
* **Deep research, LoCoMo, MemoryAgentBench, BFCL:** A is ahead of B when the 95 % interval of the paired difference per
  question (bootstrap, 10,000 draws, seed 1) leaves out zero. Deep research uses F1 over all 48 questions; exact match is
  shown. MemoryAgentBench is judged per pool.
* **Better row counts for the rival.** Where the learned-embedder row has the higher mean on a measure, Polis is compared with that one.
* **"Polis leads"** on a measure may be said only if it is ahead of every harness **and** of plain keyword search. If it is
  ahead of every harness but not of keyword search, the sentence has to say so.
* **Failures:** a run that fails or is stopped is repeated once and the failure stays in the file. If it fails again it
  counts as 0. A question without an answer is wrong.
* **Deep research:** if every harness has a mean F1 under 0.05, the set is too hard for this model; I say so and use an easier one.
* No correction for the number of comparisons is made; the report says how many there are.

## Changed before the first scored run (2026-12-31 22:51 UTC; no scored result existed)

Trial runs on seed 9 (goal) and `dev` (research), both used by the builder before, showed that this machine is slower than the builder's.

* Four worlds instead of five, three research seeds instead of four: the last one of each list (995501, 930437) was dropped.
* Learned-embedder rows in the goal benchmark only at 200 writers. At 50 every memory holds all facts anyway.
* A run may take 180 minutes instead of 60, the same for every harness.
* The shared model client waits an hour for an answer instead of 300 seconds, the same for every harness
  (`tester/site/sitecustomize.py`; the frozen code is untouched). OpenCode has its own limit of 5 minutes and then asks again;
  I checked with a model that takes 7 minutes that it, DeepSeek Harness and all others still finish with the right answer.

## Machine replaced during the runs (2027-01-01 06:55 UTC)

At 06:20 UTC on 1 January the cloud machine restarted on a different processor. Nothing about the test changed. llama.cpp (same
commit, same options) was built again for the new processor, which can change single model answers. So that harnesses are
only compared on the same machine, every block (one world at one size) runs whole on one of the two. The one run already
done of an unfinished block (428366, 50 writers, OpenAI Agents SDK) was set aside and runs again (I had seen its score, 0.25 tasks finished; the reason is the machine, not the score):
`results/discarded.json`. `results/hosts.json` says which block ran where. The model's answer store starts empty on the new machine.

## Amendment, 2027-01-02 03:20 UTC (after seeing the OpenAI Agents SDK row of LoCoMo)

Two of my three LoCoMo conversations (conv-43, conv-47) are longer than the model's 32k window when a session carries them whole,
so 61 of the 100 questions of the OpenAI Agents SDK got no answer. That is a limit of the small model, and came from my choice of
conversations. The page promised to run this harness only where its session fits. So there is **no verdict between Polis and the
OpenAI Agents SDK on LoCoMo**; the report gives its score on conv-42 (39 questions, where it fits) beside everybody else's there.
This takes a comparison away from Polis, it gives it none. The raw rows stay in the results.
