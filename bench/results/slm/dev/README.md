# Development runs, not results

Everything here was made while Polis was being changed and while the other
harnesses' setups were being chosen, with the same small model as the results.
It is kept so that anybody can see what was tried. Don't quote it.

| file | what | Polis's code |
|---|---|---|
| `goal_seed7.json` | goal benchmark, seed 7, 50 and 200 writers, first setups | before its last memory fix |
| `goal_seed7_second.json` | the same for Polis after the fix, and LangGraph with 80 hits | after |
| `goal_seed101.json` | seed 101, 50 writers, first setups; looked at once | after |
| `goal_seed101_before.json` | the same for Polis only | before the two memory fixes |
| `tuning.json` | every setup of every harness, seed 7, 200 writers: this is where `CHOSEN` in `bench/goal/setups.py` comes from | after |
| `rehearsal_seed9.json` | the goal benchmark's program run once on every harness, 20 writers, 4 question agents | after, frozen |
| `research_dev.json` | deep research: 8 development questions, HotpotQA on every harness, MuSiQue on three rows; and a first try with other prompts | after |

In the runs of `goal_seed7.json` and `goal_seed101.json` the memory tokens of Polis
are recorded as 0. That was a counting bug in the adapter, fixed since. The answers
are not affected.
