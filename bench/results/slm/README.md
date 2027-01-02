# Small-model results

* `goal.json`: the goal benchmark with a real small model, every run, several worlds (docs/bench/SLM.md).
* `mab.json`, `bfcl.json`, `locomo_summary.json`, `research.json`: the public benchmarks and deep research
  (docs/bench/PUBLIC.md).
* `learned/`: the tester's extra rows with a learned embedder. `verdicts.json`: wins and ties by the rules fixed in
  advance. `hosts.json`: which machine ran what. `discarded.json`, `set-aside/`: runs that were thrown away, and why.
* `dev/`: **development runs, not results.** They were made while Polis was being changed and while the other
  harnesses' setups were being chosen; `dev/README.md` lists them.
