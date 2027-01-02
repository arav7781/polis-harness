# Small-model results

* `goal.json`: the goal benchmark with a real small model, every run, several worlds (docs/bench/SLM.md).
* `mab.json`, `bfcl.json`, `locomo_summary.json`, `research.json`: the public benchmarks and deep research
  (docs/bench/PUBLIC.md).
* `independent/`: the tester's extra rows with a learned embedder, the verdicts, which machine ran what, and the
  one run that was set aside. `analyse.py` is the tester's own scoring of wins.
* `dev/`: **development runs, not results.** They were made while Polis was being changed and while the other
  harnesses' setups were being chosen; `dev/README.md` lists them.
