#!/usr/bin/env bash
# Every small-model run of docs/bench/SLM.md and docs/bench/PUBLIC.md (many hours on 4 CPU cores).
# Needs `bench/slm/serve.sh build` and `bench/slm/serve.sh fetch` once. The server stops at the end, also on failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python3}"
M="--model ollama/qwen2.5-1.5b-instruct-q8_0"           # "ollama/": any OpenAI-compatible server on loopback
LONG="$M --base-url http://127.0.0.1:11435/v1"
trap 'bench/slm/serve.sh stop' EXIT
bench/slm/serve.sh start
"$PY" -m bench.slm.run_goal $M --sizes "${SIZES:-50,200,1000}" --run-minutes 120 --total-hours 12
for seed in 101 102; do
  "$PY" -m bench.slm.run_goal $M --sizes 50 --seed $seed --results-dir bench/results/slm/heldout --out goal_seed$seed.json
done
bench/slm/serve.sh stop; sleep 3
bench/slm/serve.sh start-long
"$PY" -m bench.slm.run_bfcl $LONG
"$PY" -m bench.slm.run_locomo $LONG --concurrency 4
"$PY" -m bench.slm.run_mab $LONG
"$PY" -m bench.slm.run_mab --retrieval-only
"$PY" -m bench.memory.longmemeval
"$PY" -m bench.slm.report
