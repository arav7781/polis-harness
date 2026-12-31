#!/usr/bin/env bash
# Every small-model run of docs/bench/SLM.md and docs/bench/PUBLIC.md (many hours on 4 CPU cores).
#   PY=.../python SEEDS=<a,b,c,d,e> bench/slm/run_all.sh
# Needs `bench/slm/serve.sh build` and `bench/slm/serve.sh fetch` once. The server stops at the end, also on failure.
# Run it again after an interruption: finished runs of the goal benchmark and answered LoCoMo questions are kept.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PY="${PY:-python3}"
: "${SEEDS:?set SEEDS to worlds nobody has looked at, e.g. SEEDS=<a,b,c,d,e>}"
SAMPLE="${SAMPLE:-0}"                                    # seed of the question samples of the public benchmarks
M="--model ollama/qwen2.5-1.5b-instruct-q8_0"           # "ollama/": any OpenAI-compatible server on loopback
LONG="$M --base-url http://127.0.0.1:11435/v1 --seed $SAMPLE"
trap 'bench/slm/serve.sh stop' EXIT
bench/slm/serve.sh start
"$PY" -m bench.slm.run_goal $M --seeds "$SEEDS" --sizes "${SIZES:-50,200}" --append
"$PY" -m bench.research.run $M --seeds "${RESEARCH_SEEDS:-$SEEDS}" --projects "${PROJECTS:-16}" --append
bench/slm/serve.sh stop; sleep 3
bench/slm/serve.sh start-long
"$PY" -m bench.slm.run_mab $LONG
"$PY" -m bench.slm.run_locomo $LONG --concurrency 4
"$PY" -m bench.slm.run_bfcl $LONG
bench/slm/serve.sh stop
"$PY" -m bench.slm.run_mab --retrieval-only
"$PY" -m bench.memory.longmemeval
"$PY" -m bench.slm.report
