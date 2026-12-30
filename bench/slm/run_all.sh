#!/usr/bin/env bash
# Every small-model run, one command: server up, load test, goal benchmark, LoCoMo subset, report,
# server down (also on failure). Assumes `bench/slm/serve.sh install` was run once and the model is
# in the server (`bench/slm/serve.sh pull <tag>` or `import <tag> <gguf>`).
#
#   SLM_MODEL=ollama/qwen2.5:1.5b bench/slm/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-/home/claude/benchenv/bin/python}"
MODEL="${SLM_MODEL:-ollama/qwen2.5:1.5b}"
export SLM_PARALLEL="${SLM_PARALLEL:-8}" SLM_MAX_QUEUE="${SLM_MAX_QUEUE:-4096}" SLM_CTX="${SLM_CTX:-8192}"
bench/slm/serve.sh start
trap 'bench/slm/serve.sh stop' EXIT
"$PY" -m bench.slm.loadtest --model "$MODEL"
"$PY" -m bench.slm.run_goal --model "$MODEL" --model-concurrency "$SLM_PARALLEL" ${SLM_GOAL_ARGS:-}
"$PY" -m bench.slm.run_locomo --model "$MODEL" --concurrency "$SLM_PARALLEL" ${SLM_LOCOMO_ARGS:-}
"$PY" -m bench.slm.report
