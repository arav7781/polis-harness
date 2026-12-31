#!/usr/bin/env bash
# The local model server for the small-model runs: llama.cpp's llama-server on 127.0.0.1, and the
# benchmark's gateway in front of it. No account, no key, nothing leaves the machine after `fetch`.
#
#   bench/slm/serve.sh build            # llama.cpp at the pinned commit (cmake and a C++ compiler)
#   bench/slm/serve.sh fetch            # Qwen's own GGUF of Qwen2.5-1.5B-Instruct, checked by SHA-256
#   bench/slm/serve.sh start            # goal benchmark: 8 slots of 6k tokens; gateway on :11434
#   bench/slm/serve.sh start-long       # public benchmarks: 4 slots of 32k tokens, no gateway; server on :11435
#   bench/slm/serve.sh status | stop
#
# Settings (environment): SLM_DIR (default ~/polis-slm), PY (python with this repo's bench requirements).
set -euo pipefail
SLM_DIR="${SLM_DIR:-$HOME/polis-slm}"
PY="${PY:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=c5d32a1369bd50305e1371f745d0068dea36de29
REPO_REV=91cad51170dc346986eccefdc2dd33a9da36ead9
FILE=qwen2.5-1.5b-instruct-q8_0.gguf
SHA256=d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8
SERVER="$SLM_DIR/llama.cpp/build/bin/llama-server"
UP=http://127.0.0.1:11435

serve() {        # slots, context per slot, extra arguments
  [ -f "$SLM_DIR/server.pid" ] && { echo "already running? see: $0 status"; exit 1; }
  local np="$1" ctx="$2"; shift 2
  setsid "$SERVER" -m "$SLM_DIR/$FILE" -a "${FILE%.gguf}" --host 127.0.0.1 --port 11435 \
    -np "$np" -c "$((np * ctx))" -t "${SLM_THREADS:-4}" --jinja "$@" > "$SLM_DIR/server.log" 2>&1 < /dev/null &
  echo $! > "$SLM_DIR/server.pid"
  wait_for "$UP"
}

wait_for() {     # address: up to 2 minutes
  for _ in $(seq 240); do
    curl -s --noproxy 127.0.0.1 "$1/health" | grep -q ok && return 0
    sleep 0.5
  done
  echo "no answer from $1; see the logs in $SLM_DIR"; return 1
}

halt() {         # one pid file
  [ -f "$1" ] || return 0
  kill "$(cat "$1")" 2>/dev/null || true
  rm -f "$1"
}

case "${1:-status}" in
  build)
    mkdir -p "$SLM_DIR"
    [ -d "$SLM_DIR/llama.cpp" ] || git clone https://github.com/ggml-org/llama.cpp "$SLM_DIR/llama.cpp"
    git -C "$SLM_DIR/llama.cpp" checkout -q "$COMMIT"
    cmake -S "$SLM_DIR/llama.cpp" -B "$SLM_DIR/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "$SLM_DIR/llama.cpp/build" --target llama-server -j
    ;;
  fetch)
    mkdir -p "$SLM_DIR"
    curl -fL -o "$SLM_DIR/$FILE" "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/$REPO_REV/$FILE"
    echo "$SHA256  $SLM_DIR/$FILE" | sha256sum -c -
    ;;
  start)
    serve 8 6144 --cache-ram 1024      # the default prompt cache grows to 8 GB
    cd "$HERE/../.."
    setsid "$PY" -m bench.slm.gateway --upstream "$UP" --cache "$SLM_DIR/answers.jsonl" --concurrency 8 \
      > "$SLM_DIR/gateway.log" 2>&1 < /dev/null &
    echo $! > "$SLM_DIR/gateway.pid"
    wait_for http://127.0.0.1:11434
    ;;
  start-long)
    serve 4 32768 --cache-ram 512
    ;;
  status)
    curl -s --noproxy 127.0.0.1 "$UP/v1/models" && echo || echo "not running"
    ;;
  stop)
    halt "$SLM_DIR/gateway.pid"
    halt "$SLM_DIR/server.pid"
    ;;
  *) echo "usage: $0 build|fetch|start|start-long|status|stop"; exit 2 ;;
esac
