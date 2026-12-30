#!/usr/bin/env bash
# The local model server for the small-model runs: Ollama, user-local, bound to 127.0.0.1.
#
#   bench/slm/serve.sh install          # Ollama release binary from github.com/ollama/ollama, checked by SHA-256
#   bench/slm/serve.sh start            # serve on 127.0.0.1:11434 (pid in $OLLAMA_DIR/serve.pid)
#   bench/slm/serve.sh pull qwen2.5:1.5b    # from Ollama's registry (registry.ollama.ai must be reachable)
#   bench/slm/serve.sh import qwen2.5:1.5b /path/model.gguf   # or: a GGUF you obtained, as an Ollama model
#   bench/slm/serve.sh status | stop
#
# Settings (environment): OLLAMA_DIR (default /home/claude/ollama), SLM_PARALLEL (default 8),
# SLM_MAX_QUEUE (4096), SLM_CTX (8192), OLLAMA_VERSION (default: latest release).
set -euo pipefail
OLLAMA_DIR="${OLLAMA_DIR:-/home/claude/ollama}"
PY="${PY:-/home/claude/benchenv/bin/python}"
HOSTPORT="127.0.0.1:11434"
BIN="$OLLAMA_DIR/bin/ollama"
PIDFILE="$OLLAMA_DIR/serve.pid"
HERE="$(cd "$(dirname "$0")" && pwd)"

cmd="${1:-status}"
case "$cmd" in
  install)
    mkdir -p "$OLLAMA_DIR/dl" "$OLLAMA_DIR/models" "$OLLAMA_DIR/logs"
    ver="${OLLAMA_VERSION:-}"
    if [ -z "$ver" ]; then
      ver="$(curl -sSIL --max-time 30 https://github.com/ollama/ollama/releases/latest | grep -i '^location:' | tail -1 | sed -E 's#.*/tag/([^[:space:]]+).*#\1#' | tr -d '\r')"
    fi
    echo "Ollama $ver"
    base="https://github.com/ollama/ollama/releases/download/$ver"
    curl -sSL --max-time 900 -o "$OLLAMA_DIR/dl/ollama-linux-amd64.tar.zst" "$base/ollama-linux-amd64.tar.zst"
    want="$(curl -sSL --max-time 60 "$base/sha256sum.txt" | grep 'ollama-linux-amd64.tar.zst' | cut -d' ' -f1)"
    got="$(sha256sum "$OLLAMA_DIR/dl/ollama-linux-amd64.tar.zst" | cut -d' ' -f1)"
    [ -n "$want" ] && [ "$want" = "$got" ] || { echo "checksum mismatch ($got vs $want)"; exit 1; }
    # the CPU build only (CUDA/ROCm/Vulkan libraries are skipped); zstd via the python zstandard module
    "$PY" -I "$HERE/unzst.py" "$OLLAMA_DIR/dl/ollama-linux-amd64.tar.zst" "$OLLAMA_DIR"
    rm -f "$OLLAMA_DIR/dl/ollama-linux-amd64.tar.zst"
    "$BIN" --version || true
    ;;
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "running (pid $(cat "$PIDFILE"))"; exit 0; fi
    mkdir -p "$OLLAMA_DIR/models" "$OLLAMA_DIR/logs"
    OLLAMA_HOST="$HOSTPORT" OLLAMA_MODELS="$OLLAMA_DIR/models" \
      OLLAMA_NUM_PARALLEL="${SLM_PARALLEL:-8}" OLLAMA_MAX_QUEUE="${SLM_MAX_QUEUE:-4096}" \
      OLLAMA_CONTEXT_LENGTH="${SLM_CTX:-8192}" OLLAMA_KEEP_ALIVE=-1 OLLAMA_MAX_LOADED_MODELS=1 \
      OLLAMA_NOPRUNE=1 OLLAMA_NO_CLOUD=1 \
      setsid "$BIN" serve > "$OLLAMA_DIR/logs/serve.log" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 30); do
      curl -s --max-time 2 --noproxy 127.0.0.1 "http://$HOSTPORT/api/version" >/dev/null 2>&1 && break
      sleep 0.5
    done
    echo "started pid $(cat "$PIDFILE"): $(curl -s --noproxy 127.0.0.1 "http://$HOSTPORT/api/version")"
    ;;
  pull)
    OLLAMA_HOST="$HOSTPORT" "$BIN" pull "${2:?model tag}"
    ;;
  import)
    tag="${2:?model tag}"; gguf="${3:?path to .gguf}"
    tmp="$(mktemp -d)"
    printf 'FROM %s\n' "$gguf" > "$tmp/Modelfile"
    OLLAMA_HOST="$HOSTPORT" "$BIN" create "$tag" -f "$tmp/Modelfile"
    rm -f "$tmp/Modelfile"; rmdir "$tmp"
    ;;
  status)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "running (pid $(cat "$PIDFILE"))"
      curl -s --noproxy 127.0.0.1 "http://$HOSTPORT/api/tags"; echo
    else
      echo "not running"
    fi
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then
      pid="$(cat "$PIDFILE")"
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
      rm -f "$PIDFILE"
      echo "stopped pid $pid"
    else
      echo "not running"
    fi
    ;;
  *) echo "usage: $0 install|start|pull <tag>|import <tag> <gguf>|status|stop"; exit 2 ;;
esac
