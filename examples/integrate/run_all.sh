#!/usr/bin/env bash
# Run every integration example offline and report pass/fail.
#
#   bash examples/integrate/run_all.sh
#
# Starts a Studio backend with the free demo model on a free local port (fresh temp data
# directory, its own token), runs each example against it, and stops the backend by its pid.
# No API key, no paid call, no network beyond 127.0.0.1.
# 11_wrap_existing_agent.py needs langgraph: set PYTHON_LANGGRAPH to a python that has it.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-python3}"
PY_LG="${PYTHON_LANGGRAPH:-$PY}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
DATA="$(mktemp -d)"
PORT="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
export POLIS_URL="http://127.0.0.1:$PORT"
export POLIS_TOKEN="examples-$("$PY" -c 'import secrets; print(secrets.token_hex(12))')"

POLIS_STUDIO_TOKEN="$POLIS_TOKEN" "$PY" -m polis.studio.server --demo --port "$PORT" --data-dir "$DATA" \
  --log-level warning > "$DATA/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT
for _ in $(seq 1 100); do
  curl -s --noproxy 127.0.0.1 "$POLIS_URL/api/health" > /dev/null && break
  sleep 0.1
done
echo "backend pid $SERVER_PID on $POLIS_URL (data $DATA)"

pass=0; fail=0; failed=()
run() {
  local name="$1"; shift
  local t0=$SECONDS
  if out="$("$@" 2>&1)" && grep -q "^OK " <<<"$out"; then
    pass=$((pass + 1)); echo "PASS  $name ($((SECONDS - t0)) s)"
  else
    fail=$((fail + 1)); failed+=("$name"); echo "FAIL  $name"; echo "$out" | tail -25 | sed 's/^/      /'
  fi
}

cd "$REPO"
run 01_sdk.py                      "$PY" "$HERE/01_sdk.py"
run 02_studio_api.sh               bash "$HERE/02_studio_api.sh"
if command -v node > /dev/null; then
  run 03_studio_client.ts          node "$HERE/03_studio_client.ts"
fi
run 04_webhook_trigger.py          "$PY" "$HERE/04_webhook_trigger.py" --selftest
run 05_queue_worker.py             "$PY" "$HERE/05_queue_worker.py"
run 06_tools_and_mcp.py            "$PY" "$HERE/06_tools_and_mcp.py"
run 07_studio_with_your_tools.py   "$PY" "$HERE/07_studio_with_your_tools.py" --selftest
run 08_shared_memory.py            "$PY" "$HERE/08_shared_memory.py"
run 09_lex_from_other_agents.py    "$PY" "$HERE/09_lex_from_other_agents.py"
run 10_own_models.py               "$PY" "$HERE/10_own_models.py"
if "$PY_LG" -c "import langgraph" 2> /dev/null; then
  run 11_wrap_existing_agent.py    "$PY_LG" "$HERE/11_wrap_existing_agent.py"
else
  echo "SKIP  11_wrap_existing_agent.py (langgraph not installed; set PYTHON_LANGGRAPH)"
fi

echo "$pass passed, $fail failed${failed[*]:+: ${failed[*]}}"
[ "$fail" -eq 0 ]
