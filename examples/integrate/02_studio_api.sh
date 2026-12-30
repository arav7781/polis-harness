#!/usr/bin/env bash
# (b) Call the Studio HTTP API from any language: here with curl and jq.
#
#   POLIS_URL=http://127.0.0.1:8080 POLIS_TOKEN=... bash examples/integrate/02_studio_api.sh
#
# Creates a flow (input -> agent -> approval -> output), starts a run, follows its
# events over server-sent events, approves the waiting step and prints the result.
# MODEL defaults to the free demo model (backend started with --demo); set it to
# "<connection id>/<model>" from GET /api/models to use one of your models.
set -euo pipefail

: "${POLIS_URL:?set POLIS_URL, e.g. http://127.0.0.1:8080}"
: "${POLIS_TOKEN:?set POLIS_TOKEN (the backend prints it at start, or POLIS_STUDIO_TOKEN)}"
MODEL="${MODEL:-demo/scripted}"
AUTH=(-H "Authorization: Bearer ${POLIS_TOKEN}" -H "Content-Type: application/json")
CURL=(curl -sS --fail-with-body --noproxy 127.0.0.1,localhost)
WORK="$(mktemp -d)"
trap 'kill "${STREAM_PID:-0}" 2>/dev/null || true' EXIT

# 1. a flow (once; keep its id in your config)
FLOW=$(jq -n --arg model "$MODEL" '{
  name: "Refund triage (curl example)",
  settings: {memory_team: "support"},
  nodes: [
    {id: "ticket", type: "input", label: "Ticket",
     config: {fields: [{name: "text", label: "Ticket text", type: "text", required: true}]}},
    {id: "triage", type: "agent", label: "Triage",
     config: {model: $model, instructions: "Decide whether to refund. Answer in one line.",
              prompt: "Ticket: {{input.text}}",
              memory: {read: ["run", "team"], write: "team", recall_budget: 800}}},
    {id: "gate", type: "approval", label: "Supervisor", config: {message: "Send this reply? {{triage.output}}"}},
    {id: "reply", type: "output", label: "Reply", config: {template: "{{triage.output}}"}}],
  edges: [{id: "e1", source: "ticket", target: "triage"}, {id: "e2", source: "triage", target: "gate"},
          {id: "e3", source: "gate", target: "reply"}]}')
FLOW_ID=$("${CURL[@]}" -X POST "${AUTH[@]}" "$POLIS_URL/api/flows" -d "$FLOW" | jq -r .id)
echo "flow: $FLOW_ID"

# 2. start a run
RUN_ID=$("${CURL[@]}" -X POST "${AUTH[@]}" "$POLIS_URL/api/flows/$FLOW_ID/runs" \
  -d '{"inputs": {"text": "Order 5521 arrived broken, I want my money back"}}' | jq -r .id)
echo "run: $RUN_ID"

# 3. follow the events (SSE) in the background; one JSON event per "data:" line
"${CURL[@]}" -N -H "Authorization: Bearer ${POLIS_TOKEN}" "$POLIS_URL/api/runs/$RUN_ID/stream" \
  > "$WORK/events.sse" &
STREAM_PID=$!

# 4. when the run waits for a person, approve it (your app would ask someone first)
for _ in $(seq 1 120); do
  STATUS=$("${CURL[@]}" "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID" | jq -r .status)
  [ "$STATUS" = "waiting" ] && break
  sleep 0.25
done
APPROVAL_ID=$("${CURL[@]}" "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID" | jq -r '.approvals[0].id')
"${CURL[@]}" -X POST "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID/approvals/$APPROVAL_ID" \
  -d '{"decision": "approve", "note": "approved from the support desk"}' > /dev/null
echo "approved: $APPROVAL_ID"

# 5. wait for the end and read the output
for _ in $(seq 1 120); do
  RUN=$("${CURL[@]}" "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID")
  case $(jq -r .status <<<"$RUN") in succeeded|failed|cancelled) break;; esac
  sleep 0.25
done
wait "$STREAM_PID" 2>/dev/null || true          # the stream ends by itself at the end of the run
# Catch up on anything the stream did not deliver: GET /events?since=<last id seen> (or reconnect the
# stream with ?since=). Do this after every disconnect; ids are the events' seq numbers.
LAST=$(grep '^id: ' "$WORK/events.sse" | tail -1 | cut -d' ' -f2); LAST=${LAST:-0}
"${CURL[@]}" "${AUTH[@]}" "$POLIS_URL/api/runs/$RUN_ID/events?since=$LAST" | jq -c '.[]' > "$WORK/rest.jsonl"
echo "status: $(jq -r .status <<<"$RUN")"
echo "reply:  $(jq -r .outputs.reply <<<"$RUN")"
echo "events (stream): $(grep '^data: {"seq' "$WORK/events.sse" | sed 's/^data: //' | jq -r .type | tr '\n' ' ')"
echo "events (caught up after the stream): $(jq -r .type "$WORK/rest.jsonl" | tr '\n' ' ')"

test "$(jq -r .status <<<"$RUN")" = succeeded
grep -q '"type":"approval.requested"' "$WORK/events.sse"
cat "$WORK/events.sse" "$WORK/rest.jsonl" | grep -q '"type":"run.finished"'
echo "OK 02_studio_api"
