// (b) Call the Studio HTTP API from TypeScript / JavaScript with fetch (Node 18+, Deno, Bun, browsers).
//
//   POLIS_URL=http://127.0.0.1:8080 POLIS_TOKEN=... node 03_studio_client.ts   (Node 22.18+ runs .ts as is;
//   older Node: npx tsx 03_studio_client.ts)
//
// Starts a run of a flow, reads its server-sent events with fetch (works where EventSource can't send an
// Authorization header), approves the step that waits for a person, and prints the output.
// With no FLOW_ID, it creates a small flow on the demo model first.

type RunEvent = { seq: number; run_id: string; type: string; node_id: string | null; data: Record<string, any> };
type Run = { id: string; status: string; outputs: Record<string, unknown>; approvals: { id: string; status: string }[] };

const BASE = (process.env.POLIS_URL ?? "http://127.0.0.1:8080").replace(/\/$/, "");
const TOKEN = process.env.POLIS_TOKEN ?? "";
const MODEL = process.env.MODEL ?? "demo/scripted";
const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

async function api<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(BASE + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(`${method} ${path}: ${res.status} ${data.error ?? ""}`);
  return data as T;
}

// Server-sent events over fetch: yields each event; after the stream closes, catches up with
// GET /events?since=<last seq> so nothing is missed (do the same after any disconnect).
async function* runEvents(runId: string): AsyncGenerator<RunEvent> {
  let last = 0;
  const res = await fetch(`${BASE}/api/runs/${runId}/stream?since=0`, { headers });
  if (!res.ok || !res.body) throw new Error(`stream: ${res.status}`);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  let ended = false;
  while (!ended) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let cut: number;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      if (block.startsWith("event: end")) { ended = true; break; }
      const data = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("\n");
      if (!data) continue;                       // ": keep-alive" comments
      const ev = JSON.parse(data) as RunEvent;
      last = Math.max(last, ev.seq);
      yield ev;
      if (ev.type === "run.finished") return;
    }
  }
  await reader.cancel().catch(() => {});
  for (const ev of await api<RunEvent[]>("GET", `/api/runs/${runId}/events?since=${last}`)) yield ev;
}

async function main(): Promise<void> {
  let flowId = process.env.FLOW_ID;
  if (!flowId) {
    const flow = await api<{ id: string }>("POST", "/api/flows", {
      name: "Contract review (TypeScript example)",
      nodes: [
        { id: "doc", type: "input", label: "Contract", config: { fields: [{ name: "text", type: "text", required: true }] } },
        { id: "review", type: "agent", label: "Reviewer",
          config: { model: MODEL, instructions: "List risky clauses.", prompt: "Contract: {{input.text}}",
                    memory: { read: ["run"], write: "run", recall_budget: 600 } } },
        { id: "legal", type: "approval", label: "Legal sign-off", config: { message: "Approve? {{review.output}}" } },
        { id: "out", type: "output", label: "Result", config: { template: "{{review.output}}" } },
      ],
      edges: [
        { id: "a", source: "doc", target: "review" }, { id: "b", source: "review", target: "legal" },
        { id: "c", source: "legal", target: "out" },
      ],
    });
    flowId = flow.id;
  }
  const run = await api<Run>("POST", `/api/flows/${flowId}/runs`, { inputs: { text: "Supplier may terminate at any time." } });
  console.log("run", run.id);

  const seen: string[] = [];
  for await (const ev of runEvents(run.id)) {
    seen.push(ev.type);
    if (ev.type === "agent.message") console.log("  agent:", String(ev.data.text ?? "").slice(0, 80));
    if (ev.type === "approval.requested") {
      // your app decides here: a Slack button, a ticket, a rules check ...
      await api("POST", `/api/runs/${run.id}/approvals/${ev.data.approval_id}`, { decision: "approve", note: "from TS" });
      console.log("  approved", ev.data.approval_id);
    }
  }
  const done = await api<Run>("GET", `/api/runs/${run.id}`);
  console.log("status", done.status, "| output:", done.outputs.out);
  console.log("events:", seen.join(" "));
  if (done.status !== "succeeded" || !seen.includes("approval.requested") || !seen.includes("run.finished")) {
    throw new Error("unexpected result");
  }
  console.log("OK 03_studio_client");
}

main().catch((e) => { console.error(e); process.exit(1); });
