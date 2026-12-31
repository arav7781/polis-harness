// Drives one DeepSeek Harness runtime (`dsh --profile sdk-minimal`) through the official
// TypeScript SDK (@deepseek-ai/dsh-sdk-client) for the Polis benchmarks. Started by
// bench/harnesses/dsh.py, one process per measurement:
//
//   node driver.mjs '<json options>'
//     options: {dshHome, cwd, patches: [path, ...], provider, model, maxTokens}
//
// Prints {"event":"ready",...}, then answers one JSON request per stdin line with one JSON
// line on stdout: {id, ok, result} or {id, ok:false, error}. Requests run concurrently. Ops:
//
//   run       {sessionID?, text}    HarnessSession.run (a new session unless one is named)
//   tree      {text}                prompt + session/wait: waits for sub-agents and the
//                                   parent's merge turn, as the SDK documents for owners of
//                                   a task with managed descendants
//   resume    {sessionID, text}     resumeSession (a persisted session), then run
//   continue  {sessionID, text}     run on a session this runtime already owns
//   stop      {}                    close the runtime and exit
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const envDir = process.env.DSH_ENV;
const sdk = await import(pathToFileURL(
  path.join(envDir, "node_modules", "@deepseek-ai", "dsh-sdk-client", "lib", "index.js")).href);
const { DeepSeekHarness, finalResponse } = sdk;

const opts = JSON.parse(process.argv[2] || "{}");
const out = (o) => process.stdout.write(JSON.stringify(o) + "\n");

const t0 = performance.now();
const harness = new DeepSeekHarness({
  profile: "sdk-minimal", dshHome: opts.dshHome, patches: opts.patches, cwd: opts.cwd, processCwd: opts.cwd,
  provider: opts.provider, model: opts.model, maxTokens: opts.maxTokens, initializeTimeoutMs: 120000,
});
await harness.start();
out({ event: "ready", startup_ms: performance.now() - t0, pid: process.pid });

function errorOf(events) {
  const end = events.findLast((e) => e.type === "turn/end");
  const r = end?.data?.reason;
  return r && r.kind === "error" ? String(r.message || r.error?.message || JSON.stringify(r)).slice(0, 500) : null;
}

function summary(r) {
  return { sessionID: r.sessionId, text: r.finalResponse, finish: r.finishReason, error: errorOf(r.events) };
}

let n = 0;
const ops = {
  async run(m) { return summary(await harness.session(m.sessionID).run(m.text)); },
  async continue(m) { return summary(await harness.session(m.sessionID).run(m.text)); },
  async resume(m) { return summary(await (await harness.resumeSession(m.sessionID)).run(m.text)); },
  async tree(m) {
    const id = `tree-${process.pid}-${n++}`;
    const sub = harness.client.subscribeSessionTree(id);
    try {
      await harness.client.prompt(id, [{ type: "text", text: m.text }]);
      await harness.client.request("session/wait", { sessionId: id });
      const events = [];
      for (let x = sub.tryNext(); x !== undefined; x = sub.tryNext()) {
        if (x.method === "session.event" && x.params.sessionId === id) events.push(x.params.event);
      }
      return { sessionID: id, text: finalResponse ? finalResponse(events) : lastText(events), error: errorOf(events) };
    } finally { sub.close(); }
  },
  async stop() { await harness.close(); setTimeout(() => process.exit(0), 50); return {}; },
};

function lastText(events) {
  const e = events.findLast((x) => x.type === "assistant/message");
  return e ? e.data.message.content.filter((b) => b.type === "text").map((b) => b.text).join("") : "";
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let m;
  try { m = JSON.parse(line); } catch { out({ id: null, ok: false, error: "bad json" }); return; }
  const f = ops[m.op];
  if (!f) { out({ id: m.id, ok: false, error: "unknown op " + m.op }); return; }
  f(m).then((result) => out({ id: m.id, ok: true, result }),
            (e) => out({ id: m.id, ok: false, error: String((e && e.message) || e).slice(0, 1500) }));
});
const bye = () => { harness.close().finally(() => process.exit(0)); };
rl.on("close", bye);
for (const sig of ["SIGTERM", "SIGINT"]) process.on(sig, bye);
