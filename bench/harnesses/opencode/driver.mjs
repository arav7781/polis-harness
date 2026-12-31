// Drives one OpenCode server through the official SDK (@opencode-ai/sdk) for the
// Polis benchmarks. Started by bench/harnesses/fw_opencode.py and
// bench/goal/fw_opencode.py, one process per measurement:
//
//   node driver.mjs '<json options>'      options: {port, config, cwd}
//
// It starts `opencode serve` with createOpencodeServer (the SDK passes the
// config through OPENCODE_CONFIG_CONTENT), connects createOpencodeClient, prints
// {"event":"ready",...} and then answers one JSON request per stdin line with one
// JSON line on stdout: {id, ok, result} or {id, ok:false, error}. Requests run
// concurrently. Ops:
//
//   run       {title, agent, text, system?}  session.create + session.prompt
//   continue  {sessionID, agent, text}       session.prompt on an existing session
//   messages  {sessionID}                    session.messages
//   list      {}                             session.list
//   stop      {}                             close the server and exit
//
// Node's built-in fetch gives up on a response whose headers take more than 300 s
// (a synchronous prompt in a 10,000-session run can take longer), so the client
// gets a small fetch over node:http with keep-alive and no timeout. Requests and
// responses are otherwise exactly the SDK's.
import http from "node:http";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

// the SDK is installed in OPENCODE_ENV (default /home/claude/opencodeenv, pinned by
// bench/harnesses/opencode/package.json and its lockfile), not next to this file
const envDir = process.env.OPENCODE_ENV || "/home/claude/opencodeenv";
const { createOpencodeClient, createOpencodeServer } = await import(
  pathToFileURL(path.join(envDir, "node_modules", "@opencode-ai", "sdk", "dist", "index.js")).href);

const opts = JSON.parse(process.argv[2] || "{}");
if (opts.cwd) process.chdir(opts.cwd);

const agent = new http.Agent({ keepAlive: true, maxSockets: Infinity, maxFreeSockets: 1024 });

async function nodeFetch(req) {
  const url = new URL(req.url);
  const body = req.method === "GET" || req.method === "HEAD" ? null : Buffer.from(await req.arrayBuffer());
  const headers = {};
  req.headers.forEach((v, k) => { headers[k] = v; });
  if (body) headers["content-length"] = String(body.length);
  return await new Promise((resolve, reject) => {
    const r = http.request({ hostname: url.hostname, port: url.port, path: url.pathname + url.search,
                             method: req.method, headers, agent }, (res) => {
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("end", () => {
        const h = new Headers();
        for (const [k, v] of Object.entries(res.headers)) {
          if (Array.isArray(v)) v.forEach((x) => h.append(k, x)); else if (v !== undefined) h.set(k, String(v));
        }
        const status = res.statusCode || 500;
        const buf = Buffer.concat(chunks);
        resolve(new Response(status === 204 || status === 304 ? null : buf, { status, headers: h }));
      });
      res.on("error", reject);
    });
    r.setTimeout(0);
    r.on("error", reject);
    if (body) r.write(body);
    r.end();
  });
}

const t0 = performance.now();
const server = await createOpencodeServer({ hostname: "127.0.0.1", port: opts.port, timeout: 120000,
                                            config: opts.config || {} });
const client = createOpencodeClient({ baseUrl: server.url, fetch: nodeFetch });
const out = (o) => process.stdout.write(JSON.stringify(o) + "\n");
out({ event: "ready", url: server.url, startup_ms: performance.now() - t0, pid: process.pid });

function textOf(parts) {
  return (parts || []).filter((p) => p.type === "text" && !p.synthetic).map((p) => p.text).join("");
}

function summary(data) {
  const info = data?.info || {};
  const parts = data?.parts || [];
  return { messageID: info.id, sessionID: info.sessionID, text: textOf(parts), finish: info.finish,
           error: info.error ? (info.error.data?.message || info.error.name || JSON.stringify(info.error)) : null,
           tools: parts.filter((p) => p.type === "tool").map((p) => ({ tool: p.tool, status: p.state?.status,
                                                                     output: p.state?.output })) };
}

async function prompt(sessionID, agentName, text, system) {
  const body = { agent: agentName, parts: [{ type: "text", text }] };
  if (system) body.system = system;
  const r = await client.session.prompt({ path: { id: sessionID }, body });
  if (r.error) throw new Error("prompt: " + JSON.stringify(r.error).slice(0, 500));
  return summary(r.data);
}

const ops = {
  async run(m) {
    const s = await client.session.create({ body: { title: m.title || "bench" } });
    if (s.error) throw new Error("create: " + JSON.stringify(s.error).slice(0, 500));
    return await prompt(s.data.id, m.agent, m.text, m.system);
  },
  async continue(m) { return await prompt(m.sessionID, m.agent, m.text, m.system); },
  async messages(m) {
    const r = await client.session.messages({ path: { id: m.sessionID } });
    if (r.error) throw new Error("messages: " + JSON.stringify(r.error).slice(0, 500));
    return r.data.map((x) => ({ role: x.info.role, finish: x.info.finish, error: x.info.error ? true : false,
                                text: textOf(x.parts),
                                tools: x.parts.filter((p) => p.type === "tool")
                                  .map((p) => ({ tool: p.tool, status: p.state?.status, output: p.state?.output })) }));
  },
  async list() {
    const r = await client.session.list();
    if (r.error) throw new Error("list: " + JSON.stringify(r.error).slice(0, 500));
    return r.data.map((s) => ({ id: s.id, title: s.title, parentID: s.parentID }));
  },
  async stop() { server.close(); setTimeout(() => process.exit(0), 200); return {}; },
};

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let m;
  try { m = JSON.parse(line); } catch (e) { out({ id: null, ok: false, error: "bad json" }); return; }
  const f = ops[m.op];
  if (!f) { out({ id: m.id, ok: false, error: "unknown op " + m.op }); return; }
  f(m).then((result) => out({ id: m.id, ok: true, result }),
            (e) => out({ id: m.id, ok: false, error: String(e && e.message || e).slice(0, 1000) }));
});
rl.on("close", () => { server.close(); setTimeout(() => process.exit(0), 200); });
for (const sig of ["SIGTERM", "SIGINT"]) process.on(sig, () => { server.close(); process.exit(0); });
