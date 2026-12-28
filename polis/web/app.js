// Polis web UI: vanilla JS, no dependencies. Talks to /api/* with the
// polis_token cookie (set by /?token=...) and follows /api/events (SSE).
"use strict";

const $ = (sel) => document.querySelector(sel);
const S = {
  info: null,
  sessions: new Map(),      // id -> row from /api/sessions
  current: null,            // session id
  events: new Map(),        // session id -> Map(seq -> event)
  rendered: new Set(),      // "sid:seq" already drawn
  toolBlocks: new Map(),    // tool_call_id -> details element
  agentOf: new Map(),       // session id -> agent id
  status: new Map(),        // session id -> status string
  agents: new Map(),        // agent id -> info
  approvals: new Map(),     // approval id -> approval
  collapsed: new Set(),     // session ids collapsed in the tree
  streaming: null,          // {sid, el, text}
  view: "chat",
  boardTimer: null,
};

// ---- helpers -------------------------------------------------------------
function el(tag, attrs, ...children) {
  const n = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    n.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return n;
}

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", credentials: "same-origin", headers: {} };
  if (opts.body !== undefined) {
    init.method = opts.method || "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.body);
  }
  const r = await fetch(path, init);
  if (r.status === 401) { $("#auth").classList.remove("hidden"); throw new Error("unauthorized"); }
  let data = null;
  try { data = await r.json(); } catch (_) { data = null; }
  if (!r.ok) throw new Error((data && data.error) || `HTTP ${r.status}`);
  return data;
}

function pretty(v) {
  if (typeof v === "string") return v;
  try { return JSON.stringify(v, null, 2); } catch (_) { return String(v); }
}
function short(v, n = 90) {
  const s = typeof v === "string" ? v : JSON.stringify(v);
  return s && s.length > n ? s.slice(0, n - 1) + "…" : (s || "");
}
function fmtTime(ts) {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
function fmtCost(c) { return "$" + (Number(c) || 0).toFixed(4); }
function fmtNum(n) { n = Number(n) || 0; return n >= 10000 ? (n / 1000).toFixed(1) + "k" : String(n); }
function stateBadge(s) { return el("span", { class: "state " + String(s || "").replace(/[^a-z_]/gi, ""), text: s || "?" }); }
function scrollDown() { const t = $("#transcript"); t.scrollTop = t.scrollHeight; }
function nearBottom() { const t = $("#transcript"); return t.scrollHeight - t.scrollTop - t.clientHeight < 120; }

// Minimal, safe markdown: fenced code, inline code, bold, paragraphs.
function renderMarkdown(text) {
  const frag = document.createDocumentFragment();
  const parts = String(text || "").split(/```/);
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      const nl = part.indexOf("\n");
      const code = nl >= 0 && /^[\w+-]*$/.test(part.slice(0, nl)) ? part.slice(nl + 1) : part;
      frag.appendChild(el("pre", null, el("code", { text: code.replace(/\n$/, "") })));
      return;
    }
    for (const para of part.split(/\n{2,}/)) {
      if (!para.trim()) continue;
      const p = el("p");
      para.split("\n").forEach((line, j) => {
        if (j) p.appendChild(el("br"));
        inline(line, p);
      });
      frag.appendChild(p);
    }
  });
  return frag;
}
function inline(line, parent) {
  const re = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let last = 0, m;
  while ((m = re.exec(line))) {
    if (m.index > last) parent.appendChild(document.createTextNode(line.slice(last, m.index)));
    const tok = m[0];
    parent.appendChild(tok.startsWith("`") ? el("code", { text: tok.slice(1, -1) }) : el("strong", { text: tok.slice(2, -2) }));
    last = m.index + tok.length;
  }
  if (last < line.length) parent.appendChild(document.createTextNode(line.slice(last)));
}

// ---- sessions sidebar ------------------------------------------------------
async function loadSessions() {
  const data = await api("/api/sessions");
  S.sessions.clear();
  for (const s of data.sessions || []) {
    S.sessions.set(s.id, s);
    if (s.agent_id) S.agentOf.set(s.id, s.agent_id);
    if (s.running) S.status.set(s.id, "running");
  }
  renderSessions();
}
let sessionsTimer = null;
function reloadSessionsSoon() {
  clearTimeout(sessionsTimer);
  sessionsTimer = setTimeout(() => loadSessions().catch(() => {}), 300);
}

function renderSessions() {
  const ul = $("#sessions");
  const q = $("#filter").value.trim().toLowerCase();
  ul.textContent = "";
  const kids = new Map();
  const roots = [];
  for (const s of S.sessions.values()) {
    const p = s.parent_session;
    if (p && S.sessions.has(p)) { if (!kids.has(p)) kids.set(p, []); kids.get(p).push(s); }
    else roots.push(s);
  }
  const key = (s) => -(s.created || s.created_at || s.ts || 0);
  roots.sort((a, b) => key(a) - key(b));
  const matches = (s) => !q || (s.title || "").toLowerCase().includes(q) || s.id.includes(q) ||
    (kids.get(s.id) || []).some(matches);
  const build = (s) => {
    const children = (kids.get(s.id) || []);
    const open = !S.collapsed.has(s.id);
    const st = S.status.get(s.id) || "";
    const row = el("div", {
      class: "srow" + (s.id === S.current ? " active" : ""), title: s.id,
      onclick: () => openSession(s.id),
    },
      el("span", {
        class: "toggle", text: children.length ? (open ? "▾" : "▸") : "",
        onclick: (e) => { e.stopPropagation(); if (S.collapsed.has(s.id)) S.collapsed.delete(s.id); else S.collapsed.add(s.id); renderSessions(); },
      }),
      el("span", { class: "sdot " + st }),
      el("span", { class: "stitle", text: s.title || s.task || s.id }),
      el("span", { class: "sagent", text: s.agent || "" }));
    const li = el("li", null, row);
    if (children.length && open) {
      const sub = el("ul");
      children.sort((a, b) => -key(a) + key(b)).filter(matches).forEach((c) => sub.appendChild(build(c)));
      li.appendChild(sub);
    }
    return li;
  };
  roots.filter(matches).forEach((s) => ul.appendChild(build(s)));
  if (!ul.children.length) ul.appendChild(el("li", { class: "muted small", text: q ? "No match." : "No sessions yet." }));
}

// ---- transcript ------------------------------------------------------------
function resetTranscript() {
  const t = $("#transcript");
  t.textContent = "";
  S.rendered.clear();
  S.toolBlocks.clear();
  S.streaming = null;
}

function newSession() {
  S.current = null;
  resetTranscript();
  const empty = el("div", { class: "empty" },
    el("div", { class: "empty-logo", text: "◆" }),
    el("h2", { text: "What should the agents work on?" }),
    el("p", { class: "muted", text: "Start a session below. Tool calls, subagents and approvals stream in live." }));
  $("#transcript").appendChild(empty);
  $("#session-title").textContent = "New session";
  $("#session-sub").textContent = "";
  renderUsage([]);
  updateComposer();
  renderSessions();
  setView("chat");
  $("#prompt").focus();
}

async function openSession(id) {
  S.current = id;
  setView("chat");
  resetTranscript();
  renderSessions();
  const meta = S.sessions.get(id) || {};
  $("#session-title").textContent = meta.title || id;
  $("#session-sub").textContent = id;
  let data;
  try { data = await api(`/api/sessions/${encodeURIComponent(id)}`); }
  catch (e) { $("#transcript").appendChild(el("div", { class: "card-inline error", text: "Could not load: " + e.message })); return; }
  if (S.current !== id) return;
  if (data.agent_id) S.agentOf.set(id, data.agent_id);
  if (data.running) S.status.set(id, "running");
  const m = data.meta || {};
  $("#session-title").textContent = m.title || id;
  $("#session-sub").textContent = [m.agent, m.parent_session ? "subagent of " + m.parent_session : "", id].filter(Boolean).join(" · ");
  const store = new Map();
  for (const ev of data.events || []) store.set(ev.seq, ev);
  S.events.set(id, store);
  for (const ev of data.events || []) drawEvent(ev);
  for (const a of S.approvals.values()) if (a.session_id === id) drawApproval(a);
  renderUsage(data.events || []);
  updateComposer();
  scrollDown();
}

function addToTranscript(node) {
  const stick = nearBottom();
  const t = $("#transcript");
  if (S.streaming && S.streaming.el.parentNode === t) t.insertBefore(node, S.streaming.el);
  else t.appendChild(node);
  if (stick) scrollDown();
}

function toolBlock(call) {
  const body = el("div", { class: "tbody" },
    el("div", { class: "label", text: "arguments" }),
    el("pre", { text: pretty(call.arguments || {}) }),
    el("div", { class: "label pending-label", text: "result" }),
    el("pre", { class: "result muted", text: "running…" }));
  const status = el("span", { class: "state running", text: "running" });
  const d = el("details", { class: "tool" },
    el("summary", null, el("span", { text: "🔧" }), el("span", { class: "tname", text: call.name }),
      el("span", { class: "targs", text: short(call.arguments || {}) }), status),
    body);
  d._status = status;
  d._result = body.querySelector(".result");
  return d;
}

function setToolResult(d, data) {
  d._result.textContent = data.content || "";
  d._result.classList.remove("muted");
  const err = !!(data.is_error || (data.meta && data.meta.is_error));
  d._status.className = "state " + (err ? "err" : "ok");
  d._status.textContent = err ? "error" : "ok";
}

function drawEvent(ev) {
  const key = `${ev.session_id}:${ev.seq}`;
  if (S.rendered.has(key)) return;
  S.rendered.add(key);
  const d = ev.data || {};
  switch (ev.type) {
    case "message/user": {
      if (d.meta && d.meta.compaction) return;
      addToTranscript(el("div", { class: "msg user" }, el("div", { class: "role", text: "you" }),
        el("div", { class: "bubble", text: d.content || "" })));
      break;
    }
    case "message/assistant": {
      if (S.streaming && S.streaming.sid === ev.session_id) { S.streaming.el.remove(); S.streaming = null; }
      const wrap = el("div", { class: "msg assistant" },
        el("div", { class: "role", text: (S.sessions.get(ev.session_id) || {}).agent || "assistant" }));
      if (d.content) wrap.appendChild(el("div", { class: "bubble" }, renderMarkdown(d.content)));
      for (const c of d.tool_calls || []) {
        const blk = toolBlock(c);
        S.toolBlocks.set(c.id, blk);
        wrap.appendChild(blk);
      }
      if (!d.content && !(d.tool_calls || []).length) wrap.appendChild(el("div", { class: "bubble muted", text: "(empty reply)" }));
      addToTranscript(wrap);
      break;
    }
    case "message/tool": {
      const blk = S.toolBlocks.get(d.tool_call_id);
      if (blk) { setToolResult(blk, d); break; }
      const solo = toolBlock({ name: d.name || "tool", arguments: {} });
      setToolResult(solo, d);
      addToTranscript(el("div", { class: "msg assistant" }, solo));
      break;
    }
    case "message/system": {
      addToTranscript(el("details", { class: "block msg" }, el("summary", { class: "muted", text: "System prompt" }),
        el("div", { class: "tbody" }, el("pre", { text: d.content || "" }))));
      break;
    }
    case "context/compaction":
      addToTranscript(el("div", { class: "note divider", text: "context compacted" }));
      break;
    case "subagent/spawned": {
      const child = d.child_session;
      addToTranscript(el("div", { class: "card-inline" }, "↳ Subagent ",
        el("strong", { text: d.agent || "agent" }), " started: ", short(d.task || "", 140), " ",
        child ? el("a", { onclick: () => openSession(child), text: "open" }) : null));
      reloadSessionsSoon();
      break;
    }
    case "subagent/finished": {
      const child = d.child_session;
      addToTranscript(el("div", { class: "card-inline" }, "✓ Subagent finished ", stateBadge(d.status), " ",
        short(d.output || "", 160), " ", child ? el("a", { onclick: () => openSession(child), text: "open" }) : null));
      break;
    }
    case "agent/error":
      addToTranscript(el("div", { class: "card-inline error", text: "Error: " + (d.error || pretty(d)) }));
      break;
    case "agent/status":
      addToTranscript(el("div", { class: "note" }, "agent ", stateBadge(d.status)));
      break;
    case "session/meta":
      break;
    default:
      addToTranscript(el("details", { class: "block msg" }, el("summary", { class: "muted", text: ev.type }),
        el("div", { class: "tbody" }, el("pre", { text: pretty(d) }))));
  }
}

function renderUsage(events) {
  const u = { input_tokens: 0, output_tokens: 0, cost: 0 };
  for (const ev of events) {
    if (ev.type !== "message/assistant") continue;
    const x = (ev.data || {}).usage || {};
    u.input_tokens += Number(x.input_tokens) || 0;
    u.output_tokens += Number(x.output_tokens) || 0;
    u.cost += Number(x.cost) || 0;
  }
  const box = $("#usage");
  box.textContent = "";
  if (!events.length) return;
  box.append(el("span", { text: "in " + fmtNum(u.input_tokens) }), el("span", { text: "out " + fmtNum(u.output_tokens) }),
    el("span", { text: fmtCost(u.cost) }));
}

function updateComposer() {
  const st = S.current ? S.status.get(S.current) : null;
  const running = st === "running" || st === "cancelling";
  $("#cancel").classList.toggle("hidden", !running);
  $("#send").disabled = running;
  $("#status").textContent = "";
  if (st) $("#status").appendChild(stateBadge(st));
  $("#preset").disabled = !!S.current;
}

// ---- streaming deltas -------------------------------------------------------
function onStream(d) {
  if (!d || d.session_id !== S.current || !d.text) return;
  if (!S.streaming || S.streaming.sid !== d.session_id) {
    const bubble = el("div", { class: "bubble" });
    const node = el("div", { class: "msg assistant streaming" }, el("div", { class: "role", text: "typing…" }), bubble);
    S.streaming = { sid: d.session_id, el: node, bubble, text: "" };
    $("#transcript").appendChild(node);
  }
  const stick = nearBottom();
  S.streaming.text += d.text;
  S.streaming.bubble.textContent = S.streaming.text;
  S.streaming.bubble.appendChild(el("span", { class: "cursor" }));
  if (stick) scrollDown();
}

// ---- approvals ---------------------------------------------------------------
function approvalCard(a, compact) {
  const decide = async (verdict, card) => {
    card.querySelectorAll("button").forEach((b) => (b.disabled = true));
    try { await api(`/api/approvals/${encodeURIComponent(a.id)}`, { body: { verdict } }); }
    catch (e) { card.appendChild(el("div", { class: "small", text: "Failed: " + e.message })); card.querySelectorAll("button").forEach((b) => (b.disabled = false)); }
  };
  const card = el("div", { class: "approval", "data-approval": a.id },
    el("div", { class: "ahead" }, el("span", { text: "⚠" }), "Approve ", el("code", { text: a.tool }), "?",
      el("span", { class: "state open", text: a.permission })),
    a.reason ? el("div", { class: "small muted", text: a.reason }) : null,
    compact ? el("div", { class: "small muted", text: short(a.arguments, 120) }) : el("pre", { text: pretty(a.arguments) }),
    compact && a.session_id ? el("div", { class: "small" }, el("a", { onclick: () => openSession(a.session_id), text: "open session" })) : null);
  const actions = el("div", { class: "actions" },
    el("button", { class: "btn ok tiny", text: "Allow", onclick: () => decide("allow", card) }),
    el("button", { class: "btn danger tiny", text: "Deny", onclick: () => decide("deny", card) }),
    el("button", { class: "btn tiny", text: "Always", title: "Allow this tool from now on", onclick: () => decide("always", card) }));
  card.appendChild(actions);
  return card;
}
function drawApproval(a) {
  if (document.querySelector(`#transcript [data-approval="${CSS.escape(a.id)}"]`)) return;
  addToTranscript(approvalCard(a, false));
}
function renderApprovals() {
  const n = S.approvals.size;
  const badge = $("#approval-badge");
  badge.textContent = String(n);
  badge.classList.toggle("hidden", n === 0);
  const tray = $("#approval-tray");
  tray.textContent = "";
  for (const a of S.approvals.values()) if (a.session_id !== S.current) tray.appendChild(approvalCard(a, true));
  tray.classList.toggle("hidden", !tray.children.length);
}
function addApproval(a) {
  S.approvals.set(a.id, a);
  if (a.session_id && a.session_id === S.current) drawApproval(a);
  renderApprovals();
}
function removeApproval(id, verdict) {
  S.approvals.delete(id);
  document.querySelectorAll(`[data-approval="${CSS.escape(id)}"]`).forEach((n) => {
    if (n.closest("#transcript")) {
      n.querySelector(".actions").replaceWith(el("div", null, "Decision: ", stateBadge(verdict === "always" ? "allow" : verdict), verdict === "always" ? " (always)" : ""));
    } else n.remove();
  });
  renderApprovals();
}

// ---- board -------------------------------------------------------------------
async function loadBoard() {
  let b;
  try { b = await api("/api/board"); } catch (_) { return; }
  $("#board-unavailable").classList.toggle("hidden", !!b.available);
  const counts = $("#counts");
  counts.textContent = "";
  const entries = Object.entries(b.counts || {});
  const total = entries.reduce((s, [, v]) => s + (Number(v) || 0), 0);
  if (b.available) counts.appendChild(el("div", { class: "count" }, el("div", { class: "n", text: String(total) }), el("div", { class: "k", text: "total" })));
  for (const [k, v] of entries) {
    counts.appendChild(el("div", { class: "count" }, el("div", { class: "n", text: typeof v === "object" ? short(v, 20) : String(v) }),
      el("div", { class: "k" }, stateBadge(k))));
  }
  const tbody = $("#tasks");
  tbody.textContent = "";
  for (const t of b.tasks || []) {
    const agent = t.assigned_to || t.claimed_by || t.holder || t.agent_id || t.lease_agent || "";
    tbody.appendChild(el("tr", null,
      el("td", { class: "mono", text: short(t.task_id || t.id || "", 28), title: t.task_id || t.id || "" }),
      el("td", { text: t.task_type || t.type || "" }),
      el("td", null, stateBadge(t.state)),
      el("td", { class: "mono", text: short(agent, 24) }),
      el("td", { class: "mono", text: t.fence != null ? String(t.fence) : "" }),
      el("td", { class: "muted", text: fmtTime(t.updated_at || t.created_at) })));
  }
  if (!(b.tasks || []).length) tbody.appendChild(el("tr", null, el("td", { colspan: "6", class: "muted", text: "No tasks yet." })));
}
function boardSoon() {
  if (S.view !== "board" || S.boardTimer) return;
  S.boardTimer = setTimeout(() => { S.boardTimer = null; loadBoard(); }, 800);
}
function onBoardEvent(d) {
  const ul = $("#board-events");
  const kind = d.kind || d.type || d.event || "event";
  ul.prepend(el("li", null, el("span", { class: "muted", text: new Date().toLocaleTimeString() + " " }), stateBadge(kind), " ",
    short(Object.fromEntries(Object.entries(d).filter(([k]) => k !== "kind")), 160)));
  while (ul.children.length > 200) ul.lastChild.remove();
  boardSoon();
}

// ---- agents ------------------------------------------------------------------
async function loadAgents() {
  let data;
  try { data = await api("/api/agents"); } catch (_) { return; }
  const tbody = $("#agents");
  tbody.textContent = "";
  for (const a of data.agents || []) {
    const u = a.usage || {};
    const running = a.status === "running";
    tbody.appendChild(el("tr", null,
      el("td", { class: "mono" }, el("a", { onclick: () => a.session_id && openSession(a.session_id), text: a.id })),
      el("td", { text: a.agent || "" }), el("td", null, stateBadge(a.status)),
      el("td", { text: String(a.steps || 0) }),
      el("td", { text: fmtNum((u.input_tokens || 0) + (u.output_tokens || 0)) }),
      el("td", { text: fmtCost(u.cost) }),
      el("td", null, running ? el("button", { class: "btn danger tiny", text: "Cancel", onclick: () => cancelAgent(a.id) }) : null)));
  }
  if (!(data.agents || []).length) tbody.appendChild(el("tr", null, el("td", { colspan: "7", class: "muted", text: "No agents started from this UI yet." })));
}
async function cancelAgent(id) {
  try { await api(`/api/agents/${encodeURIComponent(id)}/cancel`, { body: {} }); } catch (e) { alert(e.message); }
}

// ---- views -------------------------------------------------------------------
function setView(v) {
  S.view = v;
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.view === v;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".view").forEach((n) => n.classList.toggle("active", n.id === "view-" + v));
  if (v === "board") loadBoard();
  if (v === "agents") loadAgents();
}

// ---- live events ---------------------------------------------------------------
function connect() {
  const conn = $("#conn");
  const es = new EventSource("/api/events");
  es.addEventListener("open", () => { conn.className = "conn live"; $("#conn-label").textContent = "live"; });
  es.addEventListener("error", () => { conn.className = "conn down"; $("#conn-label").textContent = "reconnecting"; });
  es.addEventListener("hello", (e) => {
    const d = JSON.parse(e.data);
    S.approvals.clear();
    document.querySelectorAll("#transcript [data-approval]").forEach((n) => n.remove());
    for (const a of d.approvals || []) addApproval(a);
    renderApprovals();
  });
  es.addEventListener("resync", () => { loadSessions().catch(() => {}); if (S.current) openSession(S.current); });
  es.addEventListener("session/event", (e) => {
    const ev = JSON.parse(e.data);
    const sid = ev.session_id;
    if (!S.sessions.has(sid)) reloadSessionsSoon();
    if (!S.events.has(sid)) S.events.set(sid, new Map());
    S.events.get(sid).set(ev.seq, ev);
    if (ev.type === "session/meta") reloadSessionsSoon();
    if (sid === S.current) {
      drawEvent(ev);
      if (ev.type === "message/assistant") renderUsage([...S.events.get(sid).values()]);
    }
  });
  es.addEventListener("agent/status", (e) => {
    const d = JSON.parse(e.data);
    if (d.session_id) {
      S.status.set(d.session_id, d.status);
      if (d.agent_id) S.agentOf.set(d.session_id, d.agent_id);
    }
    if (d.session_id === S.current) {
      updateComposer();
      if (d.status !== "running" && S.streaming) { S.streaming.el.remove(); S.streaming = null; }
      if (d.error) addToTranscript(el("div", { class: "card-inline error", text: "Error: " + d.error }));
    }
    renderSessions();
    if (S.view === "agents") loadAgents();
  });
  es.addEventListener("llm/stream", (e) => onStream(JSON.parse(e.data)));
  es.addEventListener("board/event", (e) => onBoardEvent(JSON.parse(e.data)));
  es.addEventListener("approval/pending", (e) => addApproval(JSON.parse(e.data)));
  es.addEventListener("approval/resolved", (e) => { const d = JSON.parse(e.data); removeApproval(d.id, d.verdict); });
}

// ---- composer ------------------------------------------------------------------
async function send(ev) {
  ev.preventDefault();
  const box = $("#prompt");
  const prompt = box.value.trim();
  if (!prompt) return;
  $("#send").disabled = true;
  try {
    if (!S.current) {
      const r = await api("/api/sessions", { body: { prompt, agent: $("#preset").value || undefined } });
      S.agentOf.set(r.session_id, r.agent_id);
      S.status.set(r.session_id, "running");
      S.sessions.set(r.session_id, { id: r.session_id, title: prompt.slice(0, 80), agent: $("#preset").value });
      box.value = "";
      await openSession(r.session_id);
      reloadSessionsSoon();
    } else {
      const r = await api(`/api/sessions/${encodeURIComponent(S.current)}/messages`, { body: { prompt } });
      S.agentOf.set(r.session_id, r.agent_id);
      S.status.set(r.session_id, "running");
      box.value = "";
      updateComposer();
    }
  } catch (e) {
    addToTranscript(el("div", { class: "card-inline error", text: "Could not send: " + e.message }));
    $("#send").disabled = false;
  }
}

async function init() {
  $("#composer").addEventListener("submit", send);
  $("#prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
  });
  $("#cancel").addEventListener("click", () => { const a = S.agentOf.get(S.current); if (a) cancelAgent(a); });
  $("#new-session").addEventListener("click", newSession);
  $("#filter").addEventListener("input", renderSessions);
  $("#board-refresh").addEventListener("click", loadBoard);
  $("#agents-refresh").addEventListener("click", loadAgents);
  $("#approval-badge").addEventListener("click", () => { const a = S.approvals.values().next().value; if (a && a.session_id) openSession(a.session_id); });
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setView(t.dataset.view)));
  try {
    S.info = await api("/api/info");
  } catch (_) { return; }
  $("#model").textContent = S.info.model || "no model";
  $("#workspace").textContent = S.info.workspace || "";
  $("#workspace").title = S.info.workspace || "";
  const sel = $("#preset");
  const presets = S.info.presets && S.info.presets.length ? S.info.presets : [S.info.default_preset || "general"];
  for (const p of presets) sel.appendChild(el("option", { value: p, text: p, selected: p === S.info.default_preset }));
  await loadSessions().catch(() => {});
  connect();
  updateComposer();
}

document.addEventListener("DOMContentLoaded", init);
