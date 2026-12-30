// Client for the Polis Studio backend (docs/STUDIO_API.md).
// The backend address and token are chosen in the setup wizard and kept in
// localStorage, because the backend runs wherever the user deploys it.
"use client";

import type {
  Connection, Flow, Info, MemoryStats, ModelChoice, Provider, Recall, RecordDetail, Run, RunEvent,
  ScopeInfo, Template, TestResult, Validation, MemoryRecord,
} from "./types";

const KEY = "polis.backend";

export interface BackendConfig {
  url: string; // e.g. "https://polis.acme.internal" or "http://localhost:8080"
  token: string;
  mode?: "cloud" | "onprem" | "local";
  target?: string; // aws | gcp | azure | kubernetes | docker | bare-metal | local
}

export function getBackend(): BackendConfig | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as BackendConfig) : null;
  } catch {
    return null;
  }
}

export function setBackend(cfg: BackendConfig | null) {
  if (cfg) window.localStorage.setItem(KEY, JSON.stringify(cfg));
  else window.localStorage.removeItem(KEY);
}

export class ApiError extends Error {
  constructor(public status: number, message: string, public detail?: unknown) {
    super(message);
  }
}

async function call<T>(method: string, path: string, body?: unknown, cfg?: BackendConfig): Promise<T> {
  const b = cfg ?? getBackend();
  if (!b) throw new ApiError(0, "No backend connected yet. Finish setup first.");
  const res = await fetch(b.url.replace(/\/$/, "") + "/api" + path, {
    method,
    headers: {
      "Content-Type": "application/json",
      ...(b.token ? { Authorization: `Bearer ${b.token}` } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
  });
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) throw new ApiError(res.status, (data && data.error) || res.statusText, data?.detail);
  return data as T;
}

export const api = {
  health: (cfg?: BackendConfig) => call<{ ok: boolean; version: string }>("GET", "/health", undefined, cfg),
  info: (cfg?: BackendConfig) => call<Info>("GET", "/info", undefined, cfg),

  providers: () => call<Provider[]>("GET", "/providers"),
  connections: () => call<Connection[]>("GET", "/connections"),
  createConnection: (body: { provider: string; name: string; secrets: Record<string, string>; base_url?: string; extra?: Record<string, string> }) =>
    call<Connection>("POST", "/connections", body),
  updateConnection: (id: string, body: Partial<{ name: string; secrets: Record<string, string>; base_url: string; extra: Record<string, string> }>) =>
    call<Connection>("PATCH", `/connections/${id}`, body),
  deleteConnection: (id: string) => call<{ ok: boolean }>("DELETE", `/connections/${id}`),
  testConnection: (id: string) => call<TestResult>("POST", `/connections/${id}/test`),
  models: () => call<ModelChoice[]>("GET", "/models"),

  flows: () => call<Flow[]>("GET", "/flows"),
  flow: (id: string) => call<Flow>("GET", `/flows/${id}`),
  createFlow: (f: Partial<Flow>) => call<Flow>("POST", "/flows", f),
  saveFlow: (f: Flow) => call<Flow>("PUT", `/flows/${f.id}`, f),
  deleteFlow: (id: string) => call<{ ok: boolean }>("DELETE", `/flows/${id}`),
  validateFlow: (f: Partial<Flow>) => call<Validation>("POST", "/flows/validate", f),
  templates: () => call<Template[]>("GET", "/templates"),
  instantiate: (id: string, name?: string) => call<Flow>("POST", `/templates/${id}/instantiate`, { name }),

  startRun: (flowId: string, inputs: Record<string, unknown>) => call<Run>("POST", `/flows/${flowId}/runs`, { inputs }),
  runs: (flowId?: string) => call<Run[]>("GET", `/runs${flowId ? `?flow_id=${encodeURIComponent(flowId)}` : ""}`),
  run: (id: string) => call<Run>("GET", `/runs/${id}`),
  cancelRun: (id: string) => call<Run>("POST", `/runs/${id}/cancel`),
  events: (id: string, since = 0) => call<RunEvent[]>("GET", `/runs/${id}/events?since=${since}`),
  decide: (runId: string, approvalId: string, decision: "approve" | "reject", note = "") =>
    call<Run>("POST", `/runs/${runId}/approvals/${approvalId}`, { decision, note }),

  memoryStats: () => call<MemoryStats>("GET", "/memory/stats"),
  memoryScopes: () => call<ScopeInfo[]>("GET", "/memory/scopes"),
  recall: (query: string, scopes?: string[], kinds?: string[], budget_tokens = 1500) =>
    call<Recall>("POST", "/memory/recall", { query, scopes, kinds, budget_tokens }),
  memoryRecord: (id: string) => call<RecordDetail>("GET", `/memory/records/${id}`),
  memoryScan: (scope = "", kind?: string, limit = 100) =>
    call<MemoryRecord[]>("GET", `/memory/scan?scope=${encodeURIComponent(scope)}${kind ? `&kind=${kind}` : ""}&limit=${limit}`),
};

/** Live run events over Server-Sent Events. Returns a function that stops listening. */
export function streamRun(runId: string, onEvent: (e: RunEvent) => void, since = 0): () => void {
  const b = getBackend();
  if (!b) return () => {};
  const url = `${b.url.replace(/\/$/, "")}/api/runs/${runId}/stream?since=${since}&token=${encodeURIComponent(b.token)}`;
  const es = new EventSource(url);
  es.onmessage = (m) => onEvent(JSON.parse(m.data) as RunEvent);
  es.addEventListener("end", () => es.close());
  es.onerror = () => es.close();
  return () => es.close();
}
