// Mirrors polis/studio/types.py and docs/STUDIO_API.md. Change all three together.

export type ProviderStyle = "openai" | "anthropic" | "gemini" | "azure" | "bedrock";

export interface ModelInfo {
  id: string;
  name: string;
  context: number;
  input_price?: number | null;
  output_price?: number | null;
  tools: boolean;
  vision: boolean;
}

export interface ProviderField {
  name: string;
  label: string;
  secret: boolean;
  required: boolean;
  placeholder?: string;
  default?: string;
}

export interface Provider {
  id: string;
  name: string;
  logo: string; // file in /providers/, "" for a generic icon
  style: ProviderStyle;
  base_url: string;
  key_env: string;
  docs_url: string;
  keys_url: string;
  local: boolean;
  fields: ProviderField[];
  models: ModelInfo[];
  tagline: string;
}

export interface Connection {
  id: string;
  provider: string;
  name: string;
  base_url: string;
  extra: Record<string, string>;
  key_hint: string;
  status: "untested" | "ok" | "error";
  error: string;
  last_checked: number | null;
  models: ModelInfo[];
  created_at: number;
}

export interface TestResult {
  ok: boolean;
  latency_ms: number;
  models: ModelInfo[];
  error: string;
}

export interface ModelChoice {
  ref: string; // "<connection_id>/<model_id>"
  connection_id: string;
  provider: string;
  model: ModelInfo;
}

export type NodeType =
  | "input"
  | "agent"
  | "swarm"
  | "router"
  | "tool"
  | "memory"
  | "rule"
  | "approval"
  | "output";

export interface FlowNode {
  id: string;
  type: NodeType;
  label: string;
  position: { x: number; y: number };
  config: Record<string, unknown>;
}

export interface FlowEdge {
  id: string;
  source: string;
  target: string;
  source_handle?: string | null;
  target_handle?: string | null;
}

export interface Flow {
  id: string;
  name: string;
  description: string;
  version: number;
  nodes: FlowNode[];
  edges: FlowEdge[];
  settings: Record<string, unknown>;
  created_at: number;
  updated_at: number;
  template?: string | null;
}

export interface Issue {
  message: string;
  node_id?: string | null;
  field?: string | null;
  severity: "error" | "warning";
}

export interface Validation {
  ok: boolean;
  issues: Issue[];
  order: string[];
}

export interface Template {
  id: string;
  name: string;
  description: string;
  category: string;
  flow: Omit<Flow, "id" | "created_at" | "updated_at" | "version">;
  needs: string[];
}

export type RunStatus = "queued" | "running" | "waiting" | "succeeded" | "failed" | "cancelled";
export type NodeStatus = "pending" | "running" | "waiting" | "succeeded" | "failed" | "skipped" | "cancelled";

export interface NodeState {
  status: NodeStatus;
  output: unknown;
  error: string;
  started_at: number | null;
  finished_at: number | null;
  agents: number;
  tokens: number;
  cost_usd: number;
}

export interface Approval {
  id: string;
  node_id: string;
  message: string;
  status: "pending" | "approved" | "rejected";
  decided_by?: string;
  note?: string;
}

export interface Run {
  id: string;
  flow_id: string;
  flow_version: number;
  status: RunStatus;
  inputs: Record<string, unknown>;
  outputs: Record<string, unknown>;
  error: string;
  nodes: Record<string, NodeState>;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  agents_spawned: number;
  tokens: number;
  cost_usd: number;
  approvals: Approval[];
}

export interface RunEvent {
  seq: number;
  run_id: string;
  ts: number;
  type: string;
  node_id?: string | null;
  data: Record<string, unknown>;
}

export interface MemoryRecord {
  id: string;
  scope: string;
  kind: "working" | "episodic" | "semantic" | "procedural" | "social" | "digest";
  content: unknown;
  writer: string;
  hlc: string;
  key: string | null;
  parents: string[];
  links: [string, string][];
  entities: string[];
  epoch: number;
  task_id: string | null;
  fence: number | null;
  source: unknown;
  merge: string | null;
  tombstone: boolean;
  importance: number;
  confidence: number;
  seq: number;
  shard: number;
  version: number;
  replaces: string | null;
  sig: string | null;
  committed_at: number;
}

export interface RecallHit {
  record: MemoryRecord;
  score: number;
  why: Record<string, number>;
}

export interface Recall {
  hits: RecallHit[];
  context: string;
  tokens: number;
  budget: number;
  dropped: number;
  digests: MemoryRecord[];
}

export interface MemoryStats {
  records: number;
  shards: number;
  scopes: number;
  bytes: number;
  by_kind: Record<string, number>;
  writers: number;
}

export interface ScopeInfo {
  scope: string;
  records: number;
  last_hlc: string;
  digest: string | null;
}

export interface RecordDetail {
  record: MemoryRecord;
  trust: number;
  parents: MemoryRecord[];
  children: MemoryRecord[];
  history: MemoryRecord[];
}

export interface Info {
  version: string;
  deployment: { mode: string; target: string; storage: string };
  engram: MemoryStats;
  providers: number;
  connections: number;
  flows: number;
  runs: number;
  demo?: boolean; // the backend offers the free scripted demo model
  max_agents?: number;
}
