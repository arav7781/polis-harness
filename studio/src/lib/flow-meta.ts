// Node type catalog, default configs and graph helpers for the flow builder.
// Pure functions only, so the builder, the gallery previews and the run view
// can all share them.
import type { Flow, FlowEdge, FlowNode, Issue, ModelChoice, NodeType } from "./types";

export const NODE_TYPES: NodeType[] = [
  "input", "agent", "swarm", "router", "tool", "memory", "rule", "approval", "output",
];

export interface NodeTypeMeta {
  title: string;
  blurb: string;
  /** Tailwind classes for the icon tile. */
  tile: string;
  /** Tailwind fill class for SVG previews and the minimap. */
  fill: string;
  /** Whether the node accepts incoming connections. */
  hasInput: boolean;
  /** Whether the node sends its result on. */
  hasOutput: boolean;
}

export const NODE_META: Record<NodeType, NodeTypeMeta> = {
  input: { title: "Input", blurb: "What the flow starts with", tile: "bg-sky/15 text-sky", fill: "fill-sky", hasInput: false, hasOutput: true },
  agent: { title: "Agent", blurb: "One AI agent with a job", tile: "bg-plum text-amber", fill: "fill-plum", hasInput: true, hasOutput: true },
  swarm: { title: "Swarm", blurb: "Many agents, one per item", tile: "bg-amber/25 text-amber-2", fill: "fill-amber", hasInput: true, hasOutput: true },
  router: { title: "Router", blurb: "Send work down different paths", tile: "bg-olive/15 text-olive-2", fill: "fill-olive", hasInput: true, hasOutput: true },
  tool: { title: "Tool", blurb: "Call a tool or an outside service", tile: "bg-paper-2 text-ink-2", fill: "fill-ink-2", hasInput: true, hasOutput: true },
  memory: { title: "Memory", blurb: "Recall or save shared memory", tile: "bg-sky/15 text-plum-2", fill: "fill-sky", hasInput: true, hasOutput: true },
  rule: { title: "Rule", blurb: "Check against a shared business rule", tile: "bg-olive/15 text-olive-2", fill: "fill-olive-2", hasInput: true, hasOutput: true },
  approval: { title: "Approval", blurb: "Wait for a person to approve", tile: "bg-amber-2/15 text-amber-2", fill: "fill-amber-2", hasInput: true, hasOutput: true },
  output: { title: "Output", blurb: "What the flow hands back", tile: "bg-ink text-paper", fill: "fill-ink", hasInput: true, hasOutput: false },
};

export const MEMORY_SCOPES = ["run", "team", "org"] as const;
export const MEMORY_SCOPE_LABEL: Record<string, string> = {
  run: "This run",
  team: "Team",
  org: "Whole organization",
};

const MEMORY_SCOPE_PHRASE: Record<string, string> = {
  run: "this run's memory",
  team: "team memory",
  org: "memory shared by everyone",
};

export function defaultAgentConfig(): Record<string, unknown> {
  return {
    model: "",
    instructions: "",
    tools: [],
    max_steps: 8,
    temperature: 0.2,
    memory: { read: ["run", "team"], write: "run", recall_budget: 1200 },
  };
}

export function defaultConfig(type: NodeType): Record<string, unknown> {
  switch (type) {
    case "input":
      return { fields: [{ name: "text", label: "Text", type: "text", required: true }] };
    case "agent":
      return defaultAgentConfig();
    case "swarm":
      return { ...defaultAgentConfig(), over: "{{input.items}}", concurrency: 16, max_agents: 1000, reduce: "list" };
    case "router":
      return { routes: [{ handle: "yes", when: "" }], default: "else" };
    case "tool":
      return { tool: "", args: {} };
    case "memory":
      return { op: "recall", scope: "run", query: "", budget_tokens: 800 };
    case "rule":
      return { definition: "", input: "" };
    case "approval":
      return { message: "Please check this before we go on." };
    case "output":
      return { template: "" };
  }
}

export function nextNodeId(type: NodeType, taken: Iterable<string>): string {
  const ids = new Set(taken);
  let i = 1;
  while (ids.has(`${type}_${i}`)) i++;
  return `${type}_${i}`;
}

// -- config accessors (configs come from JSON, so read them defensively) -------

export function str(v: unknown, fallback = ""): string {
  return typeof v === "string" ? v : v == null ? fallback : String(v);
}
export function num(v: unknown, fallback: number): number {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : fallback;
}
export function strList(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x) => typeof x === "string") : [];
}
export function obj(v: unknown): Record<string, unknown> {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

export interface InputField { name: string; label: string; type: "text" | "number" | "json" | "file"; required: boolean }
export function inputFields(config: Record<string, unknown>): InputField[] {
  const raw = Array.isArray(config.fields) ? config.fields : [];
  return raw.map((f) => {
    const o = obj(f);
    const t = str(o.type, "text");
    return {
      name: str(o.name),
      label: str(o.label),
      type: (["text", "number", "json", "file"].includes(t) ? t : "text") as InputField["type"],
      required: o.required !== false,
    };
  });
}

export interface Route { handle: string; when: string }
export function routerRoutes(config: Record<string, unknown>): Route[] {
  const raw = Array.isArray(config.routes) ? config.routes : [];
  return raw.map((r) => ({ handle: str(obj(r).handle), when: str(obj(r).when) }));
}
export function routerDefault(config: Record<string, unknown>): string {
  return str(config.default, "else") || "else";
}
/** Every outgoing handle of a router: one per route, then the default. */
export function routerHandles(config: Record<string, unknown>): string[] {
  const hs = routerRoutes(config).map((r) => r.handle).filter(Boolean);
  const d = routerDefault(config);
  return hs.includes(d) ? hs : [...hs, d];
}

// -- models ----------------------------------------------------------------------

export function findModel(models: ModelChoice[], ref: string): ModelChoice | undefined {
  return models.find((m) => m.ref === ref);
}
/** Provider id and a display name for a "<conn>/<model>" ref, even when the
 *  model list hasn't loaded or the connection was removed. */
export function describeModel(models: ModelChoice[], ref: string): { provider: string; name: string; known: boolean } {
  const m = findModel(models, ref);
  if (m) return { provider: m.provider, name: m.model.name || m.model.id, known: true };
  const slash = ref.indexOf("/");
  return { provider: "", name: slash >= 0 ? ref.slice(slash + 1) : ref, known: false };
}

// -- summaries --------------------------------------------------------------------

export function short(s: string, n = 60): string {
  const t = s.replace(/\s+/g, " ").trim();
  return t.length > n ? t.slice(0, n - 1) + "…" : t;
}

/** One line that says what a node is set up to do, for its card on the canvas. */
export function summarize(type: NodeType, config: Record<string, unknown>): string {
  switch (type) {
    case "input": {
      const f = inputFields(config);
      return f.length ? `Asks for ${f.map((x) => x.label || x.name).filter(Boolean).join(", ")}` : "No fields yet";
    }
    case "agent":
      return str(config.instructions) ? short(str(config.instructions)) : "No instructions yet";
    case "swarm": {
      const over = str(config.over);
      return over ? `One agent for each item in ${over}` : "Pick what to split into items";
    }
    case "router":
      return `${routerHandles(config).length} paths`;
    case "tool":
      return str(config.tool) ? `Uses ${str(config.tool)}` : "No tool picked yet";
    case "memory": {
      const where = MEMORY_SCOPE_PHRASE[str(config.scope, "run")] ?? `${str(config.scope)} memory`;
      return str(config.op) === "remember" ? `Saves to ${where}` : `Recalls from ${where}`;
    }
    case "rule":
      return str(config.definition) ? `Checks ${str(config.definition)}` : "No rule picked yet";
    case "approval":
      return str(config.message) ? short(str(config.message)) : "Waits for a person";
    case "output":
      return str(config.template) ? short(str(config.template)) : "Hands back the last result";
  }
}

// -- graph helpers ---------------------------------------------------------------

/** Nodes upstream of `id`, nearest first. */
export function ancestors(id: string, edges: Pick<FlowEdge, "source" | "target">[]): string[] {
  const into = new Map<string, string[]>();
  for (const e of edges) {
    const l = into.get(e.target) ?? [];
    l.push(e.source);
    into.set(e.target, l);
  }
  const seen = new Set<string>([id]);
  const out: string[] = [];
  let frontier = [id];
  while (frontier.length) {
    const next: string[] = [];
    for (const n of frontier) {
      for (const s of into.get(n) ?? []) {
        if (!seen.has(s)) {
          seen.add(s);
          out.push(s);
          next.push(s);
        }
      }
    }
    frontier = next;
  }
  return out;
}

export interface TemplateRef { value: string; label: string }

/** Values a field of node `id` can use as {{...}} templates. */
export function upstreamRefs(
  id: string,
  nodes: Pick<FlowNode, "id" | "type" | "label" | "config">[],
  edges: Pick<FlowEdge, "source" | "target">[],
  opts: { item?: boolean } = {},
): TemplateRef[] {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const refs: TemplateRef[] = [];
  if (opts.item) refs.push({ value: "{{item}}", label: "The current item" });
  const up = ancestors(id, edges);
  const inputs = nodes.filter((n) => n.type === "input");
  // Inputs are always reachable through the run's inputs, even if not wired.
  for (const n of [...up.map((u) => byId.get(u)).filter(Boolean), ...inputs] as FlowNode[]) {
    if (n.type === "input") {
      for (const f of inputFields(n.config)) {
        if (!f.name) continue;
        const v = `{{input.${f.name}}}`;
        if (!refs.some((r) => r.value === v)) refs.push({ value: v, label: `Input: ${f.label || f.name}` });
      }
    } else {
      const v = `{{${n.id}.output}}`;
      if (!refs.some((r) => r.value === v)) refs.push({ value: v, label: `Result of ${n.label || n.id}` });
    }
  }
  return refs;
}

export function issuesByNode(issues: Issue[]): Map<string, Issue[]> {
  const m = new Map<string, Issue[]>();
  for (const i of issues) {
    if (!i.node_id) continue;
    const l = m.get(i.node_id) ?? [];
    l.push(i);
    m.set(i.node_id, l);
  }
  return m;
}

export function inputNodeFields(flow: Pick<Flow, "nodes">): InputField[] {
  const out: InputField[] = [];
  for (const n of flow.nodes) if (n.type === "input") for (const f of inputFields(n.config)) if (f.name) out.push(f);
  return out;
}

export const CATEGORY_LABEL: Record<string, string> = {
  finance: "Finance",
  research: "Research",
  support: "Customer support",
  engineering: "Engineering",
  sales: "Sales",
  marketing: "Marketing",
  operations: "Operations",
  ops: "Operations",
  legal: "Legal",
  hr: "People and hiring",
  data: "Data",
};
export function categoryLabel(c: string): string {
  return CATEGORY_LABEL[c] ?? (c ? c[0].toUpperCase() + c.slice(1).replace(/[-_]/g, " ") : "Other");
}
