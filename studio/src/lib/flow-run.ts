// Plain-language formatting for runs and run events.
import type { NodeStatus, NodeType, RunEvent, RunStatus } from "./types";
import { NODE_META, short, str } from "./flow-meta";

export type Tone = "neutral" | "ok" | "warn" | "error" | "amber" | "plum";

export const RUN_STATUS: Record<RunStatus, { label: string; tone: Tone }> = {
  queued: { label: "Queued", tone: "neutral" },
  running: { label: "Running", tone: "amber" },
  waiting: { label: "Waiting for you", tone: "warn" },
  succeeded: { label: "Finished", tone: "ok" },
  failed: { label: "Failed", tone: "error" },
  cancelled: { label: "Cancelled", tone: "neutral" },
};

export const NODE_STATUS: Record<NodeStatus, { label: string; tone: Tone }> = {
  pending: { label: "Not started", tone: "neutral" },
  running: { label: "Running", tone: "amber" },
  waiting: { label: "Waiting", tone: "warn" },
  succeeded: { label: "Done", tone: "ok" },
  failed: { label: "Failed", tone: "error" },
  skipped: { label: "Skipped", tone: "neutral" },
  cancelled: { label: "Cancelled", tone: "neutral" },
};

export function runStatus(s: string) {
  return RUN_STATUS[s as RunStatus] ?? { label: s, tone: "neutral" as Tone };
}
export function nodeStatus(s: string) {
  return NODE_STATUS[s as NodeStatus] ?? { label: s, tone: "neutral" as Tone };
}

export function isLive(status: string): boolean {
  return status === "queued" || status === "running" || status === "waiting";
}

/** Timestamps from the backend are seconds; accept milliseconds too. */
export function toMs(t: number | null | undefined): number | null {
  if (t == null || !Number.isFinite(t) || t <= 0) return null;
  return t > 1e12 ? t : t * 1000;
}

export function duration(ms: number): string {
  if (ms < 0) ms = 0;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  const m = Math.floor(s / 60);
  const rs = Math.round(s % 60);
  if (m < 60) return `${m} min ${rs} s`;
  const h = Math.floor(m / 60);
  return `${h} h ${m % 60} min`;
}

export function spanMs(start: number | null | undefined, end: number | null | undefined, now = Date.now()): number | null {
  const a = toMs(start);
  if (a == null) return null;
  return (toMs(end) ?? now) - a;
}

export function money(usd: number): string {
  if (!usd) return "$0.00";
  if (usd < 0.01) return `$${usd.toFixed(4)}`;
  return `$${usd.toFixed(2)}`;
}

export function compact(n: number): string {
  if (n < 1000) return String(n);
  if (n < 1_000_000) return `${(n / 1000).toFixed(n < 10_000 ? 1 : 0)}k`;
  return `${(n / 1_000_000).toFixed(1)}M`;
}

export function timeOfDay(ts: number): string {
  const ms = toMs(ts);
  if (ms == null) return "";
  return new Date(ms).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function ago(ts: number | null | undefined, now = Date.now()): string {
  const ms = toMs(ts);
  if (ms == null) return "never";
  const s = Math.round((now - ms) / 1000);
  if (s < 45) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  const d = Math.round(s / 86400);
  if (d < 30) return `${d} day${d === 1 ? "" : "s"} ago`;
  return new Date(ms).toLocaleDateString();
}

// -- events ----------------------------------------------------------------------

export type EventGroup = "steps" | "agents" | "tools" | "memory" | "approvals" | "logs";
export const EVENT_GROUPS: { id: EventGroup | "all"; label: string }[] = [
  { id: "all", label: "Everything" },
  { id: "steps", label: "Steps" },
  { id: "agents", label: "Agents" },
  { id: "tools", label: "Tools" },
  { id: "memory", label: "Memory" },
  { id: "approvals", label: "Approvals" },
  { id: "logs", label: "Logs" },
];

export function eventGroup(type: string): EventGroup {
  if (type.startsWith("agent.")) return "agents";
  if (type.startsWith("tool.")) return "tools";
  if (type.startsWith("memory.")) return "memory";
  if (type.startsWith("approval.")) return "approvals";
  if (type === "log") return "logs";
  return "steps";
}

export interface NodeRef { label: string; type?: NodeType | string }

function pick(d: Record<string, unknown>, ...keys: string[]): unknown {
  for (const k of keys) if (d[k] !== undefined && d[k] !== null && d[k] !== "") return d[k];
  return undefined;
}

function textOf(v: unknown, n = 120): string {
  if (v == null) return "";
  if (typeof v === "string") return short(v, n);
  try {
    return short(JSON.stringify(v), n);
  } catch {
    return "";
  }
}

/** "Swarm 'Check suppliers'" style name for a node. */
export function nodeName(nodeId: string | null | undefined, nodes: Record<string, NodeRef>): string {
  if (!nodeId) return "The flow";
  const n = nodes[nodeId];
  const title = n?.type ? NODE_META[n.type as NodeType]?.title : undefined;
  const label = n?.label || nodeId;
  return title ? `${title} '${label}'` : `'${label}'`;
}

/** A human-readable line for one event. `count` is set when several of the
 *  same event were folded together. */
export function describeEvent(e: RunEvent, nodes: Record<string, NodeRef>, count = 1): string {
  const d = e.data ?? {};
  const who = nodeName(e.node_id, nodes);
  switch (e.type) {
    case "run.started":
      return "Run started";
    case "run.finished": {
      const s = str(pick(d, "status"));
      return s ? `Run ended: ${runStatus(s).label.toLowerCase()}` : "Run ended";
    }
    case "node.started": {
      const agents = Number(pick(d, "agents", "count", "items", "total"));
      if (Number.isFinite(agents) && agents > 0) return `${who} started ${agents.toLocaleString()} agent${agents === 1 ? "" : "s"}`;
      return `${who} started`;
    }
    case "node.output": {
      const route = str(pick(d, "route"));
      return route ? `${who} sent the work down the path ${route}` : `${who} produced a result`;
    }
    case "node.finished": {
      const s = str(pick(d, "status"));
      if (s && s !== "succeeded") return `${who} ended: ${nodeStatus(s).label.toLowerCase()}`;
      const secs = Number(pick(d, "seconds"));
      return Number.isFinite(secs) ? `${who} finished in ${duration(secs * 1000)}` : `${who} finished`;
    }
    case "node.failed": {
      const err = textOf(pick(d, "error", "message", "reason"));
      return err ? `${who} failed: ${err}` : `${who} failed`;
    }
    case "node.skipped": {
      const why = textOf(pick(d, "reason", "message"));
      return why ? `${who} was skipped: ${why}` : `${who} was skipped`;
    }
    case "agent.spawned":
      return count > 1 ? `${who} started ${count.toLocaleString()} agents` : `${who} started an agent`;
    case "agent.message": {
      if (count > 1) return `Agents in ${who} sent ${count.toLocaleString()} messages`;
      const t = textOf(pick(d, "text", "content", "message", "output"));
      return t ? `Agent in ${who} said: ${t}` : `Agent in ${who} sent a message`;
    }
    case "tool.call": {
      const tool = str(pick(d, "tool", "name"));
      if (count > 1) return `${who} made ${count.toLocaleString()} tool calls${tool ? ` to ${tool}` : ""}`;
      return tool ? `${who} used the tool ${tool}` : `${who} used a tool`;
    }
    case "memory.write": {
      const scope = str(pick(d, "scope"));
      if (count > 1) return `${who} saved ${count.toLocaleString()} memories${scope ? ` to ${scope}` : ""}`;
      return scope ? `${who} saved a memory to ${scope}` : `${who} saved a memory`;
    }
    case "memory.recall": {
      const hits = Number(pick(d, "hits", "count", "records"));
      const scope = str(pick(d, "scope"));
      const from = scope ? ` from ${scope}` : "";
      if (count > 1) return `${who} recalled memory ${count.toLocaleString()} times${from}`;
      if (Number.isFinite(hits)) return `${who} recalled ${hits} memor${hits === 1 ? "y" : "ies"}${from}`;
      return `${who} recalled memory${from}`;
    }
    case "approval.requested":
      return `${who} is waiting for approval`;
    case "approval.resolved": {
      const dec = str(pick(d, "decision", "status"));
      const by = str(pick(d, "decided_by", "by"));
      const verb = dec.startsWith("reject") ? "rejected" : dec ? "approved" : "decided";
      return `Approval for ${who} was ${verb}${by ? ` by ${by}` : ""}`;
    }
    case "log": {
      const t = textOf(pick(d, "message", "text", "msg"), 160);
      return t || "Log message";
    }
    default:
      return `${who}: ${e.type}`;
  }
}

/** Event types that can arrive in the thousands from a swarm. Consecutive
 *  ones for the same node fold into a single line. */
const FOLDABLE = new Set(["agent.spawned", "agent.message", "tool.call", "memory.write", "memory.recall"]);

export interface FoldedEvent { event: RunEvent; count: number; key: string }

export function foldEvents(events: RunEvent[]): FoldedEvent[] {
  const out: FoldedEvent[] = [];
  for (const e of events) {
    const last = out[out.length - 1];
    if (last && FOLDABLE.has(e.type) && last.event.type === e.type && last.event.node_id === e.node_id) {
      last.count += 1;
      continue;
    }
    out.push({ event: e, count: 1, key: `${e.seq}` });
  }
  return out;
}

export function eventTone(type: string): Tone {
  if (type === "node.failed") return "error";
  if (type === "node.finished" || type === "run.finished") return "ok";
  if (type.startsWith("approval.")) return "warn";
  if (type === "node.started" || type === "run.started") return "amber";
  return "neutral";
}

export function formatValue(v: unknown): { text: string; json: boolean } {
  if (v == null) return { text: "", json: false };
  if (typeof v === "string") {
    const t = v.trim();
    if ((t.startsWith("{") && t.endsWith("}")) || (t.startsWith("[") && t.endsWith("]"))) {
      try {
        return { text: JSON.stringify(JSON.parse(t), null, 2), json: true };
      } catch {
        /* plain text */
      }
    }
    return { text: v, json: false };
  }
  try {
    return { text: JSON.stringify(v, null, 2), json: true };
  } catch {
    return { text: String(v), json: false };
  }
}
