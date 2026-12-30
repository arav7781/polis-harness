"use client";
import * as React from "react";
import { Handle, Position, type NodeProps, type NodeTypes } from "@xyflow/react";
import { CircleExclamationPoint, Users } from "lucide-react";
import type { Issue, ModelChoice, NodeState, NodeType } from "@/lib/types";
import {
  describeModel, NODE_META, NODE_TYPES, num, routerDefault, routerRoutes, str, summarize,
} from "@/lib/flow-meta";
import { nodeStatus } from "@/lib/flow-run";
import { NODE_W, type BNode } from "@/lib/flow-graph";
import { ProviderLogo } from "@/components/ProviderLogo";
import { NodeStatusIcon } from "@/components/run/RunView";
import { cn } from "@/components/ui";
import { NodeTypeTile } from "./icons";

export interface BuilderView {
  issues: Map<string, Issue[]>;
  runNodes: Record<string, NodeState> | null;
  models: ModelChoice[];
  defaultModel: string;
}

export const BuilderContext = React.createContext<BuilderView>({
  issues: new Map(),
  runNodes: null,
  models: [],
  defaultModel: "",
});

const STATUS_RING: Record<string, string> = {
  running: "flow-node-running ring-2 ring-amber",
  waiting: "ring-2 ring-amber-2 ring-offset-2 ring-offset-paper",
  succeeded: "ring-2 ring-olive",
  failed: "ring-2 ring-rose",
  skipped: "opacity-60",
  cancelled: "opacity-60",
};

function FlowNodeCardImpl({ id, type, data, selected }: NodeProps<BNode>) {
  const t = type as NodeType;
  const meta = NODE_META[t];
  const { issues, runNodes, models, defaultModel } = React.useContext(BuilderContext);
  const nodeIssues = issues.get(id);
  const errors = nodeIssues?.filter((i) => i.severity === "error").length ?? 0;
  const warnings = (nodeIssues?.length ?? 0) - errors;
  const rs = runNodes?.[id];
  const cfg = data.config;

  return (
    <div
      style={{ width: NODE_W }}
      title={nodeIssues?.map((i) => i.message).join("\n")}
      className={cn(
        "relative rounded-2xl border bg-card text-left shadow-card transition-shadow",
        selected ? "border-ink shadow-pop" : "border-line hover:border-line-2",
        errors > 0 && "border-rose outline-2 outline-offset-2 outline-rose/60",
        errors === 0 && warnings > 0 && "border-amber",
        rs && STATUS_RING[rs.status],
      )}
    >
      {meta.hasInput && <Handle type="target" position={Position.Left} className="flow-handle" aria-label="Connect into this step" />}

      {(errors > 0 || warnings > 0) && (
        <span className={cn("absolute -top-2.5 -right-2.5 z-10 inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] font-semibold shadow-card",
          errors ? "bg-rose text-white" : "bg-amber text-ink")}
              aria-label={`${errors + warnings} problem${errors + warnings === 1 ? "" : "s"}`}>
          <CircleExclamationPoint className="size-3" aria-hidden />{errors + warnings}
        </span>
      )}

      <div className="flex items-center gap-2.5 px-3 pt-3">
        <NodeTypeTile type={t} size={30} />
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-semibold leading-tight text-ink">{data.label || meta.title}</div>
          <div className="eyebrow mt-0.5 text-[10px] text-muted">{meta.title}</div>
        </div>
        {rs && <NodeStatusIcon status={rs.status} />}
      </div>

      <div className="flex flex-col gap-1.5 px-3 pt-2 pb-3">
        {(t === "agent" || t === "swarm") && <ModelLine models={models} ref_={str(cfg.model) || defaultModel} />}
        <p className="line-clamp-2 text-xs leading-snug text-ink-2">{summarize(t, cfg)}</p>
        {t === "swarm" && (
          <div className="flex items-center gap-1.5 text-xs text-ink-2">
            <Users className="size-3.5 text-amber-2" aria-hidden />
            {rs && rs.agents > 0
              ? <span><b className="tabular-nums">{rs.agents.toLocaleString()}</b> agents</span>
              : <span>Up to <b className="tabular-nums">{num(cfg.max_agents, 1000).toLocaleString()}</b> agents, {num(cfg.concurrency, 16)} at a time</span>}
          </div>
        )}
        {t === "agent" && rs && rs.agents > 1 && (
          <div className="text-xs text-ink-2"><b className="tabular-nums">{rs.agents}</b> agents</div>
        )}
      </div>

      {t === "router" && <RouterHandles config={cfg} />}

      {rs && (
        <div className="flex items-center justify-between border-t border-line px-3 py-1.5 text-[11px] text-muted">
          <span>{nodeStatus(rs.status).label}</span>
          {rs.tokens > 0 && <span className="tabular-nums">{rs.tokens.toLocaleString()} tokens</span>}
        </div>
      )}

      {meta.hasOutput && t !== "router" && <Handle type="source" position={Position.Right} className="flow-handle" aria-label="Drag to connect to the next step" />}
    </div>
  );
}

function ModelLine({ models, ref_ }: { models: ModelChoice[]; ref_: string }) {
  if (!ref_) return <div className="text-xs font-medium text-rose">No model picked</div>;
  const m = describeModel(models, ref_);
  return (
    <div className="flex min-w-0 items-center gap-1.5 rounded-lg bg-paper-2 px-2 py-1 text-xs">
      {m.provider ? <ProviderLogo provider={m.provider} size={14} tile={false} className="flex shrink-0" /> : null}
      <span className="truncate font-medium text-ink">{m.name}</span>
    </div>
  );
}

function RouterHandles({ config }: { config: Record<string, unknown> }) {
  const routes = routerRoutes(config).filter((r) => r.handle);
  const def = routerDefault(config);
  const rows = [...routes.map((r) => ({ handle: r.handle, hint: r.when, isDefault: false })),
    ...(routes.some((r) => r.handle === def) ? [] : [{ handle: def, hint: "Anything else", isDefault: true }])];
  return (
    <div className="flex flex-col border-t border-line py-1">
      {rows.map((r) => (
        <div key={r.handle} className="relative flex items-center justify-end gap-2 py-1 pr-4 pl-3 text-xs">
          <span className="min-w-0 truncate text-muted">{r.hint ? r.hint : r.isDefault ? "" : "No condition yet"}</span>
          <span className={cn("shrink-0 rounded-md px-1.5 py-0.5 font-medium", r.isDefault ? "bg-paper-2 text-ink-2" : "bg-olive/15 text-olive-2")}>{r.handle}</span>
          <Handle type="source" id={r.handle} position={Position.Right} className="flow-handle flow-handle-route"
                  aria-label={`Path ${r.handle}`} />
        </div>
      ))}
    </div>
  );
}

export const FlowNodeCard = React.memo(FlowNodeCardImpl);

export const nodeTypes: NodeTypes = Object.fromEntries(NODE_TYPES.map((t) => [t, FlowNodeCard])) as NodeTypes;
