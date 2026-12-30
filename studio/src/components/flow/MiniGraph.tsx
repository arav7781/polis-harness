import type { FlowEdge, FlowNode, NodeType } from "@/lib/types";
import { NODE_META } from "@/lib/flow-meta";
import { cn } from "@/components/ui";

const W = 200;
const H = 64;

/** A small static drawing of a flow graph, from its node positions. */
export function MiniGraph({ nodes, edges, className, label }: {
  nodes: Pick<FlowNode, "id" | "type" | "position" | "label">[];
  edges: Pick<FlowEdge, "source" | "target">[];
  className?: string;
  label?: string;
}) {
  if (!nodes.length) {
    return (
      <div className={cn("flex items-center justify-center bg-grid text-xs text-muted", className)} role="img" aria-label="Empty flow">
        Empty flow
      </div>
    );
  }
  const xs = nodes.map((n) => n.position?.x ?? 0);
  const ys = nodes.map((n) => n.position?.y ?? 0);
  const pad = 40;
  const minX = Math.min(...xs) - pad;
  const minY = Math.min(...ys) - pad;
  const w = Math.max(...xs) + W + pad - minX;
  const h = Math.max(...ys) + H + pad - minY;
  const pos = new Map(nodes.map((n) => [n.id, n.position ?? { x: 0, y: 0 }]));

  return (
    <svg viewBox={`${minX} ${minY} ${Math.max(w, 400)} ${Math.max(h, 160)}`} preserveAspectRatio="xMidYMid meet"
         className={cn("bg-grid", className)} role="img" aria-label={label ?? `Flow with ${nodes.length} steps`}>
      {edges.map((e, i) => {
        const a = pos.get(e.source);
        const b = pos.get(e.target);
        if (!a || !b) return null;
        const x1 = a.x + W, y1 = a.y + H / 2, x2 = b.x, y2 = b.y + H / 2;
        const dx = Math.max(40, Math.abs(x2 - x1) / 2);
        return (
          <path key={i} d={`M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`}
                className="fill-none stroke-line-2" strokeWidth={4} />
        );
      })}
      {nodes.map((n) => {
        const p = n.position ?? { x: 0, y: 0 };
        const meta = NODE_META[n.type as NodeType] ?? NODE_META.agent;
        return (
          <g key={n.id}>
            <rect x={p.x} y={p.y} width={W} height={H} rx={16} className="fill-card stroke-line" strokeWidth={3} />
            <rect x={p.x + 14} y={p.y + 16} width={32} height={32} rx={9} className={meta.fill} />
            <rect x={p.x + 58} y={p.y + 20} width={110} height={10} rx={5} className="fill-ink/70" />
            <rect x={p.x + 58} y={p.y + 37} width={76} height={8} rx={4} className="fill-line-2" />
          </g>
        );
      })}
    </svg>
  );
}
