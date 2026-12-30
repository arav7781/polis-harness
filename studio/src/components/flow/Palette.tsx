"use client";
import type { NodeType } from "@/lib/types";
import { NODE_META, NODE_TYPES } from "@/lib/flow-meta";
import { cn } from "@/components/ui";
import { NodeTypeTile } from "./icons";

export const DRAG_MIME = "application/x-polis-node";

/** The list of step types. Drag one onto the canvas, or click (or press Enter) to add it. */
export function Palette({ onAdd, layout = "column" }: { onAdd: (type: NodeType) => void; layout?: "column" | "row" }) {
  const row = layout === "row";
  return (
    <nav aria-label="Steps you can add" className={cn(row ? "flex gap-1.5 overflow-x-auto px-3 py-2" : "flex flex-col gap-1 p-3")}>
      {!row && (
        <div className="px-1 pb-2">
          <div className="eyebrow text-[10px] text-muted">Add a step</div>
          <p className="mt-1 text-xs text-muted">Drag onto the canvas or click to add.</p>
        </div>
      )}
      {NODE_TYPES.map((t) => {
        const m = NODE_META[t];
        return (
          <button
            key={t}
            type="button"
            draggable
            onDragStart={(e) => {
              e.dataTransfer.setData(DRAG_MIME, t);
              e.dataTransfer.effectAllowed = "move";
            }}
            onClick={() => onAdd(t)}
            aria-label={`Add ${m.title} step: ${m.blurb}`}
            className={cn(
              "group flex shrink-0 cursor-grab items-center gap-2.5 rounded-xl border text-left transition-colors active:cursor-grabbing",
              "hover:bg-card focus-visible:border-ink focus-visible:bg-card focus-visible:outline-none",
              row ? "border-line bg-card px-2 py-1.5 hover:border-line-2" : "border-transparent px-2 py-2 hover:border-line",
            )}
          >
            <NodeTypeTile type={t} size={row ? 24 : 30} />
            <span className="min-w-0">
              <span className="block text-sm font-medium text-ink">{m.title}</span>
              {!row && <span className="block text-xs leading-snug text-muted">{m.blurb}</span>}
            </span>
          </button>
        );
      })}
    </nav>
  );
}
