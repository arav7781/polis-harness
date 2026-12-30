"use client";
import { cn } from "@/components/ui";
import { num } from "@/lib/app-hooks";

export const KIND_META: Record<string, { label: string; dot: string; body: string }> = {
  working: { label: "Working", dot: "bg-sky", body: "Scratch notes for the task at hand" },
  episodic: { label: "Episodic", dot: "bg-amber", body: "What happened, step by step" },
  semantic: { label: "Facts", dot: "bg-plum", body: "Things learned that stay true" },
  procedural: { label: "How-to", dot: "bg-olive", body: "Ways of doing things that worked" },
  social: { label: "Social", dot: "bg-rose", body: "Who knows what, who to ask" },
  digest: { label: "Digest", dot: "bg-line-2", body: "Short summaries of a whole scope" },
};

export function kindMeta(k: string) {
  return KIND_META[k] ?? { label: k, dot: "bg-muted", body: "" };
}

/** Stacked bar of memory records by kind, with a legend. */
export function KindBar({ byKind, className }: { byKind: Record<string, number>; className?: string }) {
  const entries = Object.entries(byKind).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((s, [, v]) => s + v, 0);
  if (total === 0) return <div className={cn("text-xs text-muted", className)}>No memories yet.</div>;
  return (
    <div className={className}>
      <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-paper-2" role="img"
           aria-label={entries.map(([k, v]) => `${kindMeta(k).label}: ${v}`).join(", ")}>
        {entries.map(([k, v]) => (
          <div key={k} className={cn("h-full", kindMeta(k).dot)} style={{ width: `${(v / total) * 100}%` }} />
        ))}
      </div>
      <ul className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1.5">
        {entries.map(([k, v]) => (
          <li key={k} className="flex items-center gap-1.5 text-xs text-ink-2" title={kindMeta(k).body}>
            <span className={cn("h-2 w-2 rounded-full", kindMeta(k).dot)} aria-hidden />
            {kindMeta(k).label} <span className="tabular-nums text-muted">{num(v)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
