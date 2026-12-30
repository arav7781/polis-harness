"use client";
// STUB: the flow-builder engineer replaces this with the live run view
// (node statuses, event timeline, outputs, approvals). Keep the props.
export function RunView({ runId, compact = false }: { runId: string; compact?: boolean }) {
  return <div className="text-sm text-muted">Run {runId}{compact ? "" : " details"}</div>;
}
