"use client";
import { useEffect, useState } from "react";
import { ArrowLeft, BadgeCheck, ShieldOff } from "lucide-react";
import { Badge, Button, cn } from "@/components/ui";
import { Bar, CopyButton, Dialog, ErrorState, Skeleton } from "@/components/app/common";
import { api } from "@/lib/api";
import { dateTime, useLoad } from "@/lib/app-hooks";
import type { MemoryRecord } from "@/lib/types";
import { kindMeta } from "./KindBar";

export function contentText(c: unknown): string {
  if (c == null) return "";
  if (typeof c === "string") return c;
  try { return JSON.stringify(c, null, 2); } catch { return String(c); }
}

export function preview(c: unknown, n = 140): string {
  const t = typeof c === "string" ? c : (() => { try { return JSON.stringify(c); } catch { return String(c); } })();
  return t.length > n ? t.slice(0, n - 1) + "…" : t;
}

export function shortId(id: string) {
  return id.length > 14 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id;
}

export function KindDot({ kind }: { kind: string }) {
  return <span className={cn("inline-block h-2 w-2 shrink-0 rounded-full", kindMeta(kind).dot)} aria-hidden />;
}

function RecordChip({ r, onOpen }: { r: MemoryRecord; onOpen: (id: string) => void }) {
  return (
    <button type="button" onClick={() => onOpen(r.id)} title={preview(r.content, 200)}
            className="flex max-w-full items-center gap-1.5 rounded-full border border-line bg-paper px-2.5 py-1 text-xs text-ink-2 hover:border-line-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-amber">
      <KindDot kind={r.kind} />
      <span className="truncate">{preview(r.content, 40) || shortId(r.id)}</span>
    </button>
  );
}

function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 py-1.5">
      <dt className="shrink-0 text-xs text-muted">{k}</dt>
      <dd className="min-w-0 text-right text-xs text-ink">{children}</dd>
    </div>
  );
}

export function RecordDrawer({ recordId, onClose }: { recordId: string | null; onClose: () => void }) {
  const [stack, setStack] = useState<string[]>([]);
  useEffect(() => { setStack(recordId ? [recordId] : []); }, [recordId]);
  const id = stack[stack.length - 1] ?? null;
  const detail = useLoad(() => (id ? api.memoryRecord(id) : Promise.resolve(null)), [id]);
  const open = (next: string) => setStack((s) => (s[s.length - 1] === next ? s : [...s, next]));
  const d = detail.data && detail.data.record.id === id ? detail.data : null;
  const r = d?.record;

  return (
    <Dialog open={!!recordId} onClose={onClose} side="right" wide
      title={r ? <span className="flex items-center gap-2"><KindDot kind={r.kind} />{kindMeta(r.kind).label} memory</span> : "Memory"}
      description={r ? <span className="font-mono text-xs">{r.scope}</span> : undefined}>
      {stack.length > 1 && (
        <Button variant="ghost" size="sm" className="mb-3 -ml-2" onClick={() => setStack((s) => s.slice(0, -1))}>
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden /> Back
        </Button>
      )}
      {detail.error ? <ErrorState error={detail.error} onRetry={detail.reload} /> : !d || !r ? (
        <div className="space-y-3" role="status" aria-label="Loading memory">
          <Skeleton className="h-32" /><Skeleton className="h-48" />
        </div>
      ) : (
        <div className="space-y-6">
          {r.tombstone && <Badge tone="error">Deleted. Kept for the record.</Badge>}
          <section aria-labelledby="rec-content">
            <div className="mb-2 flex items-center justify-between">
              <h3 id="rec-content" className="text-xs font-semibold uppercase tracking-wide text-muted">Content</h3>
              <CopyButton text={contentText(r.content)} />
            </div>
            <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-xl border border-line bg-paper p-3 font-mono text-xs leading-relaxed text-ink">
              {contentText(r.content)}
            </pre>
            {r.entities.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1">
                {r.entities.map((e) => <Badge key={e}>{e}</Badge>)}
              </div>
            )}
          </section>

          <section aria-labelledby="rec-trust" className="rounded-xl border border-line p-3">
            <div className="flex items-center justify-between">
              <h3 id="rec-trust" className="text-xs font-semibold uppercase tracking-wide text-muted">Trust</h3>
              <span className="text-sm font-semibold tabular-nums text-ink">{Math.round(d.trust * 100)}%</span>
            </div>
            <div className="mt-2">
              <Bar value={d.trust} max={1} tone={d.trust >= 0.7 ? "olive" : d.trust >= 0.4 ? "amber" : "rose"} label="Trust" />
            </div>
            <p className="mt-2 text-xs text-muted">
              Goes up when checked work used this memory and passed, or other agents agree with it. Goes down when it led to mistakes.
            </p>
            <div className="mt-3 grid grid-cols-2 gap-3">
              <div><div className="text-[11px] text-muted">Importance</div><Bar value={r.importance} tone="plum" label="Importance" /></div>
              <div><div className="text-[11px] text-muted">Writer&apos;s confidence</div><Bar value={r.confidence} tone="sky" label="Confidence" /></div>
            </div>
          </section>

          <section aria-labelledby="rec-prov">
            <h3 id="rec-prov" className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted">Where it came from</h3>
            <dl className="divide-y divide-line">
              <Row k="Written by"><span className="font-mono">{r.writer}</span></Row>
              <Row k="Epoch">{r.epoch}</Row>
              <Row k="Task">{r.task_id ? <span className="font-mono">{r.task_id}</span> : "None"}</Row>
              <Row k="Fence">{r.fence ?? "None"}</Row>
              <Row k="Signature">
                {r.sig
                  ? <span className="inline-flex items-center gap-1 text-olive-2"><BadgeCheck className="h-3.5 w-3.5" aria-hidden /> Signed</span>
                  : <span className="inline-flex items-center gap-1 text-muted"><ShieldOff className="h-3.5 w-3.5" aria-hidden /> Not signed</span>}
              </Row>
              <Row k="Saved">{dateTime(r.committed_at)}</Row>
              <Row k="Clock"><span className="font-mono">{r.hlc}</span></Row>
              {r.key && <Row k="Key"><span className="font-mono">{r.key}</span> · version {r.version}</Row>}
              {r.merge && <Row k="Merge rule">{r.merge}</Row>}
              <Row k="Shard">{r.shard} · #{r.seq}</Row>
              <Row k="Id"><span className="break-all font-mono">{r.id}</span></Row>
            </dl>
          </section>

          {(d.parents.length > 0 || d.children.length > 0) && (
            <section aria-labelledby="rec-graph" className="grid gap-4 sm:grid-cols-2">
              <h3 id="rec-graph" className="sr-only">Related memories</h3>
              <div>
                <div className="mb-1.5 text-xs font-medium text-ink-2">Built from ({d.parents.length})</div>
                <div className="flex flex-wrap gap-1.5">
                  {d.parents.length ? d.parents.map((p) => <RecordChip key={p.id} r={p} onOpen={open} />)
                    : <span className="text-xs text-muted">Nothing. This is an original.</span>}
                </div>
              </div>
              <div>
                <div className="mb-1.5 text-xs font-medium text-ink-2">Used by ({d.children.length})</div>
                <div className="flex flex-wrap gap-1.5">
                  {d.children.length ? d.children.map((c) => <RecordChip key={c.id} r={c} onOpen={open} />)
                    : <span className="text-xs text-muted">Nothing built on it yet.</span>}
                </div>
              </div>
            </section>
          )}

          {r.key && d.history.length > 0 && (
            <section aria-labelledby="rec-hist">
              <h3 id="rec-hist" className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Versions</h3>
              <ol className="space-y-1.5">
                {[...d.history].sort((a, b) => b.version - a.version).map((h) => (
                  <li key={h.id}>
                    <button type="button" onClick={() => open(h.id)} disabled={h.id === r.id}
                            className={cn("flex w-full items-center gap-3 rounded-xl border px-3 py-2 text-left text-xs",
                              "focus-visible:outline-2 focus-visible:outline-amber",
                              h.id === r.id ? "border-ink bg-paper" : "border-line hover:border-line-2")}>
                      <span className="shrink-0 font-mono text-muted">v{h.version}</span>
                      <span className="min-w-0 flex-1 truncate text-ink-2">{preview(h.content, 90)}</span>
                      <span className="shrink-0 text-muted">{h.id === r.id ? "Showing" : h.writer}</span>
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </div>
      )}
    </Dialog>
  );
}
