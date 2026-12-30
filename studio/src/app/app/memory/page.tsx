"use client";
import { useState } from "react";
import { RotateCw, X } from "lucide-react";
import { Button, Card, cn } from "@/components/ui";
import { AppPage } from "@/components/app/AppShell";
import { ErrorState, LinkButton, PageHeader, Skeleton, SkeletonRows } from "@/components/app/common";
import { KindBar } from "@/components/app/memory/KindBar";
import { RecallPlayground } from "@/components/app/memory/RecallPlayground";
import { KindDot, RecordDrawer, preview } from "@/components/app/memory/RecordDrawer";
import { ScopeTree } from "@/components/app/memory/ScopeTree";
import { api } from "@/lib/api";
import { bytes, num, timeAgo, useLoad } from "@/lib/app-hooks";

function ScopeRecords({ scope, onOpen, onClose }: { scope: string; onOpen: (id: string) => void; onClose: () => void }) {
  const recs = useLoad(() => api.memoryScan(scope, undefined, 50), [scope]);
  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-ink">Newest in <span className="font-mono">{scope}</span></h3>
          <p className="text-xs text-muted">Up to 50 memories, newest first.</p>
        </div>
        <Button variant="ghost" size="sm" onClick={onClose} aria-label="Close scope"><X className="h-4 w-4" aria-hidden /></Button>
      </div>
      {recs.error ? <ErrorState error={recs.error} onRetry={recs.reload} /> : !recs.data ? <SkeletonRows rows={3} /> : (
        recs.data.length === 0 ? <p className="text-sm text-muted">This scope is empty.</p> : (
          <ul className="max-h-96 divide-y divide-line overflow-y-auto">
            {recs.data.map((r) => (
              <li key={r.id}>
                <button type="button" onClick={() => onOpen(r.id)}
                        className="flex w-full items-start gap-2 px-1 py-2 text-left hover:bg-paper-2/60 focus-visible:outline-2 focus-visible:outline-amber">
                  <span className="mt-1.5"><KindDot kind={r.kind} /></span>
                  <span className="min-w-0 flex-1">
                    <span className={cn("block truncate text-sm text-ink", r.tombstone && "line-through text-muted")}>{preview(r.content, 120)}</span>
                    <span className="block truncate text-[11px] text-muted">
                      {r.key ? `${r.key} v${r.version} · ` : ""}{r.writer} · {timeAgo(r.committed_at)}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )
      )}
    </Card>
  );
}

export default function MemoryPage() {
  const stats = useLoad(() => api.memoryStats());
  const scopes = useLoad(() => api.memoryScopes());
  const [selected, setSelected] = useState<string[]>([]);
  const [browsing, setBrowsing] = useState<string | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);

  const s = stats.data;
  const toggle = (sc: string) => setSelected((p) => (p.includes(sc) ? p.filter((x) => x !== sc) : [...p, sc]));

  return (
    <AppPage className="max-w-7xl">
      <PageHeader eyebrow="Memory" title="Shared memory"
        body="Everything your agents learn goes into one memory they share, sorted into scopes from the whole organisation down to a single agent. Try asking it a question."
        actions={<Button variant="secondary" onClick={() => { stats.reload(); scopes.reload(); }}>
          <RotateCw className={cn("h-4 w-4", (stats.loading || scopes.loading) && "animate-spin")} aria-hidden /> Refresh
        </Button>} />

      {stats.error ? <ErrorState error={stats.error} onRetry={stats.reload} /> : (
        <Card className="p-5">
          {!s ? <Skeleton className="h-20" /> : (
            <div className="grid gap-6 md:grid-cols-[auto_1fr] md:items-center">
              <dl className="grid grid-cols-3 gap-x-6 gap-y-3 sm:grid-cols-5">
                {[
                  ["Memories", num(s.records)], ["Scopes", num(s.scopes)], ["Writers", num(s.writers)],
                  ["Shards", num(s.shards)], ["Size", bytes(s.bytes)],
                ].map(([k, v]) => (
                  <div key={k}><dt className="text-xs text-muted">{k}</dt><dd className="text-xl font-semibold tabular-nums text-ink">{v}</dd></div>
                ))}
              </dl>
              <KindBar byKind={s.by_kind} />
            </div>
          )}
        </Card>
      )}

      {s && s.records === 0 ? (
        <div className="mt-6 flex flex-col items-center rounded-xl2 border border-dashed border-line-2 bg-paper-2/50 p-10 text-center">
          <div className="text-sm font-medium text-ink">No memories yet</div>
          <p className="mt-1 max-w-md text-sm text-muted">
            Agents write memories as they work. Run a flow and come back to see what they learned and shared.
          </p>
          <LinkButton href="/app/flows" className="mt-4">Open flows</LinkButton>
        </div>
      ) : (
        <div className="mt-6 grid gap-6 lg:grid-cols-[300px_1fr]">
          <aside aria-label="Scopes" className="space-y-4">
            <Card className="p-4">
              <h2 className="mb-3 text-sm font-semibold text-ink">Scopes</h2>
              {scopes.error ? <ErrorState error={scopes.error} onRetry={scopes.reload} /> : !scopes.data ? <SkeletonRows rows={5} /> : (
                <ScopeTree scopes={scopes.data} selected={selected} onToggle={toggle}
                           browsing={browsing} onBrowse={(sc) => setBrowsing((b) => (b === sc ? null : sc))} />
              )}
            </Card>
          </aside>
          <div className="min-w-0 space-y-6">
            {browsing && <ScopeRecords scope={browsing} onOpen={setOpenId} onClose={() => setBrowsing(null)} />}
            <Card className="p-5">
              <h2 className="mb-1 text-sm font-semibold text-ink">Recall playground</h2>
              <p className="mb-4 text-xs text-muted">
                Agents don&apos;t get the top few matches. They get the best set that fits the room in their prompt, with
                summaries first and each memory cited.
              </p>
              <RecallPlayground scopes={selected} onRemoveScope={toggle} onClearScopes={() => setSelected([])} onOpen={setOpenId} />
            </Card>
          </div>
        </div>
      )}

      <RecordDrawer recordId={openId} onClose={() => setOpenId(null)} />
    </AppPage>
  );
}
