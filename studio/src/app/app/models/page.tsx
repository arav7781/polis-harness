"use client";
import { useMemo, useState } from "react";
import { Loader2, Pencil, Plus, PlugZap, Search, Trash2 } from "lucide-react";
import { Badge, Button, Card, Input, cn } from "@/components/ui";
import { AppPage } from "@/components/app/AppShell";
import { ConfirmDialog, ErrorState, PageHeader, Skeleton, SkeletonRows } from "@/components/app/common";
import { ConnectDialog } from "@/components/app/models/ConnectDialog";
import { ProviderLogo } from "@/components/ProviderLogo";
import { api } from "@/lib/api";
import { explainError, timeAgo, useLoad } from "@/lib/app-hooks";
import { PROVIDERS } from "@/lib/providers";
import type { Connection, Provider } from "@/lib/types";

type Filter = "all" | "cloud" | "local" | "yours";
const FILTERS: { id: Filter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "cloud", label: "Cloud APIs" },
  { id: "local", label: "Local" },
  { id: "yours", label: "Your cloud" },
];

function categoryOf(p: Provider): Exclude<Filter, "all"> {
  if (p.local) return "local";
  if (p.style === "azure" || p.style === "bedrock" || p.id === "azure" || p.id === "bedrock") return "yours";
  return "cloud";
}

const STATUS: Record<Connection["status"], { tone: "ok" | "error" | "neutral"; label: string }> = {
  ok: { tone: "ok", label: "Working" },
  error: { tone: "error", label: "Not working" },
  untested: { tone: "neutral", label: "Not tested" },
};

function ConnectionRow({ c, provider, onEdit, onRemove, onTested }: {
  c: Connection; provider?: Provider; onEdit: () => void; onRemove: () => void; onTested: () => void;
}) {
  const [testing, setTesting] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const s = STATUS[c.status] ?? STATUS.untested;
  return (
    <li className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center">
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <ProviderLogo provider={c.provider} size={24} />
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="truncate text-sm font-medium text-ink">{c.name}</span>
            <Badge tone={s.tone}>{s.label}</Badge>
          </div>
          <div className="mt-0.5 flex flex-wrap gap-x-3 text-xs text-muted">
            <span>{provider?.name ?? c.provider}</span>
            {c.key_hint && <span className="font-mono">Key {c.key_hint}</span>}
            <span>{c.models.length} model{c.models.length === 1 ? "" : "s"}</span>
            <span>Checked {timeAgo(c.last_checked)}</span>
          </div>
          {c.status === "error" && c.error && <p className="mt-1 text-xs text-rose">{c.error}</p>}
          {err && <p role="alert" className="mt-1 text-xs text-rose">{err}</p>}
        </div>
      </div>
      <div className="flex shrink-0 gap-2">
        <Button variant="secondary" size="sm" disabled={testing} onClick={async () => {
          setTesting(true); setErr(null);
          try { await api.testConnection(c.id); } catch (e) { setErr(explainError(e)); }
          finally { setTesting(false); onTested(); }
        }}>
          {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden /> : <PlugZap className="h-3.5 w-3.5" aria-hidden />}
          Test<span className="sr-only"> {c.name}</span>
        </Button>
        <Button variant="secondary" size="sm" onClick={onEdit} disabled={!provider}>
          <Pencil className="h-3.5 w-3.5" aria-hidden /> Edit<span className="sr-only"> {c.name}</span>
        </Button>
        <Button variant="ghost" size="sm" onClick={onRemove} className="text-rose hover:text-rose">
          <Trash2 className="h-3.5 w-3.5" aria-hidden /> Remove<span className="sr-only"> {c.name}</span>
        </Button>
      </div>
    </li>
  );
}

export default function ModelsPage() {
  const providersQ = useLoad(() => api.providers());
  const conns = useLoad(() => api.connections());
  const providers: Provider[] = providersQ.data?.length ? providersQ.data : PROVIDERS;
  const [filter, setFilter] = useState<Filter>("all");
  const [q, setQ] = useState("");
  const [dialog, setDialog] = useState<{ provider: Provider; existing: Connection | null } | null>(null);
  const [removing, setRemoving] = useState<Connection | null>(null);
  const [removeBusy, setRemoveBusy] = useState(false);
  const [removeErr, setRemoveErr] = useState<string | null>(null);

  const find = (id: string) => providers.find((p) => p.id === id) ?? PROVIDERS.find((p) => p.id === id);

  const shown = useMemo(() => providers.filter((p) => {
    if (filter !== "all" && categoryOf(p) !== filter) return false;
    const t = q.trim().toLowerCase();
    if (!t) return true;
    return `${p.name} ${p.tagline} ${p.id} ${p.models.map((m) => m.name).join(" ")}`.toLowerCase().includes(t);
  }), [providers, filter, q]);

  const connectedCount = (id: string) => (conns.data ?? []).filter((c) => c.provider === id).length;

  return (
    <AppPage>
      <PageHeader eyebrow="Models" title="Models"
        body="Connect the AI models your agents will use. Bring your own keys, your cloud's models, or models running on your own machines." />

      <section aria-labelledby="conn-h" className="mb-10">
        <h2 id="conn-h" className="mb-3 text-sm font-semibold text-ink">Your connections</h2>
        {conns.error ? <ErrorState error={conns.error} onRetry={conns.reload} /> : !conns.data ? <SkeletonRows rows={2} /> : (
          conns.data.length === 0 ? (
            <div className="rounded-xl2 border border-dashed border-line-2 bg-paper-2/50 p-6 text-center">
              <div className="text-sm font-medium text-ink">No models connected yet</div>
              <p className="mt-1 text-sm text-muted">Pick a provider below. If you&apos;re not sure, OpenAI, Anthropic or Google Gemini are easy places to start.</p>
              {providers.some((p) => p.id === "demo") && (
                <p className="mt-2 text-sm text-ink-2">The free demo model is ready, so you can run any template now and add a real model later.</p>
              )}
            </div>
          ) : (
            <Card><ul className="divide-y divide-line">
              {conns.data.map((c) => (
                <ConnectionRow key={c.id} c={c} provider={find(c.provider)}
                  onTested={conns.reload}
                  onEdit={() => { const p = find(c.provider); if (p) setDialog({ provider: p, existing: c }); }}
                  onRemove={() => { setRemoveErr(null); setRemoving(c); }} />
              ))}
            </ul></Card>
          )
        )}
      </section>

      <section aria-labelledby="gal-h">
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h2 id="gal-h" className="text-sm font-semibold text-ink">Add a provider</h2>
            <p className="text-xs text-muted">{providers.length} providers. Each connection can serve many models.</p>
          </div>
          <div className="relative sm:w-72">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" aria-hidden />
            <Input aria-label="Search providers" placeholder="Search providers or models" value={q}
                   onChange={(e) => setQ(e.target.value)} className="pl-9" />
          </div>
        </div>
        <div role="group" aria-label="Filter providers" className="mb-4 flex flex-wrap gap-1.5">
          {FILTERS.map((f) => (
            <button key={f.id} type="button" aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}
                    className={cn("rounded-full border px-3 py-1 text-xs font-medium focus-visible:outline-2 focus-visible:outline-amber",
                      filter === f.id ? "border-ink bg-ink text-paper" : "border-line bg-card text-ink-2 hover:border-line-2")}>
              {f.label}
            </button>
          ))}
        </div>
        {providersQ.error != null && !providersQ.data && (
          <p className="mb-3 text-xs text-muted">Showing the built-in provider list because the backend list didn&apos;t load.</p>
        )}

        {providersQ.loading && !providersQ.data && !providersQ.error ? (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {Array.from({ length: 8 }).map((_, i) => <Skeleton key={i} className="h-32 rounded-xl2" />)}
          </div>
        ) : shown.length === 0 ? (
          <div className="rounded-xl2 border border-dashed border-line-2 p-8 text-center text-sm text-muted">
            No providers match &quot;{q}&quot;. If it speaks the OpenAI API, use &quot;Any OpenAI-compatible API&quot;.
          </div>
        ) : (
          <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {shown.map((p) => {
              const n = connectedCount(p.id);
              if (p.id === "demo") return (
                <li key={p.id}>
                  <Card className="flex h-full flex-col border-amber/60 p-4">
                    <div className="flex items-start justify-between gap-2">
                      <ProviderLogo provider={p.id} size={26} />
                      <Badge tone="ok">Built in</Badge>
                    </div>
                    <div className="mt-3 text-sm font-semibold text-ink">{p.name}</div>
                    <p className="mt-0.5 flex-1 text-xs leading-relaxed text-muted">{p.tagline}</p>
                    <span className="mt-3 text-xs font-medium text-olive-2">Ready to use, no key needed</span>
                  </Card>
                </li>
              );
              return (
                <li key={p.id}>
                  <button type="button" onClick={() => setDialog({ provider: p, existing: null })}
                          className="group h-full w-full rounded-xl2 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber">
                    <Card className="flex h-full flex-col p-4 transition-all group-hover:-translate-y-0.5 group-hover:border-line-2 group-hover:shadow-pop">
                      <div className="flex items-start justify-between gap-2">
                        <ProviderLogo provider={p.id} size={26} />
                        <div className="flex flex-wrap justify-end gap-1">
                          {p.local && <Badge tone="amber">Local</Badge>}
                          {categoryOf(p) === "yours" && <Badge tone="plum">Your cloud</Badge>}
                          {n > 0 && <Badge tone="ok">{n} connected</Badge>}
                        </div>
                      </div>
                      <div className="mt-3 text-sm font-semibold text-ink">{p.name}</div>
                      <p className="mt-0.5 flex-1 text-xs leading-relaxed text-muted">{p.tagline}</p>
                      <span className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-ink-2 group-hover:text-ink">
                        <Plus className="h-3.5 w-3.5" aria-hidden /> Connect
                      </span>
                    </Card>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <ConnectDialog open={!!dialog} provider={dialog?.provider ?? null} existing={dialog?.existing}
                     onClose={() => setDialog(null)} onChanged={conns.reload} />

      <ConfirmDialog open={!!removing} onClose={() => setRemoving(null)} busy={removeBusy}
        title={`Remove ${removing?.name ?? "connection"}?`}
        body={<>
          <p>Flows that use this connection will stop working until you pick another model. The saved key is deleted from your backend.</p>
          {removeErr && <p role="alert" className="mt-2 text-rose">{removeErr}</p>}
        </>}
        onConfirm={async () => {
          if (!removing) return;
          setRemoveBusy(true); setRemoveErr(null);
          try { await api.deleteConnection(removing.id); setRemoving(null); conns.reload(); }
          catch (e) { setRemoveErr(explainError(e)); }
          finally { setRemoveBusy(false); }
        }} />
    </AppPage>
  );
}
