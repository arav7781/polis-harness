"use client";
import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Check, LoaderCircle, Plus, Search } from "lucide-react";
import { api } from "@/lib/api";
import type { NodeType, Template } from "@/lib/types";
import { categoryLabel, NODE_META } from "@/lib/flow-meta";
import { AppPage } from "@/components/app/AppShell";
import { MiniGraph } from "@/components/flow/MiniGraph";
import { NodeTypeTile } from "@/components/flow/icons";
import { Button, Card, cn, Empty, Eyebrow, Input } from "@/components/ui";

export default function TemplatesPage() {
  const router = useRouter();
  const [templates, setTemplates] = React.useState<Template[] | null>(null);
  const [error, setError] = React.useState("");
  const [busy, setBusy] = React.useState<string | null>(null);
  const [q, setQ] = React.useState("");
  const [cat, setCat] = React.useState<string>("all");

  React.useEffect(() => {
    api.templates().then(setTemplates).catch((e) => setError(e instanceof Error ? e.message : "Could not load templates."));
  }, []);

  async function use(t: Template) {
    setBusy(t.id);
    setError("");
    try {
      const f = await api.instantiate(t.id);
      router.push(`/app/flows/${encodeURIComponent(f.id)}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not copy this template.");
      setBusy(null);
    }
  }

  const categories = React.useMemo(() => [...new Set((templates ?? []).map((t) => t.category || "other"))], [templates]);
  const needle = q.trim().toLowerCase();
  const filtered = (templates ?? []).filter((t) =>
    (cat === "all" || (t.category || "other") === cat)
    && (!needle || `${t.name} ${t.description} ${t.category}`.toLowerCase().includes(needle)));
  const groups = categories
    .map((c) => ({ id: c, items: filtered.filter((t) => (t.category || "other") === c) }))
    .filter((g) => g.items.length);

  return (
    <AppPage className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <Eyebrow>Templates</Eyebrow>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight">Start from a template</h1>
          <p className="mt-1 max-w-xl text-sm text-muted">
            Ready-made flows for common jobs. Using one makes your own copy that you can change however you like.
          </p>
        </div>
        <Link href="/app/flows"><Button variant="ghost">Back to flows</Button></Link>
      </div>

      {templates && templates.length > 0 && (
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative w-full max-w-xs">
            <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted" aria-hidden />
            <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a template" aria-label="Find a template" className="pl-9" />
          </div>
          {categories.length > 1 && (
            <div className="flex flex-wrap gap-1.5" role="radiogroup" aria-label="Category">
              {["all", ...categories].map((c) => (
                <button key={c} type="button" role="radio" aria-checked={cat === c} onClick={() => setCat(c)}
                        className={cn("rounded-full border px-3 py-1 text-sm transition-colors focus-visible:outline-2 focus-visible:outline-amber",
                          cat === c ? "border-ink bg-ink text-paper" : "border-line bg-card text-ink-2 hover:border-line-2")}>
                  {c === "all" ? "All" : categoryLabel(c)}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {error && <p role="alert" className="rounded-xl border border-rose/30 bg-rose/10 px-4 py-2 text-sm text-rose">{error}</p>}

      {!templates && !error && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3" aria-busy="true" aria-label="Loading templates">
          {[0, 1, 2, 3, 4, 5].map((i) => <div key={i} className="h-80 animate-pulse rounded-xl2 border border-line bg-paper-2/60" />)}
        </div>
      )}

      {templates && templates.length === 0 && (
        <Empty title="No templates on this server yet" body="You can still draw a flow from scratch."
               action={<Link href="/app/flows"><Button variant="secondary"><Plus className="size-4" /> New flow</Button></Link>} />
      )}

      {/* With every category showing, one grid reads better than six one-card rows. */}
      {cat === "all" && !needle && filtered.length > 0 ? (
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((t) => <TemplateCard key={t.id} t={t} busy={busy === t.id} disabled={!!busy} onUse={() => use(t)}
                                             category={categoryLabel(t.category || "other")} />)}
        </ul>
      ) : groups.map((g) => (
        <section key={g.id} aria-labelledby={`cat-${g.id}`} className="flex flex-col gap-3">
          <h2 id={`cat-${g.id}`} className="text-sm font-semibold text-ink-2">{categoryLabel(g.id)}</h2>
          <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {g.items.map((t) => <TemplateCard key={t.id} t={t} busy={busy === t.id} disabled={!!busy} onUse={() => use(t)} />)}
          </ul>
        </section>
      ))}
      {templates && templates.length > 0 && !groups.length && <p className="text-sm text-muted">No templates match.</p>}
    </AppPage>
  );
}

function TemplateCard({ t, busy, disabled, onUse, category }:
  { t: Template; busy: boolean; disabled: boolean; onUse: () => void; category?: string }) {
  const nodes = t.flow?.nodes ?? [];
  const edges = t.flow?.edges ?? [];
  const types = [...new Set(nodes.map((n) => n.type))].filter((x) => x in NODE_META) as NodeType[];
  return (
    <li>
      <Card className="flex h-full flex-col overflow-hidden">
        <MiniGraph nodes={nodes} edges={edges} className="h-36 w-full border-b border-line" label={`Preview of the ${t.name} template`} />
        <div className="flex flex-1 flex-col gap-3 p-4">
          <div>
            {category && <div className="eyebrow mb-1 text-muted">{category}</div>}
            <h3 className="text-base font-semibold leading-snug">{t.name}</h3>
            <p className="mt-1 text-sm text-muted">{t.description}</p>
          </div>
          {types.length > 0 && (
            <div className="flex items-center gap-1" aria-label={`Uses ${types.map((x) => NODE_META[x].title).join(", ")}`}>
              {types.map((x) => <span key={x} title={NODE_META[x].title}><NodeTypeTile type={x} size={22} /></span>)}
              <span className="ml-1 text-xs text-muted">{nodes.length} steps</span>
            </div>
          )}
          {t.needs?.length > 0 && (
            <div>
              <div className="text-xs font-medium text-ink-2">You will need</div>
              <ul className="mt-1 flex flex-col gap-0.5">
                {t.needs.map((n) => (
                  <li key={n} className="flex items-start gap-1.5 text-xs text-ink-2">
                    <Check className="mt-0.5 size-3.5 shrink-0 text-olive-2" aria-hidden />{n}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <Button className="mt-auto w-full" variant="primary" onClick={onUse} disabled={disabled}>
            {busy ? <LoaderCircle className="size-4 animate-spin" /> : null}
            {busy ? "Making your copy" : "Use this template"}
            {!busy && <ArrowRight className="size-4" />}
          </Button>
        </div>
      </Card>
    </li>
  );
}
