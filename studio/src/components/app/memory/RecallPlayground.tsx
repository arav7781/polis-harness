"use client";
import { useId, useState } from "react";
import { Loader2, Search, Sparkles, X } from "lucide-react";
import { Badge, Button, Card, Input, Label, cn } from "@/components/ui";
import { Bar, CopyButton, ErrorState } from "@/components/app/common";
import { api } from "@/lib/api";
import { num } from "@/lib/app-hooks";
import type { Recall } from "@/lib/types";
import { KIND_META, kindMeta } from "./KindBar";
import { KindDot, preview } from "./RecordDrawer";

const SIGNAL_LABEL: Record<string, string> = {
  lexical: "Words match", bm25: "Words match", text: "Words match",
  vector: "Meaning match", semantic: "Meaning match", embedding: "Meaning match",
  entity: "Same people or things", entities: "Same people or things", graph: "Linked memories",
  recency: "Recent", importance: "Important", trust: "Trusted", scope: "Close scope", digest: "Summary",
};
const SIGNAL_TONE = ["plum", "amber", "olive", "sky", "rose"] as const;

export function RecallPlayground({ scopes, onRemoveScope, onClearScopes, onOpen }: {
  scopes: string[]; onRemoveScope: (s: string) => void; onClearScopes: () => void; onOpen: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [budget, setBudget] = useState(1200);
  const [kinds, setKinds] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [res, setRes] = useState<Recall | null>(null);
  const budgetId = useId();

  async function run() {
    setBusy(true); setError(null);
    try {
      setRes(await api.recall(query.trim(), scopes.length ? scopes : undefined, kinds.length ? kinds : undefined, budget));
    } catch (e) { setError(e); }
    finally { setBusy(false); }
  }

  const signals = res ? Array.from(new Set(res.hits.flatMap((h) => Object.keys(h.why)))) : [];
  const maxWhy = res ? Math.max(0.0001, ...res.hits.flatMap((h) => Object.values(h.why).map(Math.abs))) : 1;
  const toneOf = (s: string) => SIGNAL_TONE[Math.max(0, signals.indexOf(s)) % SIGNAL_TONE.length];

  return (
    <div className="space-y-4">
      <form onSubmit={(e) => { e.preventDefault(); run(); }} className="space-y-4">
        <div>
          <Label htmlFor="recall-q">Ask the memory something</Label>
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" aria-hidden />
              <Input id="recall-q" value={query} onChange={(e) => setQuery(e.target.value)} className="pl-9"
                     placeholder="What do we know about refunds for late deliveries?" />
            </div>
            <Button type="submit" disabled={busy}>
              {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Sparkles className="h-4 w-4" aria-hidden />}
              Recall
            </Button>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-ink-2">
              <span>Scopes</span>
              {scopes.length > 0 && <button type="button" onClick={onClearScopes} className="text-muted hover:text-ink">Clear</button>}
            </div>
            <div className="flex min-h-10 flex-wrap items-center gap-1.5 rounded-xl border border-line bg-card px-2 py-1.5">
              {scopes.length === 0 && <span className="px-1 text-xs text-muted">All scopes. Tick scopes in the list to narrow it.</span>}
              {scopes.map((s) => (
                <span key={s} className="inline-flex items-center gap-1 rounded-full bg-paper-2 py-0.5 pl-2.5 pr-1 font-mono text-[11px] text-ink">
                  {s}
                  <button type="button" onClick={() => onRemoveScope(s)} aria-label={`Remove ${s}`}
                          className="rounded-full p-0.5 text-muted hover:bg-line hover:text-ink">
                    <X className="h-3 w-3" aria-hidden />
                  </button>
                </span>
              ))}
            </div>
          </div>
          <div>
            <label htmlFor={budgetId} className="mb-1.5 flex items-center justify-between text-xs font-medium text-ink-2">
              <span>Room in the agent&apos;s prompt</span>
              <span className="tabular-nums text-ink">{num(budget)} tokens</span>
            </label>
            <input id={budgetId} type="range" min={200} max={4000} step={100} value={budget}
                   onChange={(e) => setBudget(Number(e.target.value))} className="w-full accent-ink" />
            <div className="flex justify-between text-[11px] text-muted"><span>200</span><span>4,000</span></div>
          </div>
        </div>

        <div role="group" aria-label="Kinds of memory" className="flex flex-wrap gap-1.5">
          {Object.entries(KIND_META).map(([k, m]) => {
            const on = kinds.includes(k);
            return (
              <button key={k} type="button" aria-pressed={on} title={m.body}
                      onClick={() => setKinds((p) => (on ? p.filter((x) => x !== k) : [...p, k]))}
                      className={cn("inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs focus-visible:outline-2 focus-visible:outline-amber",
                        on ? "border-ink bg-ink text-paper" : "border-line bg-card text-ink-2 hover:border-line-2")}>
                <span className={cn("h-2 w-2 rounded-full", m.dot)} aria-hidden />{m.label}
              </button>
            );
          })}
          {kinds.length === 0 && <span className="self-center text-[11px] text-muted">All kinds</span>}
        </div>
      </form>

      {error != null && <ErrorState error={error} title="Recall didn't work" onRetry={run} />}

      {!res && !error && !busy && (
        <div className="rounded-xl2 border border-dashed border-line-2 bg-paper-2/40 p-6 text-center text-sm text-muted">
          Type a question and press Recall to see exactly what an agent would be handed, and why each memory was picked.
        </div>
      )}

      {res && (
        <div className="space-y-4" aria-live="polite">
          <Card className="p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-ink">What the agent sees</h3>
                <p className="text-xs text-muted">
                  {num(res.tokens)} of {num(res.budget)} tokens used · {res.hits.length} memories · {res.digests.length} summaries
                  {res.dropped > 0 && ` · ${num(res.dropped)} more didn't fit`}
                </p>
              </div>
              <CopyButton text={res.context} label="Copy context" />
            </div>
            <div className="mt-2"><Bar value={res.tokens} max={res.budget} tone="amber" label="Tokens used" /></div>
            <pre tabIndex={0} aria-label="Packed context"
                 className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-xl bg-plum p-4 font-mono text-xs leading-relaxed text-paper">
              {res.context || "(nothing matched, so the agent gets no extra context)"}
            </pre>
          </Card>

          {res.hits.length > 0 && (
            <div>
              <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1">
                <h3 className="text-sm font-semibold text-ink">Why these memories</h3>
                {signals.map((s) => (
                  <span key={s} className="inline-flex items-center gap-1 text-[11px] text-muted">
                    <span className={cn("h-2 w-2 rounded-full", { plum: "bg-plum", amber: "bg-amber", olive: "bg-olive", sky: "bg-sky", rose: "bg-rose" }[toneOf(s)])} aria-hidden />
                    {SIGNAL_LABEL[s] ?? s}
                  </span>
                ))}
              </div>
              <ol className="space-y-2">
                {res.hits.map((h, i) => (
                  <li key={h.record.id}>
                    <button type="button" onClick={() => onOpen(h.record.id)}
                            className="w-full rounded-xl2 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber">
                      <Card className="p-3 transition-colors hover:border-line-2">
                        <div className="flex items-start gap-3">
                          <span className="mt-0.5 w-5 shrink-0 text-right font-mono text-xs text-muted">{i + 1}</span>
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-2 text-xs">
                              <KindDot kind={h.record.kind} />
                              <span className="text-ink-2">{kindMeta(h.record.kind).label}</span>
                              <span className="font-mono text-muted">{h.record.scope}</span>
                              <Badge className="ml-auto">score {h.score.toFixed(2)}</Badge>
                            </div>
                            <p className="mt-1 text-sm text-ink">{preview(h.record.content, 220)}</p>
                            {Object.keys(h.why).length > 0 && (
                              <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-3">
                                {Object.entries(h.why).sort((a, b) => b[1] - a[1]).map(([sig, v]) => (
                                  <div key={sig} className="min-w-0">
                                    <dt className="flex justify-between text-[11px] text-muted">
                                      <span className="truncate">{SIGNAL_LABEL[sig] ?? sig}</span>
                                      <span className="tabular-nums">{v.toFixed(2)}</span>
                                    </dt>
                                    <dd><Bar value={Math.abs(v)} max={maxWhy} tone={toneOf(sig)} label={`${SIGNAL_LABEL[sig] ?? sig}: ${v.toFixed(2)}`} /></dd>
                                  </div>
                                ))}
                              </dl>
                            )}
                          </div>
                        </div>
                      </Card>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
