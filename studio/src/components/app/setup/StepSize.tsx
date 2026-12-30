"use client";
import { Check, Lock } from "lucide-react";
import { Card, Input, Label, cn } from "@/components/ui";
import type { DeployTarget, StorageKind } from "@/lib/deploy";
import type { WizardState } from "./state";
import { SIZES, STORAGE_LABEL, targetInfo } from "./targets";

function RadioCard({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" role="radio" aria-checked={on} onClick={onClick}
            className="rounded-xl2 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber">
      <Card className={cn("relative h-full p-4 transition-colors hover:border-line-2", on && "border-ink ring-2 ring-amber")}>
        {on && (
          <span className="absolute right-3 top-3 inline-flex h-5 w-5 items-center justify-center rounded-full bg-amber text-ink">
            <Check className="h-3 w-3" aria-hidden />
          </span>
        )}
        {children}
      </Card>
    </button>
  );
}

export function StepSize({ state, update }: { state: WizardState; update: (p: Partial<WizardState>) => void }) {
  const t = targetInfo(state.target as DeployTarget);
  const storage = state.storage ?? t.storage[0];
  const needsBucket = storage !== "local";
  const hasDomain = state.domain.trim().length > 0;

  return (
    <div className="space-y-8">
      <section aria-labelledby="size-h">
        <h3 id="size-h" className="text-sm font-semibold text-ink">How big?</h3>
        <p className="mb-3 text-xs text-muted">You can change this later. Pick the size you need today.</p>
        <div role="radiogroup" aria-labelledby="size-h" className="grid gap-3 sm:grid-cols-3">
          {SIZES.map((s) => (
            <RadioCard key={s.id} on={state.size === s.id} onClick={() => update({ size: s.id, plan: null })}>
              <div className="text-sm font-semibold text-ink">{s.name}</div>
              <div className="mt-0.5 text-xs font-medium text-amber-2">{s.agents}</div>
              <p className="mt-2 text-xs leading-relaxed text-muted">{s.body}</p>
            </RadioCard>
          ))}
        </div>
      </section>

      <section aria-labelledby="store-h">
        <h3 id="store-h" className="text-sm font-semibold text-ink">Where should agent memory be kept?</h3>
        <p className="mb-3 text-xs text-muted">
          Memory is everything your agents learn and share. It stays in storage you own.
        </p>
        <div role="radiogroup" aria-labelledby="store-h" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {t.storage.map((k: StorageKind, i: number) => (
            <RadioCard key={k} on={storage === k} onClick={() => update({ storage: k, plan: null })}>
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                {STORAGE_LABEL[k].name}
                {i === 0 && <span className="rounded-full bg-paper-2 px-2 py-0.5 text-[10px] font-medium text-ink-2">Suggested</span>}
              </div>
              <p className="mt-1 text-xs leading-relaxed text-muted">{STORAGE_LABEL[k].body}</p>
            </RadioCard>
          ))}
        </div>
        {needsBucket && (
          <div className="mt-3 max-w-sm">
            <Label htmlFor="bucket">{STORAGE_LABEL[storage].bucket} (optional)</Label>
            <Input id="bucket" value={state.bucket} placeholder="polis-memory"
                   onChange={(e) => update({ bucket: e.target.value, plan: null })} />
            <p className="mt-1 text-xs text-muted">Leave empty and we will suggest a name in the files.</p>
          </div>
        )}
      </section>

      <section aria-labelledby="net-h" className="grid gap-5 sm:grid-cols-2">
        <h3 id="net-h" className="sr-only">Region and address</h3>
        {t.regions && t.regions.length > 0 && (
          <div>
            <Label htmlFor="region">Region</Label>
            <select id="region" value={state.region || t.regions[0]}
                    onChange={(e) => update({ region: e.target.value, plan: null })}
                    className="h-10 w-full rounded-xl border border-line bg-card px-3 text-sm text-ink focus:border-ink focus:outline-none">
              {t.regions.map((r) => <option key={r} value={r}>{r}</option>)}
            </select>
            <p className="mt-1 text-xs text-muted">Pick the one closest to your team.</p>
          </div>
        )}
        {state.target !== "local" && (
          <div>
            <Label htmlFor="domain">Address for the backend (optional)</Label>
            <Input id="domain" value={state.domain} placeholder="polis.yourcompany.com"
                   onChange={(e) => update({ domain: e.target.value.replace(/^https?:\/\//, "").replace(/\/.*$/, ""), plan: null })} />
            <p className="mt-1 text-xs text-muted">A name you control. Without one, you connect by the server&apos;s IP address.</p>
          </div>
        )}
        {state.target !== "local" && (
          <div className="sm:col-span-2">
            <div className="flex items-center justify-between gap-4 rounded-xl border border-line bg-paper px-4 py-3">
              <div className="flex items-start gap-3">
                <Lock className="mt-0.5 h-4 w-4 text-ink-2" aria-hidden />
                <div>
                  <div id="tls-l" className="text-sm font-medium text-ink">Use HTTPS</div>
                  <p className="text-xs text-muted">
                    {hasDomain ? "Encrypts traffic with a free certificate. Strongly suggested." : "Add an address above to turn on HTTPS."}
                  </p>
                </div>
              </div>
              <button type="button" role="switch" aria-checked={state.tls && hasDomain} aria-labelledby="tls-l"
                      disabled={!hasDomain}
                      onClick={() => update({ tls: !state.tls, plan: null })}
                      className={cn("relative h-6 w-11 shrink-0 rounded-full transition-colors disabled:opacity-50",
                        "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber",
                        state.tls && hasDomain ? "bg-ink" : "bg-line-2")}>
                <span className={cn("absolute top-0.5 h-5 w-5 rounded-full bg-card shadow transition-all",
                  state.tls && hasDomain ? "left-[1.375rem]" : "left-0.5")} />
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
