"use client";
import { useEffect, useState } from "react";
import { CheckCircle2, ExternalLink, Eye, EyeOff, Loader2, XCircle } from "lucide-react";
import { Badge, Button, Input, Label } from "@/components/ui";
import { Dialog } from "@/components/app/common";
import { ProviderLogo } from "@/components/ProviderLogo";
import { api } from "@/lib/api";
import { explainError } from "@/lib/app-hooks";
import type { Connection, ModelInfo, Provider, ProviderField, TestResult } from "@/lib/types";

function SecretInput({ id, value, onChange, placeholder, required }: {
  id: string; value: string; onChange: (v: string) => void; placeholder?: string; required?: boolean;
}) {
  const [show, setShow] = useState(false);
  return (
    <div className="flex gap-2">
      <Input id={id} type={show ? "text" : "password"} value={value} placeholder={placeholder} required={required}
             autoComplete="off" spellCheck={false} onChange={(e) => onChange(e.target.value)} />
      <Button type="button" variant="secondary" onClick={() => setShow((v) => !v)} aria-label={show ? "Hide" : "Show"}>
        {show ? <EyeOff className="h-4 w-4" aria-hidden /> : <Eye className="h-4 w-4" aria-hidden />}
      </Button>
    </div>
  );
}

export function ModelList({ models }: { models: ModelInfo[] }) {
  if (models.length === 0) return <p className="text-xs text-muted">No models were listed. You can still type a model name in a flow.</p>;
  return (
    <ul className="max-h-56 divide-y divide-line overflow-y-auto rounded-xl border border-line">
      {models.map((m) => (
        <li key={m.id} className="flex items-center justify-between gap-3 px-3 py-2">
          <div className="min-w-0">
            <div className="truncate text-sm text-ink">{m.name || m.id}</div>
            <div className="truncate font-mono text-[11px] text-muted">{m.id}</div>
          </div>
          <div className="flex shrink-0 gap-1">
            {m.context > 0 && <Badge>{m.context >= 1000 ? `${Math.round(m.context / 1000)}k` : m.context} context</Badge>}
            {m.tools && <Badge tone="ok">Tools</Badge>}
            {m.vision && <Badge tone="warn">Images</Badge>}
          </div>
        </li>
      ))}
    </ul>
  );
}

type Phase = { kind: "edit" } | { kind: "saving" } | { kind: "testing" } | { kind: "done"; result: TestResult } | { kind: "error"; message: string };

function isBaseUrl(f: ProviderField) { return f.name === "base_url"; }

export function ConnectDialog({ provider, existing, open, onClose, onChanged }: {
  provider: Provider | null; existing?: Connection | null; open: boolean;
  onClose: () => void; onChanged: () => void;
}) {
  const [name, setName] = useState("");
  const [values, setValues] = useState<Record<string, string>>({});
  const [savedId, setSavedId] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "edit" });

  useEffect(() => {
    if (!open || !provider) return;
    setName(existing?.name ?? provider.name);
    const v: Record<string, string> = {};
    for (const f of provider.fields) {
      if (f.secret) v[f.name] = "";
      else if (isBaseUrl(f)) v[f.name] = existing?.base_url || f.default || "";
      else v[f.name] = existing?.extra?.[f.name] ?? f.default ?? "";
    }
    setValues(v);
    setSavedId(existing?.id ?? null);
    setPhase({ kind: "edit" });
    // Reset only when a different dialog opens, not when the list reloads.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, provider?.id, existing?.id]);

  if (!provider) return null;
  const editing = !!savedId;
  const missing = provider.fields.filter((f) => f.required && !(values[f.name] ?? "").trim() && !(f.secret && editing));
  const busy = phase.kind === "saving" || phase.kind === "testing";

  async function saveAndTest() {
    if (!provider) return;
    const secrets: Record<string, string> = {};
    const extra: Record<string, string> = {};
    let base_url: string | undefined;
    for (const f of provider.fields) {
      const val = (values[f.name] ?? "").trim();
      if (f.secret) { if (val) secrets[f.name] = val; }
      else if (isBaseUrl(f)) { if (val) base_url = val; }
      else if (val) extra[f.name] = val;
    }
    setPhase({ kind: "saving" });
    let id = savedId;
    try {
      if (id) {
        await api.updateConnection(id, {
          name: name.trim() || provider.name, ...(Object.keys(secrets).length ? { secrets } : {}),
          ...(base_url !== undefined ? { base_url } : {}), extra,
        });
      } else {
        const c = await api.createConnection({ provider: provider.id, name: name.trim() || provider.name, secrets, base_url, extra });
        id = c.id;
        setSavedId(c.id);
      }
      // Secrets are saved on the backend now; drop them from the page.
      setValues((v) => Object.fromEntries(Object.entries(v).map(([k, x]) =>
        [k, provider.fields.find((f) => f.name === k)?.secret ? "" : x])));
      onChanged();
    } catch (e) {
      setPhase({ kind: "error", message: explainError(e) });
      return;
    }
    await runTest(id!);
  }

  async function runTest(id: string) {
    setPhase({ kind: "testing" });
    try {
      const result = await api.testConnection(id);
      setPhase({ kind: "done", result });
    } catch (e) {
      setPhase({ kind: "error", message: explainError(e) });
    } finally {
      onChanged();
    }
  }

  const done = phase.kind === "done" && phase.result.ok;

  return (
    <Dialog open={open} onClose={onClose} side="right"
      title={<span className="flex items-center gap-3"><ProviderLogo provider={provider.id} size={22} />{editing && existing ? `Edit ${existing.name}` : `Connect ${provider.name}`}</span>}
      description={provider.tagline}
      footer={done ? <Button onClick={onClose}>Done</Button> : <>
        <Button variant="secondary" onClick={onClose}>Cancel</Button>
        <Button onClick={saveAndTest} disabled={busy || missing.length > 0}>
          {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
          {phase.kind === "saving" ? "Saving..." : phase.kind === "testing" ? "Testing..." : "Save and test"}
        </Button>
      </>}>
      <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); if (!busy && missing.length === 0) saveAndTest(); }}>
        {provider.local && (
          <p className="rounded-xl border border-line bg-paper px-3 py-2 text-xs text-ink-2">
            This runs on your own machine. The address must be reachable from the Polis backend, not just from this browser.
          </p>
        )}
        <div>
          <Label htmlFor="conn-name">Name</Label>
          <Input id="conn-name" value={name} onChange={(e) => setName(e.target.value)} placeholder={provider.name} />
          <p className="mt-1 text-xs text-muted">So you can tell connections apart, like &quot;OpenAI team key&quot;.</p>
        </div>
        {provider.fields.map((f) => (
          <div key={f.name}>
            <div className="flex items-center justify-between">
              <Label htmlFor={`f-${f.name}`}>{f.label}{f.required && !(f.secret && editing) ? "" : " (optional)"}</Label>
              {f.secret && provider.keys_url && (
                <a href={provider.keys_url} target="_blank" rel="noopener noreferrer"
                   className="mb-1.5 inline-flex items-center gap-1 text-xs text-ink-2 underline-offset-2 hover:text-ink hover:underline">
                  Get a key <ExternalLink className="h-3 w-3" aria-hidden /><span className="sr-only">(opens in a new tab)</span>
                </a>
              )}
            </div>
            {f.secret ? (
              <SecretInput id={`f-${f.name}`} value={values[f.name] ?? ""} required={f.required && !editing}
                           onChange={(v) => setValues((p) => ({ ...p, [f.name]: v }))}
                           placeholder={editing ? `Leave empty to keep the saved one${existing?.key_hint ? ` (${existing.key_hint})` : ""}` : f.placeholder} />
            ) : (
              <Input id={`f-${f.name}`} value={values[f.name] ?? ""} placeholder={f.placeholder} required={f.required}
                     onChange={(e) => setValues((p) => ({ ...p, [f.name]: e.target.value }))} />
            )}
          </div>
        ))}
        {provider.docs_url && (
          <p className="text-xs text-muted">
            Not sure what to enter?{" "}
            <a href={provider.docs_url} target="_blank" rel="noopener noreferrer" className="text-ink-2 underline underline-offset-2 hover:text-ink">
              Read {provider.name}&apos;s guide<span className="sr-only"> (opens in a new tab)</span>
            </a>
          </p>
        )}
        <p className="text-xs text-muted">Keys are sent to your backend and stored there. Studio never shows them again.</p>
        <button type="submit" className="hidden" aria-hidden tabIndex={-1} />
      </form>

      <div aria-live="polite" className="mt-5">
        {phase.kind === "done" && phase.result.ok && (
          <div className="space-y-3 rounded-xl2 border border-olive/40 bg-olive/10 p-4">
            <div className="flex items-center gap-2 text-sm font-medium text-ink">
              <CheckCircle2 className="h-5 w-5 text-olive-2" aria-hidden />
              It works. Answered in {phase.result.latency_ms} ms with {phase.result.models.length} models.
            </div>
            <ModelList models={phase.result.models} />
          </div>
        )}
        {((phase.kind === "done" && !phase.result.ok) || phase.kind === "error") && (
          <div role="alert" className="rounded-xl2 border border-rose/30 bg-rose/5 p-4">
            <div className="flex items-start gap-2">
              <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose" aria-hidden />
              <div className="text-sm">
                <div className="font-medium text-ink">{savedId ? "Saved, but the test didn't pass" : "We couldn't save it"}</div>
                <p className="mt-0.5 text-ink-2">
                  {phase.kind === "error" ? phase.message : phase.result.error || "The provider did not answer."}
                </p>
                <p className="mt-1 text-xs text-muted">Check the key and address above, then press Save and test again.</p>
                {savedId && <Button variant="secondary" size="sm" className="mt-2" onClick={() => runTest(savedId)}>Test again</Button>}
              </div>
            </div>
          </div>
        )}
      </div>
    </Dialog>
  );
}
