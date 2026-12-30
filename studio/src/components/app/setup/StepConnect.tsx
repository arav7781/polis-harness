"use client";
import { useState } from "react";
import { CheckCircle2, Eye, EyeOff, Loader2, PlugZap, XCircle } from "lucide-react";
import { Button, Card, Input, Label } from "@/components/ui";
import { api, type BackendConfig } from "@/lib/api";
import { explainError } from "@/lib/app-hooks";
import type { Info } from "@/lib/types";

type Result = { ok: true; info: Info } | { ok: false; message: string; stage: "reach" | "token" };

export function normaliseUrl(u: string) {
  let v = u.trim().replace(/\/+$/, "").replace(/\/api$/, "");
  if (v && !/^https?:\/\//i.test(v)) v = (/^(localhost|127\.|0\.0\.0\.0|\[::1\])/.test(v) ? "http://" : "https://") + v;
  return v;
}

export function StepConnect({ url, token, onChange, onSave, mode, target, saveLabel = "Save and open Studio" }: {
  url: string; token: string; mode?: BackendConfig["mode"]; target?: string; saveLabel?: string;
  onChange: (p: { url?: string; token?: string }) => void;
  onSave: (cfg: BackendConfig) => void;
}) {
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Result | null>(null);

  const cfg: BackendConfig = { url: normaliseUrl(url), token: token.trim(), mode, target };
  const valid = (() => { try { return !!new URL(cfg.url); } catch { return false; } })();
  const mixed = typeof window !== "undefined" && window.location.protocol === "https:" && cfg.url.startsWith("http://")
    && !/^http:\/\/(localhost|127\.0\.0\.1)/.test(cfg.url);

  async function test() {
    setBusy(true);
    setResult(null);
    try {
      await api.health(cfg);
    } catch (e) {
      setResult({ ok: false, stage: "reach", message: explainError(e) });
      setBusy(false);
      return;
    }
    try {
      const info = await api.info(cfg);
      setResult({ ok: true, info });
    } catch (e) {
      setResult({ ok: false, stage: "token", message: explainError(e) });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <Label htmlFor="be-url">Backend address</Label>
          <Input id="be-url" value={url} inputMode="url" autoComplete="url" placeholder="https://polis.yourcompany.com"
                 onChange={(e) => { onChange({ url: e.target.value }); setResult(null); }} />
          <p className="mt-1 text-xs text-muted">The address the backend is reachable at, from this browser.</p>
          {/<[^>]+>/.test(url) && (
            <p className="mt-1 text-xs text-amber-2">
              Replace the part in angle brackets, like &lt;server-address&gt;, with your server&apos;s IP address or name.
            </p>
          )}
          {mixed && (
            <p className="mt-1 text-xs text-amber-2">
              This page uses HTTPS, so most browsers block a plain http:// backend. Turn on HTTPS for the backend, or open
              Studio over http.
            </p>
          )}
        </div>
        <div className="sm:col-span-2">
          <Label htmlFor="be-token">Access token</Label>
          <div className="flex gap-2">
            <Input id="be-token" type={show ? "text" : "password"} value={token} autoComplete="off" spellCheck={false}
                   placeholder="Paste the token from the deploy step or the backend's startup log"
                   onChange={(e) => { onChange({ token: e.target.value }); setResult(null); }} />
            <Button type="button" variant="secondary" onClick={() => setShow((v) => !v)} aria-label={show ? "Hide token" : "Show token"}>
              {show ? <EyeOff className="h-4 w-4" aria-hidden /> : <Eye className="h-4 w-4" aria-hidden />}
            </Button>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        <Button onClick={test} disabled={!valid || busy}>
          {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <PlugZap className="h-4 w-4" aria-hidden />}
          {busy ? "Testing..." : "Test connection"}
        </Button>
        {result?.ok && (
          <Button variant="amber" onClick={() => {
            // Prefer what the backend says about where it runs.
            const d = result.info.deployment;
            const m = (["cloud", "onprem", "local"] as const).find((x) => x === d.mode);
            onSave({ ...cfg, mode: m ?? cfg.mode, target: d.target || cfg.target });
          }}>{saveLabel}</Button>
        )}
      </div>

      <div aria-live="polite">
        {result?.ok && (
          <Card className="border-olive/40 bg-olive/10 p-4">
            <div className="flex items-start gap-3">
              <CheckCircle2 className="mt-0.5 h-5 w-5 text-olive-2" aria-hidden />
              <div className="text-sm">
                <div className="font-medium text-ink">Connected to Polis {result.info.version}</div>
                <p className="mt-0.5 text-ink-2">
                  Running as {result.info.deployment.mode} on {result.info.deployment.target}, memory stored in{" "}
                  {result.info.deployment.storage}. It has {result.info.flows} flows, {result.info.connections} model
                  connections and {result.info.engram.records.toLocaleString("en-US")} memories.
                </p>
              </div>
            </div>
          </Card>
        )}
        {result && !result.ok && (
          <Card className="border-rose/30 bg-rose/5 p-4" role="alert">
            <div className="flex items-start gap-3">
              <XCircle className="mt-0.5 h-5 w-5 text-rose" aria-hidden />
              <div className="text-sm">
                <div className="font-medium text-ink">
                  {result.stage === "reach" ? "We couldn't reach the backend" : "The backend answered, but didn't let us in"}
                </div>
                <p className="mt-0.5 text-ink-2">{result.message}</p>
              </div>
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
