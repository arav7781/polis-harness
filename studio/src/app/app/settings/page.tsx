"use client";
import { useState } from "react";
import { useRouter } from "next/navigation";
import { LogOut, Pencil } from "lucide-react";
import { Button, Card } from "@/components/ui";
import { AppPage, backendLabel } from "@/components/app/AppShell";
import { ConfirmDialog, ErrorState, LinkButton, PageHeader, Skeleton } from "@/components/app/common";
import { StepConnect } from "@/components/app/setup/StepConnect";
import { api, setBackend, type BackendConfig } from "@/lib/api";
import { bytes, notifyBackendChanged, num, useBackend, useLoad } from "@/lib/app-hooks";

function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-0.5 py-2.5 sm:flex-row sm:items-center sm:justify-between">
      <dt className="text-xs text-muted">{k}</dt>
      <dd className="min-w-0 break-all text-sm text-ink sm:text-right">{children}</dd>
    </div>
  );
}

export default function SettingsPage() {
  const router = useRouter();
  const { backend } = useBackend();
  const info = useLoad(() => api.info(), [backend?.url, backend?.token]);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<{ url: string; token: string }>({ url: "", token: "" });
  const [confirm, setConfirm] = useState(false);
  const [saved, setSaved] = useState(false);

  if (!backend) return null;

  function save(cfg: BackendConfig) {
    setBackend(cfg);
    notifyBackendChanged();
    setEditing(false);
    setSaved(true);
    setTimeout(() => setSaved(false), 3000);
  }

  return (
    <AppPage className="max-w-3xl">
      <PageHeader eyebrow="Settings" title="Settings" />

      <Card className="p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-ink">Backend connection</h2>
            <p className="text-xs text-muted">Studio talks to this backend from your browser. Each browser keeps its own setting.</p>
          </div>
          {!editing && (
            <div className="flex gap-2">
              <Button variant="secondary" size="sm" onClick={() => { setDraft({ url: backend.url, token: backend.token }); setEditing(true); }}>
                <Pencil className="h-3.5 w-3.5" aria-hidden /> Change
              </Button>
              <Button variant="ghost" size="sm" className="text-rose hover:text-rose" onClick={() => setConfirm(true)}>
                <LogOut className="h-3.5 w-3.5" aria-hidden /> Disconnect
              </Button>
            </div>
          )}
        </div>
        {saved && <p role="status" className="mt-3 text-xs text-olive-2">Saved. Studio now uses the new backend.</p>}
        {editing ? (
          <div className="mt-5">
            <StepConnect url={draft.url} token={draft.token} mode={backend.mode} target={backend.target}
                         onChange={(p) => setDraft((d) => ({ ...d, ...p }))} onSave={save} saveLabel="Save" />
            <Button variant="ghost" size="sm" className="mt-3" onClick={() => setEditing(false)}>Cancel</Button>
          </div>
        ) : (
          <dl className="mt-3 divide-y divide-line">
            <Row k="Where it runs">{backendLabel(backend)}</Row>
            <Row k="Address"><span className="font-mono">{backend.url}</span></Row>
            <Row k="Access token">
              <span className="font-mono">{backend.token ? `${"•".repeat(12)}${backend.token.slice(-4)}` : "None"}</span>
            </Row>
          </dl>
        )}
        <div className="mt-4 border-t border-line pt-4 text-xs text-muted">
          Moving to a new server? <LinkButton href="/setup" variant="ghost" size="sm" className="ml-1">Run setup again</LinkButton>
        </div>
      </Card>

      <Card className="mt-6 p-5">
        <h2 className="text-sm font-semibold text-ink">About</h2>
        {info.error ? <div className="mt-3"><ErrorState error={info.error} onRetry={info.reload} /></div> : !info.data ? (
          <Skeleton className="mt-3 h-32" />
        ) : (
          <dl className="mt-3 divide-y divide-line">
            <Row k="Polis version">{info.data.version}</Row>
            <Row k="Deployment">{info.data.deployment.mode} on {info.data.deployment.target}</Row>
            <Row k="Memory storage">{info.data.deployment.storage}</Row>
            <Row k="Memories">{num(info.data.engram.records)} ({bytes(info.data.engram.bytes)})</Row>
            <Row k="Providers available">{num(info.data.providers)}</Row>
          </dl>
        )}
      </Card>

      <ConfirmDialog open={confirm} onClose={() => setConfirm(false)} confirmLabel="Disconnect"
        title="Disconnect this backend?"
        body="Studio forgets the address and token in this browser. Nothing on the backend is deleted, and you can connect again any time."
        onConfirm={() => { setBackend(null); notifyBackendChanged(); router.push("/setup"); }} />
    </AppPage>
  );
}
