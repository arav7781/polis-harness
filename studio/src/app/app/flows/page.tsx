"use client";
import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LayoutTemplate, LoaderCircle, Plus, Search, Trash, Workflow } from "lucide-react";
import { api, ApiError } from "@/lib/api";
import type { Flow, Run } from "@/lib/types";
import { defaultConfig } from "@/lib/flow-meta";
import { ago, runStatus } from "@/lib/flow-run";
import { AppPage } from "@/components/app/AppShell";
import { MiniGraph } from "@/components/flow/MiniGraph";
import { Modal } from "@/components/flow/Modal";
import { Badge, Button, Card, Empty, Eyebrow, Input } from "@/components/ui";

function blankFlow(): Partial<Flow> {
  return {
    name: "Untitled flow",
    description: "",
    nodes: [
      { id: "input_1", type: "input", label: "Input", position: { x: 0, y: 80 }, config: defaultConfig("input") },
      { id: "output_1", type: "output", label: "Output", position: { x: 640, y: 80 }, config: defaultConfig("output") },
    ],
    edges: [],
    settings: { budget_usd: 5, max_agents: 1000 },
  };
}

export default function FlowsPage() {
  const router = useRouter();
  const [flows, setFlows] = React.useState<Flow[] | null>(null);
  const [lastRun, setLastRun] = React.useState<Record<string, Run>>({});
  const [error, setError] = React.useState("");
  const [creating, setCreating] = React.useState(false);
  const [q, setQ] = React.useState("");
  const [toDelete, setToDelete] = React.useState<Flow | null>(null);
  const [deleting, setDeleting] = React.useState(false);
  const [deleteError, setDeleteError] = React.useState("");

  React.useEffect(() => {
    api.flows()
      .then((f) => setFlows([...f].sort((a, b) => b.updated_at - a.updated_at)))
      .catch((e) => setError(e instanceof Error ? e.message : "Could not load your flows."));
    api.runs()
      .then((runs) => {
        const m: Record<string, Run> = {};
        for (const r of runs) if (!m[r.flow_id] || r.created_at > m[r.flow_id].created_at) m[r.flow_id] = r;
        setLastRun(m);
      })
      .catch(() => {});
  }, []);

  async function createBlank() {
    setCreating(true);
    setError("");
    try {
      const f = await api.createFlow(blankFlow());
      router.push(`/app/flows/${encodeURIComponent(f.id)}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not create a flow.");
      setCreating(false);
    }
  }

  async function confirmDelete() {
    if (!toDelete) return;
    setDeleting(true);
    setDeleteError("");
    try {
      await api.deleteFlow(toDelete.id);
      setFlows((fs) => fs?.filter((f) => f.id !== toDelete.id) ?? null);
      setToDelete(null);
    } catch (e) {
      setDeleteError(e instanceof ApiError ? e.message : "Could not delete the flow.");
    } finally {
      setDeleting(false);
    }
  }

  const shown = (flows ?? []).filter((f) => !q.trim() || `${f.name} ${f.description}`.toLowerCase().includes(q.trim().toLowerCase()));

  return (
    <AppPage className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <Eyebrow>Flows</Eyebrow>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight">Your agent flows</h1>
          <p className="mt-1 max-w-xl text-sm text-muted">A flow is a set of steps your agents follow. Draw one from scratch or start from a template.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link href="/app/templates"><Button variant="secondary"><LayoutTemplate className="size-4" /> Start from a template</Button></Link>
          <Button onClick={createBlank} disabled={creating}>
            {creating ? <LoaderCircle className="size-4 animate-spin" /> : <Plus className="size-4" />} New flow
          </Button>
        </div>
      </div>

      {error && <p role="alert" className="rounded-xl border border-rose/30 bg-rose/10 px-4 py-2 text-sm text-rose">{error}</p>}

      {flows && flows.length > 3 && (
        <div className="relative max-w-sm">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted" aria-hidden />
          <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a flow" aria-label="Find a flow" className="pl-9" />
        </div>
      )}

      {!flows && !error && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3" aria-busy="true" aria-label="Loading flows">
          {[0, 1, 2].map((i) => <div key={i} className="h-64 animate-pulse rounded-xl2 border border-line bg-paper-2/60" />)}
        </div>
      )}

      {flows && flows.length === 0 && (
        <Empty title="No flows yet"
               body="Start with a ready-made template, like checking invoices or answering support emails, or draw your own."
               action={
                 <div className="flex flex-wrap justify-center gap-2">
                   <Link href="/app/templates"><Button variant="amber"><LayoutTemplate className="size-4" /> Browse templates</Button></Link>
                   <Button variant="secondary" onClick={createBlank} disabled={creating}><Plus className="size-4" /> Blank flow</Button>
                 </div>
               } />
      )}

      {flows && flows.length > 0 && (
        <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {shown.map((f) => {
            const r = lastRun[f.id];
            const st = r ? runStatus(r.status) : null;
            return (
              <li key={f.id}>
                <Card className="group relative flex h-full flex-col overflow-hidden transition-shadow hover:shadow-pop">
                  <MiniGraph nodes={f.nodes} edges={f.edges} className="h-32 w-full border-b border-line" label={`Preview of ${f.name}`} />
                  <div className="flex flex-1 flex-col gap-2 p-4">
                    <div className="flex items-start justify-between gap-2">
                      <h2 className="min-w-0 text-base font-semibold leading-snug">
                        <Link href={`/app/flows/${encodeURIComponent(f.id)}`} className="after:absolute after:inset-0 focus-visible:outline-none group-focus-within:underline">
                          {f.name || "Untitled flow"}
                        </Link>
                      </h2>
                      <Badge className="shrink-0">v{f.version}</Badge>
                    </div>
                    <p className="line-clamp-2 text-sm text-muted">{f.description || "No description yet."}</p>
                    <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1 pt-2 text-xs text-muted">
                      <span className="inline-flex items-center gap-1"><Workflow className="size-3.5" />{f.nodes.length} step{f.nodes.length === 1 ? "" : "s"}</span>
                      <span>Edited {ago(f.updated_at)}</span>
                      {st ? <Badge tone={st.tone}>Last run: {st.label.toLowerCase()}</Badge> : <span>Never run</span>}
                    </div>
                  </div>
                  <button type="button" onClick={() => { setDeleteError(""); setToDelete(f); }} aria-label={`Delete ${f.name}`}
                          className="absolute top-2 right-2 z-10 rounded-lg border border-line bg-card/90 p-1.5 text-muted opacity-0 shadow-card transition-opacity hover:text-rose focus-visible:opacity-100 group-hover:opacity-100 max-md:opacity-100">
                    <Trash className="size-4" />
                  </button>
                </Card>
              </li>
            );
          })}
          {shown.length === 0 && <li className="col-span-full text-sm text-muted">No flows match “{q}”.</li>}
        </ul>
      )}

      <Modal open={!!toDelete} onClose={() => setToDelete(null)} title="Delete this flow?"
             description={toDelete ? <>“{toDelete.name}” will be removed for everyone who uses this Studio.</> : null}
             footer={
               <>
                 <Button variant="ghost" onClick={() => setToDelete(null)}>Keep it</Button>
                 <Button variant="danger" onClick={confirmDelete} disabled={deleting}>
                   {deleting ? <LoaderCircle className="size-4 animate-spin" /> : <Trash className="size-4" />} Delete flow
                 </Button>
               </>
             }>
        <p className="text-sm text-ink-2">This can&apos;t be undone.</p>
        {deleteError && <p role="alert" className="mt-2 text-sm text-rose">{deleteError}</p>}
      </Modal>
    </AppPage>
  );
}
