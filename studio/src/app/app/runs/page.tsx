"use client";
import { useMemo, useState } from "react";
import { RotateCw } from "lucide-react";
import { Button, Card, Input, cn } from "@/components/ui";
import { AppPage } from "@/components/app/AppShell";
import { ErrorState, LinkButton, PageHeader, SkeletonRows } from "@/components/app/common";
import { RunsTable } from "@/components/app/RunsTable";
import { api } from "@/lib/api";
import { useInterval, useLoad } from "@/lib/app-hooks";
import type { RunStatus } from "@/lib/types";

const FILTERS: { id: "all" | "active" | RunStatus; label: string }[] = [
  { id: "all", label: "All" },
  { id: "active", label: "In progress" },
  { id: "waiting", label: "Waiting for you" },
  { id: "succeeded", label: "Done" },
  { id: "failed", label: "Failed" },
];

export default function RunsPage() {
  const runs = useLoad(() => api.runs());
  const flows = useLoad(() => api.flows());
  const [filter, setFilter] = useState<(typeof FILTERS)[number]["id"]>("all");
  const [q, setQ] = useState("");

  const anyActive = (runs.data ?? []).some((r) => r.status === "running" || r.status === "queued");
  useInterval(() => { if (anyActive) runs.reload(); }, 5000);

  const shown = useMemo(() => {
    const name = (id: string) => flows.data?.find((f) => f.id === id)?.name ?? "";
    return (runs.data ?? []).filter((r) => {
      if (filter === "active" && !(r.status === "running" || r.status === "queued")) return false;
      if (filter !== "all" && filter !== "active" && r.status !== filter) return false;
      if (q && !(`${name(r.flow_id)} ${r.id}`.toLowerCase().includes(q.toLowerCase()))) return false;
      return true;
    });
  }, [runs.data, flows.data, filter, q]);

  return (
    <AppPage>
      <PageHeader eyebrow="Runs" title="Runs" body="Every time a flow runs, it shows up here with what it cost and how many agents took part."
        actions={<Button variant="secondary" onClick={runs.reload} disabled={runs.loading}>
          <RotateCw className={cn("h-4 w-4", runs.loading && "animate-spin")} aria-hidden /> Refresh
        </Button>} />

      <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div role="group" aria-label="Filter runs" className="flex flex-wrap gap-1.5">
          {FILTERS.map((f) => (
            <button key={f.id} type="button" aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}
                    className={cn("rounded-full border px-3 py-1 text-xs font-medium focus-visible:outline-2 focus-visible:outline-amber",
                      filter === f.id ? "border-ink bg-ink text-paper" : "border-line bg-card text-ink-2 hover:border-line-2")}>
              {f.label}
            </button>
          ))}
        </div>
        <Input aria-label="Search runs" placeholder="Search by flow name or run id" value={q} onChange={(e) => setQ(e.target.value)}
               className="sm:max-w-xs" />
      </div>

      {runs.error ? <ErrorState error={runs.error} onRetry={runs.reload} /> : !runs.data ? <SkeletonRows rows={6} /> : (
        runs.data.length === 0 ? (
          <div className="flex flex-col items-center rounded-xl2 border border-dashed border-line-2 bg-paper-2/50 p-10 text-center">
            <div className="text-sm font-medium text-ink">No runs yet</div>
            <p className="mt-1 max-w-md text-sm text-muted">Open a flow and press Run. Or start from a template if you don&apos;t have a flow yet.</p>
            <div className="mt-4 flex gap-2">
              <LinkButton href="/app/flows">Open flows</LinkButton>
              <LinkButton href="/app/templates" variant="secondary">Browse templates</LinkButton>
            </div>
          </div>
        ) : shown.length === 0 ? (
          <div className="rounded-xl2 border border-dashed border-line-2 p-8 text-center text-sm text-muted">
            No runs match. Try another filter or clear the search.
          </div>
        ) : (
          <Card className="overflow-hidden"><RunsTable runs={shown} flows={flows.data} /></Card>
        )
      )}
    </AppPage>
  );
}
