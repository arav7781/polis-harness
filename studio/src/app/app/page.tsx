"use client";
import Link from "next/link";
import { Activity, Brain, CheckCircle2, Circle, Cpu, Workflow } from "lucide-react";
import { Card } from "@/components/ui";
import { AppPage } from "@/components/app/AppShell";
import { ErrorState, LinkButton, PageHeader, Skeleton, StatTile } from "@/components/app/common";
import { KindBar } from "@/components/app/memory/KindBar";
import { RunsTable } from "@/components/app/RunsTable";
import { api } from "@/lib/api";
import { bytes, num, useLoad } from "@/lib/app-hooks";

export default function OverviewPage() {
  const info = useLoad(() => api.info());
  const runs = useLoad(() => api.runs());
  const flows = useLoad(() => api.flows());
  const conns = useLoad(() => api.connections());

  const i = info.data;
  const hasModel = (conns.data?.length ?? i?.connections ?? 0) > 0 || !!i?.demo;
  const hasFlow = (flows.data?.length ?? i?.flows ?? 0) > 0;
  const hasRun = (runs.data?.length ?? i?.runs ?? 0) > 0;
  const checklist = [
    { done: hasModel, title: "Connect a model", body: "Add a key from OpenAI, Anthropic, Google or any other provider, or a local model.", href: "/app/models", cta: "Connect a model" },
    { done: hasFlow, title: "Create a flow from a template", body: "Start from a ready-made team of agents and change it to fit.", href: "/app/templates", cta: "Browse templates" },
    { done: hasRun, title: "Run it", body: "Give it some input and watch the agents work together.", href: "/app/flows", cta: "Open flows" },
  ];
  const doneCount = checklist.filter((c) => c.done).length;
  const loadingChecklist = conns.loading && !conns.data;

  return (
    <AppPage>
      <PageHeader eyebrow="Overview" title="Welcome back" body="Here is what your agents have been up to." />

      {info.error ? (
        <ErrorState error={info.error} onRetry={info.reload} />
      ) : (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          {!i ? Array.from({ length: 4 }).map((_, k) => <Skeleton key={k} className="h-[104px] rounded-xl2" />) : (
            <>
              <StatTile label="Flows" value={num(i.flows)} icon={<Workflow className="h-4 w-4" aria-hidden />} />
              <StatTile label="Runs" value={num(i.runs)} icon={<Activity className="h-4 w-4" aria-hidden />} />
              <StatTile label="Model connections" value={num(i.connections)} hint={`${num(i.providers)} providers available`}
                        icon={<Cpu className="h-4 w-4" aria-hidden />} />
              <StatTile label="Memories" value={num(i.engram.records)} hint={`across ${num(i.engram.scopes)} scopes`}
                        icon={<Brain className="h-4 w-4" aria-hidden />} />
            </>
          )}
        </div>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <Card className="p-5 lg:col-span-2">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Recent runs</h2>
            <Link href="/app/runs" className="text-xs text-muted hover:text-ink">See all</Link>
          </div>
          <div className="-mx-5 mt-3">
            {runs.error ? (
              <div className="px-5"><ErrorState error={runs.error} onRetry={runs.reload} /></div>
            ) : !runs.data ? (
              <div className="space-y-2 px-5">{Array.from({ length: 4 }).map((_, k) => <Skeleton key={k} className="h-10" />)}</div>
            ) : runs.data.length === 0 ? (
              <div className="px-5 py-8 text-center text-sm text-muted">
                No runs yet. Open a flow and press Run to see it here.
              </div>
            ) : (
              <RunsTable runs={runs.data.slice(0, 6)} flows={flows.data} compact />
            )}
          </div>
        </Card>

        <Card className="p-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Get started</h2>
            <span className="text-xs tabular-nums text-muted">{doneCount} of 3 done</span>
          </div>
          {loadingChecklist ? (
            <div className="mt-4 space-y-3">{[0, 1, 2].map((k) => <Skeleton key={k} className="h-16" />)}</div>
          ) : (
            <ol className="mt-4 space-y-4">
              {checklist.map((c, k) => {
                const next = !c.done && checklist.slice(0, k).every((x) => x.done);
                return (
                  <li key={c.title} className="flex gap-3">
                    {c.done
                      ? <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-olive-2" aria-label="Done" />
                      : <Circle className="mt-0.5 h-5 w-5 shrink-0 text-line-2" aria-label="Not done yet" />}
                    <div className="min-w-0">
                      <div className={c.done ? "text-sm text-muted line-through" : "text-sm font-medium text-ink"}>{c.title}</div>
                      {!c.done && <p className="mt-0.5 text-xs text-muted">{c.body}</p>}
                      {next && <LinkButton href={c.href} size="sm" className="mt-2">{c.cta}</LinkButton>}
                    </div>
                  </li>
                );
              })}
            </ol>
          )}
        </Card>
      </div>

      <Card className="mt-6 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-ink">Shared memory</h2>
            <p className="text-xs text-muted">What your agents have learned, kept in one place they all can read.</p>
          </div>
          <LinkButton href="/app/memory" variant="secondary" size="sm">Explore memory</LinkButton>
        </div>
        {!i ? <Skeleton className="mt-4 h-16" /> : (
          <div className="mt-4 grid gap-6 md:grid-cols-[1fr_auto]">
            <KindBar byKind={i.engram.by_kind} />
            <dl className="grid grid-cols-4 gap-4 text-xs md:gap-6">
              <div><dt className="text-muted">Scopes</dt><dd className="mt-0.5 text-base font-semibold tabular-nums text-ink">{num(i.engram.scopes)}</dd></div>
              <div><dt className="text-muted">Writers</dt><dd className="mt-0.5 text-base font-semibold tabular-nums text-ink">{num(i.engram.writers)}</dd></div>
              <div><dt className="text-muted">Shards</dt><dd className="mt-0.5 text-base font-semibold tabular-nums text-ink">{num(i.engram.shards)}</dd></div>
              <div><dt className="text-muted">Size</dt><dd className="mt-0.5 text-base font-semibold tabular-nums text-ink">{bytes(i.engram.bytes)}</dd></div>
            </dl>
          </div>
        )}
      </Card>
    </AppPage>
  );
}
