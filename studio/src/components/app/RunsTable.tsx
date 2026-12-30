"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ChevronRight } from "lucide-react";
import type { Flow, Run } from "@/lib/types";
import { dateTime, duration, money, num, timeAgo } from "@/lib/app-hooks";
import { RunStatusBadge } from "./common";

export function RunsTable({ runs, flows, compact = false }: { runs: Run[]; flows?: Flow[]; compact?: boolean }) {
  const router = useRouter();
  const nameOf = (id: string) => flows?.find((f) => f.id === id)?.name ?? "Untitled flow";
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-sm">
        <caption className="sr-only">Runs, newest first</caption>
        <thead>
          <tr className="border-b border-line text-xs text-muted">
            <th scope="col" className="px-4 py-2.5 font-medium">Status</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Flow</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Started</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Took</th>
            {!compact && <th scope="col" className="px-4 py-2.5 text-right font-medium">Agents</th>}
            <th scope="col" className="px-4 py-2.5 text-right font-medium">Cost</th>
            <th scope="col" className="w-8 px-2"><span className="sr-only">Open</span></th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} onClick={() => router.push(`/app/runs/${r.id}`)}
                className="cursor-pointer border-b border-line last:border-0 hover:bg-paper-2/60">
              <td className="px-4 py-3"><RunStatusBadge status={r.status} /></td>
              <td className="max-w-[260px] px-4 py-3">
                <Link href={`/app/runs/${r.id}`} onClick={(e) => e.stopPropagation()}
                      className="block truncate font-medium text-ink hover:underline focus-visible:outline-2 focus-visible:outline-amber">
                  {nameOf(r.flow_id)}
                </Link>
                <div className="truncate font-mono text-[11px] text-muted">{r.id}</div>
              </td>
              <td className="px-4 py-3 text-ink-2" title={dateTime(r.started_at ?? r.created_at)}>
                {timeAgo(r.started_at ?? r.created_at)}
              </td>
              <td className="px-4 py-3 tabular-nums text-ink-2">
                {r.status === "queued" ? "waiting to start" : duration(r.started_at, r.finished_at)}
              </td>
              {!compact && <td className="px-4 py-3 text-right tabular-nums text-ink-2">{num(r.agents_spawned)}</td>}
              <td className="px-4 py-3 text-right tabular-nums text-ink-2">{money(r.cost_usd)}</td>
              <td className="px-2 py-3 text-muted"><ChevronRight className="h-4 w-4" aria-hidden /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
