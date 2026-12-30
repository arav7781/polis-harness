"use client";
import { useMemo, useState } from "react";
import { Building2, Bot, ChevronDown, ListChecks, Play, Users, type LucideIcon } from "lucide-react";
import { cn } from "@/components/ui";
import { num } from "@/lib/app-hooks";
import type { ScopeInfo } from "@/lib/types";

export const SCOPE_KINDS: { id: string; label: string; body: string; icon: LucideIcon }[] = [
  { id: "org", label: "Organisation", body: "Shared by every agent", icon: Building2 },
  { id: "team", label: "Teams", body: "Shared inside one team", icon: Users },
  { id: "run", label: "Runs", body: "Shared by the agents of one run", icon: Play },
  { id: "task", label: "Tasks", body: "One task's notes", icon: ListChecks },
  { id: "agent", label: "Agents", body: "One agent's own notes", icon: Bot },
];

export function scopeKind(scope: string) {
  const k = scope.split(":")[0];
  return SCOPE_KINDS.some((s) => s.id === k) ? k : "other";
}

export function scopeName(scope: string) {
  const i = scope.indexOf(":");
  return i < 0 ? scope : scope.slice(i + 1);
}

export function ScopeTree({ scopes, selected, onToggle, browsing, onBrowse }: {
  scopes: ScopeInfo[]; selected: string[]; onToggle: (scope: string) => void;
  browsing: string | null; onBrowse: (scope: string) => void;
}) {
  const [closed, setClosed] = useState<Record<string, boolean>>({ task: true, agent: true });
  const [filter, setFilter] = useState("");

  const groups = useMemo(() => {
    const t = filter.trim().toLowerCase();
    const list = t ? scopes.filter((s) => s.scope.toLowerCase().includes(t) || (s.digest ?? "").toLowerCase().includes(t)) : scopes;
    const kinds = [...SCOPE_KINDS, { id: "other", label: "Other", body: "", icon: ListChecks }];
    return kinds
      .map((k) => ({ ...k, items: list.filter((s) => scopeKind(s.scope) === k.id).sort((a, b) => b.last_hlc.localeCompare(a.last_hlc)) }))
      .filter((g) => g.items.length > 0);
  }, [scopes, filter]);

  return (
    <div>
      <input aria-label="Filter scopes" placeholder="Filter scopes" value={filter} onChange={(e) => setFilter(e.target.value)}
             className="mb-3 h-9 w-full rounded-xl border border-line bg-card px-3 text-sm text-ink placeholder:text-muted focus:border-ink focus:outline-none" />
      {groups.length === 0 && <p className="px-1 text-xs text-muted">No scopes match.</p>}
      <ul className="space-y-2" aria-label="Memory scopes">
        {groups.map((g) => {
          const isClosed = closed[g.id] && !filter;
          const Icon = g.icon;
          const total = g.items.reduce((s, x) => s + x.records, 0);
          return (
            <li key={g.id}>
              <button type="button" aria-expanded={!isClosed} onClick={() => setClosed((c) => ({ ...c, [g.id]: !isClosed }))}
                      className="flex w-full items-center gap-2 rounded-lg px-1.5 py-1.5 text-left hover:bg-paper-2 focus-visible:outline-2 focus-visible:outline-amber">
                <ChevronDown className={cn("h-3.5 w-3.5 text-muted transition-transform", isClosed && "-rotate-90")} aria-hidden />
                <Icon className="h-4 w-4 text-ink-2" aria-hidden />
                <span className="flex-1 text-sm font-medium text-ink">{g.label}</span>
                <span className="text-xs tabular-nums text-muted">{g.items.length} · {num(total)}</span>
              </button>
              {!isClosed && (
                <ul className="ml-3 mt-1 space-y-1 border-l border-line pl-3">
                  {g.items.slice(0, 200).map((s) => {
                    const on = selected.includes(s.scope);
                    return (
                      <li key={s.scope} className={cn("rounded-xl border p-2", browsing === s.scope ? "border-ink bg-paper" : "border-transparent hover:bg-paper-2/60")}>
                        <div className="flex items-center gap-2">
                          <input type="checkbox" checked={on} onChange={() => onToggle(s.scope)} id={`sc-${s.scope}`}
                                 className="h-3.5 w-3.5 accent-ink" aria-label={`Use ${s.scope} in recall`} />
                          <button type="button" onClick={() => onBrowse(s.scope)}
                                  className="min-w-0 flex-1 truncate text-left font-mono text-xs text-ink hover:underline focus-visible:outline-2 focus-visible:outline-amber"
                                  title={`Browse ${s.scope}`}>
                            {g.id === "org" ? "org" : scopeName(s.scope)}
                          </button>
                          <span className="shrink-0 text-[11px] tabular-nums text-muted">{num(s.records)}</span>
                        </div>
                        {s.digest && <p className="mt-1 line-clamp-2 pl-5 text-[11px] leading-snug text-muted">{s.digest}</p>}
                      </li>
                    );
                  })}
                  {g.items.length > 200 && <li className="px-2 text-[11px] text-muted">And {num(g.items.length - 200)} more. Filter to find one.</li>}
                </ul>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
