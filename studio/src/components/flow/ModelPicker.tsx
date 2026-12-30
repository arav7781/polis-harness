"use client";
import * as React from "react";
import Link from "next/link";
import { Check, ChevronDown, Plug, Search } from "lucide-react";
import type { Connection, ModelChoice } from "@/lib/types";
import { describeModel } from "@/lib/flow-meta";
import { providerById } from "@/lib/providers";
import { ProviderLogo } from "@/components/ProviderLogo";
import { cn } from "@/components/ui";

interface Group { id: string; name: string; provider: string; items: ModelChoice[] }

function contextLabel(n: number) {
  if (!n) return "";
  return n >= 1_000_000 ? `${(n / 1_000_000).toFixed(n % 1_000_000 ? 1 : 0)}M context` : `${Math.round(n / 1000)}k context`;
}

/** Pick a model from the connected providers, grouped by connection. */
export function ModelPicker({ id, value, onChange, models, connections, emptyLabel }: {
  id?: string;
  value: string;
  onChange: (ref: string) => void;
  models: ModelChoice[];
  connections: Connection[];
  /** When set, offers a "no model" choice with this label (e.g. use the flow default). */
  emptyLabel?: string;
}) {
  const [open, setOpen] = React.useState(false);
  const [q, setQ] = React.useState("");
  const root = React.useRef<HTMLDivElement>(null);
  const listId = React.useId();

  const groups = React.useMemo<Group[]>(() => {
    const names = new Map(connections.map((c) => [c.id, c.name]));
    const m = new Map<string, Group>();
    const needle = q.trim().toLowerCase();
    for (const c of models) {
      const hay = `${c.model.name} ${c.model.id} ${c.provider} ${names.get(c.connection_id) ?? ""}`.toLowerCase();
      if (needle && !hay.includes(needle)) continue;
      const g = m.get(c.connection_id) ?? {
        id: c.connection_id,
        name: names.get(c.connection_id) || providerById(c.provider)?.name || c.connection_id,
        provider: c.provider,
        items: [],
      };
      g.items.push(c);
      m.set(c.connection_id, g);
    }
    return [...m.values()];
  }, [models, connections, q]);

  React.useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, [open]);

  if (!models.length) {
    return (
      <div className="rounded-xl border border-dashed border-line-2 bg-paper-2/50 p-3 text-sm">
        <div className="flex items-center gap-2 font-medium text-ink"><Plug className="size-4" /> No models connected yet</div>
        <p className="mt-1 text-xs text-muted">Agents need a model to think with. Connect one from any provider, then come back.</p>
        <Link href="/app/models" className="mt-2 inline-block text-sm font-medium text-ink underline decoration-amber decoration-2 underline-offset-4 hover:text-plum-2">
          Connect a model first
        </Link>
      </div>
    );
  }

  const current = value ? describeModel(models, value) : null;
  const currentConn = value ? connections.find((c) => c.id === value.split("/")[0])?.name : undefined;

  function moveFocus(e: React.KeyboardEvent) {
    if (e.key === "Escape") { e.preventDefault(); setOpen(false); (root.current?.querySelector("button") as HTMLButtonElement | null)?.focus(); return; }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const opts = Array.from(root.current?.querySelectorAll<HTMLButtonElement>('[role="option"]') ?? []);
    const i = opts.indexOf(document.activeElement as HTMLButtonElement);
    const next = e.key === "ArrowDown" ? Math.min(opts.length - 1, i + 1) : Math.max(0, i - 1);
    opts[i < 0 ? 0 : next]?.focus();
  }

  function choose(ref: string) {
    onChange(ref);
    setOpen(false);
    setQ("");
  }

  return (
    <div ref={root} className="relative" onKeyDown={moveFocus}>
      <button id={id} type="button" aria-haspopup="listbox" aria-expanded={open} aria-controls={listId}
              onClick={() => setOpen(!open)}
              className="flex h-11 w-full items-center gap-2 rounded-xl border border-line bg-card px-3 text-left text-sm hover:border-line-2 focus-visible:border-ink focus-visible:outline-none">
        {current ? (
          <>
            {current.provider ? <ProviderLogo provider={current.provider} size={16} tile={false} className="flex shrink-0" /> : <Plug className="size-4 text-muted" />}
            <span className="min-w-0 flex-1">
              <span className="block truncate font-medium text-ink">{current.name}</span>
              {(currentConn || !current.known) && (
                <span className={cn("block truncate text-[11px]", current.known ? "text-muted" : "text-rose")}>
                  {current.known ? currentConn : "This model is no longer connected"}
                </span>
              )}
            </span>
          </>
        ) : (
          <span className="flex-1 text-muted">{emptyLabel ?? "Pick a model"}</span>
        )}
        <ChevronDown className={cn("size-4 shrink-0 text-muted transition-transform", open && "rotate-180")} aria-hidden />
      </button>

      {open && (
        <div className="absolute inset-x-0 top-full z-30 mt-1 overflow-hidden rounded-xl border border-line bg-card shadow-pop">
          <div className="flex items-center gap-2 border-b border-line px-3">
            <Search className="size-4 text-muted" aria-hidden />
            <input autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search models"
                   aria-label="Search models" aria-controls={listId}
                   className="h-10 flex-1 bg-transparent text-sm text-ink placeholder:text-muted focus:outline-none" />
          </div>
          <div id={listId} role="listbox" aria-label="Models" className="max-h-72 overflow-y-auto py-1">
            {emptyLabel && !q && (
              <Option selected={!value} onClick={() => choose("")}>
                <span className="flex-1 text-ink-2">{emptyLabel}</span>
              </Option>
            )}
            {groups.map((g) => (
              <div key={g.id} role="group" aria-label={g.name}>
                <div className="flex items-center gap-2 px-3 pt-2 pb-1">
                  <ProviderLogo provider={g.provider} size={14} tile={false} className="flex" />
                  <span className="eyebrow truncate text-[10px] text-muted">{g.name}</span>
                </div>
                {g.items.map((m) => (
                  <Option key={m.ref} selected={m.ref === value} onClick={() => choose(m.ref)}>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-ink">{m.model.name || m.model.id}</span>
                      <span className="block truncate text-[11px] text-muted">
                        {[contextLabel(m.model.context), m.model.tools ? "uses tools" : "", m.model.vision ? "sees images" : ""].filter(Boolean).join(" · ")}
                      </span>
                    </span>
                  </Option>
                ))}
              </div>
            ))}
            {!groups.length && <p className="px-3 py-4 text-center text-sm text-muted">No models match.</p>}
          </div>
          <div className="border-t border-line px-3 py-2 text-xs">
            <Link href="/app/models" className="text-ink-2 hover:text-ink">Connect another provider</Link>
          </div>
        </div>
      )}
    </div>
  );
}

function Option({ selected, onClick, children }: { selected: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" role="option" aria-selected={selected} onClick={onClick}
            className={cn("flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm hover:bg-paper-2 focus:bg-paper-2 focus:outline-none",
              selected && "bg-amber/10")}>
      {children}
      {selected && <Check className="size-4 shrink-0 text-ink" aria-hidden />}
    </button>
  );
}
