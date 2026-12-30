"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import {
  Activity, Brain, Cpu, LayoutDashboard, LayoutTemplate, Menu, Settings, Workflow, X, type LucideIcon,
} from "lucide-react";
import { Card, cn } from "@/components/ui";
import { LinkButton } from "./common";
import { Glaux } from "@/components/Glaux";
import { api, type BackendConfig } from "@/lib/api";
import { hostOf, useBackend, useInterval } from "@/lib/app-hooks";

const NAV: { href: string; label: string; icon: LucideIcon; exact?: boolean }[] = [
  { href: "/app", label: "Overview", icon: LayoutDashboard, exact: true },
  { href: "/app/flows", label: "Flows", icon: Workflow },
  { href: "/app/templates", label: "Templates", icon: LayoutTemplate },
  { href: "/app/runs", label: "Runs", icon: Activity },
  { href: "/app/models", label: "Models", icon: Cpu },
  { href: "/app/memory", label: "Memory", icon: Brain },
  { href: "/app/settings", label: "Settings", icon: Settings },
];

const MODE_LABEL: Record<string, string> = { cloud: "Your cloud", onprem: "Your servers", local: "This computer" };
const TARGET_LABEL: Record<string, string> = {
  aws: "AWS", gcp: "Google Cloud", azure: "Azure", kubernetes: "Kubernetes", docker: "Docker",
  "bare-metal": "Linux server", local: "Local",
};

export function backendLabel(b: BackendConfig) {
  const mode = b.mode ? MODE_LABEL[b.mode] ?? b.mode : null;
  const target = b.target ? TARGET_LABEL[b.target] ?? b.target : null;
  return [mode, target].filter(Boolean).join(" · ") || "Backend";
}

type Health = "checking" | "ok" | "down";

function useHealth(backend: BackendConfig | null) {
  const [health, setHealth] = useState<Health>("checking");
  const [version, setVersion] = useState("");
  const check = useCallback(() => {
    if (!backend) return;
    api.health(backend)
      .then((h) => { setHealth(h.ok ? "ok" : "down"); setVersion(h.version); })
      .catch(() => setHealth("down"));
  }, [backend]);
  useEffect(() => { setHealth("checking"); check(); }, [check]);
  useInterval(check, 20_000);
  return { health, version };
}

function Sidebar({ onNavigate }: { onNavigate?: () => void }) {
  const path = usePathname() ?? "";
  return (
    <div className="flex h-full flex-col">
      <Link href="/app" onClick={onNavigate}
            className="flex items-center gap-2.5 px-4 py-4 focus-visible:outline-2 focus-visible:outline-amber">
        <Glaux size={30} />
        <div className="leading-tight">
          <div className="text-sm font-semibold text-ink">Polis Studio</div>
          <div className="text-[11px] text-muted">Agents that remember</div>
        </div>
      </Link>
      <nav aria-label="Main" className="flex-1 px-2 py-2">
        <ul className="space-y-0.5">
          {NAV.map((n) => {
            const active = n.exact ? path === n.href : path === n.href || path.startsWith(n.href + "/");
            const Icon = n.icon;
            return (
              <li key={n.href}>
                <Link href={n.href} onClick={onNavigate} aria-current={active ? "page" : undefined}
                      className={cn("flex items-center gap-2.5 rounded-xl px-3 py-2 text-sm transition-colors",
                        "focus-visible:outline-2 focus-visible:outline-amber",
                        active ? "bg-ink text-paper" : "text-ink-2 hover:bg-paper-2 hover:text-ink")}>
                  <Icon className={cn("h-4 w-4", active ? "text-amber" : "text-muted")} aria-hidden />
                  {n.label}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
      <div className="m-3 rounded-xl border border-line bg-paper p-3 text-xs text-muted">
        Your data stays on your backend. Studio only talks to it from this browser.
      </div>
    </div>
  );
}

function HealthDot({ health }: { health: Health }) {
  const label = health === "ok" ? "Backend is online" : health === "down" ? "Backend is not answering" : "Checking backend";
  return (
    <span className="relative inline-flex h-2.5 w-2.5" title={label}>
      {health === "ok" && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-olive opacity-40" />}
      <span className={cn("relative inline-flex h-2.5 w-2.5 rounded-full",
        health === "ok" ? "bg-olive" : health === "down" ? "bg-rose" : "bg-amber")} />
      <span className="sr-only">{label}</span>
    </span>
  );
}

function NotConnected() {
  return (
    <div className="flex min-h-dvh items-center justify-center bg-paper bg-grid p-4">
      <Card className="w-full max-w-md p-8 text-center">
        <div className="flex justify-center"><Glaux size={64} /></div>
        <h1 className="mt-4 text-xl font-semibold text-ink">Connect Studio to your backend</h1>
        <p className="mt-2 text-sm text-muted">
          Polis runs on your own cloud or servers. Tell Studio where it is, or set it up in a few steps.
        </p>
        <div className="mt-6 flex flex-col gap-2 sm:flex-row sm:justify-center">
          <LinkButton href="/setup">Set up Polis</LinkButton>
          <LinkButton href="/setup#step-4" variant="secondary">I already have one</LinkButton>
        </div>
      </Card>
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const { backend, ready } = useBackend();
  const [open, setOpen] = useState(false);
  const { health } = useHealth(backend);
  const path = usePathname();
  useEffect(() => setOpen(false), [path]);

  if (!ready) {
    return (
      <div className="flex h-dvh bg-paper" role="status" aria-label="Loading Studio">
        <div className="hidden w-60 border-r border-line bg-card md:block" />
        <div className="flex-1 p-8"><div className="h-8 w-48 animate-pulse rounded-lg bg-paper-2" /></div>
      </div>
    );
  }
  if (!backend) return <NotConnected />;

  return (
    <div className="flex h-dvh overflow-hidden bg-paper">
      <a href="#app-main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded-lg focus:bg-amber focus:px-3 focus:py-2 focus:text-sm">
        Skip to content
      </a>
      <aside className="hidden w-60 shrink-0 border-r border-line bg-card md:block">
        <Sidebar />
      </aside>

      {open && (
        <div className="fixed inset-0 z-40 md:hidden" role="dialog" aria-modal="true" aria-label="Menu">
          <div className="absolute inset-0 bg-ink/40" onClick={() => setOpen(false)} aria-hidden />
          <div className="absolute inset-y-0 left-0 w-64 border-r border-line bg-card shadow-pop">
            <button type="button" onClick={() => setOpen(false)} aria-label="Close menu"
                    className="absolute right-2 top-3 rounded-lg p-2 text-muted hover:bg-paper-2 hover:text-ink">
              <X className="h-4 w-4" aria-hidden />
            </button>
            <Sidebar onNavigate={() => setOpen(false)} />
          </div>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-line bg-card/80 px-4 backdrop-blur">
          <div className="flex items-center gap-2">
            <button type="button" className="rounded-lg p-2 text-ink-2 hover:bg-paper-2 md:hidden" onClick={() => setOpen(true)}
                    aria-label="Open menu">
              <Menu className="h-5 w-5" aria-hidden />
            </button>
            <Link href="/app" className="flex items-center gap-2 md:hidden"><Glaux size={24} /></Link>
          </div>
          <Link href="/app/settings"
                className="flex min-w-0 items-center gap-2.5 rounded-xl border border-line bg-paper px-3 py-1.5 text-xs hover:border-line-2 focus-visible:outline-2 focus-visible:outline-amber"
                title="Change the backend in Settings">
            <HealthDot health={health} />
            <span className="hidden font-medium text-ink sm:inline">{backendLabel(backend)}</span>
            <span className="hidden text-line-2 sm:inline" aria-hidden>|</span>
            <span className="truncate font-mono text-muted">{hostOf(backend.url)}</span>
          </Link>
        </header>
        {health === "down" && (
          <div role="status" className="border-b border-rose/30 bg-rose/5 px-4 py-2 text-xs text-ink-2">
            The backend at <span className="font-mono">{hostOf(backend.url)}</span> is not answering. Check that it&apos;s running.
            We&apos;ll keep checking every 20 seconds.
          </div>
        )}
        <main id="app-main" className="relative min-h-0 flex-1 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
}

/** Standard padded container for app pages. */
export function AppPage({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("mx-auto w-full max-w-6xl px-4 py-6 sm:px-6 sm:py-8", className)}>{children}</div>;
}
