"use client";
// Small building blocks used across the app pages.

import * as React from "react";
import Link from "next/link";
import { AlertTriangle, Check, Copy, RotateCw, X } from "lucide-react";
import { Badge, Button, Card, cn } from "@/components/ui";
import { copyText, explainError } from "@/lib/app-hooks";
import type { RunStatus } from "@/lib/types";

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden className={cn("animate-pulse rounded-lg bg-paper-2", className)} />;
}

export function SkeletonRows({ rows = 4 }: { rows?: number }) {
  return (
    <div className="space-y-3" role="status" aria-label="Loading">
      {Array.from({ length: rows }).map((_, i) => <Skeleton key={i} className="h-12 w-full" />)}
    </div>
  );
}

export function PageHeader({ eyebrow, title, body, actions }: {
  eyebrow?: string; title: string; body?: React.ReactNode; actions?: React.ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div>
        {eyebrow && <div className="eyebrow mb-2 text-muted">{eyebrow}</div>}
        <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-3xl">{title}</h1>
        {body && <p className="mt-1.5 max-w-2xl text-sm text-muted">{body}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  );
}

export function ErrorState({ error, onRetry, title = "We couldn't load this" }: {
  error: unknown; onRetry?: () => void; title?: string;
}) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl2 border border-rose/30 bg-rose/5 p-4">
      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose" aria-hidden />
      <div className="min-w-0 flex-1">
        <div className="text-sm font-medium text-ink">{title}</div>
        <p className="mt-0.5 text-sm text-ink-2">{explainError(error)}</p>
      </div>
      {onRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          <RotateCw className="h-3.5 w-3.5" aria-hidden /> Try again
        </Button>
      )}
    </div>
  );
}

export function CopyButton({ text, label = "Copy", className, size = "sm", variant = "secondary" }: {
  text: string; label?: string; className?: string; size?: "sm" | "md"; variant?: "secondary" | "ghost" | "primary";
}) {
  const [done, setDone] = React.useState<null | boolean>(null);
  return (
    <Button
      type="button" variant={variant} size={size} className={className}
      onClick={async () => {
        const ok = await copyText(text);
        setDone(ok);
        setTimeout(() => setDone(null), 1600);
      }}
      aria-label={done ? "Copied" : label}
    >
      {done ? <Check className="h-3.5 w-3.5" aria-hidden /> : <Copy className="h-3.5 w-3.5" aria-hidden />}
      <span aria-live="polite">{done === true ? "Copied" : done === false ? "Select and copy" : label}</span>
    </Button>
  );
}

export function CodeLine({ text }: { text: string }) {
  return (
    <div className="flex items-start gap-2 rounded-xl border border-line bg-plum px-3 py-2">
      <pre className="min-w-0 flex-1 overflow-x-auto whitespace-pre-wrap break-all py-1 font-mono text-xs text-paper">{text}</pre>
      <CopyButton text={text} variant="ghost" className="shrink-0 text-paper hover:bg-plum-2 hover:text-paper" />
    </div>
  );
}

const RUN_TONE: Record<RunStatus, { tone: "neutral" | "ok" | "warn" | "error" | "plum"; label: string }> = {
  queued: { tone: "neutral", label: "Queued" },
  running: { tone: "plum", label: "Running" },
  waiting: { tone: "warn", label: "Waiting for you" },
  succeeded: { tone: "ok", label: "Done" },
  failed: { tone: "error", label: "Failed" },
  cancelled: { tone: "neutral", label: "Cancelled" },
};

export function RunStatusBadge({ status }: { status: RunStatus }) {
  const s = RUN_TONE[status] ?? { tone: "neutral" as const, label: status };
  return (
    <Badge tone={s.tone}>
      {status === "running" && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber" aria-hidden />}
      {s.label}
    </Badge>
  );
}

export function StatTile({ label, value, hint, icon }: {
  label: string; value: React.ReactNode; hint?: React.ReactNode; icon?: React.ReactNode;
}) {
  return (
    <Card className="p-4">
      <div className="flex items-center justify-between">
        <div className="text-xs font-medium text-muted">{label}</div>
        {icon && <div className="text-muted">{icon}</div>}
      </div>
      <div className="mt-2 text-2xl font-semibold tracking-tight text-ink tabular-nums">{value}</div>
      {hint && <div className="mt-1 text-xs text-muted">{hint}</div>}
    </Card>
  );
}

/* ---------- dialogs ---------- */

function useDialogBehaviour(open: boolean, onClose: () => void, ref: React.RefObject<HTMLDivElement | null>) {
  React.useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    const node = ref.current;
    const first = node?.querySelector<HTMLElement>("[data-autofocus]") ??
      node?.querySelector<HTMLElement>("input, textarea, select, button:not([data-close])");
    (first ?? node)?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") { e.stopPropagation(); onClose(); }
      if (e.key === "Tab" && node) {
        const items = Array.from(node.querySelectorAll<HTMLElement>(
          "a[href], button:not([disabled]), input:not([disabled]), textarea, select, [tabindex]:not([tabindex='-1'])"));
        if (items.length === 0) return;
        const a = items[0], b = items[items.length - 1];
        if (e.shiftKey && document.activeElement === a) { e.preventDefault(); b.focus(); }
        else if (!e.shiftKey && document.activeElement === b) { e.preventDefault(); a.focus(); }
      }
    };
    document.addEventListener("keydown", onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
      prev?.focus?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);
}

/** A centred dialog (side="center") or a panel sliding from the right (side="right"). */
export function Dialog({ open, onClose, title, description, children, footer, side = "center", wide = false }: {
  open: boolean; onClose: () => void; title: React.ReactNode; description?: React.ReactNode;
  children?: React.ReactNode; footer?: React.ReactNode; side?: "center" | "right"; wide?: boolean;
}) {
  const ref = React.useRef<HTMLDivElement>(null);
  const titleId = React.useId();
  useDialogBehaviour(open, onClose, ref);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50">
      <div className="absolute inset-0 bg-ink/40 backdrop-blur-[2px]" onClick={onClose} aria-hidden />
      <div
        ref={ref} role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1}
        className={cn(
          "absolute flex flex-col bg-card shadow-pop focus:outline-none",
          side === "right"
            ? cn("inset-y-0 right-0 w-full border-l border-line", wide ? "sm:max-w-2xl" : "sm:max-w-lg")
            : cn("left-1/2 top-1/2 max-h-[90vh] w-[calc(100%-2rem)] -translate-x-1/2 -translate-y-1/2 rounded-xl2 border border-line",
                 wide ? "max-w-2xl" : "max-w-md"),
        )}
      >
        <div className="flex items-start justify-between gap-4 border-b border-line px-5 py-4">
          <div className="min-w-0">
            <h2 id={titleId} className="text-base font-semibold text-ink">{title}</h2>
            {description && <div className="mt-0.5 text-sm text-muted">{description}</div>}
          </div>
          <button data-close type="button" onClick={onClose} aria-label="Close"
                  className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-amber">
            <X className="h-4 w-4" aria-hidden />
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">{children}</div>
        {footer && <div className="flex flex-wrap justify-end gap-2 border-t border-line px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

export function ConfirmDialog({ open, onClose, onConfirm, title, body, confirmLabel = "Remove", busy = false }: {
  open: boolean; onClose: () => void; onConfirm: () => void; title: string; body: React.ReactNode;
  confirmLabel?: string; busy?: boolean;
}) {
  return (
    <Dialog open={open} onClose={onClose} title={title}
      footer={<>
        <Button variant="secondary" onClick={onClose} data-autofocus>Keep it</Button>
        <Button variant="danger" onClick={onConfirm} disabled={busy}>{busy ? "Working..." : confirmLabel}</Button>
      </>}>
      <div className="text-sm text-ink-2">{body}</div>
    </Dialog>
  );
}

/** Horizontal bar, value between 0 and max. */
export function Bar({ value, max = 1, tone = "plum", label }: {
  value: number; max?: number; tone?: "plum" | "amber" | "olive" | "sky" | "rose"; label?: string;
}) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  const bg = { plum: "bg-plum", amber: "bg-amber", olive: "bg-olive", sky: "bg-sky", rose: "bg-rose" }[tone];
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-paper-2" role="meter"
         aria-valuemin={0} aria-valuemax={max} aria-valuenow={value} aria-label={label}>
      <div className={cn("h-full rounded-full", bg)} style={{ width: `${pct}%` }} />
    </div>
  );
}

/** A link that looks like a Button (avoids a button inside a link). */
export function LinkButton({ href, variant = "primary", size = "md", className, children, ...rest }:
  { href: string; variant?: "primary" | "secondary" | "ghost" | "amber"; size?: "sm" | "md"; className?: string; children: React.ReactNode }
  & Omit<React.AnchorHTMLAttributes<HTMLAnchorElement>, "href">) {
  const v = {
    primary: "bg-ink text-paper hover:bg-plum-2 shadow-card",
    secondary: "bg-card text-ink border border-line hover:border-line-2 hover:bg-paper-2",
    ghost: "text-ink-2 hover:text-ink hover:bg-paper-2",
    amber: "bg-amber text-ink hover:bg-amber-2 shadow-card",
  }[variant];
  return (
    <Link href={href} {...rest}
          className={cn("inline-flex items-center justify-center gap-2 rounded-xl font-medium transition-colors",
            "focus-visible:outline-2 focus-visible:outline-amber",
            size === "sm" ? "h-8 px-3 text-sm" : "h-10 px-4 text-sm", v, className)}>
      {children}
    </Link>
  );
}
