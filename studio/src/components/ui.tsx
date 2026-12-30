// Small UI primitives shared by every page. Keep them plain and composable.
import { clsx, type ClassValue } from "clsx";
import * as React from "react";

export function cn(...v: ClassValue[]) {
  return clsx(v);
}

type ButtonVariant = "primary" | "secondary" | "ghost" | "danger" | "amber";
const BTN: Record<ButtonVariant, string> = {
  primary: "bg-ink text-paper hover:bg-plum-2 shadow-card",
  secondary: "bg-card text-ink border border-line hover:border-line-2 hover:bg-paper-2",
  ghost: "text-ink-2 hover:text-ink hover:bg-paper-2",
  danger: "bg-rose text-white hover:opacity-90",
  amber: "bg-amber text-ink hover:bg-amber-2 shadow-card",
};

export function Button({ variant = "primary", size = "md", className, ...props }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; size?: "sm" | "md" | "lg" }) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-xl font-medium transition-colors",
        "disabled:opacity-50 disabled:pointer-events-none focus-visible:outline-2 focus-visible:outline-amber",
        size === "sm" && "h-8 px-3 text-sm",
        size === "md" && "h-10 px-4 text-sm",
        size === "lg" && "h-12 px-6 text-base",
        BTN[variant], className)}
      {...props}
    />
  );
}

export function Card({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-xl2 border border-line bg-card shadow-card", className)} {...props} />;
}

export function Badge({ tone = "neutral", className, ...props }:
  React.HTMLAttributes<HTMLSpanElement> & { tone?: "neutral" | "ok" | "warn" | "error" | "amber" | "plum" }) {
  const t = {
    neutral: "bg-paper-2 text-ink-2 border-line",
    ok: "bg-olive/15 text-olive-2 border-olive/30",
    warn: "bg-amber/15 text-amber-2 border-amber/40",
    error: "bg-rose/10 text-rose border-rose/30",
    amber: "bg-amber text-ink border-amber",
    plum: "bg-plum text-paper border-plum",
  }[tone];
  return <span className={cn("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium", t, className)} {...props} />;
}

export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  function Input({ className, ...props }, ref) {
    return <input ref={ref} className={cn(
      "h-10 w-full rounded-xl border border-line bg-card px-3 text-sm text-ink placeholder:text-muted",
      "focus:border-ink focus:outline-none", className)} {...props} />;
  });

export const Textarea = React.forwardRef<HTMLTextAreaElement, React.TextareaHTMLAttributes<HTMLTextAreaElement>>(
  function Textarea({ className, ...props }, ref) {
    return <textarea ref={ref} className={cn(
      "min-h-24 w-full rounded-xl border border-line bg-card px-3 py-2 text-sm text-ink placeholder:text-muted",
      "focus:border-ink focus:outline-none", className)} {...props} />;
  });

export function Label({ className, ...props }: React.LabelHTMLAttributes<HTMLLabelElement>) {
  return <label className={cn("mb-1.5 block text-xs font-medium text-ink-2", className)} {...props} />;
}

export function Eyebrow({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("eyebrow text-muted", className)}>{children}</div>;
}

export function Empty({ title, body, action }: { title: string; body?: string; action?: React.ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl2 border border-dashed border-line-2 bg-paper-2/50 p-10 text-center">
      <div className="text-sm font-medium text-ink">{title}</div>
      {body && <p className="mt-1 max-w-md text-sm text-muted">{body}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
