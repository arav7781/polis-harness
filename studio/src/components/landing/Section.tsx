import * as React from "react";
import Link from "next/link";
import { cn } from "@/components/ui";

export const REPO_URL = "https://github.com/arav7781/polis-harness";

/** The repeated heading block: mono eyebrow, title, short lead. */
export function SectionHead({ eyebrow, title, lead, dark = false, center = false, className }: {
  eyebrow: string; title: React.ReactNode; lead?: React.ReactNode; dark?: boolean; center?: boolean; className?: string;
}) {
  return (
    <div className={cn("max-w-2xl", center && "mx-auto text-center", className)}>
      <div className={cn("eyebrow flex items-center gap-2", center && "justify-center", dark ? "text-amber" : "text-olive-2")}>
        <span aria-hidden className={cn("inline-block h-px w-6", dark ? "bg-amber" : "bg-olive-2")} />
        {eyebrow}
      </div>
      <h2 className={cn("mt-4 text-3xl font-semibold tracking-tight sm:text-4xl", dark ? "text-paper" : "text-ink")}>
        {title}
      </h2>
      {lead && <p className={cn("mt-4 text-base leading-relaxed sm:text-lg", dark ? "text-paper/70" : "text-ink-2")}>{lead}</p>}
    </div>
  );
}

/** A plain-link button that looks like the shared Button. */
export function LinkButton({ href, variant = "primary", size = "md", className, children, external }: {
  href: string; variant?: "primary" | "secondary" | "amber" | "ghost" | "light"; size?: "sm" | "md" | "lg";
  className?: string; children: React.ReactNode; external?: boolean;
}) {
  const v = {
    primary: "bg-ink text-paper hover:bg-plum-2 shadow-card",
    secondary: "bg-card text-ink border border-line hover:border-line-2 hover:bg-paper-2",
    amber: "bg-amber text-ink hover:bg-amber-2 shadow-card",
    ghost: "text-ink-2 hover:text-ink hover:bg-paper-2",
    light: "border border-paper/25 text-paper hover:bg-paper/10",
  }[variant];
  const cls = cn(
    "inline-flex items-center justify-center gap-2 rounded-xl font-medium transition-colors",
    "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber",
    size === "sm" && "h-8 px-3 text-sm",
    size === "md" && "h-10 px-4 text-sm",
    size === "lg" && "h-12 px-6 text-base",
    v, className);
  if (external || href.startsWith("#")) {
    return <a href={href} className={cls} {...(external ? { target: "_blank", rel: "noreferrer" } : {})}>{children}</a>;
  }
  return <Link href={href} className={cls}>{children}</Link>;
}

/** GitHub's mark, for the GitHub links. Decorative. */
export function GitHubMark({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" aria-hidden className={cn("fill-current", className)}>
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
    </svg>
  );
}
