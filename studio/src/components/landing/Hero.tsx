import { ArrowRight, Check, FileText, ShieldCheck, UserCheck } from "lucide-react";
import { Glaux } from "@/components/Glaux";
import { Badge, cn } from "@/components/ui";
import { PROVIDERS } from "@/lib/providers";
import { GitHubMark, LinkButton, REPO_URL } from "./Section";

export function Hero() {
  return (
    <section aria-labelledby="hero-title" className="relative overflow-hidden border-b border-line">
      <div aria-hidden className="bg-grid absolute inset-0 [mask-image:radial-gradient(ellipse_at_top,black_35%,transparent_75%)]" />
      <div className="relative mx-auto grid max-w-6xl gap-12 px-4 pb-16 pt-14 sm:px-6 sm:pt-20 lg:grid-cols-[1fr_1.05fr] lg:items-center lg:gap-10 lg:pb-24">
        <div>
          <a href={REPO_URL} target="_blank" rel="noreferrer"
             className="eyebrow inline-flex items-center gap-2 rounded-full border border-line bg-card px-3 py-1.5 text-ink-2 shadow-card transition-colors hover:border-line-2 focus-visible:outline-2 focus-visible:outline-amber">
            <span className="h-1.5 w-1.5 rounded-full bg-olive" aria-hidden />
            Developer preview, self-hosted
            <ArrowRight className="h-3 w-3" aria-hidden />
          </a>
          <h1 id="hero-title" className="mt-6 text-4xl font-semibold leading-[1.05] tracking-tight text-ink sm:text-5xl lg:text-6xl">
            Agent teams that work together <span className="relative whitespace-nowrap">
              <span className="relative z-10">and remember</span>
              <span aria-hidden className="absolute inset-x-0 bottom-1 z-0 h-3 rounded-sm bg-amber/60 sm:h-4" />
            </span>.
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-ink-2">
            Polis Studio lets anyone draw a flow, connect their own models and run a swarm of AI agents
            on real business work. The agents split the job, check each other and share one memory.
            The backend runs in your cloud or on your own servers.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <LinkButton href="/app" size="lg">Open Studio <ArrowRight className="h-4 w-4" aria-hidden /></LinkButton>
            <LinkButton href="/setup" size="lg" variant="secondary">Set up the backend</LinkButton>
            <LinkButton href={REPO_URL} external size="lg" variant="ghost"><GitHubMark /> GitHub</LinkButton>
          </div>
          <dl className="mt-10 grid max-w-xl grid-cols-3 gap-4 border-t border-line pt-6">
            <Stat value="0" label="stale results accepted in 24 benchmark runs with fencing" />
            <Stat value="5,000" label="agents in one test run, each given every fact it needed" />
            <Stat value={String(PROVIDERS.filter((p) => p.id !== "custom").length)} label="model providers, plus any OpenAI-style API" />
          </dl>
        </div>
        <HeroFlow />
      </div>
    </section>
  );
}

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="flex flex-col-reverse">
      <dt className="mt-1 text-xs leading-snug text-ink-2">{label}</dt>
      <dd className="font-mono text-xl font-semibold text-ink sm:text-2xl">{value}</dd>
    </div>
  );
}

/* ---------- the live flow illustration ---------- */

// A fixed pattern, so server and client render the same dots.
const DOTS = Array.from({ length: 72 }, (_, i) => {
  const r = (i * 37 + 11) % 13;
  const state = r < 6 ? "done" : r < 10 ? "work" : r < 12 ? "wait" : "check";
  return { x: 10 + (i % 12) * 20, y: 10 + Math.floor(i / 12) * 20, state, delay: (i * 0.17) % 2.6 };
});

const DOT_CLS: Record<string, string> = {
  done: "fill-olive",
  work: "fill-amber lp-blink",
  wait: "fill-line-2",
  check: "fill-plum-2",
};

function HeroFlow() {
  return (
    <figure className="relative" aria-labelledby="hero-flow-cap">
      <figcaption id="hero-flow-cap" className="sr-only">
        Illustration of a flow: invoices go in, a swarm of agents works on them while sharing memory,
        a rule check runs, one step waits for a person to approve, and a verified result comes out.
      </figcaption>
      <div aria-hidden className="absolute -right-3 -top-9 z-10 lp-float sm:right-8">
        <Glaux size={56} />
      </div>
      <div className="relative overflow-hidden rounded-xl2 border border-line bg-card shadow-pop" aria-hidden>
        <div className="flex items-center gap-2 border-b border-line bg-paper-2/70 px-4 py-2.5">
          <span className="h-2.5 w-2.5 rounded-full bg-line-2" />
          <span className="h-2.5 w-2.5 rounded-full bg-line-2" />
          <span className="h-2.5 w-2.5 rounded-full bg-line-2" />
          <span className="ml-2 truncate font-mono text-xs text-muted">flows / supplier-reconciliation</span>
          <Badge tone="ok" className="ml-auto"><span className="h-1.5 w-1.5 rounded-full bg-olive lp-blink" />running</Badge>
        </div>

        <div className="bg-grid p-4 sm:p-6">
          <div className="flex flex-col items-stretch gap-0 lg:flex-row lg:items-center">
            <div className="flex min-w-0 flex-1 flex-col">
              <Node icon={<FileText className="h-4 w-4" />} title="Input" sub="November invoices" />
              <Wire vertical />

              <div className="rounded-xl border border-line bg-card/95 p-3 shadow-card">
                <div className="flex items-center justify-between">
                  <span className="eyebrow text-[0.62rem] text-muted">Swarm</span>
                  <span className="font-mono text-[0.68rem] text-ink-2">workers + verifier</span>
                </div>
                <svg viewBox="0 0 240 120" className="mt-2 w-full">
                  {DOTS.map((d, i) => (
                    <g key={i}>
                      {d.state === "work" && i % 4 === 0 && (
                        <circle cx={d.x} cy={d.y} r="5" className="fill-amber/40 lp-ring" style={{ animationDelay: `${d.delay}s` }} />
                      )}
                      <circle cx={d.x} cy={d.y} r="5" className={DOT_CLS[d.state]} style={{ animationDelay: `${d.delay}s` }} />
                    </g>
                  ))}
                </svg>
                <div className="mt-2 flex items-center gap-2 rounded-lg border border-dashed border-line-2 bg-paper-2/60 px-2.5 py-1.5">
                  <span className="h-2 w-2 rounded-full bg-amber" />
                  <span className="font-mono text-[0.68rem] text-ink-2">Engram: one shared memory</span>
                </div>
                <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[0.65rem] text-muted">
                  <Legend cls="bg-amber" label="working" />
                  <Legend cls="bg-olive" label="verified" />
                  <Legend cls="bg-plum-2" label="checking" />
                  <Legend cls="bg-line-2" label="waiting" />
                </div>
              </div>
            </div>

            <Wire />
            <div className="flex flex-col gap-0 lg:w-44">
              <Node icon={<ShieldCheck className="h-4 w-4" />} title="Rule check" sub="amount_match v2" />
              <Wire vertical />
              <Node icon={<UserCheck className="h-4 w-4" />} title="Approval" sub="You sign off" tone="amber" />
              <Wire vertical />
              <Node icon={<Check className="h-4 w-4" />} title="Output" sub="Verified report" tone="ok" />
            </div>
          </div>
        </div>
      </div>
    </figure>
  );
}

function Node({ icon, title, sub, tone = "plain" }: {
  icon: React.ReactNode; title: string; sub: string; tone?: "plain" | "amber" | "ok";
}) {
  return (
    <div className={cn(
      "flex items-center gap-3 rounded-xl border bg-card px-3 py-2.5 shadow-card",
      tone === "amber" ? "border-amber" : tone === "ok" ? "border-olive/50" : "border-line")}>
      <span className={cn(
        "flex h-8 w-8 shrink-0 items-center justify-center rounded-lg",
        tone === "amber" ? "bg-amber text-ink" : tone === "ok" ? "bg-olive/15 text-olive-2" : "bg-paper-2 text-ink-2")}>
        {icon}
      </span>
      <span className="min-w-0">
        <span className="block text-sm font-medium text-ink">{title}</span>
        <span className="block truncate font-mono text-[0.68rem] text-muted">{sub}</span>
      </span>
    </div>
  );
}

/** A connector: vertical when stacked on small screens, horizontal on large. */
function Wire({ vertical = false }: { vertical?: boolean }) {
  if (vertical) return <span className="lp-dash-y mx-auto block h-4 w-0.5 text-line-2" />;
  return (
    <>
      <span className="lp-dash-y mx-auto block h-5 w-0.5 text-line-2 lg:hidden" />
      <span className="lp-dash-x hidden h-0.5 w-6 shrink-0 text-line-2 lg:block" />
    </>
  );
}

function Legend({ cls, label }: { cls: string; label: string }) {
  return <span className="inline-flex items-center gap-1"><span className={cn("h-1.5 w-1.5 rounded-full", cls)} />{label}</span>;
}
