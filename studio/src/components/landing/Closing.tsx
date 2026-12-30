import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Glaux } from "@/components/Glaux";
import { GitHubMark, LinkButton, REPO_URL } from "./Section";

export function FinalCta() {
  return (
    <section aria-labelledby="cta-title" className="px-4 py-20 sm:px-6 sm:py-24">
      <div className="relative mx-auto max-w-6xl overflow-hidden rounded-xl2 bg-plum px-6 py-14 text-paper shadow-pop sm:px-12 sm:py-16">
        <div aria-hidden className="bg-grid-dark absolute inset-0" />
        <div aria-hidden className="absolute -right-24 -top-24 h-72 w-72 rounded-full bg-amber/20 blur-3xl" />
        <div className="relative flex flex-col gap-10 md:flex-row md:items-center">
          <div className="flex-1">
            <div className="eyebrow text-amber">Get started</div>
            <h2 id="cta-title" className="mt-3 text-3xl font-semibold tracking-tight sm:text-4xl">
              Set up the backend, then draw your first flow.
            </h2>
            <p className="mt-4 max-w-xl text-paper/70">
              The setup wizard takes a few minutes. Once Studio can reach your backend, connect a model and start from a blank canvas.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <LinkButton href="/setup" variant="amber" size="lg">Set up the backend <ArrowRight className="h-4 w-4" aria-hidden /></LinkButton>
              <LinkButton href="/app" variant="light" size="lg">Open Studio</LinkButton>
            </div>
          </div>
          <div className="flex justify-center md:w-56" aria-hidden>
            <div className="lp-float rounded-xl2 border border-paper/15 bg-plum-2 p-6">
              <Glaux size={112} />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

export function Footer() {
  const col = "flex flex-col gap-2 text-sm";
  const a = "text-ink-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-amber rounded";
  return (
    <footer className="border-t border-line bg-paper-2/50">
      <div className="mx-auto grid max-w-6xl gap-10 px-4 py-12 sm:px-6 md:grid-cols-[1.5fr_1fr_1fr_1fr]">
        <div>
          <div className="flex items-center gap-2">
            <Glaux size={28} />
            <span className="font-semibold">Polis</span>
          </div>
          <p className="mt-3 max-w-xs text-sm text-ink-2">
            A harness for teams of AI agents that coordinate and share one memory. Developer preview.
          </p>
        </div>
        <nav aria-label="Product" className={col}>
          <span className="eyebrow mb-1 text-muted">Product</span>
          <Link href="/app" className={a}>Open Studio</Link>
          <Link href="/setup" className={a}>Set up</Link>
          <a href="#how" className={a}>How it works</a>
          <a href="#providers" className={a}>Providers</a>
        </nav>
        <nav aria-label="Docs" className={col}>
          <span className="eyebrow mb-1 text-muted">Docs</span>
          <a href={`${REPO_URL}/blob/main/docs/ENGRAM.md`} target="_blank" rel="noreferrer" className={a}>Engram memory</a>
          <a href={`${REPO_URL}/blob/main/docs/LEX.md`} target="_blank" rel="noreferrer" className={a}>Lex definitions</a>
          <a href={`${REPO_URL}/blob/main/docs/SPEC.md`} target="_blank" rel="noreferrer" className={a}>Coordination spec</a>
          <a href={`${REPO_URL}/blob/main/docs/BENCHMARK.md`} target="_blank" rel="noreferrer" className={a}>Benchmark</a>
        </nav>
        <nav aria-label="Source" className={col}>
          <span className="eyebrow mb-1 text-muted">Source</span>
          <a href={REPO_URL} target="_blank" rel="noreferrer" className={`${a} inline-flex items-center gap-1.5`}><GitHubMark /> GitHub</a>
          <a href={`${REPO_URL}/issues`} target="_blank" rel="noreferrer" className={a}>Issues</a>
        </nav>
      </div>
      <div className="border-t border-line">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-5 text-xs text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <span>Polis Studio. Self-hosted. Sandboxing and approvals reduce risk. They are not a security boundary.</span>
          <span>Provider logos belong to their owners.</span>
        </div>
      </div>
    </footer>
  );
}
