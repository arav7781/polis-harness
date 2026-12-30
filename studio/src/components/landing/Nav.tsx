import Link from "next/link";
import { Menu } from "lucide-react";
import { Glaux } from "@/components/Glaux";
import { GitHubMark, LinkButton, REPO_URL } from "./Section";

const LINKS = [
  { href: "#how", label: "How it works" },
  { href: "#memory", label: "Memory" },
  { href: "#providers", label: "Providers" },
  { href: "#self-host", label: "Self-host" },
];

const linkCls =
  "rounded-lg px-3 py-2 text-sm text-ink-2 transition-colors hover:bg-paper-2 hover:text-ink " +
  "focus-visible:outline-2 focus-visible:outline-amber";

/** Sticky top bar. The mobile menu is a native <details>, so no client JS. */
export function Nav() {
  return (
    <header className="sticky top-0 z-40 border-b border-line/80 bg-paper/85 backdrop-blur supports-[backdrop-filter]:bg-paper/70">
      <nav aria-label="Main" className="mx-auto flex h-16 max-w-6xl items-center gap-4 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2 rounded-lg focus-visible:outline-2 focus-visible:outline-amber">
          <Glaux size={30} />
          <span className="text-lg font-semibold tracking-tight">Polis</span>
          <span className="eyebrow hidden rounded-md border border-line px-1.5 py-0.5 text-[0.62rem] text-muted sm:inline">Studio</span>
        </Link>

        <ul className="ml-4 hidden items-center gap-1 lg:flex">
          {LINKS.map((l) => (
            <li key={l.href}><a href={l.href} className={linkCls}>{l.label}</a></li>
          ))}
          <li>
            <a href={REPO_URL} target="_blank" rel="noreferrer" className={`${linkCls} inline-flex items-center gap-1.5`}>
              <GitHubMark /> GitHub
            </a>
          </li>
        </ul>

        <div className="ml-auto flex items-center gap-2">
          <LinkButton href="/setup" variant="secondary" size="sm" className="hidden sm:inline-flex">Set up</LinkButton>
          <LinkButton href="/app" variant="primary" size="sm">Open Studio</LinkButton>

          <details className="group relative lg:hidden">
            <summary
              className="flex h-8 w-8 cursor-pointer list-none items-center justify-center rounded-lg border border-line bg-card text-ink-2 focus-visible:outline-2 focus-visible:outline-amber [&::-webkit-details-marker]:hidden"
              aria-label="Open menu">
              <Menu className="h-4 w-4" aria-hidden />
            </summary>
            <div className="absolute right-0 mt-2 w-56 rounded-xl2 border border-line bg-card p-2 shadow-pop">
              <ul className="flex flex-col">
                {LINKS.map((l) => (
                  <li key={l.href}><a href={l.href} className={`${linkCls} block`}>{l.label}</a></li>
                ))}
                <li>
                  <a href={REPO_URL} target="_blank" rel="noreferrer" className={`${linkCls} flex items-center gap-1.5`}>
                    <GitHubMark /> GitHub
                  </a>
                </li>
                <li className="mt-1 border-t border-line pt-1 sm:hidden">
                  <Link href="/setup" className={`${linkCls} block`}>Set up</Link>
                </li>
              </ul>
            </div>
          </details>
        </div>
      </nav>
    </header>
  );
}
