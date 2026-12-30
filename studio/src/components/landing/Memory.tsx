import { BellRing, GitMerge, History, Lock, PackageOpen, ScanSearch, ShieldCheck, HardDrive } from "lucide-react";
import { Glaux } from "@/components/Glaux";
import { cn } from "@/components/ui";
import { REPO_URL, SectionHead } from "./Section";

const LEVELS = [
  { scope: "org", label: "What the whole company knows", w: "w-[34%]", cls: "bg-plum text-paper", seg: "bg-plum", grow: "grow-[1]" },
  { scope: "team", label: "What this team knows", w: "w-[50%]", cls: "bg-plum-2 text-paper", seg: "bg-plum-2", grow: "grow-[1]" },
  { scope: "run", label: "What this run has learned", w: "w-[66%]", cls: "bg-amber text-ink", seg: "bg-amber", grow: "grow-[1.4]" },
  { scope: "task", label: "What this task needs", w: "w-[82%]", cls: "bg-amber/45 text-ink", seg: "bg-amber/45", grow: "grow-[1.8]" },
  { scope: "agent", label: "Newest raw records", w: "w-full", cls: "bg-olive/30 text-ink", seg: "bg-olive/40", grow: "grow-[2.6]" },
];

const POINTS = [
  { icon: ScanSearch, title: "Recall fits a budget", body: "Ask for what fits in N tokens. Engram mixes keyword, meaning, links, recency and trust, drops near duplicates and cites each record." },
  { icon: BellRing, title: "News finds the agents who care", body: "An agent can say what it is watching for. Matching records land in its inbox, so nobody has to broadcast to everyone." },
  { icon: GitMerge, title: "Safe writes when agents race", body: "Some keys use compare-and-set, so no write is lost silently. Counters and sets merge on their own." },
  { icon: Lock, title: "Zombies cannot write", body: "Writes made for a task carry its fencing number. Engram refuses any number lower than one it has already accepted." },
  { icon: ShieldCheck, title: "Every memory has a source", body: "Records are signed by the agent that wrote them and name what they came from. Trust rises or falls with verified results." },
  { icon: PackageOpen, title: "Crash, then carry on", body: "A capsule saves an agent's working set. Its replacement restores it and continues with the same context." },
  { icon: History, title: "Ask what you knew last Tuesday", body: "The source of truth is an append-only log, so you can read memory as it was at any moment." },
  { icon: HardDrive, title: "Your disk or your bucket", body: "Local disk with a write-ahead log, or S3-style object storage. No SQLite in the memory layer." },
];

/** The Engram section: the context pyramid and how memory flows. */
export function Memory() {
  return (
    <section id="memory" aria-labelledby="memory-title" className="scroll-mt-20 border-b border-line">
      <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6 sm:py-24">
        <div className="grid gap-12 lg:grid-cols-[1fr_1.1fr] lg:items-center">
          <div>
            <SectionHead
              eyebrow="Engram memory"
              title={<span id="memory-title">Memory for a crowd of agents, not one chat</span>}
              lead="No agent can read everything a thousand others have learned. So Engram summarises each level of the work and lets every agent read the summaries above it, then the details closest to its own task."
            />
            <p className="mt-6 text-sm leading-relaxed text-ink-2">
              Knowledge moves along the shape of the work: agent, task, run, team, org.
              Writes stay where they happen until they are promoted. Reads go outward. The
              design is in{" "}
              <a href={`${REPO_URL}/blob/main/docs/ENGRAM.md`} target="_blank" rel="noreferrer"
                 className="font-medium text-ink underline decoration-amber decoration-2 underline-offset-4 hover:decoration-amber-2 focus-visible:outline-2 focus-visible:outline-amber">
                docs/ENGRAM.md
              </a>.
            </p>
          </div>

          <PyramidDiagram />
        </div>

        <ul className="mt-16 grid gap-x-8 gap-y-8 sm:grid-cols-2 lg:grid-cols-4">
          {POINTS.map((p) => (
            <li key={p.title}>
              <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-line bg-card text-plum shadow-card">
                <p.icon className="h-4 w-4" aria-hidden />
              </span>
              <h3 className="mt-3 text-sm font-semibold text-ink">{p.title}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-ink-2">{p.body}</p>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

function PyramidDiagram() {
  return (
    <figure className="relative rounded-xl2 border border-line bg-card p-5 shadow-pop sm:p-7" aria-labelledby="pyramid-cap">
      <div aria-hidden className="bg-grid absolute inset-0 rounded-xl2 opacity-60" />
      <div className="relative">
        <div className="flex items-center justify-between">
          <span className="eyebrow text-muted">The context pyramid</span>
          <Glaux size={28} className="lp-float" />
        </div>

        <ol className="mt-5 flex flex-col items-center gap-1.5" aria-label="Memory scopes, from the whole org down to one agent">
          {LEVELS.map((l) => (
            <li key={l.scope} className={cn("flex min-h-10 items-center justify-between gap-2 rounded-lg px-3 py-1.5", l.w, l.cls)}>
              <span className="font-mono text-xs font-medium">{l.scope}</span>
              <span className="truncate text-[0.7rem] opacity-80 sm:text-xs">{l.label}</span>
            </li>
          ))}
        </ol>

        <div aria-hidden className="mt-3 flex justify-between px-1">
          {Array.from({ length: 16 }, (_, i) => (
            <span key={i} className="flex flex-col items-center gap-0.5">
              <span className="lp-dash-y block h-3 w-0.5 text-line-2" />
              <span className={cn("h-2 w-2 rounded-full", i % 5 === 2 ? "bg-amber lp-blink" : "bg-olive")}
                    style={{ animationDelay: `${(i * 0.3) % 2.6}s` }} />
            </span>
          ))}
        </div>
        <div className="mt-1 text-center font-mono text-[0.68rem] text-muted">agents write records; summaries roll up</div>

        <div className="mt-6 border-t border-line pt-5">
          <div className="flex items-center justify-between font-mono text-[0.68rem] text-muted">
            <span>A new agent&apos;s context window</span><span>token budget</span>
          </div>
          <div className="mt-2 flex h-6 w-full overflow-hidden rounded-md border border-line" aria-hidden>
            {LEVELS.map((l) => <span key={l.scope} className={cn("h-full border-r border-card", l.seg, l.grow)} />)}
            <span className="h-full grow-[4] bg-paper-2" />
          </div>
          <div className="mt-2 flex justify-between font-mono text-[0.65rem] text-muted" aria-hidden>
            <span>summaries, top down</span><span>room left for the task</span>
          </div>
        </div>
      </div>
      <figcaption id="pyramid-cap" className="sr-only">
        Memory is kept in five scopes: org, team, run, task and agent. Each higher scope keeps a short cited
        summary of the ones below. A new agent fills its context window with the org, team, run and task
        summaries, then the newest records, and keeps room for its own work.
      </figcaption>
    </figure>
  );
}
