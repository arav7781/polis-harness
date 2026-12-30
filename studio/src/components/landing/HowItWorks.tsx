import { Cloud, LineChart, Plug, Users, Workflow } from "lucide-react";
import { SectionHead } from "./Section";

const STEPS = [
  {
    icon: Cloud,
    title: "Deploy the backend where you want",
    body: "Pick your cloud or your own servers in the setup wizard. It writes the config files and the commands to run.",
  },
  {
    icon: Plug,
    title: "Connect your models",
    body: "Add a key for any provider, or point at a local model. Keys are stored on your backend and never sent back to the page.",
  },
  {
    icon: Workflow,
    title: "Draw a flow",
    body: "Drag in agents, swarms, routers, tools, rule checks, memory and approval steps. Join them with lines. That is the whole program.",
  },
  {
    icon: Users,
    title: "Run a swarm of agents",
    body: "One flow can fan out to many agents at once. They claim tasks, share what they learn and hand off cleanly if one crashes.",
  },
  {
    icon: LineChart,
    title: "Review and improve",
    body: "Watch each step live, approve what needs a person, and see which agents and rules passed the verifier.",
  },
];

export function HowItWorks() {
  return (
    <section id="how" aria-labelledby="how-title" className="scroll-mt-20 border-b border-line bg-paper-2/40">
      <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6 sm:py-24">
        <SectionHead
          eyebrow="How it works"
          title={<span id="how-title">From an empty canvas to a working team in five steps</span>}
        />
        <ol className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {STEPS.map((s, i) => (
            <li key={s.title} className="relative flex flex-col rounded-xl2 border border-line bg-card p-5 shadow-card">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs text-muted">{String(i + 1).padStart(2, "0")}</span>
                <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-paper-2 text-plum">
                  <s.icon className="h-4 w-4" aria-hidden />
                </span>
              </div>
              <h3 className="mt-6 text-base font-semibold leading-snug text-ink">{s.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-2">{s.body}</p>
              {i < STEPS.length - 1 && (
                <span aria-hidden className="lp-dash-x absolute -right-4 top-9 hidden h-0.5 w-4 text-line-2 lg:block" />
              )}
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
