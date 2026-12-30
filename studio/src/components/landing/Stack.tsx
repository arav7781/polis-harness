import { ProviderLogo } from "@/components/ProviderLogo";
import { cn } from "@/components/ui";
import { SectionHead } from "./Section";

const LAYERS = [
  {
    name: "Studio",
    what: "Draw flows, connect models, watch runs and approve steps. No code needed.",
    parts: ["Flow canvas", "Run view", "Approvals", "Setup wizard"],
    accent: true,
  },
  {
    name: "Flows and agents",
    what: "A planner splits the goal, workers take the tasks, a verifier checks every result.",
    parts: ["Planner", "Workers", "Verifier", "fan_out", "Tools and MCP"],
  },
  {
    name: "Coordination",
    what: "A task board where every claim is a lease with a rising fencing number, made by a signed identity.",
    parts: ["Board", "Leases", "Fencing", "Identities", "CVs"],
  },
  {
    name: "Memory and rules",
    what: "Engram holds what agents learn. Lex holds the business rules they all follow.",
    parts: ["Engram", "Lex", "Capsules", "Provenance"],
  },
] as const;

// Each layer sits a little narrower than the one above, like stacked plates.
const INSET = ["", "sm:mx-3", "sm:mx-6", "sm:mx-9"];

const MODEL_ROW = ["openai", "anthropic", "gemini", "deepseek", "mistral", "qwen", "bedrock", "ollama"];

/** The layered architecture, top to bottom. */
export function Stack() {
  return (
    <section aria-labelledby="stack-title" className="relative overflow-hidden bg-plum text-paper">
      <div aria-hidden className="bg-grid-dark absolute inset-0" />
      <div className="relative mx-auto max-w-6xl px-4 py-20 sm:px-6 sm:py-24">
        <SectionHead
          dark
          eyebrow="The stack"
          title={<span id="stack-title">One studio on top. A harness you can trust underneath.</span>}
          lead="Studio is a thin layer. Everything it does goes through the Polis harness, which is built from plugins you can swap."
        />

        <ol className="relative mt-14 space-y-3">
          {LAYERS.map((l, i) => (
            <li key={l.name}
                className={cn(
                  "relative grid gap-3 rounded-xl2 border p-4 pl-12 sm:grid-cols-[10rem_1fr] sm:items-center sm:gap-x-6 lg:grid-cols-[12rem_1fr_minmax(0,17rem)] sm:p-5 sm:pl-16",
                  INSET[i],
                  "accent" in l && l.accent ? "border-amber/70 bg-plum-2" : "border-paper/15 bg-plum-2/60")}>
              <span className={cn(
                "absolute left-2 top-4 flex h-6 w-6 items-center justify-center rounded-md font-mono text-[0.68rem] sm:left-3 sm:top-1/2 sm:h-7 sm:w-7 sm:-translate-y-1/2",
                "accent" in l && l.accent ? "bg-amber text-ink" : "bg-paper/10 text-paper/80")}>
                {String(i + 1).padStart(2, "0")}
              </span>
              <span className="text-base font-semibold">{l.name}</span>
              <span className="text-sm leading-relaxed text-paper/70">{l.what}</span>
              <span className="flex flex-wrap gap-1.5 sm:col-span-2 lg:col-span-1 lg:justify-end">
                {l.parts.map((p) => (
                  <span key={p} className="rounded-md border border-paper/15 px-2 py-0.5 font-mono text-[0.68rem] text-paper/75">{p}</span>
                ))}
              </span>
            </li>
          ))}
          <li className="relative grid gap-3 rounded-xl2 border border-olive/50 bg-plum-2/40 p-4 pl-12 sm:grid-cols-[10rem_1fr] sm:items-center sm:gap-x-6 lg:grid-cols-[12rem_1fr_minmax(0,17rem)] sm:p-5 sm:pl-16 sm:mx-12">
            <span className="absolute left-2 top-4 flex h-6 w-6 items-center justify-center rounded-md bg-olive font-mono text-[0.68rem] text-ink sm:left-3 sm:top-1/2 sm:h-7 sm:w-7 sm:-translate-y-1/2">05</span>
            <span className="text-base font-semibold">Your models</span>
            <span className="text-sm leading-relaxed text-paper/70">Any provider, hosted or local. Keys stay on your backend.</span>
            <span className="flex flex-wrap gap-1.5 sm:col-span-2 lg:col-span-1 lg:justify-end">
              {MODEL_ROW.map((id) => <ProviderLogo key={id} provider={id} size={14} className="border-paper/10" />)}
            </span>
          </li>
        </ol>
      </div>
    </section>
  );
}
