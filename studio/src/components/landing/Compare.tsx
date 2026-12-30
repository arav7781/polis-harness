import { Check, Minus } from "lucide-react";
import { SectionHead } from "./Section";

// Drawn from docs/ENGRAM.md ("Why this is ahead"). The left column is the
// common pattern for memory built around one assistant and one user.
const ROWS: { topic: string; single: string; engram: string }[] = [
  { topic: "Built for", single: "One assistant talking to one user", engram: "Thousands of agents working on one job" },
  { topic: "Shape", single: "A flat list of memories", engram: "Scopes from agent to org, each with a cited summary" },
  { topic: "Getting context", single: "Top few matches", engram: "The best set that fits a token budget, with citations" },
  { topic: "New knowledge", single: "Pulled when asked", engram: "Pulled, or pushed to agents watching for it" },
  { topic: "Two writers at once", single: "Last write usually wins", engram: "Compare-and-set, or merges for counters and sets" },
  { topic: "A crashed agent comes back", single: "Its late write lands", engram: "Refused by its old fencing number" },
  { topic: "Where a memory came from", single: "Often unknown", engram: "Signed by its writer, with the records it came from" },
  { topic: "How much to trust it", single: "Every memory counts the same", engram: "Rises or falls with verified task results" },
  { topic: "Agent replaced mid-task", single: "Context is lost", engram: "A capsule restores the same working set" },
  { topic: "Looking back", single: "Current state only", engram: "Any past moment, from an append-only log" },
];

export function Compare() {
  return (
    <section aria-labelledby="compare-title" className="border-b border-line">
      <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6 sm:py-24">
        <SectionHead
          center
          eyebrow="Compared"
          title={<span id="compare-title">Single-assistant memory vs Engram</span>}
          lead="Most memory layers were made for a personal assistant. Engram starts from what changes when many agents share one memory."
        />

        <div className="mt-12 overflow-x-auto rounded-xl2 border border-line bg-card shadow-card">
          <table className="w-full min-w-[640px] border-collapse text-left text-sm">
            <caption className="sr-only">How typical single-assistant memory compares with Engram</caption>
            <thead>
              <tr className="border-b border-line bg-paper-2/60">
                <th scope="col" className="eyebrow w-[22%] px-5 py-4 font-normal text-muted">Question</th>
                <th scope="col" className="w-[36%] px-5 py-4 font-medium text-ink-2">Single-assistant memory</th>
                <th scope="col" className="px-5 py-4 font-semibold text-ink">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-amber" aria-hidden /> Engram
                  </span>
                </th>
              </tr>
            </thead>
            <tbody>
              {ROWS.map((r) => (
                <tr key={r.topic} className="border-b border-line last:border-0">
                  <th scope="row" className="px-5 py-3.5 font-medium text-ink">{r.topic}</th>
                  <td className="px-5 py-3.5 text-ink-2">
                    <span className="inline-flex items-start gap-2">
                      <Minus className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted" aria-hidden />{r.single}
                    </span>
                  </td>
                  <td className="bg-amber/5 px-5 py-3.5 text-ink">
                    <span className="inline-flex items-start gap-2">
                      <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-olive-2" aria-hidden />{r.engram}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
