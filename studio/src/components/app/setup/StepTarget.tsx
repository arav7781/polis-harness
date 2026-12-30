"use client";
import { Boxes, Check, Cloud, Laptop, Server, Terminal } from "lucide-react";
import { Card, cn } from "@/components/ui";
import type { DeployMode, DeployTarget } from "@/lib/deploy";
import { targetGroups, type TargetCard } from "./targets";

const GROUP_ICON: Record<DeployMode, React.ReactNode> = {
  cloud: <Cloud className="h-4 w-4" aria-hidden />,
  onprem: <Server className="h-4 w-4" aria-hidden />,
  local: <Laptop className="h-4 w-4" aria-hidden />,
};

function CardIcon({ c }: { c: TargetCard }) {
  if (c.logo) {
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={`/providers/${c.logo}`} alt="" width={26} height={26} className="h-[26px] w-[26px] object-contain" />;
  }
  const Icon = c.target === "kubernetes" ? Boxes : c.target === "local" ? Laptop : c.target === "docker" ? Server : Terminal;
  return <Icon className="h-6 w-6 text-ink-2" aria-hidden />;
}

export function StepTarget({ mode, target, onPick }: {
  mode: DeployMode | null; target: DeployTarget | null;
  onPick: (mode: DeployMode, target: DeployTarget) => void;
}) {
  return (
    <div className="space-y-8">
      {targetGroups().map((g) => (
        <section key={g.mode} aria-labelledby={`grp-${g.mode}`}>
          <div className="mb-3 flex items-center gap-2">
            <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-paper-2 text-ink-2">{GROUP_ICON[g.mode]}</span>
            <div>
              <h3 id={`grp-${g.mode}`} className="text-sm font-semibold text-ink">{g.title}</h3>
              <p className="text-xs text-muted">{g.body}</p>
            </div>
          </div>
          <div role="radiogroup" aria-labelledby={`grp-${g.mode}`} className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {g.cards.map((c) => {
              const on = mode === c.mode && target === c.target;
              return (
                <button
                  key={c.key} type="button" role="radio" aria-checked={on}
                  onClick={() => onPick(c.mode, c.target)}
                  className="text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber rounded-xl2"
                >
                  <Card className={cn("relative h-full p-4 transition-all hover:-translate-y-0.5 hover:border-line-2",
                    on && "border-ink ring-2 ring-amber")}>
                    {on && (
                      <span className="absolute right-3 top-3 inline-flex h-5 w-5 items-center justify-center rounded-full bg-amber text-ink">
                        <Check className="h-3 w-3" aria-hidden />
                      </span>
                    )}
                    <span className="mb-3 inline-flex h-11 w-11 items-center justify-center rounded-xl border border-line bg-paper">
                      <CardIcon c={c} />
                    </span>
                    <div className="text-sm font-semibold text-ink">{c.title}</div>
                    <p className="mt-1 text-xs leading-relaxed text-muted">{c.body}</p>
                  </Card>
                </button>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
