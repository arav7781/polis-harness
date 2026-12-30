"use client";
import { useEffect, useId, useState } from "react";
import { Download, Eye, EyeOff, FileCode2, KeyRound, ShieldAlert } from "lucide-react";
import { Button, Card, cn } from "@/components/ui";
import { CodeLine, CopyButton } from "@/components/app/common";
import { downloadText } from "@/lib/app-hooks";
import { planDeployment, type DeployPlan, type DeployPlanInput } from "@/lib/deploy";

/** A token we make ourselves if the planner returns none. */
function makeToken() {
  const a = new Uint8Array(24);
  crypto.getRandomValues(a);
  return "pst_" + Array.from(a, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function usePlan(input: DeployPlanInput | null, saved: { key: string; plan: DeployPlan } | null,
                        save: (p: { key: string; plan: DeployPlan }) => void) {
  const key = input ? JSON.stringify(input) : "";
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!input || (saved && saved.key === key)) return;
    try {
      const plan = planDeployment(input);
      save({ key, plan: { ...plan, token: plan.token || makeToken() } });
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "We could not make the deployment files.");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { plan: saved && saved.key === key ? saved.plan : null, error };
}

export function StepDeploy({ plan, error }: { plan: DeployPlan | null; error: string | null }) {
  const [tab, setTab] = useState(0);
  const [showToken, setShowToken] = useState(false);
  const tabsId = useId();

  if (error) {
    return (
      <div role="alert" className="rounded-xl2 border border-rose/30 bg-rose/5 p-4 text-sm text-ink-2">
        We could not make the deployment files: {error}. Go back, check your choices, and try again.
      </div>
    );
  }
  if (!plan) return <div className="h-64 animate-pulse rounded-xl2 bg-paper-2" role="status" aria-label="Preparing files" />;

  const files = plan.files;
  const current = files[Math.min(tab, Math.max(0, files.length - 1))];

  return (
    <div className="space-y-8">
      <section aria-labelledby="token-h">
        <Card className="border-amber/50 bg-amber/10 p-4">
          <div className="flex items-start gap-3">
            <KeyRound className="mt-0.5 h-5 w-5 shrink-0 text-amber-2" aria-hidden />
            <div className="min-w-0 flex-1">
              <h3 id="token-h" className="text-sm font-semibold text-ink">Your access token</h3>
              <p className="mt-0.5 text-xs text-ink-2">
                The backend only answers people who have this token. It is already in the files below.
              </p>
              <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-center">
                <code className="min-w-0 flex-1 truncate rounded-lg border border-line bg-card px-3 py-2 font-mono text-xs text-ink">
                  {showToken ? plan.token : plan.token.replace(/./g, "•").slice(0, 40)}
                </code>
                <div className="flex gap-2">
                  <Button variant="secondary" size="sm" onClick={() => setShowToken((v) => !v)}
                          aria-label={showToken ? "Hide token" : "Show token"}>
                    {showToken ? <EyeOff className="h-3.5 w-3.5" aria-hidden /> : <Eye className="h-3.5 w-3.5" aria-hidden />}
                    {showToken ? "Hide" : "Show"}
                  </Button>
                  <CopyButton text={plan.token} label="Copy token" />
                </div>
              </div>
              <p className="mt-3 flex items-start gap-1.5 text-xs font-medium text-ink">
                <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose" aria-hidden />
                Keep it private, like a password. Anyone with it can use your agents and read their memory.
                Store it in your password manager now.
              </p>
            </div>
          </div>
        </Card>
      </section>

      <section aria-labelledby="files-h">
        <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
          <div>
            <h3 id="files-h" className="text-sm font-semibold text-ink">Files to deploy</h3>
            <p className="text-xs text-muted">Made for your choices. Save them in one folder on the machine you deploy from.</p>
          </div>
          {files.length > 1 && (
            <Button variant="secondary" size="sm" onClick={() => files.forEach((f, i) => setTimeout(() => downloadText(f.path, f.content), i * 250))}>
              <Download className="h-3.5 w-3.5" aria-hidden /> Download all ({files.length})
            </Button>
          )}
        </div>
        {files.length === 0 ? (
          <div className="rounded-xl2 border border-dashed border-line-2 bg-paper-2/50 p-6 text-sm text-muted">
            The file generator for this target isn&apos;t ready in this version of Studio yet. You can still follow the steps
            below, or pick &quot;Just this computer&quot; to try Polis now.
          </div>
        ) : (
          <Card className="overflow-hidden">
            <div role="tablist" aria-label="Deployment files" className="flex gap-1 overflow-x-auto border-b border-line bg-paper px-2 pt-2">
              {files.map((f, i) => (
                <button key={f.path} role="tab" id={`${tabsId}-t${i}`} aria-selected={i === tab} aria-controls={`${tabsId}-p`}
                        tabIndex={i === tab ? 0 : -1}
                        onClick={() => setTab(i)}
                        onKeyDown={(e) => {
                          if (e.key === "ArrowRight") setTab((i + 1) % files.length);
                          if (e.key === "ArrowLeft") setTab((i - 1 + files.length) % files.length);
                        }}
                        className={cn("flex shrink-0 items-center gap-1.5 rounded-t-lg border border-b-0 px-3 py-2 font-mono text-xs",
                          "focus-visible:outline-2 focus-visible:outline-amber",
                          i === tab ? "border-line bg-card text-ink" : "border-transparent text-muted hover:text-ink")}>
                  <FileCode2 className="h-3.5 w-3.5" aria-hidden /> {f.path}
                </button>
              ))}
            </div>
            {current && (
              <div role="tabpanel" id={`${tabsId}-p`} aria-labelledby={`${tabsId}-t${tab}`}>
                <div className="flex items-center justify-between gap-2 border-b border-line px-3 py-2">
                  <span className="text-xs text-muted">{current.language.toUpperCase()} · {current.content.split("\n").length} lines</span>
                  <div className="flex gap-2">
                    <CopyButton text={current.content} />
                    <Button variant="secondary" size="sm" onClick={() => downloadText(current.path, current.content)}>
                      <Download className="h-3.5 w-3.5" aria-hidden /> Download
                    </Button>
                  </div>
                </div>
                <pre tabIndex={0} aria-label={`Contents of ${current.path}`}
                     className="max-h-[420px] overflow-auto bg-plum p-4 font-mono text-xs leading-relaxed text-paper">
                  {current.content}
                </pre>
              </div>
            )}
          </Card>
        )}
      </section>

      {plan.steps.length > 0 && (
        <section aria-labelledby="steps-h">
          <h3 id="steps-h" className="mb-3 text-sm font-semibold text-ink">Steps</h3>
          <ol className="space-y-4">
            {plan.steps.map((s, i) => (
              <li key={i} className="flex gap-3">
                <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-ink font-mono text-xs text-paper" aria-hidden>
                  {i + 1}
                </span>
                <div className="min-w-0 flex-1 space-y-2">
                  <div className="pt-1 text-sm font-medium text-ink"><span className="sr-only">Step {i + 1}: </span>{s.title}</div>
                  {s.command && <CodeLine text={s.command} />}
                  {s.note && <p className="text-xs text-muted">{s.note}</p>}
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}
    </div>
  );
}
