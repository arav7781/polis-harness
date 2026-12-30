"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { ArrowLeft, ArrowRight, Check, Laptop, RotateCcw } from "lucide-react";
import { Button, Card, cn } from "@/components/ui";
import { Glaux } from "@/components/Glaux";
import { setBackend, type BackendConfig } from "@/lib/api";
import { notifyBackendChanged } from "@/lib/app-hooks";
import { planInputOf, useWizardState, type WizardState } from "./state";
import { StepTarget } from "./StepTarget";
import { StepSize } from "./StepSize";
import { StepConnect } from "./StepConnect";
import { StepDeploy, usePlan } from "./StepDeploy";
import { targetInfo, USING_FALLBACK_TARGETS } from "./targets";

const STEPS = [
  { n: 1, title: "Where should Polis run?", short: "Where", body: "Polis runs on machines you control, so your data and keys never leave them." },
  { n: 2, title: "Choose size and storage", short: "Size", body: "Tell us roughly how much work it will do and where memory should live." },
  { n: 3, title: "Deploy it", short: "Deploy", body: "We made the files for your choices. Follow the steps, then come back here." },
  { n: 4, title: "Connect", short: "Connect", body: "Point Studio at your backend and check that it answers." },
] as const;

function Progress({ step, maxStep, onGo }: { step: number; maxStep: number; onGo: (n: WizardState["step"]) => void }) {
  return (
    <nav aria-label="Setup progress">
      <ol className="flex items-center gap-2 sm:gap-3">
        {STEPS.map((s, i) => {
          const done = s.n < step;
          const here = s.n === step;
          const reachable = s.n <= maxStep;
          return (
            <li key={s.n} className="flex flex-1 items-center gap-2 sm:gap-3">
              <button type="button" disabled={!reachable} onClick={() => onGo(s.n)}
                      aria-current={here ? "step" : undefined}
                      className="flex items-center gap-2 rounded-lg focus-visible:outline-2 focus-visible:outline-amber disabled:cursor-default">
                <span className={cn("flex h-7 w-7 shrink-0 items-center justify-center rounded-full border font-mono text-xs",
                  here && "border-ink bg-ink text-paper",
                  done && "border-amber bg-amber text-ink",
                  !here && !done && "border-line-2 bg-card text-muted")}>
                  {done ? <Check className="h-3.5 w-3.5" aria-hidden /> : s.n}
                </span>
                <span className={cn("hidden text-sm sm:inline", here ? "font-medium text-ink" : "text-muted")}>{s.short}</span>
                <span className="sr-only">{done ? " (done)" : here ? " (current)" : ""}</span>
              </button>
              {i < STEPS.length - 1 && <span aria-hidden className={cn("h-px flex-1", done ? "bg-amber" : "bg-line")} />}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

export function SetupWizard() {
  const router = useRouter();
  const { state, update, go, reset, loaded } = useWizardState();
  const [origin, setOrigin] = useState("");
  useEffect(() => setOrigin(window.location.origin), []);

  // Plan only on the deploy step; a fresh plan also prefills the connect step.
  const input = state.step === 3 && origin ? planInputOf(state, origin) : null;
  const { plan, error } = usePlan(input, state.plan,
    (p) => update({ plan: p, url: p.plan.backendUrl, token: p.plan.token }));

  const maxStep = !state.target ? 1 : !state.storage ? 2 : state.plan ? 4 : 3;
  const meta = STEPS[state.step - 1];

  function useLocal() {
    update({ mode: "local", target: "local", storage: "local", url: "http://localhost:8080", token: state.token });
    go(4);
  }

  function save(cfg: BackendConfig) {
    setBackend(cfg);
    notifyBackendChanged();
    router.push("/app");
  }

  const canNext =
    (state.step === 1 && !!state.target) ||
    (state.step === 2 && !!state.storage) ||
    (state.step === 3 && !!plan);

  return (
    <div className="min-h-screen bg-paper">
      <header className="border-b border-line bg-card/70 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between px-4">
          <Link href="/" className="flex items-center gap-2 rounded-lg focus-visible:outline-2 focus-visible:outline-amber">
            <Glaux size={28} />
            <span className="text-sm font-semibold text-ink">Polis Studio</span>
          </Link>
          <div className="flex items-center gap-2">
            {loaded && state.step > 1 && (
              <Button variant="ghost" size="sm" onClick={() => { reset(); window.history.replaceState(null, "", "#step-1"); }}>
                <RotateCcw className="h-3.5 w-3.5" aria-hidden /> Start over
              </Button>
            )}
            <Link href="/app" className="text-sm text-muted hover:text-ink">Skip to Studio</Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-8 sm:py-12">
        {!loaded ? (
          <div className="space-y-4" role="status" aria-label="Loading setup">
            <div className="h-8 w-2/3 animate-pulse rounded-lg bg-paper-2" />
            <div className="h-72 animate-pulse rounded-xl2 bg-paper-2" />
          </div>
        ) : (
          <>
            <Progress step={state.step} maxStep={maxStep} onGo={go} />

            <div className="mt-8 flex flex-col gap-6 lg:flex-row lg:items-start">
              <div className="min-w-0 flex-1">
                <div className="eyebrow mb-2 text-muted">Step {state.step} of 4</div>
                <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-3xl">{meta.title}</h1>
                <p className="mt-1.5 max-w-2xl text-sm text-muted">{meta.body}</p>
                {state.step >= 2 && state.target && (
                  <p className="mt-2 text-xs text-ink-2">
                    Running on <span className="font-medium">{targetInfo(state.target).name}</span>
                    {state.mode === "onprem" ? " (your own servers)" : state.mode === "cloud" ? " (your cloud)" : ""}.
                  </p>
                )}

                <div className="mt-6">
                  {state.step === 1 && (
                    <>
                      <StepTarget mode={state.mode} target={state.target} onPick={(mode, target) => {
                        const t = targetInfo(target);
                        update({ mode, target, storage: t.storage[0], region: t.regions?.[0] ?? "", bucket: "", plan: null, url: "", token: "" });
                      }} />
                      {USING_FALLBACK_TARGETS && (
                        <p className="mt-4 text-xs text-muted">Showing the built-in list of places to run.</p>
                      )}
                    </>
                  )}
                  {state.step === 2 && <StepSize state={state} update={update} />}
                  {state.step === 3 && <StepDeploy plan={plan} error={error} />}
                  {state.step === 4 && (
                    <StepConnect url={state.url} token={state.token} mode={state.mode ?? undefined} target={state.target ?? undefined}
                                 onChange={(p) => update(p)} onSave={save} />
                  )}
                </div>

                <div className="mt-10 flex items-center justify-between border-t border-line pt-6">
                  <Button variant="secondary" onClick={() => go((state.step - 1) as WizardState["step"])} disabled={state.step === 1}>
                    <ArrowLeft className="h-4 w-4" aria-hidden /> Back
                  </Button>
                  {state.step < 4 && (
                    <Button onClick={() => go((state.step + 1) as WizardState["step"])} disabled={!canNext}>
                      {state.step === 3 ? "I've deployed it" : "Next"} <ArrowRight className="h-4 w-4" aria-hidden />
                    </Button>
                  )}
                </div>
              </div>

              {(state.step === 1 || state.step === 4) && (
                <aside className="lg:w-72 lg:shrink-0">
                  <Card className="bg-grid p-5">
                    <div className="flex items-center gap-2">
                      <Laptop className="h-4 w-4 text-ink-2" aria-hidden />
                      <h2 className="text-sm font-semibold text-ink">Already running Polis?</h2>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-muted">
                      If the backend is already running on this computer, connect to it directly. It prints the
                      access token when it starts.
                    </p>
                    <Button variant="secondary" size="sm" className="mt-3 w-full" onClick={useLocal}>Use local backend</Button>
                    {state.step === 1 && (
                      <button type="button" onClick={() => { update({ url: "", token: "" }); go(4); }}
                              className="mt-2 w-full text-center text-xs text-muted underline-offset-2 hover:text-ink hover:underline">
                        I have a backend somewhere else
                      </button>
                    )}
                  </Card>
                </aside>
              )}
            </div>
          </>
        )}
      </main>
    </div>
  );
}
