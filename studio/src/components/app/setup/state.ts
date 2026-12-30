"use client";
// Wizard state, kept in localStorage (choices) and the URL hash (step), so a
// refresh never loses progress.
import { useCallback, useEffect, useState } from "react";
import type { DeployMode, DeployPlan, DeployPlanInput, DeployTarget, StorageKind } from "@/lib/deploy";

export interface WizardState {
  step: 1 | 2 | 3 | 4;
  mode: DeployMode | null;
  target: DeployTarget | null;
  size: DeployPlanInput["size"];
  storage: StorageKind | null;
  bucket: string;
  region: string;
  domain: string;
  tls: boolean;
  plan: { key: string; plan: DeployPlan } | null;
  url: string;
  token: string;
}

export const INITIAL: WizardState = {
  step: 1, mode: null, target: null, size: "small", storage: null, bucket: "", region: "",
  domain: "", tls: true, plan: null, url: "", token: "",
};

const KEY = "polis.setup";

function stepFromHash(): WizardState["step"] | null {
  const m = /step-([1-4])/.exec(window.location.hash);
  return m ? (Number(m[1]) as WizardState["step"]) : null;
}

export function useWizardState() {
  const [state, setState] = useState<WizardState>(INITIAL);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let saved: Partial<WizardState> = {};
    try { saved = JSON.parse(window.localStorage.getItem(KEY) || "{}"); } catch { /* ignore */ }
    const merged: WizardState = { ...INITIAL, ...saved };
    const hashStep = stepFromHash();
    if (hashStep) merged.step = hashStep;
    // Never land on a step whose earlier choices are missing.
    if ((merged.step === 2 || merged.step === 3) && !merged.target) merged.step = 1;
    if (merged.step === 3 && !merged.storage) merged.step = 2;
    setState(merged);
    setLoaded(true);
    const onHash = () => {
      const s = stepFromHash();
      if (s) setState((p) => (p.step === s ? p : { ...p, step: s }));
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    if (!loaded) return;
    window.localStorage.setItem(KEY, JSON.stringify(state));
    const want = `#step-${state.step}`;
    if (window.location.hash !== want) window.history.replaceState(null, "", want);
  }, [state, loaded]);

  const update = useCallback((patch: Partial<WizardState>) => setState((p) => ({ ...p, ...patch })), []);
  const go = useCallback((step: WizardState["step"]) => {
    setState((p) => ({ ...p, step }));
    window.history.pushState(null, "", `#step-${step}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);
  const reset = useCallback(() => {
    window.localStorage.removeItem(KEY);
    setState(INITIAL);
  }, []);

  return { state, update, go, reset, loaded };
}

export function planInputOf(s: WizardState, origin: string): DeployPlanInput | null {
  if (!s.target || !s.storage) return null;
  return {
    target: s.target,
    region: s.region || undefined,
    size: s.size,
    storage: s.storage,
    bucket: s.storage !== "local" ? s.bucket.trim() || undefined : undefined,
    domain: s.domain.trim() || undefined,
    tls: s.tls && !!s.domain.trim(),
    allowedOrigin: origin,
  };
}
