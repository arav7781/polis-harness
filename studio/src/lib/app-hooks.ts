// Hooks and formatters for the signed-in app (/app/*) and the setup wizard.
"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { ApiError, getBackend, type BackendConfig } from "./api";

/* ---------- backend config as a React store ---------- */

const listeners = new Set<() => void>();
let cachedRaw: string | null | undefined;
let cachedCfg: BackendConfig | null = null;

function readBackend(): BackendConfig | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem("polis.backend");
  if (raw !== cachedRaw) {
    cachedRaw = raw;
    cachedCfg = getBackend();
  }
  return cachedCfg;
}

/** Call after setBackend() so every component sees the change. */
export function notifyBackendChanged() {
  listeners.forEach((l) => l());
}

function subscribe(cb: () => void) {
  listeners.add(cb);
  const onStorage = (e: StorageEvent) => { if (e.key === "polis.backend") cb(); };
  window.addEventListener("storage", onStorage);
  return () => { listeners.delete(cb); window.removeEventListener("storage", onStorage); };
}

/** The saved backend, or null. `ready` is false during server render and
 *  the first client render, so pages can show a skeleton instead of
 *  flashing the "not connected" card. */
export function useBackend(): { backend: BackendConfig | null; ready: boolean } {
  const backend = useSyncExternalStore(subscribe, readBackend, () => null);
  const ready = useSyncExternalStore(subscribe, () => true, () => false);
  return { backend, ready };
}

/* ---------- data loading ---------- */

export interface Loaded<T> {
  data: T | undefined;
  error: unknown;
  loading: boolean;
  reload: () => void;
  setData: (fn: (d: T | undefined) => T | undefined) => void;
}

/** Runs `fn` on mount and whenever `deps` change. Keeps the last data while
 *  reloading so lists don't flicker. */
export function useLoad<T>(fn: () => Promise<T>, deps: unknown[] = []): Loaded<T> {
  const [data, setDataState] = useState<T | undefined>(undefined);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    let alive = true;
    setLoading(true);
    fnRef.current()
      .then((d) => { if (alive) { setDataState(d); setError(null); } })
      .catch((e) => { if (alive) setError(e); })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick, ...deps]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const setData = useCallback((f: (d: T | undefined) => T | undefined) => setDataState(f), []);
  return { data, error, loading, reload, setData };
}

/** Polls `fn` every `ms` while the tab is visible. */
export function useInterval(fn: () => void, ms: number) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    const id = window.setInterval(() => { if (document.visibilityState === "visible") ref.current(); }, ms);
    return () => window.clearInterval(id);
  }, [ms]);
}

/* ---------- errors in plain words ---------- */

export const CORS_HINT =
  "The browser could not reach the backend. Check the address, that it's running, and that POLIS_STUDIO_ORIGINS includes this site's address.";

export function explainError(e: unknown): string {
  if (e instanceof TypeError) return CORS_HINT;
  if (e instanceof ApiError) {
    if (e.status === 0) return e.message;
    if (e.status === 401) return "The backend did not accept the access token. Check the token in Settings, or paste the one printed when the backend started.";
    if (e.status === 404) return "The backend could not find that. It may have been removed. Go back and try again.";
    if (e.status >= 500) return `The backend hit a problem (${e.message}). Check its logs, then try again.`;
    return e.message || "The request did not work. Try again.";
  }
  if (e instanceof SyntaxError) return "The address answered, but not like a Polis backend. Check that the address points at the backend, not at this Studio site.";
  if (e instanceof Error) return e.message;
  return "Something went wrong. Try again.";
}

/* ---------- formatters ---------- */

/** Backend timestamps are Unix seconds. */
export function toMs(ts: number | null | undefined): number | null {
  if (ts == null) return null;
  return ts < 1e12 ? ts * 1000 : ts;
}

export function timeAgo(ts: number | null | undefined, now = Date.now()): string {
  const ms = toMs(ts);
  if (ms == null) return "never";
  const s = Math.max(0, Math.round((now - ms) / 1000));
  if (s < 45) return "just now";
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  if (d < 30) return `${d} day${d === 1 ? "" : "s"} ago`;
  return new Date(ms).toLocaleDateString();
}

export function dateTime(ts: number | null | undefined): string {
  const ms = toMs(ts);
  return ms == null ? "" : new Date(ms).toLocaleString();
}

export function duration(start: number | null | undefined, end: number | null | undefined, now = Date.now()): string {
  const a = toMs(start);
  if (a == null) return "not started";
  const b = toMs(end) ?? now;
  const s = Math.max(0, (b - a) / 1000);
  if (s < 1) return `${Math.round(s * 1000)} ms`;
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${Math.round(s % 60)} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

export function money(usd: number | null | undefined): string {
  const v = usd ?? 0;
  if (v === 0) return "$0";
  if (v < 0.01) return "<$0.01";
  return `$${v.toFixed(v < 10 ? 2 : 0)}`;
}

export function num(n: number | null | undefined): string {
  return (n ?? 0).toLocaleString("en-US");
}

export function bytes(n: number | null | undefined): string {
  const v = n ?? 0;
  if (v < 1024) return `${v} B`;
  const u = ["KB", "MB", "GB", "TB"];
  let x = v / 1024, i = 0;
  while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
  return `${x.toFixed(x < 10 ? 1 : 0)} ${u[i]}`;
}

export function hostOf(url: string): string {
  try { return new URL(url).host; } catch { return url; }
}

/** Copy text, falling back to a hidden textarea on plain-http pages. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* fall through */ }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

export function downloadText(filename: string, content: string) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename.split("/").pop() || filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
