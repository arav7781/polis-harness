"use client";
// The live view of one run: status, per-step progress, approvals, outputs and
// the event timeline. Used in the builder's run drawer (compact) and on the
// run detail page (full).
import * as React from "react";
import {
  Ban, Bot, Check, ChevronRight, CircleCheck, CircleDashed, CircleX, Clock, Coins, Hourglass, LoaderCircle,
  SkipForward, Sparkles, UserCheck,
} from "lucide-react";
import { api, ApiError, streamRun } from "@/lib/api";
import type { Approval, Flow, NodeState, NodeType, Run, RunEvent } from "@/lib/types";
import {
  compact as compactNum, describeEvent, duration, EVENT_GROUPS, eventGroup, eventTone, foldEvents, formatValue,
  isLive, money, nodeName, nodeStatus, runStatus, spanMs, timeOfDay, type EventGroup, type NodeRef, type Tone,
} from "@/lib/flow-run";
import { NODE_META } from "@/lib/flow-meta";
import { NodeTypeTile } from "@/components/flow/icons";
import { Badge, Button, Card, cn, Eyebrow, Input } from "@/components/ui";

const MAX_EVENTS = 5000;
const POLL_MS = 1500;
const QUIET_MS = 3000;
const REFRESH_MS = 3000;

export function RunView({ runId, compact = false, flow: flowProp, onRun }: {
  runId: string;
  compact?: boolean;
  /** The flow, when the caller already has it (saves a request). */
  flow?: Flow | null;
  /** Called whenever the run record changes, e.g. to paint node status on a canvas. */
  onRun?: (run: Run) => void;
}) {
  const [run, setRun] = React.useState<Run | null>(null);
  const [events, setEvents] = React.useState<RunEvent[]>([]);
  const [flow, setFlow] = React.useState<Flow | null>(flowProp ?? null);
  const [error, setError] = React.useState("");
  const [now, setNow] = React.useState(() => Date.now());
  const lastSeq = React.useRef(0);
  const lastSseAt = React.useRef(0);
  const needRefresh = React.useRef(false);
  const lastRefresh = React.useRef(0);

  const live = run ? isLive(run.status) : false;

  const addEvents = React.useCallback((batch: RunEvent[]) => {
    const fresh = batch.filter((e) => e.seq > lastSeq.current).sort((a, b) => a.seq - b.seq);
    if (!fresh.length) return;
    lastSeq.current = fresh[fresh.length - 1].seq;
    needRefresh.current = true;
    setEvents((prev) => {
      const next = prev.concat(fresh);
      return next.length > MAX_EVENTS ? next.slice(next.length - MAX_EVENTS) : next;
    });
  }, []);

  const refresh = React.useCallback(async () => {
    lastRefresh.current = Date.now();
    needRefresh.current = false;
    try {
      const r = await api.run(runId);
      setRun(r);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not load this run.");
    }
  }, [runId]);

  // First load.
  React.useEffect(() => {
    let alive = true;
    lastSeq.current = 0;
    setEvents([]);
    setRun(null);
    setError("");
    (async () => {
      try {
        const [r, evs] = await Promise.all([api.run(runId), api.events(runId, 0).catch(() => [] as RunEvent[])]);
        if (!alive) return;
        setRun(r);
        addEvents(evs);
      } catch (e) {
        if (alive) setError(e instanceof ApiError ? e.message : "Could not load this run.");
      }
    })();
    return () => { alive = false; };
  }, [runId, addEvents]);

  React.useEffect(() => { if (flowProp) setFlow(flowProp); }, [flowProp]);
  React.useEffect(() => {
    if (flowProp || !run?.flow_id || flow?.id === run.flow_id) return;
    api.flow(run.flow_id).then(setFlow).catch(() => {});
  }, [run?.flow_id, flowProp, flow?.id]);

  React.useEffect(() => { if (run) onRun?.(run); }, [run, onRun]);

  // Live updates: server-sent events, with polling whenever the stream goes quiet
  // (which also covers a stream that failed to connect).
  React.useEffect(() => {
    if (!live) return;
    lastSseAt.current = Date.now();
    const stop = streamRun(runId, (e) => {
      lastSseAt.current = Date.now();
      addEvents([e]);
      if (e.type === "run.finished" || e.type.startsWith("approval.")) void refresh();
    }, lastSeq.current);
    let busy = false;
    const timer = window.setInterval(async () => {
      if (busy) return;
      busy = true;
      try {
        const t = Date.now();
        // The stream has been silent (or never connected): poll for events.
        if (t - lastSseAt.current > QUIET_MS) {
          const evs = await api.events(runId, lastSeq.current).catch(() => [] as RunEvent[]);
          addEvents(evs);
        }
        if (needRefresh.current || t - lastRefresh.current > REFRESH_MS) await refresh();
      } finally {
        busy = false;
      }
    }, POLL_MS);
    return () => { stop(); window.clearInterval(timer); };
  }, [live, runId, addEvents, refresh]);

  // Ticking clock for live durations.
  React.useEffect(() => {
    if (!live) return;
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [live]);

  const nodeRefs = React.useMemo<Record<string, NodeRef>>(() => {
    const m: Record<string, NodeRef> = {};
    for (const n of flow?.nodes ?? []) m[n.id] = { label: n.label, type: n.type };
    return m;
  }, [flow]);

  if (error && !run) {
    return <div role="alert" className="rounded-xl border border-rose/30 bg-rose/10 p-4 text-sm text-rose">{error}</div>;
  }
  if (!run) {
    return (
      <div className="flex items-center gap-2 p-4 text-sm text-muted" aria-live="polite">
        <LoaderCircle className="size-4 animate-spin" /> Loading run
      </div>
    );
  }

  return (
    <div className={cn("flex flex-col", compact ? "gap-4" : "gap-6")}>
      <RunHeader run={run} flow={flow} compact={compact} now={now} onRun={setRun} />
      {error && <div role="alert" className="rounded-xl border border-rose/30 bg-rose/10 px-3 py-2 text-sm text-rose">{error}</div>}
      <Approvals run={run} nodes={nodeRefs} onRun={setRun} />
      <div className={cn("grid gap-4", compact ? "xl:grid-cols-2" : "lg:grid-cols-[1.15fr_1fr] lg:gap-6")}>
        <div className="flex min-w-0 flex-col gap-4">
          <NodeProgress run={run} flow={flow} compact={compact} now={now} />
          <Outputs run={run} />
        </div>
        <Timeline events={events} nodes={nodeRefs} compact={compact} live={live} />
      </div>
    </div>
  );
}

// -- header -------------------------------------------------------------------------

function RunHeader({ run, flow, compact, now, onRun }: {
  run: Run; flow: Flow | null; compact: boolean; now: number; onRun: (r: Run) => void;
}) {
  const st = runStatus(run.status);
  const live = isLive(run.status);
  const [cancelling, setCancelling] = React.useState(false);
  const [err, setErr] = React.useState("");
  const ms = spanMs(run.started_at ?? run.created_at, run.finished_at, now);

  async function cancel() {
    setCancelling(true);
    setErr("");
    try {
      onRun(await api.cancelRun(run.id));
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "Could not cancel the run.");
    } finally {
      setCancelling(false);
    }
  }

  const stats: { icon: React.ReactNode; label: string; value: string }[] = [
    { icon: <Clock className="size-3.5" />, label: "Time", value: ms == null ? "Not started" : duration(ms) },
    { icon: <Bot className="size-3.5" />, label: "Agents", value: (run.agents_spawned ?? 0).toLocaleString() },
    { icon: <Sparkles className="size-3.5" />, label: "Tokens", value: compactNum(run.tokens ?? 0) },
    { icon: <Coins className="size-3.5" />, label: "Cost", value: money(run.cost_usd ?? 0) },
  ];

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <StatusBadge tone={st.tone} live={live} label={st.label} />
        <div className="min-w-0 flex-1">
          {!compact && <Eyebrow>Run {run.id.slice(0, 8)}</Eyebrow>}
          <div className={cn("truncate font-semibold", compact ? "text-sm" : "text-xl")}>
            {flow ? flow.name : "Run"}
            <span className="ml-2 text-xs font-normal text-muted">version {run.flow_version}</span>
          </div>
        </div>
        {live && (
          <Button variant="secondary" size="sm" onClick={cancel} disabled={cancelling} aria-label="Cancel this run">
            {cancelling ? <LoaderCircle className="size-4 animate-spin" /> : <Ban className="size-4" />} Cancel run
          </Button>
        )}
      </div>
      <dl className={cn("grid grid-cols-2 gap-2 sm:grid-cols-4", compact && "gap-1.5")}>
        {stats.map((s) => (
          <div key={s.label} className={cn("rounded-xl border border-line bg-paper-2/50", compact ? "px-3 py-1.5" : "px-4 py-3")}>
            <dt className="flex items-center gap-1.5 text-xs text-muted">{s.icon}{s.label}</dt>
            <dd className={cn("font-semibold tabular-nums", compact ? "text-sm" : "text-lg")}>{s.value}</dd>
          </div>
        ))}
      </dl>
      {run.error && <p role="alert" className="rounded-xl border border-rose/30 bg-rose/10 px-3 py-2 text-sm text-rose">{run.error}</p>}
      {err && <p role="alert" className="text-sm text-rose">{err}</p>}
    </div>
  );
}

function StatusBadge({ tone, live, label }: { tone: Tone; live: boolean; label: string }) {
  return (
    <Badge tone={tone} className="h-7 px-3 text-sm" aria-live="polite">
      {live && <span className="relative flex size-2"><span className="absolute inline-flex size-full animate-ping rounded-full bg-current opacity-60" /><span className="relative inline-flex size-2 rounded-full bg-current" /></span>}
      {label}
    </Badge>
  );
}

// -- approvals -------------------------------------------------------------------

function Approvals({ run, nodes, onRun }: { run: Run; nodes: Record<string, NodeRef>; onRun: (r: Run) => void }) {
  const all = run.approvals ?? [];
  const pending = all.filter((a) => a.status === "pending");
  const done = all.filter((a) => a.status !== "pending");
  if (!all.length) return null;
  return (
    <section aria-label="Approvals" className="flex flex-col gap-2">
      {pending.map((a) => <ApprovalCard key={a.id} runId={run.id} approval={a} nodes={nodes} onRun={onRun} />)}
      {done.length > 0 && (
        <ul className="flex flex-col gap-1 text-sm text-ink-2">
          {done.map((a) => (
            <li key={a.id} className="flex items-center gap-2">
              {a.status === "approved" ? <CircleCheck className="size-4 text-olive-2" /> : <CircleX className="size-4 text-rose" />}
              <span>{nodeName(a.node_id, nodes)} was {a.status}{a.decided_by ? ` by ${a.decided_by}` : ""}{a.note ? `: ${a.note}` : ""}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function ApprovalCard({ runId, approval, nodes, onRun }: {
  runId: string; approval: Approval; nodes: Record<string, NodeRef>; onRun: (r: Run) => void;
}) {
  const [note, setNote] = React.useState("");
  const [busy, setBusy] = React.useState<"" | "approve" | "reject">("");
  const [err, setErr] = React.useState("");
  const noteId = React.useId();

  async function decide(d: "approve" | "reject") {
    setBusy(d);
    setErr("");
    try {
      onRun(await api.decide(runId, approval.id, d, note));
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "Could not send your decision.");
    } finally {
      setBusy("");
    }
  }

  return (
    <div className="rounded-xl border border-amber/50 bg-amber/10 p-4" role="group" aria-label="Approval needed">
      <div className="flex items-start gap-3">
        <span className="mt-0.5 rounded-lg bg-amber p-1.5 text-ink"><UserCheck className="size-4" /></span>
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold">Your approval is needed</div>
          <div className="text-xs text-muted">{nodeName(approval.node_id, nodes)}</div>
          <p className="mt-2 whitespace-pre-wrap text-sm text-ink">{approval.message || "Please review before the run goes on."}</p>
          <label htmlFor={noteId} className="mt-3 mb-1 block text-xs font-medium text-ink-2">Note (optional)</label>
          <Input id={noteId} value={note} onChange={(e) => setNote(e.target.value)} placeholder="Why you approved or rejected" className="h-9 bg-card" />
          <div className="mt-3 flex flex-wrap gap-2">
            <Button size="sm" onClick={() => decide("approve")} disabled={!!busy}>
              {busy === "approve" ? <LoaderCircle className="size-4 animate-spin" /> : <Check className="size-4" />} Approve
            </Button>
            <Button size="sm" variant="secondary" onClick={() => decide("reject")} disabled={!!busy}>
              {busy === "reject" ? <LoaderCircle className="size-4 animate-spin" /> : <CircleX className="size-4" />} Reject
            </Button>
          </div>
          {err && <p role="alert" className="mt-2 text-sm text-rose">{err}</p>}
        </div>
      </div>
    </div>
  );
}

// -- node progress ------------------------------------------------------------------

export function NodeStatusIcon({ status, className }: { status: string; className?: string }) {
  const c = cn("size-4 shrink-0", className);
  switch (status) {
    case "running": return <LoaderCircle className={cn(c, "animate-spin text-amber-2")} aria-label="Running" />;
    case "succeeded": return <CircleCheck className={cn(c, "text-olive-2")} aria-label="Done" />;
    case "failed": return <CircleX className={cn(c, "text-rose")} aria-label="Failed" />;
    case "waiting": return <Hourglass className={cn(c, "text-amber-2")} aria-label="Waiting" />;
    case "skipped": return <SkipForward className={cn(c, "text-muted")} aria-label="Skipped" />;
    case "cancelled": return <Ban className={cn(c, "text-muted")} aria-label="Cancelled" />;
    default: return <CircleDashed className={cn(c, "text-line-2")} aria-label="Not started" />;
  }
}

function NodeProgress({ run, flow, compact, now }: { run: Run; flow: Flow | null; compact: boolean; now: number }) {
  const states = run.nodes ?? {};
  const order = React.useMemo(() => {
    const ids = flow ? flow.nodes.map((n) => n.id).filter((id) => id in states) : [];
    for (const id of Object.keys(states)) if (!ids.includes(id)) ids.push(id);
    return ids;
  }, [flow, states]);
  const byId = React.useMemo(() => new Map((flow?.nodes ?? []).map((n) => [n.id, n])), [flow]);
  const done = order.filter((id) => ["succeeded", "skipped"].includes(states[id]?.status)).length;

  return (
    <Card className="overflow-hidden">
      <div className="flex items-center justify-between border-b border-line px-4 py-2.5">
        <h3 className="text-sm font-semibold">Steps</h3>
        <span className="text-xs text-muted">{done} of {order.length} done</span>
      </div>
      {order.length ? (
        <ul className={cn("divide-y divide-line", compact && "max-h-80 overflow-y-auto")}>
          {order.map((id) => {
            const n = byId.get(id);
            return <NodeRow key={id} id={id} label={n?.label || id} type={n?.type} state={states[id]} now={now} />;
          })}
        </ul>
      ) : (
        <p className="px-4 py-6 text-center text-sm text-muted">No steps have started yet.</p>
      )}
    </Card>
  );
}

function NodeRow({ id, label, type, state, now }: { id: string; label: string; type?: NodeType; state: NodeState; now: number }) {
  const [open, setOpen] = React.useState(false);
  const st = nodeStatus(state.status);
  const ms = spanMs(state.started_at, state.finished_at, now);
  const out = formatValue(state.output);
  const hasDetail = !!out.text || !!state.error;
  const panelId = `node-${id}-detail`;
  return (
    <li>
      <button type="button" onClick={() => hasDetail && setOpen(!open)} aria-expanded={hasDetail ? open : undefined}
              aria-controls={hasDetail ? panelId : undefined} disabled={!hasDetail}
              className="flex w-full items-center gap-3 px-4 py-2.5 text-left hover:bg-paper-2/60 disabled:cursor-default disabled:hover:bg-transparent focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-amber">
        <NodeStatusIcon status={state.status} />
        {type && <NodeTypeTile type={type} size={22} />}
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium">{label}</div>
          <div className="text-xs text-muted">
            {type ? NODE_META[type].title : "Step"} · {st.label}
            {state.agents > 0 && ` · ${state.agents.toLocaleString()} agent${state.agents === 1 ? "" : "s"}`}
            {ms != null && ` · ${duration(ms)}`}
            {state.tokens > 0 && ` · ${compactNum(state.tokens)} tokens`}
          </div>
        </div>
        {hasDetail && <ChevronRight className={cn("size-4 text-muted transition-transform", open && "rotate-90")} aria-hidden />}
      </button>
      {open && hasDetail && (
        <div id={panelId} className="px-4 pb-3">
          {state.error && <p className="mb-2 rounded-lg bg-rose/10 px-3 py-2 text-sm text-rose">{state.error}</p>}
          {out.text && <ValueBlock text={out.text} json={out.json} />}
        </div>
      )}
    </li>
  );
}

function ValueBlock({ text, json }: { text: string; json: boolean }) {
  return (
    <pre className={cn("max-h-72 overflow-auto rounded-lg border border-line bg-paper-2/60 p-3 text-xs leading-relaxed text-ink",
      json ? "font-mono" : "whitespace-pre-wrap font-sans text-sm")}>{text}</pre>
  );
}

// -- outputs -----------------------------------------------------------------------

function Outputs({ run }: { run: Run }) {
  const entries = Object.entries(run.outputs ?? {});
  if (!entries.length) return null;
  return (
    <Card className="overflow-hidden">
      <div className="border-b border-line px-4 py-2.5"><h3 className="text-sm font-semibold">Results</h3></div>
      <div className="flex flex-col gap-3 p-4">
        {entries.map(([k, v]) => {
          const f = formatValue(v);
          return (
            <div key={k}>
              <div className="mb-1 text-xs font-medium text-ink-2">{k}</div>
              <ValueBlock text={f.text || "(empty)"} json={f.json} />
            </div>
          );
        })}
      </div>
    </Card>
  );
}

// -- timeline ------------------------------------------------------------------------

const PAGE = 150;

function Timeline({ events, nodes, compact, live }: { events: RunEvent[]; nodes: Record<string, NodeRef>; compact: boolean; live: boolean }) {
  const [filter, setFilter] = React.useState<EventGroup | "all">("all");
  const [limit, setLimit] = React.useState(PAGE);
  const counts = React.useMemo(() => {
    const c: Record<string, number> = { all: events.length };
    for (const e of events) c[eventGroup(e.type)] = (c[eventGroup(e.type)] ?? 0) + 1;
    return c;
  }, [events]);
  const folded = React.useMemo(() => {
    const list = filter === "all" ? events : events.filter((e) => eventGroup(e.type) === filter);
    return foldEvents(list).reverse();
  }, [events, filter]);
  const shown = folded.slice(0, limit);

  return (
    <Card className="flex min-w-0 flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-2.5">
        <h3 className="text-sm font-semibold">What happened</h3>
        {live && <span className="text-xs text-muted" aria-live="polite">Updating live</span>}
      </div>
      <div className="flex flex-wrap gap-1.5 border-b border-line px-4 py-2" role="radiogroup" aria-label="Show events of type">
        {EVENT_GROUPS.filter((g) => g.id === "all" || counts[g.id]).map((g) => (
          <button key={g.id} type="button" role="radio" aria-checked={filter === g.id}
                  onClick={() => { setFilter(g.id); setLimit(PAGE); }}
                  className={cn("rounded-full border px-2.5 py-0.5 text-xs transition-colors focus-visible:outline-2 focus-visible:outline-amber",
                    filter === g.id ? "border-ink bg-ink text-paper" : "border-line bg-card text-ink-2 hover:border-line-2")}>
            {g.label} <span className="tabular-nums opacity-70">{counts[g.id] ?? 0}</span>
          </button>
        ))}
      </div>
      {shown.length ? (
        <ol className={cn("flex flex-col overflow-y-auto px-4 py-2", compact ? "max-h-80" : "max-h-[640px]")} aria-label="Events, newest first">
          {shown.map(({ event, count, key }) => (
            <li key={key} className="flex gap-3 py-1.5 text-sm">
              <time className="w-16 shrink-0 pt-px font-mono text-[11px] text-muted tabular-nums">{timeOfDay(event.ts)}</time>
              <span className={cn("mt-1.5 size-2 shrink-0 rounded-full", DOT[eventTone(event.type)])} aria-hidden />
              <span className="min-w-0 flex-1 break-words text-ink-2">{describeEvent(event, nodes, count)}</span>
            </li>
          ))}
          {folded.length > limit && (
            <li className="py-2">
              <Button variant="ghost" size="sm" onClick={() => setLimit(limit + PAGE)}>Show older events</Button>
            </li>
          )}
        </ol>
      ) : (
        <p className="px-4 py-6 text-center text-sm text-muted">{events.length ? "Nothing of this type yet." : "No events yet."}</p>
      )}
    </Card>
  );
}

const DOT: Record<Tone, string> = {
  neutral: "bg-line-2",
  ok: "bg-olive",
  warn: "bg-amber",
  error: "bg-rose",
  amber: "bg-amber-2",
  plum: "bg-plum",
};
