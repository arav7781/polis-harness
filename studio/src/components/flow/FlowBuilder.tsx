"use client";
// The no-code flow builder: palette, canvas, inspector, validation, saving and
// live runs.
import "@xyflow/react/dist/style.css";
import "./flow.css";
import * as React from "react";
import Link from "next/link";
import {
  addEdge, Background, BackgroundVariant, Controls, MarkerType, MiniMap, Panel as RFPanel, ReactFlow, ReactFlowProvider,
  useReactFlow, type Connection as RFConnection, type DefaultEdgeOptions, type EdgeChangeset, type IsValidConnection,
  type NodeChangeset, type OnBeforeDelete,
} from "@xyflow/react";
import {
  ArrowLeft, Check, ChevronDown, CircleExclamationPoint, LoaderCircle, Maximize2, PanelRightClose, Play, Redo2, Save,
  SlidersHorizontal, Undo2, X,
} from "lucide-react";
import { api, ApiError } from "@/lib/api";
import type { Connection, Flow, Issue, ModelChoice, NodeType, Run, Validation } from "@/lib/types";
import {
  defaultConfig, inputNodeFields, issuesByNode, NODE_META, nextNodeId, routerHandles, str,
} from "@/lib/flow-meta";
import { flowToRF, NODE_W, nodeAriaLabel, rfToFlowParts, type BEdge, type BNode } from "@/lib/flow-graph";
import { isLive, runStatus } from "@/lib/flow-run";
import { RunView } from "@/components/run/RunView";
import { Badge, Button, cn, Empty } from "@/components/ui";
import { BuilderContext, nodeTypes, type BuilderView } from "./FlowNodeCard";
import { Inspector, type FlowMeta } from "./Inspector";
import { DRAG_MIME, Palette } from "./Palette";
import { RunDialog } from "./RunDialog";

// -- loader -----------------------------------------------------------------------

export function FlowBuilder({ flowId }: { flowId: string }) {
  const [flow, setFlow] = React.useState<Flow | null>(null);
  const [models, setModels] = React.useState<ModelChoice[]>([]);
  const [connections, setConnections] = React.useState<Connection[]>([]);
  const [error, setError] = React.useState<{ status: number; message: string } | null>(null);

  React.useEffect(() => {
    let alive = true;
    setFlow(null);
    setError(null);
    api.flow(flowId)
      .then((f) => alive && setFlow(f))
      .catch((e) => alive && setError({ status: e instanceof ApiError ? e.status : 0, message: e instanceof Error ? e.message : "Could not load the flow." }));
    api.models().then((m) => alive && setModels(m)).catch(() => {});
    api.connections().then((c) => alive && setConnections(c)).catch(() => {});
    return () => { alive = false; };
  }, [flowId]);

  if (error) {
    return (
      <div className="mx-auto max-w-xl p-8">
        <Empty title={error.status === 404 ? "This flow was not found" : "Could not open this flow"}
               body={error.status === 404 ? "It may have been deleted." : error.message}
               action={<Link href="/app/flows"><Button variant="secondary"><ArrowLeft className="size-4" /> Back to flows</Button></Link>} />
      </div>
    );
  }
  if (!flow) {
    return (
      <div className="flex h-full min-h-[520px] items-center justify-center gap-2 text-sm text-muted" aria-live="polite">
        <LoaderCircle className="size-4 animate-spin" /> Opening the builder
      </div>
    );
  }
  return (
    <ReactFlowProvider>
      <Builder key={flow.id} initial={flow} models={models} connections={connections} />
    </ReactFlowProvider>
  );
}

// -- builder ----------------------------------------------------------------------

type Snap = { nodes: BNode[]; edges: BEdge[] };
const HISTORY = 100;

const defaultEdgeOptions: DefaultEdgeOptions = {
  type: "default",
  markerEnd: { type: MarkerType.ArrowClosed, color: "var(--color-line-2)", width: 18, height: 18 },
};

const MINIMAP_COLOR: Record<string, string> = Object.fromEntries(
  Object.entries(NODE_META).map(([t, m]) => [t, `var(--color-${m.fill.replace("fill-", "")})`]),
);

const minimapColor = (n: { type?: string }) => MINIMAP_COLOR[n.type ?? "agent"] ?? "var(--color-line-2)";

const ariaLabelConfig = {
  "controls.ariaLabel": "Canvas controls",
  "controls.zoomIn.ariaLabel": "Zoom in",
  "controls.zoomOut.ariaLabel": "Zoom out",
  "controls.fitView.ariaLabel": "Fit the whole flow on screen",
  "controls.interactive.ariaLabel": "Lock or unlock editing",
  "minimap.ariaLabel": "Overview map of the flow",
  "handle.ariaLabel": "Connection point",
};

const DELETE_KEYS = ["Backspace", "Delete"];
const MULTI_KEYS = ["Meta", "Control"];
const SNAP: [number, number] = [16, 16];
const FIT = { padding: 0.25, maxZoom: 1 };
const PRO = { hideAttribution: false };
const PANEL_STYLE = { margin: 12 };

function isTyping(t: EventTarget | null) {
  const el = t as HTMLElement | null;
  return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
}

function Builder({ initial, models, connections }: { initial: Flow; models: ModelChoice[]; connections: Connection[] }) {
  const rf = useReactFlow<BNode, BEdge>();
  const canvasRef = React.useRef<HTMLDivElement>(null);
  const [base, setBase] = React.useState<Flow>(initial);
  const [nodes, setNodes] = React.useState<BNode[]>(() => flowToRF(initial).nodes);
  const [edges, setEdges] = React.useState<BEdge[]>(() => flowToRF(initial).edges);
  const [meta, setMeta] = React.useState<FlowMeta>({ name: initial.name, description: initial.description, settings: initial.settings ?? {} });
  const [dirty, setDirty] = React.useState(false);
  const [saving, setSaving] = React.useState<"idle" | "saving" | "error">("idle");
  const [saveError, setSaveError] = React.useState("");
  const [validation, setValidation] = React.useState<Validation | null>(null);
  const [validating, setValidating] = React.useState(false);
  const [issuesOpen, setIssuesOpen] = React.useState(false);
  const [runDialog, setRunDialog] = React.useState(false);
  const [runBusy, setRunBusy] = React.useState(false);
  const [runError, setRunError] = React.useState("");
  const [runId, setRunId] = React.useState<string | null>(null);
  const [run, setRun] = React.useState<Run | null>(null);
  const [drawer, setDrawer] = React.useState<"open" | "min" | "closed">("closed");
  const [inspectorOpen, setInspectorOpen] = React.useState(false);

  // Latest values for callbacks that shouldn't re-subscribe.
  const nodesRef = React.useRef(nodes);
  const edgesRef = React.useRef(edges);
  const metaRef = React.useRef(meta);
  const baseRef = React.useRef(base);
  nodesRef.current = nodes;
  edgesRef.current = edges;
  metaRef.current = meta;
  baseRef.current = base;

  // -- dirty tracking and undo ------------------------------------------------------
  const changeCount = React.useRef(0);
  const markDirty = React.useCallback(() => { changeCount.current++; setDirty(true); }, []);
  const past = React.useRef<Snap[]>([]);
  const future = React.useRef<Snap[]>([]);
  const lastKey = React.useRef<{ key: string; at: number } | null>(null);
  const [, setHistoryTick] = React.useState(0);

  const snap = (): Snap => ({
    nodes: nodesRef.current.map((n) => ({ ...n, selected: false, dragging: false })),
    edges: edgesRef.current.map((e) => ({ ...e, selected: false })),
  });
  const checkpoint = React.useCallback((key?: string) => {
    const now = Date.now();
    if (key && lastKey.current?.key === key && now - lastKey.current.at < 1200) {
      lastKey.current.at = now;
      return;
    }
    lastKey.current = key ? { key, at: now } : null;
    past.current.push(snap());
    if (past.current.length > HISTORY) past.current.shift();
    future.current = [];
    setHistoryTick((t) => t + 1);
  }, []);
  const restore = (s: Snap) => { setNodes(s.nodes); setEdges(s.edges); markDirty(); setHistoryTick((t) => t + 1); };
  const undo = React.useCallback(() => {
    const s = past.current.pop();
    if (!s) return;
    future.current.push(snap());
    lastKey.current = null;
    restore(s);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const redo = React.useCallback(() => {
    const s = future.current.pop();
    if (!s) return;
    past.current.push(snap());
    lastKey.current = null;
    restore(s);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // -- React Flow handlers --------------------------------------------------------
  const onNodesChange = React.useCallback((changes: NodeChangeset<BNode>) => {
    if (changes.getByType("remove").length || changes.getByType("position").length || changes.getByType("add").length) markDirty();
    setNodes((nds) => changes.applyTo(nds));
  }, [markDirty]);
  const onEdgesChange = React.useCallback((changes: EdgeChangeset<BEdge>) => {
    if (changes.getByType("remove").length || changes.getByType("add").length) markDirty();
    setEdges((eds) => changes.applyTo(eds));
  }, [markDirty]);
  const onBeforeDelete: OnBeforeDelete<BNode, BEdge> = React.useCallback(async ({ nodes: n, edges: e }) => {
    if (n.length || e.length) checkpoint();
    return true;
  }, [checkpoint]);
  const onConnect = React.useCallback((c: RFConnection) => {
    if (!c.source || !c.target || c.source === c.target) return;
    const exists = edgesRef.current.some((e) => e.source === c.source && e.target === c.target && (e.sourceHandle ?? null) === (c.sourceHandle ?? null));
    if (exists) return;
    checkpoint();
    const src = nodesRef.current.find((n) => n.id === c.source);
    const isRouter = src?.type === "router";
    setEdges((eds) => addEdge({
      ...c,
      id: `e_${c.source}_${c.sourceHandle || "out"}_${c.target}_${Date.now().toString(36)}`,
      label: isRouter && c.sourceHandle ? c.sourceHandle : undefined,
    }, eds));
    markDirty();
  }, [checkpoint, markDirty]);
  const isValidConnection: IsValidConnection<BEdge> = React.useCallback((c) => c.source !== c.target, []);
  const onDragStart = React.useCallback(() => checkpoint(), [checkpoint]);

  // -- editing -------------------------------------------------------------------
  const selectOnly = (id: string | null) => {
    setNodes((nds) => nds.map((n) => (n.selected !== (n.id === id) ? { ...n, selected: n.id === id } : n)));
    setEdges((eds) => eds.map((e) => (e.selected ? { ...e, selected: false } : e)));
  };

  const addNode = React.useCallback((type: NodeType, at?: { x: number; y: number }) => {
    checkpoint();
    const id = nextNodeId(type, nodesRef.current.map((n) => n.id));
    let position = at;
    if (!position) {
      const r = canvasRef.current?.getBoundingClientRect();
      const c = r ? rf.screenToFlowPosition({ x: r.left + r.width / 2, y: r.top + r.height / 2 }) : { x: 0, y: 0 };
      const offset = (nodesRef.current.length % 6) * 24;
      position = { x: c.x - NODE_W / 2 + offset, y: c.y - 50 + offset };
    }
    const config = defaultConfig(type);
    if ((type === "agent" || type === "swarm") && !str(metaRef.current.settings.default_model) && models[0]) config.model = models[0].ref;
    const sameType = nodesRef.current.filter((n) => n.type === type).length;
    const label = sameType ? `${NODE_META[type].title} ${sameType + 1}` : NODE_META[type].title;
    const node: BNode = { id, type, position, data: { label, config }, ariaLabel: nodeAriaLabel(type, label), selected: true };
    setNodes((nds) => [...nds.map((n) => (n.selected ? { ...n, selected: false } : n)), node]);
    setEdges((eds) => eds.map((e) => (e.selected ? { ...e, selected: false } : e)));
    markDirty();
    setInspectorOpen(true);
  }, [checkpoint, markDirty, models, rf]);

  const onDrop = React.useCallback((e: React.DragEvent) => {
    const type = e.dataTransfer.getData(DRAG_MIME) as NodeType;
    if (!type || !(type in NODE_META)) return;
    e.preventDefault();
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    addNode(type, { x: p.x - NODE_W / 2, y: p.y - 40 });
  }, [addNode, rf]);

  const updateConfig = React.useCallback((id: string, patch: Record<string, unknown>, key?: string) => {
    checkpoint(key);
    setNodes((nds) => nds.map((n) => (n.id === id ? { ...n, data: { ...n.data, config: { ...n.data.config, ...patch } } } : n)));
    markDirty();
  }, [checkpoint, markDirty]);

  const updateLabel = React.useCallback((id: string, label: string) => {
    checkpoint(`${id}.label`);
    setNodes((nds) => nds.map((n) => (n.id === id ? { ...n, ariaLabel: nodeAriaLabel(n.type as string, label), data: { ...n.data, label } } : n)));
    markDirty();
  }, [checkpoint, markDirty]);

  const renameHandle = React.useCallback((id: string, from: string, to: string) => {
    if (from === to) return;
    setEdges((eds) => eds.map((e) => (e.source === id && (e.sourceHandle ?? "") === from ? { ...e, sourceHandle: to, label: to } : e)));
  }, []);
  const removeHandle = React.useCallback((id: string, handle: string) => {
    setEdges((eds) => eds.filter((e) => !(e.source === id && (e.sourceHandle ?? "") === handle)));
  }, []);

  const deleteSelected = React.useCallback(() => {
    void rf.deleteElements({ nodes: nodesRef.current.filter((n) => n.selected), edges: edgesRef.current.filter((e) => e.selected) });
  }, [rf]);

  const duplicate = React.useCallback((id: string) => {
    const src = nodesRef.current.find((n) => n.id === id);
    if (!src) return;
    checkpoint();
    const nid = nextNodeId(src.type as NodeType, nodesRef.current.map((n) => n.id));
    const label = `${src.data.label} copy`;
    const copy: BNode = {
      id: nid, type: src.type, position: { x: src.position.x + 40, y: src.position.y + 40 }, selected: true,
      ariaLabel: nodeAriaLabel(src.type as string, label),
      data: { label, config: structuredClone(src.data.config) },
    };
    setNodes((nds) => [...nds.map((n) => (n.selected ? { ...n, selected: false } : n)), copy]);
    markDirty();
  }, [checkpoint, markDirty]);

  const updateMeta = React.useCallback((patch: Partial<FlowMeta>) => {
    setMeta((m) => ({ ...m, ...patch, settings: patch.settings ?? m.settings }));
    markDirty();
  }, [markDirty]);

  // -- flow document ------------------------------------------------------------
  const currentFlow = React.useCallback((): Flow => {
    const handles = new Map(nodesRef.current.filter((n) => n.type === "router").map((n) => [n.id, new Set(routerHandles(n.data.config))]));
    const ids = new Set(nodesRef.current.map((n) => n.id));
    // Drop edges whose router path no longer exists or whose ends were removed.
    const edgesOk = edgesRef.current.filter((e) => ids.has(e.source) && ids.has(e.target)
      && (!handles.has(e.source) || !e.sourceHandle || handles.get(e.source)!.has(e.sourceHandle)));
    const m = metaRef.current;
    return { ...baseRef.current, name: m.name.trim() || "Untitled flow", description: m.description, settings: m.settings, ...rfToFlowParts(nodesRef.current, edgesOk) };
  }, []);

  const validate = React.useCallback(async (open = true) => {
    setValidating(true);
    try {
      const v = await api.validateFlow(currentFlow());
      setValidation(v);
      if (open) setIssuesOpen(true);
      return v;
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : "Could not check the flow.");
      return null;
    } finally {
      setValidating(false);
    }
  }, [currentFlow]);

  const save = React.useCallback(async (): Promise<Flow | null> => {
    setSaving("saving");
    setSaveError("");
    const before = changeCount.current;
    try {
      const saved = await api.saveFlow(currentFlow());
      setBase(saved);
      if (changeCount.current === before) setDirty(false);
      setSaving("idle");
      api.validateFlow(saved).then(setValidation).catch(() => {});
      return saved;
    } catch (e) {
      setSaving("error");
      setSaveError(e instanceof Error ? e.message : "Could not save.");
      return null;
    }
  }, [currentFlow]);

  const startRun = React.useCallback(async (inputs: Record<string, unknown>) => {
    setRunBusy(true);
    setRunError("");
    try {
      let flowId = baseRef.current.id;
      if (dirty) {
        const saved = await save();
        if (!saved) { setRunError("Your changes could not be saved, so the run did not start."); return; }
        flowId = saved.id;
      }
      const r = await api.startRun(flowId, inputs);
      setRunId(r.id);
      setRun(r);
      setDrawer("open");
      setRunDialog(false);
    } catch (e) {
      if (e instanceof ApiError && e.status === 422) {
        const d = e.detail as { issues?: Issue[] } | Issue[] | undefined;
        const issues = Array.isArray(d) ? d : d?.issues;
        if (issues?.length) {
          // Problems with what was typed into the run form stay in the form.
          const names = new Set(inputNodeFields(rfToFlowParts(nodesRef.current, [])).map((f) => f.name));
          if (issues.every((i) => i.field && names.has(i.field))) {
            setRunError(issues.map((i) => i.message).join(" "));
            return;
          }
          setValidation({ ok: false, issues, order: [] });
          setIssuesOpen(true);
          setRunDialog(false);
          return;
        }
      }
      setRunError(e instanceof Error ? e.message : "The run did not start.");
    } finally {
      setRunBusy(false);
    }
  }, [dirty, save]);

  // -- keyboard and leaving --------------------------------------------------------
  React.useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const mod = e.metaKey || e.ctrlKey;
      if (!mod) return;
      const k = e.key.toLowerCase();
      if (k === "s") { e.preventDefault(); void save(); return; }
      if (isTyping(e.target)) return;
      if (k === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
      else if ((k === "z" && e.shiftKey) || k === "y") { e.preventDefault(); redo(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [save, undo, redo]);

  React.useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // -- derived view -----------------------------------------------------------------
  const issues = validation?.issues ?? [];
  const errorCount = issues.filter((i) => i.severity === "error").length;
  const view = React.useMemo<BuilderView>(() => ({
    issues: issuesByNode(issues),
    runNodes: runId && run ? run.nodes : null,
    models,
    defaultModel: str(meta.settings.default_model),
  }), [issues, run, runId, models, meta.settings.default_model]);

  const displayEdges = React.useMemo(() => {
    const rn = runId && run && isLive(run.status) ? run.nodes : null;
    return edges.map((e) => {
      const live = rn && rn[e.source]?.status === "succeeded" && rn[e.target]?.status === "running";
      return e.label || live
        ? { ...e, className: live ? "flow-edge-live" : undefined, labelBgPadding: [6, 3] as [number, number], labelBgBorderRadius: 6 }
        : e;
    });
  }, [edges, run, runId]);

  // The inspector only cares about node data, not positions, so don't re-render it on every drag frame.
  const shapeRef = React.useRef<BNode[]>(nodes);
  const shape = React.useMemo(() => {
    const prev = shapeRef.current;
    const same = prev.length === nodes.length && prev.every((p, i) => p.id === nodes[i].id && p.data === nodes[i].data);
    if (!same) shapeRef.current = nodes;
    return shapeRef.current;
  }, [nodes]);
  const selectedIds = nodes.filter((n) => n.selected).map((n) => n.id);
  const selectedKey = selectedIds.join(",");
  const selectedNode = selectedIds.length === 1 ? shape.find((n) => n.id === selectedIds[0]) ?? null : null;
  const fields = React.useMemo(() => inputNodeFields({ nodes: rfToFlowParts(shape, []).nodes }), [shape]);

  // On narrow screens the inspector floats over the canvas: show it while something is selected.
  React.useEffect(() => { setInspectorOpen(!!selectedKey); }, [selectedKey]);

  const focusNode = (id: string) => {
    selectOnly(id);
    void rf.fitView({ nodes: [{ id }], duration: 300, maxZoom: 1.2, padding: 0.6 });
  };

  const saveLabel = saving === "saving" ? "Saving" : saving === "error" ? "Not saved" : dirty ? "Unsaved changes" : "All changes saved";
  const canUndo = past.current.length > 0;
  const canRedo = future.current.length > 0;
  const onRun = React.useCallback((r: Run) => setRun(r), []);

  return (
    <BuilderContext.Provider value={view}>
      <div className="flex h-full min-h-[520px] flex-col overflow-hidden bg-paper">
        {/* top bar */}
        <header className="flex flex-wrap items-center gap-2 border-b border-line bg-card px-3 py-2">
          <Link href="/app/flows" aria-label="Back to all flows"
                className="rounded-lg p-2 text-ink-2 hover:bg-paper-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-amber">
            <ArrowLeft className="size-4" />
          </Link>
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <input value={meta.name} onChange={(e) => updateMeta({ name: e.target.value })} aria-label="Flow name"
                   placeholder="Untitled flow"
                   className="h-9 min-w-0 max-w-sm flex-1 rounded-lg border border-transparent bg-transparent px-2 text-base font-semibold text-ink hover:border-line focus:border-ink focus:bg-card focus:outline-none" />
            <Badge className="hidden sm:inline-flex">v{base.version}</Badge>
            <span className={cn("hidden items-center gap-1.5 text-xs md:inline-flex", saving === "error" ? "text-rose" : dirty ? "text-amber-2" : "text-muted")}
                  aria-live="polite" title={saveError || undefined}>
              {saving === "saving" ? <LoaderCircle className="size-3.5 animate-spin" /> : dirty || saving === "error" ? <span className="size-2 rounded-full bg-current" /> : <Check className="size-3.5" />}
              {saveLabel}
            </span>
          </div>
          <div className="flex items-center gap-1">
            <Button variant="ghost" size="sm" onClick={undo} disabled={!canUndo} aria-label="Undo" title="Undo (Ctrl+Z)"><Undo2 className="size-4" /></Button>
            <Button variant="ghost" size="sm" onClick={redo} disabled={!canRedo} aria-label="Redo" title="Redo (Ctrl+Shift+Z)"><Redo2 className="size-4" /></Button>
          </div>
          <Button variant="secondary" size="sm" onClick={() => validate(true)} disabled={validating}>
            {validating ? <LoaderCircle className="size-4 animate-spin" /> : errorCount ? <CircleExclamationPoint className="size-4 text-rose" /> : <Check className="size-4" />}
            Check
            {validation && issues.length > 0 && <span className="tabular-nums text-xs text-muted">{issues.length}</span>}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => void save()} disabled={saving === "saving"} title="Save (Ctrl+S)">
            <Save className="size-4" /> Save
          </Button>
          <Button variant="amber" size="sm" onClick={() => { setRunError(""); setRunDialog(true); }}>
            <Play className="size-4" /> Run
          </Button>
          <Button variant="ghost" size="sm" className="2xl:hidden" onClick={() => setInspectorOpen(!inspectorOpen)}
                  aria-expanded={inspectorOpen} aria-controls="flow-inspector" aria-label="Show step settings">
            <SlidersHorizontal className="size-4" />
          </Button>
        </header>
        {saveError && (
          <div role="alert" className="flex items-center justify-between gap-2 border-b border-rose/30 bg-rose/10 px-4 py-1.5 text-sm text-rose">
            <span>{saveError}</span>
            <button type="button" onClick={() => setSaveError("")} aria-label="Dismiss" className="rounded p-1 hover:bg-rose/10"><X className="size-4" /></button>
          </div>
        )}

        <div className="relative flex min-h-0 flex-1">
          {/* palette */}
          <aside className="hidden w-56 shrink-0 overflow-y-auto border-r border-line bg-paper-2/40 lg:block">
            <Palette onAdd={(t) => addNode(t)} />
          </aside>

          <div className="relative flex min-w-0 flex-1 flex-col">
            <div className="border-b border-line bg-paper-2/40 lg:hidden"><Palette layout="row" onAdd={(t) => addNode(t)} /></div>

            {/* canvas */}
            <div ref={canvasRef} className="relative min-h-0 flex-1" onDragOver={(e) => { if (e.dataTransfer.types.includes(DRAG_MIME)) { e.preventDefault(); e.dataTransfer.dropEffect = "move"; } }} onDrop={onDrop}>
              <ReactFlow<BNode, BEdge>
                className="polis-flow"
                nodes={nodes}
                edges={displayEdges}
                nodeTypes={nodeTypes}
                onNodesChange={onNodesChange}
                onEdgesChange={onEdgesChange}
                onConnect={onConnect}
                onBeforeDelete={onBeforeDelete}
                onNodeDragStart={onDragStart}
                onSelectionDragStart={onDragStart}
                isValidConnection={isValidConnection}
                defaultEdgeOptions={defaultEdgeOptions}
                deleteKeyCode={DELETE_KEYS}
                multiSelectionKeyCode={MULTI_KEYS}
                selectionKeyCode="Shift"
                snapToGrid
                snapGrid={SNAP}
                fitView
                fitViewOptions={FIT}
                minZoom={0.2}
                maxZoom={1.8}
                proOptions={PRO}
                ariaLabelConfig={ariaLabelConfig}
                aria-label="Flow canvas"
              >
                <Background variant={BackgroundVariant.Dots} gap={16} size={1.4} />
                <Controls position="bottom-left" showInteractive={false} />
                <MiniMap position="bottom-right" pannable zoomable nodeBorderRadius={12}
                         nodeColor={minimapColor} />
                {issuesOpen && validation && (
                  <RFPanel position="top-left" style={PANEL_STYLE} className="w-[min(380px,calc(100%-1.5rem))]">
                    <IssuesPanel validation={validation} nodes={nodes} onPick={focusNode} onClose={() => setIssuesOpen(false)} />
                  </RFPanel>
                )}
                {run && drawer === "closed" && (
                  <RFPanel position="top-right" style={PANEL_STYLE}>
                    <button type="button" onClick={() => setDrawer("open")}
                            className="flex items-center gap-2 rounded-xl border border-line bg-card px-3 py-1.5 text-sm shadow-card hover:border-line-2">
                      <Badge tone={runStatus(run.status).tone}>{runStatus(run.status).label}</Badge> Show run
                    </button>
                  </RFPanel>
                )}
              </ReactFlow>
              {nodes.length === 0 && (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-6">
                  <div className="pointer-events-auto max-w-sm rounded-xl2 border border-dashed border-line-2 bg-card/90 p-6 text-center shadow-card">
                    <div className="text-sm font-semibold">Start by adding a step</div>
                    <p className="mt-1 text-sm text-muted">Drag an Input from the left, then an Agent, then an Output, and connect them by dragging between the dots.</p>
                    <Link href="/app/templates" className="mt-3 inline-block text-sm font-medium underline decoration-amber decoration-2 underline-offset-4">Or start from a template</Link>
                  </div>
                </div>
              )}
            </div>

            {/* run drawer */}
            {/* Kept mounted while a run is shown, so the canvas keeps getting live status. */}
            {runId && (
              <section aria-label="Run" className={cn("flex flex-col border-t border-line bg-card shadow-pop",
                drawer === "open" && "h-[45%] min-h-64", drawer === "closed" && "hidden")}>
                <div className="flex items-center gap-2 border-b border-line px-4 py-2">
                  <span className="text-sm font-semibold">Run</span>
                  {run && <Badge tone={runStatus(run.status).tone}>{runStatus(run.status).label}</Badge>}
                  <span className="flex-1" />
                  <Link href={`/app/runs/${runId}`} className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-ink-2 hover:bg-paper-2 hover:text-ink">
                    <Maximize2 className="size-3.5" /> Open full page
                  </Link>
                  <button type="button" onClick={() => setDrawer(drawer === "open" ? "min" : "open")} aria-label={drawer === "open" ? "Shrink run panel" : "Expand run panel"}
                          className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-ink">
                    <ChevronDown className={cn("size-4 transition-transform", drawer !== "open" && "rotate-180")} />
                  </button>
                  <button type="button" onClick={() => { setDrawer("closed"); if (run && !isLive(run.status)) { setRunId(null); setRun(null); } }}
                          aria-label="Close run panel" title={run && !isLive(run.status) ? "Close and clear run results from the canvas" : "Hide run panel"}
                          className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-ink">
                    <X className="size-4" />
                  </button>
                </div>
                <div className={cn("min-h-0 flex-1 overflow-y-auto p-4", drawer !== "open" && "hidden")}>
                  <RunView runId={runId} compact flow={base} onRun={onRun} />
                </div>
              </section>
            )}
          </div>

          {/* inspector */}
          <aside id="flow-inspector" aria-label="Step settings"
                 className={cn("w-[360px] shrink-0 border-l border-line bg-card",
                   "max-2xl:absolute max-2xl:inset-y-0 max-2xl:right-0 max-2xl:z-20 max-2xl:w-[min(380px,100%)] max-2xl:shadow-pop",
                   !inspectorOpen && "max-2xl:hidden")}>
            <div className="flex justify-end border-b border-line px-2 py-1 2xl:hidden">
              <button type="button" onClick={() => setInspectorOpen(false)} aria-label="Hide step settings" className="rounded-lg p-1.5 text-muted hover:bg-paper-2">
                <PanelRightClose className="size-4" />
              </button>
            </div>
            <Inspector
              node={selectedNode}
              selectedCount={selectedIds.length}
              nodes={shape}
              edges={edges}
              models={models}
              connections={connections}
              issues={issues}
              meta={meta}
              onMeta={updateMeta}
              onLabel={updateLabel}
              onConfig={updateConfig}
              onRenameHandle={renameHandle}
              onRemoveHandle={removeHandle}
              onDelete={deleteSelected}
              onDuplicate={duplicate}
              onDeselect={() => selectOnly(null)}
            />
          </aside>
        </div>
      </div>

      <RunDialog open={runDialog} onClose={() => setRunDialog(false)} fields={fields} onStart={startRun}
                 busy={runBusy} error={runError} dirty={dirty} />
    </BuilderContext.Provider>
  );
}

function IssuesPanel({ validation, nodes, onPick, onClose }: {
  validation: Validation; nodes: BNode[]; onPick: (id: string) => void; onClose: () => void;
}) {
  const label = (id?: string | null) => (id ? nodes.find((n) => n.id === id)?.data.label || id : "");
  return (
    <div className="overflow-hidden rounded-xl border border-line bg-card shadow-pop" role="region" aria-label="Flow check results">
      <div className="flex items-center gap-2 border-b border-line px-3 py-2">
        {validation.ok ? <Check className="size-4 text-olive-2" /> : <CircleExclamationPoint className="size-4 text-rose" />}
        <span className="flex-1 text-sm font-semibold">
          {validation.ok
            ? validation.issues.length ? "Ready to run, with a few notes" : "Ready to run"
            : `${validation.issues.filter((i) => i.severity === "error").length} thing${validation.issues.filter((i) => i.severity === "error").length === 1 ? "" : "s"} to fix`}
        </span>
        <button type="button" onClick={onClose} aria-label="Close check results" className="rounded p-1 text-muted hover:bg-paper-2 hover:text-ink"><X className="size-4" /></button>
      </div>
      {validation.issues.length > 0 ? (
        <ul className="max-h-64 overflow-y-auto py-1">
          {validation.issues.map((i, k) => (
            <li key={k}>
              <button type="button" disabled={!i.node_id} onClick={() => i.node_id && onPick(i.node_id)}
                      className="flex w-full items-start gap-2 px-3 py-1.5 text-left text-sm hover:bg-paper-2 disabled:hover:bg-transparent">
                <span className={cn("mt-1.5 size-2 shrink-0 rounded-full", i.severity === "error" ? "bg-rose" : "bg-amber")} aria-hidden />
                <span className="min-w-0">
                  {i.node_id && <span className="block text-xs font-medium text-ink">{label(i.node_id)}</span>}
                  <span className="text-ink-2">{i.message}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="px-3 py-2 text-sm text-muted">Every step is set up and connected.</p>
      )}
    </div>
  );
}
