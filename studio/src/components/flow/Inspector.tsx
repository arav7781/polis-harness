"use client";
// The right-hand panel: a form for the selected step, or the flow's settings.
import * as React from "react";
import { Copy, Plus, Trash, X } from "lucide-react";
import type { Connection, Issue, ModelChoice, NodeType } from "@/lib/types";
import {
  inputFields, MEMORY_SCOPE_LABEL, MEMORY_SCOPES, NODE_META, num, obj, routerDefault, routerRoutes, str, strList,
  upstreamRefs, type InputField, type Route, type TemplateRef,
} from "@/lib/flow-meta";
import type { BEdge, BNode } from "@/lib/flow-graph";
import { Button, cn, Input, Textarea } from "@/components/ui";
import { Checkbox, Field, insertAt, NumberInput, RefChips, Select, Slider, TagInput } from "./fields";
import { ModelPicker } from "./ModelPicker";
import { NodeTypeTile } from "./icons";

export interface FlowMeta { name: string; description: string; settings: Record<string, unknown> }

export interface InspectorProps {
  node: BNode | null;
  selectedCount: number;
  nodes: BNode[];
  edges: BEdge[];
  models: ModelChoice[];
  connections: Connection[];
  issues: Issue[];
  meta: FlowMeta;
  onMeta: (patch: Partial<FlowMeta>, key?: string) => void;
  onLabel: (id: string, label: string) => void;
  onConfig: (id: string, patch: Record<string, unknown>, key?: string) => void;
  onRenameHandle: (id: string, from: string, to: string) => void;
  onRemoveHandle: (id: string, handle: string) => void;
  onDelete: () => void;
  onDuplicate: (id: string) => void;
  onDeselect: () => void;
}

export function Inspector(p: InspectorProps) {
  if (p.selectedCount > 1) {
    return (
      <Panel title={`${p.selectedCount} steps selected`}>
        <p className="text-sm text-ink-2">Drag any of them to move them together, or remove them all at once.</p>
        <Button variant="secondary" className="mt-4 w-full" onClick={p.onDelete}><Trash className="size-4" /> Remove selected</Button>
        <Tips />
      </Panel>
    );
  }
  if (!p.node) return <FlowSettings {...p} />;
  return <NodeForm key={p.node.id} {...p} node={p.node} />;
}

function Panel({ title, eyebrow, icon, actions, children }: {
  title: string; eyebrow?: string; icon?: React.ReactNode; actions?: React.ReactNode; children: React.ReactNode;
}) {
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-3 border-b border-line px-4 py-3">
        {icon}
        <div className="min-w-0 flex-1">
          {eyebrow && <div className="eyebrow text-[10px] text-muted">{eyebrow}</div>}
          <h2 className="truncate text-sm font-semibold">{title}</h2>
        </div>
        {actions}
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">{children}</div>
    </div>
  );
}

function Section({ title, children, className }: { title?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={cn("flex flex-col gap-4 border-b border-line pb-5 mb-5 last:mb-0 last:border-0 last:pb-0", className)}>
      {title && <h3 className="eyebrow text-[10px] text-muted">{title}</h3>}
      {children}
    </section>
  );
}

function Tips() {
  return (
    <div className="mt-6 rounded-xl bg-paper-2/70 p-3 text-xs leading-relaxed text-ink-2">
      <div className="mb-1 font-medium text-ink">Handy keys</div>
      <ul className="flex flex-col gap-0.5">
        <li><Kbd>Delete</Kbd> removes what is selected</li>
        <li><Kbd>Shift</Kbd> + drag, or <Kbd>Ctrl</Kbd> + click, selects several steps</li>
        <li><Kbd>Ctrl</Kbd> <Kbd>Z</Kbd> undoes, <Kbd>Ctrl</Kbd> <Kbd>Shift</Kbd> <Kbd>Z</Kbd> redoes</li>
        <li><Kbd>Ctrl</Kbd> <Kbd>S</Kbd> saves</li>
      </ul>
    </div>
  );
}
function Kbd({ children }: { children: React.ReactNode }) {
  return <kbd className="rounded border border-line bg-card px-1 font-mono text-[10px] text-ink">{children}</kbd>;
}

// -- flow settings ----------------------------------------------------------------

function FlowSettings({ meta, onMeta, models, connections, nodes, edges }: InspectorProps) {
  const s = meta.settings;
  const set = (k: string, v: unknown) => onMeta({ settings: { ...s, [k]: v } }, `settings.${k}`);
  return (
    <Panel title="Flow settings" eyebrow="Nothing selected">
      <Section>
        <Field label="Name">{(id) => <Input id={id} value={meta.name} onChange={(e) => onMeta({ name: e.target.value }, "name")} />}</Field>
        <Field label="What it does" hint="A sentence for your team, shown in the list of flows.">
          {(id) => <Textarea id={id} value={meta.description} onChange={(e) => onMeta({ description: e.target.value }, "description")}
                             placeholder="Reads supplier invoices and flags the ones that don't match" className="min-h-20" />}
        </Field>
      </Section>
      <Section title="Limits">
        <Field label="Spending limit per run (USD)" hint="The run stops if it would cost more than this. Leave at 0 for no limit.">
          {(id) => <NumberInput id={id} value={num(s.budget_usd, 0)} min={0} step={0.5} onChange={(n) => set("budget_usd", n)} />}
        </Field>
        <Field label="Most agents per run" hint="A safety cap across all swarms in this flow.">
          {(id) => <NumberInput id={id} value={num(s.max_agents, 1000)} min={1} step={1} onChange={(n) => set("max_agents", Math.round(n))} />}
        </Field>
      </Section>
      <Section title="Defaults">
        <Field label="Default model" hint="Agents without their own model use this one.">
          {(id) => <ModelPicker id={id} value={str(s.default_model)} onChange={(v) => set("default_model", v)} models={models}
                                connections={connections} emptyLabel="No default" />}
        </Field>
        <Field label="Team memory space" hint="Agents that read or save team memory share this space, across runs and across flows that use the same name.">
          {(id) => <Input id={id} value={str(s.memory_team)} onChange={(e) => set("memory_team", e.target.value)} placeholder="finance-ops" className="font-mono" />}
        </Field>
      </Section>
      <p className="text-xs text-muted">{nodes.length} steps, {edges.length} connections.</p>
      <Tips />
    </Panel>
  );
}

// -- node forms ---------------------------------------------------------------------

type NodeFormProps = InspectorProps & { node: BNode };

function NodeForm(p: NodeFormProps) {
  const { node } = p;
  const t = node.type as NodeType;
  const meta = NODE_META[t];
  const nodeIssues = p.issues.filter((i) => i.node_id === node.id);
  const refs = React.useMemo(
    () => upstreamRefs(node.id, p.nodes.map((n) => ({ id: n.id, type: n.type as NodeType, label: n.data.label, config: n.data.config })), p.edges),
    [node.id, p.nodes, p.edges],
  );
  const ctx: FormCtx = {
    cfg: node.data.config,
    set: (k, v) => p.onConfig(node.id, { [k]: v }, `${node.id}.${k}`),
    patch: (patch, key) => p.onConfig(node.id, patch, key ? `${node.id}.${key}` : undefined),
    issue: (field) => nodeIssues.filter((i) => i.field === field).map((i) => i.message).join(" "),
    refs,
  };

  return (
    <Panel
      title={node.data.label || meta.title}
      eyebrow={`${meta.title} · ${node.id}`}
      icon={<NodeTypeTile type={t} size={32} />}
      actions={
        <div className="flex items-center gap-0.5">
          <IconBtn label="Duplicate this step" onClick={() => p.onDuplicate(node.id)}><Copy className="size-4" /></IconBtn>
          <IconBtn label="Remove this step" onClick={p.onDelete}><Trash className="size-4" /></IconBtn>
          <IconBtn label="Close and show flow settings" onClick={p.onDeselect}><X className="size-4" /></IconBtn>
        </div>
      }
    >
      {nodeIssues.length > 0 && (
        <ul className="mb-4 flex flex-col gap-1 rounded-xl border border-rose/30 bg-rose/10 px-3 py-2 text-sm" aria-label="Problems with this step">
          {nodeIssues.map((i, k) => (
            <li key={k} className={i.severity === "error" ? "text-rose" : "text-amber-2"}>{i.message}</li>
          ))}
        </ul>
      )}
      <Section>
        <Field label="Name" hint={meta.blurb}>
          {(id) => <Input id={id} value={node.data.label} onChange={(e) => p.onLabel(node.id, e.target.value)} placeholder={meta.title} />}
        </Field>
      </Section>
      {t === "input" && <InputForm {...ctx} />}
      {t === "agent" && <AgentForm {...ctx} models={p.models} connections={p.connections} defaultModel={str(p.meta.settings.default_model)} />}
      {t === "swarm" && (
        <>
          <SwarmForm {...ctx} />
          <AgentForm {...ctx} swarm models={p.models} connections={p.connections} defaultModel={str(p.meta.settings.default_model)} />
        </>
      )}
      {t === "router" && <RouterForm {...ctx} onRename={(a, b) => p.onRenameHandle(node.id, a, b)} onRemove={(h) => p.onRemoveHandle(node.id, h)} />}
      {t === "tool" && <ToolForm {...ctx} />}
      {t === "memory" && <MemoryForm {...ctx} />}
      {t === "rule" && <RuleForm {...ctx} />}
      {t === "approval" && <ApprovalForm {...ctx} />}
      {t === "output" && <OutputForm {...ctx} />}
    </Panel>
  );
}

function IconBtn({ label, onClick, children }: { label: string; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" onClick={onClick} aria-label={label} title={label}
            className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-amber">
      {children}
    </button>
  );
}

interface FormCtx {
  cfg: Record<string, unknown>;
  set: (key: string, value: unknown) => void;
  patch: (patch: Record<string, unknown>, key?: string) => void;
  issue: (field: string) => string;
  refs: TemplateRef[];
}

function ErrorText({ msg }: { msg: string }) {
  return msg ? <p className="mt-1 text-xs font-medium text-rose">{msg}</p> : null;
}

/** A text field (single line or multi line) with {{...}} insert buttons. */
function TemplateField({ label, hint, value, onChange, refs, multiline, placeholder, mono, error }: {
  label: string; hint?: React.ReactNode; value: string; onChange: (v: string) => void; refs: TemplateRef[];
  multiline?: boolean; placeholder?: string; mono?: boolean; error?: string;
}) {
  const ref = React.useRef<HTMLInputElement & HTMLTextAreaElement>(null);
  const pick = (v: string) => {
    const el = ref.current;
    const next = insertAt(el, value, v);
    onChange(next);
    if (el && document.activeElement === el) {
      const caret = (el.selectionStart ?? next.length) + v.length;
      requestAnimationFrame(() => el.setSelectionRange(caret, caret));
    }
  };
  return (
    <Field label={label} hint={hint}>
      {(id) => (
        <>
          {multiline
            ? <Textarea ref={ref} id={id} value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder}
                        className={cn("min-h-28", mono && "font-mono text-xs", error && "border-rose")} aria-invalid={!!error || undefined} />
            : <Input ref={ref} id={id} value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder}
                     className={cn(mono && "font-mono text-xs", error && "border-rose")} aria-invalid={!!error || undefined} />}
          <ErrorText msg={error ?? ""} />
          <RefChips refs={refs} onPick={pick} />
        </>
      )}
    </Field>
  );
}

// input

function slug(s: string) {
  return s.toLowerCase().trim().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40);
}

function InputForm({ cfg, set, issue }: FormCtx) {
  const fields = inputFields(cfg);
  const update = (i: number, patch: Partial<InputField>) => set("fields", fields.map((f, k) => (k === i ? { ...f, ...patch } : f)));
  return (
    <Section title="What people fill in to start a run">
      <ErrorText msg={issue("fields")} />
      <ul className="flex flex-col gap-3">
        {fields.map((f, i) => (
          <li key={i} className="rounded-xl border border-line bg-paper-2/40 p-3">
            <div className="grid grid-cols-2 gap-2">
              <Field label="Label">
                {(id) => <Input id={id} value={f.label} placeholder="Invoices"
                                onChange={(e) => {
                                  const label = e.target.value;
                                  const auto = !f.name || f.name === slug(f.label);
                                  update(i, auto ? { label, name: slug(label) } : { label });
                                }} />}
              </Field>
              <Field label="Name in templates">
                {(id) => <Input id={id} value={f.name} placeholder="invoices" className="font-mono text-xs"
                                onChange={(e) => update(i, { name: slug(e.target.value) || e.target.value })} />}
              </Field>
              <Field label="Kind">
                {(id) => (
                  <Select id={id} value={f.type} onChange={(e) => update(i, { type: e.target.value as InputField["type"] })}>
                    <option value="text">Text</option>
                    <option value="number">Number</option>
                    <option value="json">List or table (JSON)</option>
                    <option value="file">File</option>
                  </Select>
                )}
              </Field>
              <div className="flex items-end justify-between gap-2 pb-2">
                <Checkbox checked={f.required} onChange={(v) => update(i, { required: v })} label="Required" />
                <button type="button" onClick={() => set("fields", fields.filter((_, k) => k !== i))} aria-label={`Remove field ${f.label || f.name}`}
                        className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-rose"><Trash className="size-4" /></button>
              </div>
            </div>
            {f.name && <p className="mt-2 font-mono text-[11px] text-muted">Use it as {`{{input.${f.name}}}`}</p>}
          </li>
        ))}
      </ul>
      <Button variant="secondary" size="sm" onClick={() => set("fields", [...fields, { name: "", label: "", type: "text", required: true }])}>
        <Plus className="size-4" /> Add a field
      </Button>
    </Section>
  );
}

// agent and swarm

function AgentForm({ cfg, set, issue, refs, models, connections, defaultModel, swarm }: FormCtx & {
  models: ModelChoice[]; connections: Connection[]; defaultModel: string; swarm?: boolean;
}) {
  const mem = obj(cfg.memory);
  const read = strList(mem.read);
  const setMem = (k: string, v: unknown) => set("memory", { ...mem, [k]: v });
  const instructionRefs = swarm ? [{ value: "{{item}}", label: "The item this agent works on" }, ...refs] : refs;
  return (
    <>
      <Section title={swarm ? "Each agent" : "The agent"}>
        <Field label="Model" hint={defaultModel && !str(cfg.model) ? "Using the flow's default model." : "Which AI model does the thinking."}>
          {(id) => (
            <>
              <ModelPicker id={id} value={str(cfg.model)} onChange={(v) => set("model", v)} models={models} connections={connections}
                           emptyLabel={defaultModel ? "Use the flow's default model" : undefined} />
              <ErrorText msg={issue("model")} />
            </>
          )}
        </Field>
        <TemplateField label="Instructions" multiline value={str(cfg.instructions)} onChange={(v) => set("instructions", v)}
                       refs={instructionRefs} error={issue("instructions")}
                       placeholder={swarm ? "Check {{item}} against the purchase order and say if the amounts match." : "Summarize the invoices and list anything unusual."}
                       hint="Tell the agent its job in plain words, as you would brief a colleague." />
        <Field label="Tools it may use" hint="Type a tool name and press Enter.">
          {(id) => <TagInput id={id} value={strList(cfg.tools)} onChange={(v) => set("tools", v)} placeholder="web_search" />}
        </Field>
      </Section>
      <Section title="How it works">
        <Field label="Most steps" hint="How many think-and-act rounds the agent gets before it must answer.">
          {(id) => <NumberInput id={id} value={num(cfg.max_steps, 8)} min={1} max={100} step={1} onChange={(n) => set("max_steps", Math.max(1, Math.round(n)))} />}
        </Field>
        <Field label="Creativity" hint="Lower gives steadier, repeatable answers. Higher gives more varied ones.">
          {(id) => <Slider id={id} value={num(cfg.temperature, 0.2)} min={0} max={1} step={0.05} onChange={(n) => set("temperature", n)} format={(n) => n.toFixed(2)} />}
        </Field>
      </Section>
      <Section title="Memory">
        <fieldset>
          <legend className="mb-1.5 text-xs font-medium text-ink-2">Reads from</legend>
          <div className="flex flex-col gap-1.5">
            {MEMORY_SCOPES.map((s) => (
              <Checkbox key={s} label={MEMORY_SCOPE_LABEL[s]} checked={read.includes(s)}
                        hint={s === "run" ? "What other agents in this run found" : s === "team" ? "What your team's agents learned before" : "Shared facts for everyone"}
                        onChange={(v) => setMem("read", v ? [...read, s] : read.filter((x) => x !== s))} />
            ))}
          </div>
        </fieldset>
        <Field label="Saves what it learns to">
          {(id) => (
            <Select id={id} value={mem.write === undefined ? "run" : str(mem.write)} onChange={(e) => setMem("write", e.target.value)}>
              {MEMORY_SCOPES.map((s) => <option key={s} value={s}>{MEMORY_SCOPE_LABEL[s]}</option>)}
              <option value="">Don&apos;t save</option>
            </Select>
          )}
        </Field>
        <Field label="Memory to bring in" hint="How much remembered context, in tokens, the agent gets before it starts.">
          {(id) => <Slider id={id} value={num(mem.recall_budget, 1200)} min={0} max={8000} step={100} onChange={(n) => setMem("recall_budget", n)} />}
        </Field>
      </Section>
    </>
  );
}

function SwarmForm({ cfg, set, issue, refs }: FormCtx) {
  return (
    <Section title="Split the work">
      <TemplateField label="One agent for each item in" mono value={str(cfg.over)} onChange={(v) => set("over", v)} refs={refs}
                     error={issue("over")} placeholder="{{input.items}}"
                     hint={<>Pick a list. Each item gets its own agent, and <code className="font-mono">{"{{item}}"}</code> in the instructions is that item.</>} />
      <div className="grid grid-cols-2 gap-3">
        <Field label="At the same time" hint="Agents working at once.">
          {(id) => <NumberInput id={id} value={num(cfg.concurrency, 16)} min={1} max={1000} step={1} onChange={(n) => set("concurrency", Math.max(1, Math.round(n)))} />}
        </Field>
        <Field label="Most agents" hint="The run stops if there are more items.">
          {(id) => <NumberInput id={id} value={num(cfg.max_agents, 1000)} min={1} step={1} onChange={(n) => set("max_agents", Math.max(1, Math.round(n)))} />}
        </Field>
      </div>
      <Field label="Combine the results by">
        {(id) => (
          <Select id={id} value={str(cfg.reduce, "list")} onChange={(e) => set("reduce", e.target.value)}>
            <option value="list">Keeping a list, one result per item</option>
            <option value="concat">Joining them into one text</option>
            <option value="agent">Asking one more agent to sum them up</option>
          </Select>
        )}
      </Field>
    </Section>
  );
}

// router

const ROUTER_EXAMPLES = [
  { when: 'contains(lower(input), "refund")', says: "the text mentions a refund" },
  { when: "input.amount > 1000", says: "the amount is over 1000" },
  { when: 'input.status == "overdue"', says: "the status is overdue" },
];

function RouterForm({ cfg, set, patch, issue, onRename, onRemove }: FormCtx & {
  onRename: (from: string, to: string) => void; onRemove: (handle: string) => void;
}) {
  const routes = routerRoutes(cfg);
  const def = routerDefault(cfg);
  const names = routes.map((r) => r.handle);
  const dupes = new Set(names.filter((n, i) => n && names.indexOf(n) !== i));
  const update = (i: number, r: Partial<Route>) => {
    const prev = routes[i];
    if (r.handle !== undefined && r.handle !== prev.handle) onRename(prev.handle, r.handle);
    set("routes", routes.map((x, k) => (k === i ? { ...x, ...r } : x)));
  };
  const freshName = () => { let n = routes.length + 1; while (names.includes(`path_${n}`)) n++; return `path_${n}`; };
  return (
    <Section title="Paths">
      <p className="text-xs leading-relaxed text-muted">
        The router checks each path from the top and sends the work down the first one whose condition is true.
        <code className="font-mono"> input</code> is whatever arrives from the step before.
      </p>
      <ErrorText msg={issue("routes")} />
      <ol className="flex flex-col gap-3">
        {routes.map((r, i) => (
          <li key={i} className="rounded-xl border border-line bg-paper-2/40 p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-medium text-ink-2">Path {i + 1}</span>
              <button type="button" onClick={() => { onRemove(r.handle); set("routes", routes.filter((_, k) => k !== i)); }}
                      aria-label={`Remove path ${r.handle || i + 1}`} className="rounded-lg p-1 text-muted hover:bg-paper-2 hover:text-rose">
                <Trash className="size-4" />
              </button>
            </div>
            <div className="flex flex-col gap-2">
              <Field label="Path name">
                {(id) => <Input id={id} value={r.handle} onChange={(e) => update(i, { handle: e.target.value.replace(/\s+/g, "_") })}
                                className={cn("font-mono text-xs", dupes.has(r.handle) && "border-rose")} placeholder="refund" />}
              </Field>
              {dupes.has(r.handle) && <ErrorText msg="Two paths have the same name." />}
              <ErrorText msg={issue(`routes.${i}.handle`)} />
              <Field label="Go this way when">
                {(id) => <Input id={id} value={r.when} onChange={(e) => update(i, { when: e.target.value })} className="font-mono text-xs"
                                placeholder={ROUTER_EXAMPLES[i % ROUTER_EXAMPLES.length].when} />}
              </Field>
              <ErrorText msg={issue(`routes.${i}.when`)} />
            </div>
          </li>
        ))}
      </ol>
      <Button variant="secondary" size="sm" onClick={() => set("routes", [...routes, { handle: freshName(), when: "" }])}>
        <Plus className="size-4" /> Add a path
      </Button>
      <Field label="Name of the path for everything else" hint="Work that matches no condition goes this way.">
        {(id) => <Input id={id} value={def} className="font-mono text-xs"
                        onChange={(e) => { const v = e.target.value.replace(/\s+/g, "_"); onRename(def, v); patch({ default: v }, "default"); }} />}
      </Field>
      <div className="rounded-xl bg-paper-2/70 p-3 text-xs">
        <div className="mb-1.5 font-medium text-ink">Examples</div>
        <ul className="flex flex-col gap-1.5">
          {ROUTER_EXAMPLES.map((e) => (
            <li key={e.when}><code className="font-mono text-ink">{e.when}</code><span className="text-muted"> when {e.says}</span></li>
          ))}
        </ul>
      </div>
    </Section>
  );
}

// tool

function ToolForm({ cfg, set, issue, refs }: FormCtx) {
  const args = Object.entries(obj(cfg.args)).map(([k, v]) => [k, typeof v === "string" ? v : JSON.stringify(v)] as [string, string]);
  const write = (rows: [string, string][]) => set("args", Object.fromEntries(rows));
  const [focusRow, setFocusRow] = React.useState<number | null>(null);
  return (
    <Section title="The tool">
      <Field label="Tool name" hint="The name of a tool your Polis server offers, like http_get or send_email.">
        {(id) => (
          <>
            <Input id={id} value={str(cfg.tool)} onChange={(e) => set("tool", e.target.value)} className="font-mono text-xs" placeholder="http_get" />
            <ErrorText msg={issue("tool")} />
          </>
        )}
      </Field>
      <fieldset>
        <legend className="mb-1.5 text-xs font-medium text-ink-2">What to send it</legend>
        <ul className="flex flex-col gap-2">
          {args.map(([k, v], i) => (
            <li key={i} className="flex items-center gap-1.5">
              <Input aria-label="Setting name" value={k} placeholder="url" className="h-9 w-2/5 font-mono text-xs"
                     onChange={(e) => write(args.map((r, j) => (j === i ? [e.target.value, r[1]] : r)))} />
              <Input aria-label={`Value for ${k || "this setting"}`} value={v} placeholder="{{input.url}}" className="h-9 flex-1 font-mono text-xs"
                     onFocus={() => setFocusRow(i)}
                     onChange={(e) => write(args.map((r, j) => (j === i ? [r[0], e.target.value] : r)))} />
              <button type="button" onClick={() => write(args.filter((_, j) => j !== i))} aria-label={`Remove ${k || "setting"}`}
                      className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-rose"><X className="size-4" /></button>
            </li>
          ))}
        </ul>
        <Button variant="secondary" size="sm" className="mt-2" onClick={() => write([...args, [`arg_${args.length + 1}`, ""]])}>
          <Plus className="size-4" /> Add a setting
        </Button>
        {focusRow != null && args[focusRow] && (
          <RefChips refs={refs} label={`Insert into ${args[focusRow][0] || "the value"}`}
                    onPick={(val) => write(args.map((r, j) => (j === focusRow ? [r[0], r[1] ? `${r[1]} ${val}` : val] : r)))} />
        )}
      </fieldset>
    </Section>
  );
}

// memory

function MemoryForm({ cfg, set, issue, refs }: FormCtx) {
  const op = str(cfg.op, "recall");
  return (
    <Section title="Memory">
      <div role="radiogroup" aria-label="What to do" className="grid grid-cols-2 gap-1 rounded-xl bg-paper-2 p-1">
        {[["recall", "Recall"], ["remember", "Save"]].map(([v, l]) => (
          <button key={v} type="button" role="radio" aria-checked={op === v} onClick={() => set("op", v)}
                  className={cn("rounded-lg py-1.5 text-sm font-medium", op === v ? "bg-card text-ink shadow-card" : "text-ink-2 hover:text-ink")}>
            {l}
          </button>
        ))}
      </div>
      <Field label={op === "remember" ? "Save to" : "Look in"}>
        {(id) => (
          <Select id={id} value={str(cfg.scope, "run")} onChange={(e) => set("scope", e.target.value)}>
            {MEMORY_SCOPES.map((s) => <option key={s} value={s}>{MEMORY_SCOPE_LABEL[s]}</option>)}
          </Select>
        )}
      </Field>
      {op === "recall" ? (
        <>
          <TemplateField label="What to look for" value={str(cfg.query)} onChange={(v) => set("query", v)} refs={refs}
                         error={issue("query")} placeholder="Past problems with {{input.supplier}}"
                         hint="Describe it in words. Memory finds related notes, not only exact matches." />
          <Field label="How much to bring back" hint="In tokens. About 750 words is 1000 tokens.">
            {(id) => <Slider id={id} value={num(cfg.budget_tokens, 800)} min={100} max={8000} step={100} onChange={(n) => set("budget_tokens", n)} />}
          </Field>
        </>
      ) : (
        <>
          <Field label="Key (optional)" hint="Saving again with the same key replaces the old note instead of adding one.">
            {(id) => <Input id={id} value={str(cfg.key)} onChange={(e) => set("key", e.target.value)} className="font-mono text-xs" placeholder="supplier/{{input.supplier}}" />}
          </Field>
          <TemplateField label="What to save" multiline value={str(cfg.value)} onChange={(v) => set("value", v)} refs={refs}
                         error={issue("value")} placeholder="{{agent_1.output}}" />
        </>
      )}
    </Section>
  );
}

// rule, approval, output

function RuleForm({ cfg, set, issue, refs }: FormCtx) {
  return (
    <Section title="The rule">
      <Field label="Rule" hint="The rule's name in your shared rule library, like gst/amount_match.">
        {(id) => (
          <>
            <Input id={id} value={str(cfg.definition)} onChange={(e) => set("definition", e.target.value)} className="font-mono text-xs" placeholder="gst/amount_match" />
            <ErrorText msg={issue("definition")} />
          </>
        )}
      </Field>
      <TemplateField label="What to check" mono value={str(cfg.input)} onChange={(v) => set("input", v)} refs={refs}
                     error={issue("input")} placeholder="{{agent_1.output}}" hint="Leave empty to check what arrives from the step before." />
    </Section>
  );
}

function ApprovalForm({ cfg, set, issue, refs }: FormCtx) {
  const timeout = num(cfg.timeout_s, 0);
  return (
    <Section title="Approval">
      <TemplateField label="Message to the reviewer" multiline value={str(cfg.message)} onChange={(v) => set("message", v)} refs={refs}
                     error={issue("message")} placeholder="Please check these flagged invoices before we email suppliers."
                     hint="The run pauses here until someone approves or rejects it." />
      <Field label="Give up after (minutes)" hint="Leave at 0 to wait as long as it takes.">
        {(id) => <NumberInput id={id} value={Math.round(timeout / 60)} min={0} step={5}
                              onChange={(n) => set("timeout_s", n > 0 ? Math.round(n * 60) : undefined)} />}
      </Field>
    </Section>
  );
}

function OutputForm({ cfg, set, issue, refs }: FormCtx) {
  return (
    <Section title="What the flow hands back">
      <TemplateField label="Result" multiline mono value={str(cfg.template)} onChange={(v) => set("template", v)} refs={refs}
                     error={issue("template")} placeholder="{{agent_1.output}}"
                     hint="Leave empty to hand back the result of the step before. You can mix text and values." />
    </Section>
  );
}
