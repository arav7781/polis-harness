"use client";
import * as React from "react";
import { LoaderCircle, Play } from "lucide-react";
import type { InputField } from "@/lib/flow-meta";
import { Button, Input, Label, Textarea } from "@/components/ui";
import { Modal } from "./Modal";

const MAX_FILE = 5 * 1024 * 1024;

/** Asks for the flow's inputs, then starts a run. */
export function RunDialog({ open, onClose, fields, onStart, busy, error, dirty }: {
  open: boolean;
  onClose: () => void;
  fields: InputField[];
  onStart: (inputs: Record<string, unknown>) => void;
  busy: boolean;
  error: string;
  dirty: boolean;
}) {
  const [values, setValues] = React.useState<Record<string, string>>({});
  const [files, setFiles] = React.useState<Record<string, { name: string; type: string; size: number; data: string }>>({});
  const [problems, setProblems] = React.useState<Record<string, string>>({});
  const formId = React.useId();

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const out: Record<string, unknown> = {};
    const bad: Record<string, string> = {};
    for (const f of fields) {
      const raw = values[f.name] ?? "";
      if (f.type === "file") {
        if (files[f.name]) out[f.name] = files[f.name];
        else if (f.required) bad[f.name] = "Pick a file.";
        continue;
      }
      if (!raw.trim()) {
        if (f.required) bad[f.name] = "This is needed to start.";
        continue;
      }
      if (f.type === "number") {
        const n = Number(raw);
        if (!Number.isFinite(n)) bad[f.name] = "Enter a number.";
        else out[f.name] = n;
      } else if (f.type === "json") {
        try {
          out[f.name] = JSON.parse(raw);
        } catch {
          // A plain list, one item per line, is easier than JSON for most people.
          out[f.name] = raw.split("\n").map((s) => s.trim()).filter(Boolean);
        }
      } else {
        out[f.name] = raw;
      }
    }
    setProblems(bad);
    if (Object.keys(bad).length) return;
    onStart(out);
  }

  function readFile(name: string, file: File | undefined) {
    if (!file) return setFiles(({ [name]: _, ...rest }) => rest);
    if (file.size > MAX_FILE) {
      setProblems((p) => ({ ...p, [name]: "Files up to 5 MB can be sent with a run." }));
      return;
    }
    const r = new FileReader();
    r.onload = () => setFiles((fs) => ({ ...fs, [name]: { name: file.name, type: file.type, size: file.size, data: String(r.result) } }));
    r.readAsDataURL(file);
  }

  return (
    <Modal open={open} onClose={onClose} title="Run this flow"
           description={dirty ? "Your changes will be saved first." : fields.length ? "Fill in what the flow starts with." : "This flow needs nothing to start."}
           footer={
             <>
               <Button type="button" variant="ghost" onClick={onClose}>Not now</Button>
               <Button type="submit" form={formId} variant="amber" disabled={busy}>
                 {busy ? <LoaderCircle className="size-4 animate-spin" /> : <Play className="size-4" />} Start run
               </Button>
             </>
           }>
      <form id={formId} onSubmit={submit} className="flex flex-col gap-4" noValidate>
        {fields.map((f) => {
          const id = `${formId}-${f.name}`;
          const label = f.label || f.name;
          const err = problems[f.name];
          return (
            <div key={f.name}>
              <Label htmlFor={id}>{label}{f.required ? "" : " (optional)"}</Label>
              {f.type === "text" && (
                <Textarea id={id} className="min-h-20" value={values[f.name] ?? ""} aria-invalid={!!err || undefined}
                          onChange={(e) => setValues({ ...values, [f.name]: e.target.value })} />
              )}
              {f.type === "number" && (
                <Input id={id} type="number" inputMode="decimal" value={values[f.name] ?? ""} aria-invalid={!!err || undefined}
                       onChange={(e) => setValues({ ...values, [f.name]: e.target.value })} />
              )}
              {f.type === "json" && (
                <>
                  <Textarea id={id} className="min-h-28 font-mono text-xs" value={values[f.name] ?? ""} aria-invalid={!!err || undefined}
                            placeholder={'One item per line, or JSON like ["a", "b"]'}
                            onChange={(e) => setValues({ ...values, [f.name]: e.target.value })} />
                  <p className="mt-1 text-xs text-muted">Write one item per line, or paste JSON.</p>
                </>
              )}
              {f.type === "file" && (
                <Input id={id} type="file" className="h-auto py-2" aria-invalid={!!err || undefined}
                       onChange={(e) => readFile(f.name, e.target.files?.[0])} />
              )}
              {err && <p className="mt-1 text-xs font-medium text-rose" role="alert">{err}</p>}
            </div>
          );
        })}
        {!fields.length && <p className="text-sm text-ink-2">Press Start run to begin.</p>}
        {error && <p role="alert" className="rounded-xl border border-rose/30 bg-rose/10 px-3 py-2 text-sm text-rose">{error}</p>}
      </form>
    </Modal>
  );
}
