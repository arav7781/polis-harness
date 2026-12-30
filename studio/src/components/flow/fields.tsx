"use client";
// Small form pieces for the inspector.
import * as React from "react";
import { Plus, X } from "lucide-react";
import type { TemplateRef } from "@/lib/flow-meta";
import { cn, Input, Label } from "@/components/ui";

export function Field({ label, hint, children, id, className }: {
  label: string; hint?: React.ReactNode; children: (id: string) => React.ReactNode; id?: string; className?: string;
}) {
  const auto = React.useId();
  const fid = id ?? auto;
  return (
    <div className={className}>
      <Label htmlFor={fid}>{label}</Label>
      {children(fid)}
      {hint && <p className="mt-1 text-xs leading-snug text-muted">{hint}</p>}
    </div>
  );
}

export function Select({ className, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn("h-10 w-full rounded-xl border border-line bg-card px-3 text-sm text-ink focus:border-ink focus:outline-none", className)}
      {...props}
    />
  );
}

export function NumberInput({ value, onChange, min, max, step, ...rest }: {
  value: number; onChange: (n: number) => void; min?: number; max?: number; step?: number;
} & Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "min" | "max" | "step">) {
  const [text, setText] = React.useState(String(value));
  React.useEffect(() => { if (Number(text) !== value) setText(String(value)); }, [value]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Input type="number" inputMode="decimal" value={text} min={min} max={max} step={step}
           onChange={(e) => {
             setText(e.target.value);
             const n = Number(e.target.value);
             if (e.target.value.trim() !== "" && Number.isFinite(n)) onChange(n);
           }}
           {...rest} />
  );
}

export function Slider({ id, value, onChange, min, max, step, format, ariaLabel }: {
  id?: string; value: number; onChange: (n: number) => void; min: number; max: number; step: number;
  format?: (n: number) => string; ariaLabel?: string;
}) {
  return (
    <div className="flex items-center gap-3">
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-label={ariaLabel}
             aria-valuetext={format ? format(value) : String(value)}
             onChange={(e) => onChange(Number(e.target.value))}
             className="h-2 flex-1 cursor-pointer accent-ink" />
      <span className="w-12 text-right font-mono text-xs tabular-nums text-ink-2">{format ? format(value) : value}</span>
    </div>
  );
}

export function Checkbox({ checked, onChange, label, hint }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-2 text-sm text-ink">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)}
             className="mt-0.5 size-4 shrink-0 rounded accent-ink" />
      <span>
        {label}
        {hint && <span className="block text-xs text-muted">{hint}</span>}
      </span>
    </label>
  );
}

/** Free-text tags: type and press Enter or comma to add. */
export function TagInput({ id, value, onChange, placeholder, suggestions = [] }: {
  id?: string; value: string[]; onChange: (v: string[]) => void; placeholder?: string; suggestions?: string[];
}) {
  const [draft, setDraft] = React.useState("");
  const add = (raw: string) => {
    const parts = raw.split(",").map((s) => s.trim()).filter(Boolean);
    if (!parts.length) return;
    onChange([...value, ...parts.filter((p) => !value.includes(p))]);
    setDraft("");
  };
  const unused = suggestions.filter((s) => !value.includes(s));
  return (
    <div>
      <div className="flex min-h-10 flex-wrap items-center gap-1.5 rounded-xl border border-line bg-card px-2 py-1.5 focus-within:border-ink">
        {value.map((t) => (
          <span key={t} className="inline-flex items-center gap-1 rounded-lg bg-paper-2 py-0.5 pr-1 pl-2 font-mono text-xs text-ink">
            {t}
            <button type="button" onClick={() => onChange(value.filter((x) => x !== t))} aria-label={`Remove ${t}`}
                    className="rounded p-0.5 text-muted hover:bg-line hover:text-ink">
              <X className="size-3" />
            </button>
          </span>
        ))}
        <input id={id} value={draft} placeholder={value.length ? "" : placeholder}
               onChange={(e) => (e.target.value.endsWith(",") ? add(e.target.value) : setDraft(e.target.value))}
               onKeyDown={(e) => {
                 if (e.key === "Enter") { e.preventDefault(); add(draft); }
                 else if (e.key === "Backspace" && !draft && value.length) onChange(value.slice(0, -1));
               }}
               onBlur={() => add(draft)}
               className="h-7 min-w-24 flex-1 bg-transparent px-1 text-sm text-ink placeholder:text-muted focus:outline-none" />
      </div>
      {unused.length > 0 && (
        <div className="mt-1.5 flex flex-wrap gap-1">
          {unused.map((s) => (
            <button key={s} type="button" onClick={() => onChange([...value, s])}
                    className="inline-flex items-center gap-1 rounded-lg border border-dashed border-line-2 px-1.5 py-0.5 font-mono text-[11px] text-ink-2 hover:border-ink hover:text-ink">
              <Plus className="size-3" />{s}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/** Buttons that insert a {{...}} template value into a text field. */
export function RefChips({ refs, onPick, label = "Insert a value" }: {
  refs: TemplateRef[]; onPick: (value: string) => void; label?: string;
}) {
  if (!refs.length) {
    return <p className="mt-1.5 text-xs text-muted">Connect a step before this one to use its result here.</p>;
  }
  return (
    <div className="mt-1.5" role="group" aria-label={label}>
      <div className="mb-1 text-[11px] text-muted">{label}:</div>
      <div className="flex flex-wrap gap-1">
        {refs.map((r) => (
          <button key={r.value} type="button" title={r.label}
                  onMouseDown={(e) => e.preventDefault() /* keep the caret in the field */}
                  onClick={() => onPick(r.value)}
                  className="max-w-full truncate rounded-lg border border-line bg-paper-2/60 px-1.5 py-0.5 font-mono text-[11px] text-ink-2 hover:border-ink hover:text-ink focus-visible:outline-2 focus-visible:outline-amber">
            {r.value}
          </button>
        ))}
      </div>
    </div>
  );
}

/** Insert `text` at the caret of a field (or at the end), returning the new value. */
export function insertAt(el: HTMLInputElement | HTMLTextAreaElement | null, current: string, text: string): string {
  if (!el || el.selectionStart == null || document.activeElement !== el) {
    return current ? `${current}${/\s$/.test(current) ? "" : " "}${text}` : text;
  }
  const s = el.selectionStart;
  const e = el.selectionEnd ?? s;
  return current.slice(0, s) + text + current.slice(e);
}
