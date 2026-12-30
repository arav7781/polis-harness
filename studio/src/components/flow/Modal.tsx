"use client";
import * as React from "react";
import { X } from "lucide-react";
import { cn } from "@/components/ui";

/** A modal built on the native <dialog>, so focus stays inside and Escape closes it. */
export function Modal({ open, onClose, title, description, children, footer, className }: {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: React.ReactNode;
  children?: React.ReactNode;
  footer?: React.ReactNode;
  className?: string;
}) {
  const ref = React.useRef<HTMLDialogElement>(null);
  const titleId = React.useId();

  React.useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onClose={onClose}
      onCancel={(e) => { e.preventDefault(); onClose(); }}
      onClick={(e) => { if (e.target === ref.current) onClose(); }}
      className={cn(
        "m-auto w-[min(560px,calc(100vw-2rem))] rounded-xl2 border border-line bg-card p-0 text-ink shadow-pop",
        "backdrop:bg-plum/40 backdrop:backdrop-blur-[2px]", className)}
    >
      {open && (
        <div className="flex max-h-[85dvh] flex-col">
          <div className="flex items-start justify-between gap-4 border-b border-line px-6 py-4">
            <div>
              <h2 id={titleId} className="text-base font-semibold">{title}</h2>
              {description && <div className="mt-1 text-sm text-muted">{description}</div>}
            </div>
            <button type="button" onClick={onClose} aria-label="Close"
                    className="rounded-lg p-1.5 text-muted hover:bg-paper-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-amber">
              <X className="size-4" />
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">{children}</div>
          {footer && <div className="flex justify-end gap-2 border-t border-line bg-paper-2/50 px-6 py-3">{footer}</div>}
        </div>
      )}
    </dialog>
  );
}
