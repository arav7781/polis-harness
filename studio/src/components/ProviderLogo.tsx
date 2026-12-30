import { Plug } from "lucide-react";
import { providerById } from "@/lib/providers";
import { cn } from "./ui";

/** A provider's logo from /providers/, inside a soft tile. Unknown or
 *  generic providers get a plug icon. */
export function ProviderLogo({ provider, size = 28, tile = true, className }: {
  provider: string; size?: number; tile?: boolean; className?: string;
}) {
  const p = providerById(provider);
  const img = p?.logo ? (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={`/providers/${p.logo}`} alt={`${p.name} logo`} width={size} height={size}
         style={{ width: size, height: size }} className="object-contain" />
  ) : (
    <Plug aria-label="Custom provider" style={{ width: size * 0.8, height: size * 0.8 }} className="text-ink-2" />
  );
  if (!tile) return <span className={className}>{img}</span>;
  const pad = Math.round(size * 0.35);
  return (
    <span className={cn("inline-flex items-center justify-center rounded-xl border border-line bg-card", className)}
          style={{ width: size + pad * 2, height: size + pad * 2 }}>
      {img}
    </span>
  );
}
