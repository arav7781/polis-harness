/* eslint-disable @next/next/no-img-element */
/** Glaux, the Polis owl, as crisp pixel art. */
export function Glaux({ size = 40, className = "" }: { size?: number; className?: string }) {
  return <img src="/glaux.png" alt="Glaux the owl" width={size} height={size}
              className={`pixelated ${className}`} style={{ width: size, height: size }} />;
}
