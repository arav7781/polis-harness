import { ProviderLogo } from "@/components/ProviderLogo";
import { PROVIDERS } from "@/lib/providers";
import { SectionHead } from "./Section";

/** Every provider in the built-in catalog, logo first, grey until hovered. */
export function Providers() {
  const named = PROVIDERS.filter((p) => p.id !== "custom").length;
  const local = PROVIDERS.filter((p) => p.local).length;
  return (
    <section id="providers" aria-labelledby="providers-title" className="scroll-mt-20 border-b border-line bg-paper-2/50">
      <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
        <div className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
          <SectionHead
            eyebrow="Your models"
            title={<span id="providers-title">Bring the models you already pay for</span>}
            lead={<>Pick from {named} providers, or point at any API that speaks the OpenAI format.
              {local > 0 && <> {local} of them run on your own machine, so no data has to leave it.</>} Mix them in one flow:
              a large model to plan, small fast ones to do the work.</>}
          />
        </div>
        <ul className="mt-10 grid grid-cols-3 gap-3 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8">
          {PROVIDERS.map((p) => (
            <li key={p.id}
                className="group flex flex-col items-center gap-2 rounded-xl border border-transparent p-2 text-center transition-colors hover:border-line hover:bg-card">
              <span className="grayscale opacity-70 transition duration-200 group-hover:grayscale-0 group-hover:opacity-100">
                <ProviderLogo provider={p.id} size={26} />
              </span>
              <span className="text-[0.72rem] leading-tight text-ink-2 transition-colors group-hover:text-ink">{p.name}</span>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
