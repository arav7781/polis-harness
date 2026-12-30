import Link from "next/link";
import { ArrowRight, Boxes, Database, Monitor, Server, Sparkles } from "lucide-react";
import { SectionHead } from "./Section";

type Target = { id: string; name: string; body: string; logo?: string; icon?: typeof Boxes; kind: "Cloud" | "On-prem" | "Either" };

const TARGETS: Target[] = [
  { id: "aws", name: "AWS", logo: "aws-color.svg", kind: "Cloud", body: "Run in your own AWS account. Keep memory in an S3 bucket." },
  { id: "gcp", name: "Google Cloud", logo: "google-color.svg", kind: "Cloud", body: "Run in your own project. Keep memory in Cloud Storage." },
  { id: "azure", name: "Azure", logo: "azure-color.svg", kind: "Cloud", body: "Run in your own subscription. Keep memory on a managed disk." },
  { id: "kubernetes", name: "Kubernetes", icon: Boxes, kind: "Either", body: "Any cluster, in a cloud or in your data center." },
  { id: "docker", name: "Docker on your servers", icon: Server, kind: "On-prem", body: "One machine behind your firewall, with local disk or MinIO." },
];

/** Where the backend can run, each card opening the setup wizard. */
export function SelfHost() {
  return (
    <section id="self-host" aria-labelledby="selfhost-title" className="scroll-mt-20 border-b border-line bg-paper-2/40">
      <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6 sm:py-24">
        <div className="grid gap-12 lg:grid-cols-[1fr_1fr] lg:items-end">
          <SectionHead
            eyebrow="Self-host"
            title={<span id="selfhost-title">Your cloud or your own servers. You choose.</span>}
            lead="Studio is only the screen. The backend that runs agents, holds memory and stores your model keys runs where you deploy it. The setup wizard asks where, then writes the files for that target."
          />
          <DataPath />
        </div>

        <ul className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {TARGETS.map((t) => (
            <li key={t.id}>
              <Link href={`/setup?target=${t.id}`}
                    className="group flex h-full flex-col rounded-xl2 border border-line bg-card p-5 shadow-card transition hover:-translate-y-0.5 hover:border-line-2 hover:shadow-pop focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber">
                <div className="flex items-center justify-between">
                  <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-line bg-paper-2/60">
                    {t.logo ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={`/providers/${t.logo}`} alt="" width={22} height={22} className="h-[22px] w-[22px] object-contain" />
                    ) : t.icon ? <t.icon className="h-5 w-5 text-ink-2" aria-hidden /> : null}
                  </span>
                  <span className="eyebrow text-[0.62rem] text-muted">{t.kind}</span>
                </div>
                <h3 className="mt-5 text-base font-semibold text-ink">{t.name}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-ink-2">{t.body}</p>
                <span className="mt-auto inline-flex items-center gap-1 pt-5 text-sm font-medium text-ink">
                  Set up <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" aria-hidden />
                </span>
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

function DataPath() {
  const box = "flex flex-col items-center gap-1.5 rounded-xl border bg-card px-3 py-3 text-center";
  return (
    <figure className="rounded-xl2 border border-line bg-card p-4 shadow-card sm:p-5" aria-labelledby="datapath-cap">
      <figcaption id="datapath-cap" className="eyebrow text-muted">Where your data goes</figcaption>
      <div className="mt-4 grid grid-cols-[1fr_auto_1.3fr_auto_1fr] items-center gap-2" aria-hidden>
        <div className={`${box} border-line`}>
          <Monitor className="h-4 w-4 text-ink-2" />
          <span className="text-xs font-medium text-ink">Studio</span>
          <span className="text-[0.65rem] text-muted">your browser</span>
        </div>
        <span className="lp-dash-x block h-0.5 w-5 text-line-2" />
        <div className={`${box} border-amber bg-amber/10`}>
          <Server className="h-4 w-4 text-ink" />
          <span className="text-xs font-medium text-ink">Polis backend</span>
          <span className="text-[0.65rem] text-ink-2">your network</span>
        </div>
        <span className="lp-dash-x block h-0.5 w-5 text-line-2" />
        <div className="flex flex-col gap-2">
          <div className={`${box} border-line py-2`}>
            <Sparkles className="h-3.5 w-3.5 text-ink-2" />
            <span className="text-[0.65rem] font-medium text-ink">your models</span>
          </div>
          <div className={`${box} border-line py-2`}>
            <Database className="h-3.5 w-3.5 text-ink-2" />
            <span className="text-[0.65rem] font-medium text-ink">your storage</span>
          </div>
        </div>
      </div>
      <p className="mt-4 text-xs leading-relaxed text-muted">
        Studio talks only to the backend address you give it. Prompts, memory and keys stay between your backend, your models and your storage.
      </p>
    </figure>
  );
}
