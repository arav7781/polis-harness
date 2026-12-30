import { ArrowRight, Boxes, Fingerprint, Lock, Server, UserCheck } from "lucide-react";
import { Glaux } from "@/components/Glaux";
import { Badge, cn } from "@/components/ui";
import { GitHubMark, LinkButton, REPO_URL, SectionHead } from "./Section";

function Cell({ className, eyebrow, title, body, children }: {
  className?: string; eyebrow: string; title: string; body: string; children?: React.ReactNode;
}) {
  return (
    <article className={cn("flex flex-col overflow-hidden rounded-xl2 border border-line bg-card shadow-card", className)}>
      <div className="p-6">
        <div className="eyebrow text-olive-2">{eyebrow}</div>
        <h3 className="mt-2 text-lg font-semibold tracking-tight text-ink">{title}</h3>
        <p className="mt-2 text-sm leading-relaxed text-ink-2">{body}</p>
      </div>
      {children && <div className="mt-auto" aria-hidden>{children}</div>}
    </article>
  );
}

/** What makes Polis different, in six cells. */
export function Bento() {
  return (
    <section aria-labelledby="bento-title" className="border-b border-line">
      <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6 sm:py-24">
        <SectionHead
          eyebrow="Built for many agents"
          title={<span id="bento-title">The parts a single chatbot never needed</span>}
          lead="When hundreds of agents share one job, they crash, race and disagree. Polis is built around those facts."
        />

        <div className="mt-12 grid gap-4 md:grid-cols-6">
          <Cell className="md:col-span-4 md:row-span-2" eyebrow="Engram memory"
                title="Every agent starts with the whole picture"
                body="Memory is kept per scope: agent, task, run, team and org. Each scope keeps a short summary with citations. A new agent reads the summaries from the top down, then the newest details, all inside its token budget.">
            <MiniPyramid />
          </Cell>

          <Cell className="md:col-span-2" eyebrow="Identities and CVs"
                title="Every agent signs its work"
                body="Each agent has a lasting identity and signing key. Only the verifier writes its CV, and the CV decides who gets the next task.">
            <MiniCv />
          </Cell>

          <Cell className="md:col-span-2" eyebrow="Fencing"
                title="A late agent cannot overwrite newer work"
                body="Every claim gets a higher number than the last. A frozen agent that wakes up holds an old number, so its writes are refused.">
            <MiniFence />
          </Cell>

          <Cell className="md:col-span-2" eyebrow="Lex definitions"
                title="One rulebook for every agent"
                body="Business rules are versioned and tested. Each task records the version it used. A person approves every change.">
            <MiniLex />
          </Cell>

          <Cell className="md:col-span-2" eyebrow="Human approvals"
                title="You decide the steps that matter"
                body="Put an approval step anywhere in a flow. The run waits until a person approves or rejects it.">
            <MiniApproval />
          </Cell>

          <Cell className="md:col-span-2" eyebrow="Self-host"
                title="Runs where your data lives"
                body="Deploy the backend to AWS, Google Cloud, Azure, any Kubernetes cluster or your own servers.">
            <MiniHosts />
          </Cell>

          <article className="relative overflow-hidden rounded-xl2 border border-line bg-paper-2 p-6 md:col-span-6">
            <div aria-hidden className="bg-grid absolute inset-0 opacity-60" />
            <div className="relative flex flex-col gap-6 md:flex-row md:items-center">
              <Glaux size={48} />
              <div className="flex-1">
                <div className="eyebrow text-olive-2">Open source, MIT license</div>
                <h3 className="mt-1 text-lg font-semibold tracking-tight text-ink">Read every line, then run it yourself</h3>
                <p className="mt-1 text-sm text-ink-2">The harness is Python with one dependency. Its test suite runs offline on scripted models, with no paid calls.</p>
              </div>
              <pre className="overflow-x-auto rounded-xl bg-plum px-4 py-3 font-mono text-xs leading-relaxed text-paper/90">
{`git clone ${REPO_URL}
pip install -e '.[dev]' && pytest
python -m polis.demo   # the kill -9 demo`}
              </pre>
              <LinkButton href={REPO_URL} external variant="secondary"><GitHubMark /> View on GitHub</LinkButton>
            </div>
          </article>
        </div>
      </div>
    </section>
  );
}

/* ---------- small illustrations, all decorative ---------- */

const PYRAMID = [
  { scope: "org", note: "summary", w: "w-[28%]", cls: "bg-plum text-paper" },
  { scope: "team", note: "summary", w: "w-[44%]", cls: "bg-plum-2 text-paper" },
  { scope: "run", note: "summary", w: "w-[60%]", cls: "bg-amber text-ink" },
  { scope: "task", note: "summary", w: "w-[76%]", cls: "bg-amber/50 text-ink" },
  { scope: "agent", note: "newest records", w: "w-[92%]", cls: "bg-olive/30 text-ink" },
];

function MiniPyramid() {
  return (
    <div className="relative border-t border-line bg-paper-2/60 px-6 pb-6 pt-8">
      <div className="bg-grid absolute inset-0 opacity-70" />
      <div className="relative flex flex-col items-center gap-1.5">
        {PYRAMID.map((p) => (
          <div key={p.scope} className={cn("flex h-9 items-center justify-between rounded-lg px-3 font-mono text-[0.7rem]", p.w, p.cls)}>
            <span>{p.scope}</span><span className="opacity-70">{p.note}</span>
          </div>
        ))}
      </div>
      <div className="relative mt-4 flex items-center justify-center gap-2 font-mono text-[0.68rem] text-muted">
        <ArrowRight className="h-3 w-3 rotate-90" /> read top down, packed to fit the budget
      </div>
    </div>
  );
}

function MiniCv() {
  return (
    <div className="mx-6 mb-6 rounded-xl border border-line bg-paper-2/60 p-3 font-mono text-[0.7rem] text-ink-2">
      <div className="flex items-center gap-2">
        <Fingerprint className="h-4 w-4 text-plum" />
        <span className="text-ink">worker-17</span>
        <span className="ml-auto text-muted">epoch 3</span>
      </div>
      <div className="mt-2 flex gap-0.5">
        {"pppppfpppppp".split("").map((c, i) => (
          <span key={i} className={cn("h-3 flex-1 rounded-sm", c === "p" ? "bg-olive" : "bg-rose/70")} />
        ))}
      </div>
      <div className="mt-1.5 text-muted">signed by the verifier</div>
    </div>
  );
}

function MiniFence() {
  return (
    <div className="mx-6 mb-6 space-y-1.5 font-mono text-[0.7rem]">
      <div className="flex items-center gap-2 rounded-lg border border-olive/40 bg-olive/10 px-2.5 py-1.5 text-ink">
        <span className="text-olive-2">fence 8</span><span className="text-ink-2">worker-22 commits</span>
        <span className="ml-auto text-olive-2">accepted</span>
      </div>
      <div className="flex items-center gap-2 rounded-lg border border-rose/30 bg-rose/10 px-2.5 py-1.5 text-ink">
        <Lock className="h-3 w-3 text-rose" /><span className="text-rose">fence 7</span><span className="text-ink-2">late agent</span>
        <span className="ml-auto text-rose">refused</span>
      </div>
    </div>
  );
}

function MiniLex() {
  return (
    <div className="mx-6 mb-6 rounded-xl border border-line bg-paper-2/60 p-3 font-mono text-[0.7rem]">
      <div className="text-ink">gst/amount_match</div>
      <div className="mt-2 flex items-center gap-2 text-muted"><span className="line-through">v1</span><span>deprecated</span></div>
      <div className="mt-1 flex items-center gap-2 text-ink"><span>v2</span><Badge tone="ok" className="text-[0.62rem]">governed</Badge></div>
    </div>
  );
}

function MiniApproval() {
  return (
    <div className="mx-6 mb-6 rounded-xl border border-amber bg-amber/10 p-3">
      <div className="flex items-center gap-2 text-xs font-medium text-ink"><UserCheck className="h-4 w-4" /> Send the report to finance?</div>
      <div className="mt-2.5 flex gap-2">
        <span className="rounded-lg bg-ink px-2.5 py-1 text-[0.7rem] font-medium text-paper">Approve</span>
        <span className="rounded-lg border border-line bg-card px-2.5 py-1 text-[0.7rem] font-medium text-ink">Reject</span>
      </div>
    </div>
  );
}

function MiniHosts() {
  return (
    <div className="mx-6 mb-6 flex flex-wrap items-center gap-2">
      {["aws-color.svg", "google-color.svg", "azure-color.svg"].map((f) => (
        <span key={f} className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-card">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`/providers/${f}`} alt="" width={20} height={20} className="h-5 w-5 object-contain" />
        </span>
      ))}
      <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-card"><Boxes className="h-5 w-5 text-ink-2" /></span>
      <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-line bg-card"><Server className="h-5 w-5 text-ink-2" /></span>
    </div>
  );
}
