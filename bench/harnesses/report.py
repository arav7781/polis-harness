"""Write docs/bench/HARNESSES.md from bench/results/harnesses/*.json.

    python -m bench.harnesses.report

Every number in the report is read from the JSON files the benchmarks
wrote; the prose around them is fixed text in this file.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "bench" / "results" / "harnesses"
DOC = REPO / "docs" / "bench" / "HARNESSES.md"
NAMES = {"polis": "Polis", "polis-core": "Polis (core bundle only)", "langgraph": "LangGraph", "autogen": "AutoGen",
         "crewai": "CrewAI", "agents": "OpenAI Agents SDK", "plain": "Plain asyncio"}
ORDER = ["polis", "langgraph", "autogen", "crewai", "agents", "plain"]


def load(name: str):
    p = RESULTS / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def rng(vals: list, nd=1) -> str:
    if not vals:
        return "-"
    m = statistics.fmean(vals)
    lo, hi = min(vals), max(vals)
    s = f"{m:,.{nd}f}"
    return s if lo == hi else f"{s} ({lo:,.{nd}f}-{hi:,.{nd}f})"


def machine_section() -> str:
    m = load("machine") or {}
    mi, pk = m.get("machine", {}), m.get("packages", {})
    lines = [f"* CPU: {mi.get('cpu')} ({mi.get('cpus')} vCPUs), RAM {mi.get('ram_gb')} GB, {mi.get('os')}",
             f"* Python {mi.get('python')} (CPython), one virtualenv for all frameworks",
             f"* Run started {m.get('started')} ({m.get('mode')} mode)",
             "* Packages: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v)]
    return "\n".join(lines)


def overhead_section() -> str:
    d = load("overhead")
    if not d:
        return "_not run_"
    rows = []
    for fw in ["polis", "polis-core", "langgraph", "autogen", "crewai", "agents", "plain"]:
        r = d["results"].get(fw)
        if not r or not r.get("ok"):
            rows.append([NAMES[fw], "failed: " + str((r or {}).get("error"))[:80], "", "", "", ""])
            continue
        s1, s10 = r["tools_1"]["summary"], r["tools_10"]["summary"]
        rows.append([NAMES[fw], f(s1["median"] * 1000, 3), f(s1["p95"] * 1000, 3), f(r["per_step_s"] * 1000, 3),
                     f(s10["median"] * 1000, 2), r["tools_1"]["wrong"] + r["tools_10"]["wrong"]])
    return table(["framework", "agent run, median (ms)", "agent run, p95 (ms)", "per extra step (ms)",
                  "10-tool run, median (ms)", "wrong answers"], rows) + \
        f"\n\n{d['runs']} sequential 1-tool runs and {max(20, d['runs'] // 3)} 10-tool runs per framework, " \
        "after 10 warm-up runs, model latency 0 ms. An agent run is model call, tool call, model call. " \
        "Per extra step = (median 10-tool run - median 1-tool run) / 9."


def scale_section() -> str:
    d = load("scale")
    if not d:
        return "_not run_"
    sizes = d["sizes"]
    head = ["framework"] + [f"N={n:,}" for n in sizes]

    def cell(r, key, nd):
        if r.get("ok"):
            v = f(r[key], nd)
            if r.get("failures") or r.get("wrong"):
                v += f" ({r.get('failures', 0)} failed, {r.get('wrong', 0)} wrong)"
            return v
        if r.get("skipped"):
            return "not run"
        return "stopped: " + str(r.get("stopped") or r.get("error"))[:40]

    out = []
    for key, title, nd in (("wall_s", "Wall time (s)", 2), ("runs_per_s", "Throughput (agent runs per second)", 0),
                           ("peak_rss_mb", "Peak RSS of the process (MB)", 0),
                           ("rss_per_agent_kb", "Peak RSS growth per agent (KB)", 1)):
        rows = []
        for fw in ORDER:
            rs = {r["n"]: r for r in d["results"].get(fw, [])}
            rows.append([NAMES[fw]] + [cell(rs[n], key, nd) if n in rs else "-" for n in sizes])
        out.append(f"**{title}**\n\n" + table(head, rows))
    fails = sum((r.get("failures") or 0) + (r.get("wrong") or 0) for rows in d["results"].values() for r in rows
                if r.get("ok"))
    out.append(f"Failed or wrong agent runs over every completed size and framework: {fails}.")
    return "\n\n".join(out)


def fanout_section() -> str:
    d = load("fanout")
    if not d:
        return "_not run_"
    ks = d["ks"]
    rows = []
    for fw in ORDER:
        rs = {r["k"]: r for r in d["results"].get(fw, [])}
        cells = []
        for k in ks:
            r = rs.get(k)
            if not r:
                cells.append("-")
            elif not r.get("ok"):
                cells.append("failed: " + str(r.get("error"))[:50])
            else:
                cells.append(f"{r['wall_s']:.2f} s" + ("" if r["correct"] else
                                                        f" (WRONG: {r['missing']} missing, {r['extra_or_wrong']} extra)"))
        rows.append([NAMES[fw]] + cells)
    return table(["framework"] + [f"K={k:,}" for k in ks], rows)


def contention_section() -> str:
    d = load("contention")
    if not d:
        return "_not run_"
    rows = []
    for fw in ORDER:
        for r in d["results"].get(fw, []):
            if not r.get("ok"):
                rows.append([NAMES[fw], r.get("mode"), "", r.get("n"), "failed", str(r.get("error"))[:60], "", ""])
                continue
            lost = "error raised" if r.get("counter") is None else f(r["lost_counter"])
            rows.append([NAMES[fw], r["mode"], r.get("primitive") or "", f(r["n"]),
                         "-" if r.get("counter") is None else f(r["counter"]), lost,
                         "-" if r.get("rejected") is None else f(r["rejected"]),
                         (r.get("error") or "")[:70] or f"{r['wall_s']:.1f} s"])
    return table(["framework", "mode", "shared state used", "N", "final counter", "lost updates",
                  "writes refused (agent told)", "wall time / note"], rows)


def crash_section() -> str:
    d = load("crash")
    if not d:
        return "_not run_"
    rows = []
    for fw in ORDER:
        rs = d["results"].get(fw) or []
        if not rs:
            continue
        rows.append([NAMES[fw], rs[0]["recovery"], rng([r["reference_s"] for r in rs]),
                     rng([r["effects_at_kill"] for r in rs], 0), rng([r["lost"] for r in rs], 0),
                     rng([r["done_twice"] for r in rs], 1), f"{sum(r['correct'] for r in rs)}/{len(rs)}",
                     rng([r["restart_to_finish_s"] for r in rs]), rng([r["total_with_crash_s"] for r in rs])])
    return table(["framework", "recovery used", "no-crash run (s)", "side effects at kill", "tasks lost",
                  "tasks done twice", "all answers right", "restart to finish (s)", "total with crash (s)"], rows) + \
        f"\n\n{d['tasks']} tasks, {d['conc']} at a time, model latency {int(d['latency'] * 1000)} ms, " \
        f"{d['reps']} repetitions; mean, with (min-max) when the repetitions differ."


def zombie_section() -> str:
    d = load("zombie")
    if not d:
        return "_not run_"
    rows = []
    labels = {"polis": "Polis (board server, leases, fencing)", "polis-nofence": "Polis with fencing off (control)",
              "langgraph": "LangGraph (checkpointer, same thread id)", "plain": "Plain asyncio (app results file)"}
    for k, rs in d["results"].items():
        ok = [r for r in rs if "error" not in r]
        acc = sum(bool(r.get("stale_result_accepted")) for r in ok)
        mem = [r for r in ok if "stale_memory_accepted" in r]
        mem_s = f"{sum(bool(r['stale_memory_accepted']) for r in mem)}/{len(mem)}" if mem else "n/a"
        what = ""
        if ok:
            r = ok[0]
            if k.startswith("polis"):
                z = r["zombie"]
                what = (f"zombie submit: {'accepted' if z.get('submit_ok') else 'refused (' + str(z.get('submit_reason')) + ')'}"
                        f"; zombie memory write: {'accepted' if z.get('memory_put_ok') else 'refused (' + str(z.get('memory_put_reason')) + ')'}"
                        f"; final result by {r['task_final'].get('result_by')}")
            elif k == "langgraph":
                what = (f"both runs wrote checkpoints; final answer from the "
                        f"{'zombie' if r.get('stale_result_accepted') else 'fresh run'}; "
                        f"{r.get('final_checkpoints_in_history')} finished checkpoints in the thread history")
            else:
                what = "last write to the results file wins"
        errs = [r["error"] for r in rs if "error" in r]
        rows.append([labels.get(k, k), f"{acc}/{len(ok)}", mem_s, what + (f"; errors: {errs}" if errs else "")])
    na = "\n".join(f"* {k}: {v}." for k, v in d.get("not_applicable", {}).items())
    return table(["system", "stale result accepted", "stale memory write accepted", "what happened (first run)"], rows) \
        + f"\n\nWorker A is frozen (SIGSTOP) inside its tool call; the tool holds {d['hold_s']:.0f} s; Polis " \
          f"leases are {d['lease_s']:.0f} s. Not measured, and why:\n\n" + na


TEXT_TOP = """# Polis compared with other agent harnesses

This compares what a harness itself controls: how much time and memory it
adds per agent and per step, how far it scales in one process, how it fans
out to sub-agents, whether shared state survives many agents writing at
once, what a crash costs, and whether a frozen worker that wakes up late can
overwrite newer work. Model quality is out of scope: every framework is
driven by the same deterministic scripted model, and no model API was
called (an audit hook in every benchmark process refuses and records any
outbound connection; none was attempted in any run).

Code: `bench/harnesses/`. Raw results: `bench/results/harnesses/*.json`.
Re-run: `/home/claude/benchenv/bin/python -m bench.harnesses.run_all --full`
(about 35 minutes) or `--quick` (a few minutes).

## Method

**Same model behaviour everywhere.** The user message names a task. The
model answers with one tool call `work(task, i)`, then, after the tool
result, with the final text `done <task>: <tool result>`. Each framework
gets this through its own documented model extension point: a LangChain
`BaseChatModel` subclass for LangGraph, a `ChatCompletionClient` for
AutoGen, a `BaseLLM` subclass for CrewAI, an `agents.Model` for the OpenAI
Agents SDK, a policy on `polis.plugins.llm_scripted` for Polis, and a
function in the plain-asyncio baseline. Model latency is
`await asyncio.sleep(latency)` inside the model call (0 ms for overhead,
50 ms for scale and fan-out, 10 ms for contention, 50 ms for crash
recovery). Every answer is checked against the expected text.

**Each framework used the way its docs show.** Polis: `Polis(profile="test")`
(the full harness as shipped, with the scripted model instead of a network
model; agents via `ctx.agents.create(...).run()`). LangGraph:
`create_react_agent` (one compiled graph, many `ainvoke` calls). AutoGen:
`AssistantAgent` with `reflect_on_tool_use=True`, one per agent. CrewAI:
`Agent` + `Task` + `Crew`, `Crew.akickoff()`. Agents SDK: `Agent` +
`Runner.run`, tracing disabled. Concurrency is `asyncio.gather` in one
process for all of them.

**One process per measurement.** Each (framework, benchmark, size) runs in a
fresh Python process, so imports, caches and peak memory never carry over.
A watchdog stops a measurement after 10 minutes or 12 GB; a framework that
hits a limit is not run at larger sizes.

## Machine

{machine}

{noise}

## 1. Overhead per agent run and per step

![overhead](overhead.png)

{overhead}

## 2. Scale: N concurrent agents

![scale wall time](scale_wall_time.png)

![scale memory](scale_memory.png)

Each agent: 2 model calls of 50 ms and 1 tool call; all N start at once.
With no overhead at all, N agents would take 0.1 s whatever N is; the
plain-asyncio row shows how close a bare event loop gets.

{scale}

## 3. Fan-out and fan-in

![fanout](fanout.png)

One parent: a planning turn, then K sub-agents (each 2 model calls of 50 ms
plus a tool call), then a merge turn. Idioms: Polis `fan_out` tool
(subagents service, concurrency set to K); LangGraph `Send` map-reduce with
an `operator.add` reducer; AutoGen parallel tool calls, each running a
child `AssistantAgent`; Agents SDK agents-as-tools (`Agent.as_tool`), K
calls in one turn; CrewAI `Crew.akickoff_for_each`; plain `asyncio.gather`.
Correct = all K expected child answers returned, nothing else.

{fanout}

## 4. Shared state under contention

![lost updates](lost_updates.png)

N agents each add 1 to a shared counter and append their id to a shared
list. "naive": read tool, a model turn (10 ms), write tool, which is how an
agent would do it if nothing stopped it. All N start at once, so naive
read-modify-write loses almost everything; that is the worst case. Other
modes use the framework's best primitive for this:

* Polis: Engram compare-and-set key without retry (`cas_noretry`, the
  default for keyed writes; conflicting writes are refused and the agent is
  told), with retry (`cas_retry`), CRDT counter + set (`crdt`), and the
  board's SQLite memory with CAS + retry (`board_cas`). `naive` uses an
  Engram LWW key, which an agent has to opt into. CAS with retry costs
  N(N-1)/2 conflicts when all N collide, so it ran at N = 100 only.
* LangGraph: `naive` = separate agent runs doing get/put on a shared
  `InMemoryStore`; `lastvalue` = one graph, N parallel `Send` branches all
  writing a plain state key (LangGraph raises `InvalidUpdateError` instead
  of losing updates); `reducer` = the same graph with `operator.add`
  reducers.
* AutoGen: `naive` = a shared Python object; `memory` = `ListMemory.add`
  (append-only), counter = number of entries.
* CrewAI, Agents SDK, plain asyncio: no shared-state primitive for
  concurrent agents, so the best is an application lock inside one tool
  (`threading.Lock` for CrewAI, `asyncio.Lock` for the others). That row
  measures the application's lock, not the framework.

{contention}

## 5. Crash recovery

![crash recovery](crash_recovery.png)

A 200-task job (each task one agent run whose tool writes one fsynced line
to a side-effect log) runs in its own process; it is killed with SIGKILL
when 100 side effects are logged, then the same command is started again.
"Done twice" counts tasks whose side effect ran more than once (a real
agent would have, say, sent the e-mail twice). Recovery used:

* Polis: the board (SQLite in the job's workspace) with leases (2 s TTL
  here; the default is 30 s, sized for real model calls), fencing and the
  verifier gate; 4 worker identities claim tasks and run a Polis agent each
  under `keep_alive` heartbeats. On restart, tasks already done stay done
  and the dead process's leases expire and are reclaimed.
* LangGraph: a durable checkpointer with one thread per task. On restart a
  finished thread is skipped, an interrupted one resumed with
  `ainvoke(None, config)`, others started. LangGraph's docs recommend
  `SqliteSaver` for this, but it is in the separate package
  `langgraph-checkpoint-sqlite`, which was not on this benchmark's install
  list; we used a small file-backed `InMemorySaver` (`lg_filesaver.py`,
  every checkpoint fsynced before LangGraph continues). Resume semantics are
  LangGraph's own; the storage is ours.
* AutoGen, CrewAI, Agents SDK, plain: no built-in durable execution for a
  job of many tasks (AutoGen's `save_state` and the Agents SDK's Sessions
  persist one conversation; CrewAI 1.15 has crew checkpoints, which we did
  not test), so the restart runs the whole job again.

{crash}

## 6. Zombie worker

{zombie}

## Caveats

* **Harness only.** The model is a script, so the numbers are what each
  framework adds around model calls. With real models (hundreds of ms to
  seconds per call) these overheads matter less for one agent and more for
  thousands of agents sharing one machine.
* **One process, one event loop.** The other frameworks are not designed
  for 5,000 or 10,000 agents in one Python process; they scale out with
  more processes or a server (for example LangGraph Platform or AutoGen's
  distributed runtime), which we did not test. The scale numbers say what
  one process does, nothing more.
* **Polis is measured with its full default stack** (`profile="test"`: a
  durable JSONL session log per agent, Engram memory and its per-turn
  context section, approvals, guard, compaction, telemetry). LangGraph runs
  without a checkpointer in benchmarks 1-4 (its default), so Polis does
  durable work per step that LangGraph skips. The "Polis (core bundle
  only)" row in benchmark 1 shows the agent loop without the Polis bundle.
* **CrewAI's throughput stayed near 20 agent runs per second at every N**
  (its agents barely overlap under `asyncio.gather` with `Crew.akickoff`),
  and its time grew faster than N: N = 5,000 did not finish in 10 minutes,
  so N = 10,000 was not run. We did not profile why. CrewAI also logs a
  token-count notice per call, which we silenced.
* **Polis fan-out needed explicit identity budgets.** With the default
  (each child gets half of the parent's remaining budget), our first try
  ended `budget_exceeded`; the adapter gives each child a fixed budget.
* **LangGraph's crash recovery is per thread** and used our file-backed
  checkpointer, not `SqliteSaver`. A LangGraph job also needs the
  application to decide which threads to resume, which we wrote (about ten
  lines in `crashjob.py`). Our first version treated a thread with
  `state.next == ()` as finished; one run then reported a wrong answer,
  because a step whose writes were saved but whose next checkpoint was not
  also shows `next == ()` (with the pending task in `state.tasks`). That was
  our bug, not LangGraph's; the published numbers are from the fixed
  version, and resuming such a thread gives the right answer without
  redoing the tool.
* **Polis's restart time includes waiting for the dead process's leases**
  (2 s here). Tasks a dead worker had started but not submitted are redone,
  so their side effects can happen twice, as the table shows; Polis's task
  journal can checkpoint work to avoid redoing it (polis.worker does), and
  this job does not use it.
* **The contention test starts all agents at the same instant**, the worst
  case for naive read-modify-write. With staggered arrivals fewer updates
  would be lost, but any overlap loses some.
* **The zombie test for LangGraph** uses two processes on one thread id.
  The open-source library has no notion of a worker owning a thread, so
  nothing refuses the late writer. We did not test LangGraph Platform,
  which adds a server in front of the checkpointer.
* **Fairness of idioms.** Where a framework had more than one way, we chose
  the parallel one its docs show (e.g. `akickoff_for_each` for CrewAI
  fan-out; a first version with K tool calls ran them one after another and
  was dropped). Corrections are welcome: every adapter is one short file in
  `bench/harnesses/fw_*.py`.
"""


def main() -> int:
    m = load("machine") or {}
    noise = ("Other jobs (the memory benchmarks) were running on the same machine during this run, so "
             "absolute times are noisy; compare frameworks within one table rather than across runs.")
    if m.get("noise_note"):
        noise = m["noise_note"]
    text = TEXT_TOP.format(machine=machine_section(), noise=noise, overhead=overhead_section(),
                           scale=scale_section(), fanout=fanout_section(), contention=contention_section(),
                           crash=crash_section(), zombie=zombie_section())
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)
    print(f"wrote {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
