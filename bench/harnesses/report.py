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
NAMES = {"polis": "Polis", "polis-core": "Polis (core bundle only)", "polis-http": "Polis (HTTP)",
         "langgraph": "LangGraph", "autogen": "AutoGen", "crewai": "CrewAI", "agents": "OpenAI Agents SDK",
         "plain": "Plain asyncio", "opencode": "OpenCode", "dsh": "DeepSeek Harness"}
ORDER = ["polis", "polis-http", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]
OVERHEAD_ORDER = ["polis", "polis-core", "polis-http", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain"]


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
             f"* Run started {m.get('started')} ({m.get('mode')} mode)" + _load(m),
             "* Packages: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v)]
    for r in m.get("partial_reruns") or []:
        lines.append(f"* Re-run of {', '.join(r.get('frameworks') or [])} only, started {r.get('started')}"
                     + _load(r))
    return "\n".join(lines)


def _load(m: dict) -> str:
    a, b = m.get("loadavg_at_start"), m.get("loadavg_at_end")
    if not a:
        return ""
    s = f"; 1-minute load average {a[0]:.1f} at the start"
    return s + (f", {b[0]:.1f} at the end" if b else "")


def overhead_section() -> str:
    d = load("overhead")
    if not d:
        return "_not run_"
    rows = []
    for fw in OVERHEAD_ORDER:
        r = d["results"].get(fw)
        if r is None:
            continue
        if not r.get("ok"):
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
            ps = [x for x in r.get("passes") or [] if x is not None]
            if key == "wall_s" and len(ps) > 1:
                v += f" ({f(min(ps), nd)}-{f(max(ps), nd)})"
            if r.get("failures") or r.get("wrong"):
                v += f" ({r.get('failures', 0)} failed, {r.get('wrong', 0)} wrong)"
            return v
        if r.get("skipped"):
            return "not run"
        return "stopped: " + str(r.get("stopped") or r.get("error"))[:40]

    out = []
    for key, title, nd in (("wall_s", "Wall time (s): median of the passes, fastest and slowest in brackets", 2), ("runs_per_s", "Throughput (agent runs per second)", 0),
                           ("peak_rss_mb", "Peak RSS of the process (MB)", 0),
                           ("rss_per_agent_kb", "Peak RSS growth per agent (KB)", 1)):
        rows = []
        for fw in ORDER:
            if fw not in d["results"]:
                continue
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
        if fw not in d["results"]:
            continue
        rs = {r["k"]: r for r in d["results"].get(fw, [])}
        cells = []
        for k in ks:
            r = rs.get(k)
            if not r:
                cells.append("-")
            elif not r.get("ok"):
                cells.append("failed: " + str(r.get("error"))[:50])
            else:
                ps = [x for x in r.get("passes") or [] if x is not None]
                rg = f" ({min(ps):.2f}-{max(ps):.2f})" if len(ps) > 1 else ""
                cells.append(f"{r['wall_s']:.2f} s{rg}" + ("" if r["correct"] else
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


def _polis_now() -> dict:
    """Polis's current numbers in the shape of polis_before.json."""
    out: dict = {}
    ov = load("overhead") or {}
    o = {}
    for fw in ("polis", "polis-core"):
        r = (ov.get("results") or {}).get(fw)
        if r and r.get("ok"):
            o[fw] = {"run_ms": r["tools_1"]["summary"]["median"] * 1000, "step_ms": r["per_step_s"] * 1000,
                     "run10_ms": r["tools_10"]["summary"]["median"] * 1000}
    out["overhead"] = o
    sc = load("scale") or {}
    out["scale"] = {str(r["n"]): {"wall_s": r["wall_s"], "peak_rss_mb": r["peak_rss_mb"]}
                    for r in (sc.get("results") or {}).get("polis", []) if r.get("ok")}
    fo = load("fanout") or {}
    out["fanout"] = {str(r["k"]): {"wall_s": r["wall_s"], "correct": r["correct"]}
                     for r in (fo.get("results") or {}).get("polis", []) if r.get("ok")}
    cr = load("crash") or {}
    rs = (cr.get("results") or {}).get("polis") or []
    out["crash"] = {"done_twice": [r["done_twice"] for r in rs],
                    "restart_to_finish_s": [r["restart_to_finish_s"] for r in rs],
                    "total_with_crash_s": [r["total_with_crash_s"] for r in rs]}
    return out


def changes_table() -> str:
    """Before/after for Polis: the first published run; the old and the new
    code measured interleaved on this machine (rerun_baseline.py), which is
    the fair comparison when other jobs share the machine; and this run."""
    before = load("polis_before")
    if not before:
        return "_no baseline recorded_"
    rerun = load("polis_before_rerun") or {}
    old, new = rerun.get("old"), rerun.get("new")
    now = _polis_now()

    def g(d, *path):
        for k in path:
            if not isinstance(d, dict) or k not in d:
                return None
            d = d[k]
        return d

    def val(d, path, is_list):
        v = g(d, *path)
        if is_list:
            return statistics.fmean(v) if v else None
        return v

    def change(label, ref, a):
        if a is None or ref is None:
            return "-"
        if label.startswith("crash: tasks done twice"):
            return "same" if a == ref else f"{a - ref:+.1f}"
        if "RSS" in label:
            return f"{(a - ref) / ref * 100:+.0f}%" if ref else "-"
        if ref <= 0 or a <= 0:
            return "-"
        return "same" if a == ref else (f"{ref / a:.1f}x faster" if a < ref else f"{a / ref:.1f}x slower")

    rows_spec = [
        ("agent run, median (ms)", ("overhead", "polis", "run_ms"), 2, False),
        ("per extra step (ms)", ("overhead", "polis", "step_ms"), 2, False),
        ("10-tool run, median (ms)", ("overhead", "polis", "run10_ms"), 1, False),
    ] + [(f"{int(n):,} agents at once (s)", ("scale", n, "wall_s"), 2, False) for n in ("1000", "5000", "10000")] + \
        [("peak RSS, 10,000 agents (MB)", ("scale", "10000", "peak_rss_mb"), 0, False)] + \
        [(f"fan-out K={int(k):,} (s)", ("fanout", k, "wall_s"), 2, False) for k in ("100", "1000")] + \
        [("crash: tasks done twice", ("crash", "done_twice"), 1, True),
         ("crash: restart to finish (s)", ("crash", "restart_to_finish_s"), 1, True)]
    paired = bool(old and new)
    head = ["Polis, full stack", "first published run"]
    if paired:
        head += ["old code, paired", "new code, paired", "change (paired)"]
    head += ["this run (tables above)", "change vs first run"]
    rows = []
    for label, path, nd, is_list in rows_spec:
        b = val(before, path, is_list)
        a = val(now, path, is_list)
        row = [label, f(b, nd)]
        if paired:
            o, n = val(old, path, is_list), val(new, path, is_list)
            row += [f(o, nd), f(n, nd), change(label, o, n)]
        row += [f(a, nd), change(label, b, a)]
        rows.append(row)
    note = ""
    core = g(now, "overhead", "polis-core", "run_ms")
    if core is not None:
        note += (f"\n\nFor reference, the core bundle alone (agent loop, session log, tools, no Polis "
                 f"bundle) takes {core:.2f} ms per agent run in this run.")
    if paired:
        la, lb = rerun.get("loadavg_at_start"), rerun.get("loadavg_at_end")
        ld = f" (1-minute load average {la[0]:.1f} at the start, {lb[0]:.1f} at the end)" if la and lb else ""
        note += (f"\n\n\"Paired\": the old code (commit {rerun.get('commit', '?')}, extracted with `git archive` "
                 f"into a scratch directory, same virtualenv) and the new code measured one after the other, "
                 f"measurement by measurement, {rerun.get('when', '')}{ld}, by "
                 "`bench/harnesses/rerun_baseline.py`, each with its own benchmark worker. Other jobs share "
                 "this machine and come and go, so the paired columns are the fair before/after; the "
                 "first published run and this run each had their own share of that noise. \"New\" is the "
                 "working tree, which also holds Engram engine changes made at the same time by another "
                 "engineer (its group commit no longer delays a lone writer, among others); the changes "
                 "listed below are the harness side.")
    return table(head, rows) + note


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



def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def http_section() -> str:
    """Polis in process, then every harness that reaches the model through the HTTP stub."""
    ov, sc, fo = load("overhead") or {}, load("scale") or {}, load("fanout") or {}
    rows = []
    for fw in ("polis", "polis-http", "opencode", "dsh"):
        o = (ov.get("results") or {}).get(fw) or {}
        srs = {r["n"]: r for r in (sc.get("results") or {}).get(fw, [])}
        frs = {r["k"]: r for r in (fo.get("results") or {}).get(fw, [])}

        def sw(n):
            r = srs.get(n)
            if not r:
                return "-"
            return f(r["wall_s"], 2) if r.get("ok") else ("not run" if r.get("skipped") else
                                                            "stopped: " + str(r.get("stopped") or r.get("error"))[:30])

        def rss(n):
            r = srs.get(n)
            return f(r["peak_rss_mb"], 0) if r and r.get("ok") else "-"

        fk = frs.get(1000) or {}
        rows.append([NAMES[fw],
                     f(o["tools_1"]["summary"]["median"] * 1000, 2) if o.get("ok") else "-",
                     f(o["per_step_s"] * 1000, 2) if o.get("ok") else "-",
                     sw(1000), sw(10000), rss(1000),
                     f(fk["wall_s"], 2) if fk.get("ok") else "-"])
    calls = []
    for fw in ("polis-http", "opencode", "dsh"):
        r = (sc.get("results") or {}).get(fw, [])
        r = next((x for x in r if x.get("ok") and x.get("n") == 1000), None)
        st = (r or {}).get("stub_stats") or {}
        if st:
            calls.append(f"{NAMES[fw]}: {st.get('model_agent', 0):,} model requests"
                         + (f", {st.get('mcp_tools/call', 0):,} MCP tool calls" if st.get("mcp_tools/call") else "")
                         + " for 1,000 agents (one warm-up agent included)")
    return table(["system", "agent run, median (ms)", "per extra step (ms)", "1,000 agents (s)",
                  "10,000 agents (s)", "peak RSS at 1,000 (MB)", "fan-out K=1,000 (s)"], rows) + \
        ("\n\nRequests the stub answered in the 1,000-agent run: " + "; ".join(calls) + "." if calls else "")


def network_section() -> str:
    """What the outbound-network checks recorded, over every results file."""
    py: set = set()
    seen = {fw: {"starts": 0, "proxy": {}, "sockets": set()} for fw in ("opencode", "dsh")}

    def note(fw: str, nw) -> None:
        if not nw or fw not in seen:
            return
        x = seen[fw]
        x["starts"] += 1
        for a in nw.get("proxy_attempts") or []:
            x["proxy"][a] = x["proxy"].get(a, 0) + 1
        x["sockets"].update(nw.get("foreign_sockets") or [])

    for name in ("overhead", "scale", "fanout", "contention"):
        for fw, rs in ((load(name) or {}).get("results") or {}).items():
            for r in (rs if isinstance(rs, list) else [rs]):
                py.update(r.get("net_attempts") or [])
                note(fw, r.get("network"))
    for fw in seen:
        for r in ((load("crash") or {}).get("results") or {}).get(fw, []):
            note(fw, (r.get("restart_info") or {}).get("network"))
    out = [f"* Python processes (every framework, the stub): outbound connections refused by the audit hook: "
           f"{', '.join(sorted(py)) if py else 'none attempted'}."]
    for fw, x in seen.items():
        n = x["starts"]
        if not n:
            continue
        att = "; ".join(f"`{k}` ({v} of {n} starts)" for k, v in sorted(x["proxy"].items())) or "none"
        out.append(f"* {NAMES[fw]} (server and SDK driver, {n} starts recorded): requests the refusing proxy "
                   f"received: {att}. Non-loopback sockets seen by the sampler: "
                   f"{', '.join(sorted(x['sockets'])) or 'none'}.")
        if fw == "opencode" and any("registry.npmjs.org" in k for k in x["proxy"]):
            out.append("  The registry request is OpenCode installing `@opencode-ai/plugin` into its config "
                       "directory when it loads its config (\"background dependency install\" in its log); "
                       "no setting turns it off in 1.19.6. It was refused, OpenCode logged the failure and carried on.")
    return "\n".join(out)


def deepseek_section() -> str:
    pv = (load("provenance") or {}).get("deepseek_harness") or {}
    if not pv:
        return "_not checked_"
    py = pv.get("pypi_deepseek_harness") or {}
    off = pv.get("official_project") or {}
    npm = off.get("npm") or {}
    return "\n".join([
        f"The rows are the official project, {off.get('github')}: the npm packages `{npm.get('package')}` "
        f"{npm.get('latest')} (repository {npm.get('repository')}) and `@deepseek-ai/dsh-sdk-client` "
        f"{npm.get('latest')}, pinned in `bench/harnesses/dsh/`. They need Node `{(npm.get('engines') or {}).get('node')}`; "
        f"we ran them on {str(pv.get('local_node', '?')).split(',')[0]}.",
        "",
        f"**PyPI's `deepseek-harness` {py.get('version')} is something else**: its URLs point to "
        f"`{(py.get('project_urls') or {}).get('Homepage')}` (a personal account, not the `deepseek-ai` "
        f"organisation) and it describes itself as \"{py.get('summary')}\", a client for the DeepSeek API. "
        "It was not installed.",
    ])


def opencode_provenance() -> str:
    pv = (load("provenance") or {}).get("opencode") or {}
    if not pv:
        return ""
    npm = pv.get("npm") or {}
    sdk, cli = npm.get("@opencode-ai/sdk") or {}, npm.get("opencode-ai") or {}
    return (f"Packages: `@opencode-ai/sdk` {sdk.get('version')} (maintainers {', '.join(sdk.get('maintainers') or [])}) "
            f"and `opencode-ai` {cli.get('version')} (maintainer {', '.join(cli.get('maintainers') or [])}; published "
            f"by {cli.get('publisher')}). Neither declares a repository on npm, so we checked the source: "
            + "; ".join(pv.get("cross_check") or []) + ". " + (pv.get("note") or ""))


def round2_table() -> str:
    d = load("polis_round2_paired")
    if not d:
        return "_not recorded_"
    rows = []
    spec = [("agent run, median (ms)", "overhead", "run_ms", 2), ("10-tool run, median (ms)", "overhead", "run10_ms", 2),
            ("1,000 agents at once (s)", "scale1000", "wall_s", 2), ("5,000 agents at once (s)", "scale5000", "wall_s", 2),
            ("10,000 agents at once (s)", "scale10000", "wall_s", 2),
            ("peak RSS, 10,000 agents (MB)", "scale10000", "peak_rss_mb", 0),
            ("fan-out K=100 (s)", "fanout100", "wall_s", 2), ("fan-out K=1,000 (s)", "fanout1000", "wall_s", 2)]
    for label, k, key, nd in spec:
        b = _mean([x.get(key) for x in d.get(k, {}).get("before", [])])
        a = _mean([x.get(key) for x in d.get(k, {}).get("after", [])])
        if b is None or a is None:
            continue
        ch = (f"{(a - b) / b * 100:+.0f}%" if "RSS" in label else
              (f"{b / a:.1f}x faster" if a < b else f"{a / b:.1f}x slower"))
        rows.append([label, f(b, nd), f(a, nd), ch])
    la, lb = d.get("loadavg_start"), d.get("loadavg_end")
    return table(["Polis, full stack", "before round 2", "after round 2", "change"], rows) + \
        (f"\n\nMeasured {d.get('started')} to {d.get('finished')}; 1-minute load average {la[0]:.1f} at the start "
         f"and {lb[0]:.1f} at the end (the memory benchmarks shared the machine), so read the ratios rather than "
         "the absolute times." if la and lb else "")


def losses_section() -> str:
    """Where another harness beats Polis in this run (generated, so it cannot go stale)."""
    ov, sc, fo = load("overhead") or {}, load("scale") or {}, load("fanout") or {}
    others = [fw for fw in ORDER if fw not in ("polis", "polis-http", "plain")]
    out = []
    o = ov.get("results") or {}
    p = o.get("polis") or {}
    if p.get("ok"):
        for label, get, unit in (("agent run, median", lambda r: r["tools_1"]["summary"]["median"] * 1000, "ms"),
                                 ("per extra step", lambda r: r["per_step_s"] * 1000, "ms")):
            pv = get(p)
            better = [(NAMES[fw], get(o[fw])) for fw in others if (o.get(fw) or {}).get("ok") and get(o[fw]) < pv]
            if better:
                out.append(f"* **{label}**: Polis {pv:.2f} {unit}; faster: " +
                           ", ".join(f"{n} {v:.2f} {unit}" for n, v in better) + ".")
    s = sc.get("results") or {}
    for n in sc.get("sizes") or []:
        pr = next((r for r in s.get("polis", []) if r.get("n") == n and r.get("ok")), None)
        if not pr:
            continue
        better = [(NAMES[fw], r) for fw in others for r in s.get(fw, [])
                  if r.get("n") == n and r.get("ok") and r["wall_s"] < pr["wall_s"]]
        if better and n >= 1000:
            out.append(f"* **{n:,} agents at once**: Polis {pr['wall_s']:.2f} s; faster: " +
                       ", ".join(f"{nm} {r['wall_s']:.2f} s" for nm, r in better) + ".")
    pr = next((r for r in s.get("polis", []) if r.get("n") == 10000 and r.get("ok")), None)
    if pr:
        smaller = [(NAMES[fw], r) for fw in others for r in s.get(fw, [])
                   if r.get("n") == 10000 and r.get("ok") and r["peak_rss_mb"] < pr["peak_rss_mb"]]
        if smaller:
            out.append(f"* **peak memory, 10,000 agents**: Polis {pr['peak_rss_mb']:.0f} MB; less: " +
                       ", ".join(f"{nm} {r['peak_rss_mb']:.0f} MB" for nm, r in smaller) + ".")
    fr = fo.get("results") or {}
    for k in fo.get("ks") or []:
        pr = next((r for r in fr.get("polis", []) if r.get("k") == k and r.get("ok")), None)
        if not pr or k < 100:
            continue
        better = [(NAMES[fw], r) for fw in others for r in fr.get(fw, [])
                  if r.get("k") == k and r.get("ok") and r.get("correct") and r["wall_s"] < pr["wall_s"]]
        if better:
            out.append(f"* **fan-out K={k:,}**: Polis {pr['wall_s']:.2f} s; faster: " +
                       ", ".join(f"{nm} {r['wall_s']:.2f} s" for nm, r in better) + ".")
    if not out:
        return "In this run no other harness (the plain-asyncio floor aside) was faster or smaller than Polis on these measures."
    return "\n".join(out) + ("\n\nThe plain-asyncio baseline (no framework) is faster than every harness on every "
                             "timing and is left out of this list. Polis does more durable work per step than any "
                             "of the others (a session log line per event, signed identities, leases, Engram's "
                             "episode per finished agent, the per-turn memory section), all on one event loop.")

TEXT_TOP = """# Polis compared with other agent harnesses

_Who ran what: overhead, scale, fan-out and shared state are the independent tester's runs of the frozen code
(2 January 2027). Crash recovery and the late writer are still the authors' own runs of 30 and 31 December 2026; the
independent ones are pending._

This compares what a harness itself controls: how much time and memory it
adds per agent and per step, how far it scales, how it fans out to
sub-agents, whether shared state survives many agents writing at once, what a
crash costs, and whether a frozen worker that wakes up late can overwrite
newer work. Model quality is out of scope: every framework is driven by the
same deterministic scripted model, and no model API was called (an audit hook
in every Python benchmark process refuses and records any outbound
connection, and the processes of OpenCode and DeepSeek Harness run behind a
refusing, logging proxy;
see "Network" below).

Systems: Polis, LangGraph, AutoGen, CrewAI, the OpenAI Agents SDK, OpenCode and
DeepSeek Harness (the last two driven through their official SDKs), with a
plain-asyncio loop as the floor.

This benchmark was designed and run by Polis's own authors. Every adapter is one
short file in `bench/harnesses/`, and corrections are welcome.

Code: `bench/harnesses/`. Raw results: `bench/results/harnesses/*.json` (the
previous run's files are kept in `bench/results/harnesses/previous/`).
Re-run: `/home/claude/benchenv/bin/python -m bench.harnesses.run_all --full`
(about an hour) or `--quick` (a few minutes); add `--frameworks opencode` to
re-run one framework and keep the others' results.

## Method

**Same model behaviour everywhere.** The user message names a task. The
model answers with one tool call `work(task, i)`, then, after the tool
result, with the final text `done <task>: <tool result>`. Each Python
framework gets this through its own documented model extension point: a
LangChain `BaseChatModel` subclass for LangGraph, a `ChatCompletionClient`
for AutoGen, a `BaseLLM` subclass for CrewAI, an `agents.Model` for the
OpenAI Agents SDK, a policy on `polis.plugins.llm_scripted` for Polis, and a
function in the plain-asyncio baseline. Model latency is
`await asyncio.sleep(latency)` inside the model call (0 ms for overhead,
50 ms for scale and fan-out, 10 ms for contention, 50 ms for crash
recovery). Every answer is checked against the expected text.

**Harnesses that need HTTP.** OpenCode and DeepSeek Harness are TypeScript
programs: they reach a model over HTTP and outside tools over MCP. They get the same behaviour from a scripted
OpenAI-compatible server on 127.0.0.1 (`http_stub.py`: the same `decide`
function, the same latency per call, plain JSON or server-sent events) and
the `work` tool from an MCP server on the same stub. So that this is not
compared only with in-process models, **Polis is also run through the same
stub** ("Polis (HTTP)": the same `Polis(profile="test")` with its
OpenAI-compatible adapter `polis.plugins.llm_openai` instead of the scripted
plugin; its tools stay in process) for overhead, scale and fan-out. The stub
is a separate process; neither its CPU nor its memory is counted for anyone.
One fix was needed on the way: the stub's listening socket at first lacked
`TCP_NODELAY` on accepted connections, which added about 40 ms to every
response whose headers and body went out separately (Nagle plus delayed
ACK); every number here is from the fixed stub.

**Each framework used the way its docs show.** Polis: `Polis(profile="test")`
(the full harness as shipped, with the scripted model instead of a network
model; agents via `ctx.agents.create(...).run()`). LangGraph:
`create_react_agent` (one compiled graph, many `ainvoke` calls). AutoGen:
`AssistantAgent` with `reflect_on_tool_use=True`, one per agent. CrewAI:
`Agent` + `Task` + `Crew`, `Crew.akickoff()`. Agents SDK: `Agent` +
`Runner.run`, tracing disabled. OpenCode: `createOpencodeServer` +
`createOpencodeClient` of `@opencode-ai/sdk` (Node, `opencode/driver.mjs`),
agents defined in the config with every built-in tool off and only the
benchmark tools on, one `session.create` + `session.prompt` per agent run.
DeepSeek Harness: `DeepSeekHarness.session().run()` of
`@deepseek-ai/dsh-sdk-client` on a new session per agent run
(`dsh/driver.mjs`), profile `sdk-minimal` (the one its own `BENCHMARK.md`
names) with its built-in tools off and only the benchmark tools on.
Concurrency is `asyncio.gather` in one Python process for the Python
frameworks; for OpenCode and DeepSeek Harness the Python worker sends the runs
to the SDK driver, and the sessions run concurrently in the one server
(runtime) process.

**One process per measurement.** Each (framework, benchmark, size) runs in a
fresh process (with its own server, runtime and stub where used), so
imports, caches and peak memory never carry over. A watchdog stops a
measurement after 10 minutes or 12 GB (counting every process the
measurement started); a framework that hits a limit is not run at larger
sizes.

## Machine and run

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
plain-asyncio row shows how close a bare event loop gets. Peak RSS is the
Python process for the Python frameworks, and the server (runtime) plus its
SDK driver for OpenCode and DeepSeek Harness.

{scale}

## 3. Fan-out and fan-in

![fanout](fanout.png)

One parent: a planning turn, then K sub-agents (each 2 model calls of 50 ms
plus a tool call), then a merge turn. Idioms: Polis `fan_out` tool
(subagents service, concurrency set to K); LangGraph `Send` map-reduce with
an `operator.add` reducer; AutoGen parallel tool calls, each running a
child `AssistantAgent`; Agents SDK agents-as-tools (`Agent.as_tool`), K
calls in one turn; CrewAI `Crew.akickoff_for_each`; OpenCode's `task` tool
(K calls in one turn, each a child session of a `mode: subagent` agent);
DeepSeek Harness's `subagent` tool (K calls in one turn; it returns at once and
each finished child reports back in a message, which starts another parent
turn; `maxActiveSubagents` raised from 8 to K); plain `asyncio.gather`. Correct = all K expected child answers returned,
nothing else.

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
* CrewAI, Agents SDK, OpenCode, DeepSeek Harness, plain asyncio: no shared-state primitive for
  concurrent agents, so the best is an application lock inside one tool
  (`threading.Lock` for CrewAI, `asyncio.Lock` for the others; the tools of
  OpenCode and DeepSeek Harness are the MCP tools of the stub, which hold the
  value and the lock).
  That row measures the application's lock, not the framework.

{contention}

## 5. Crash recovery

![crash recovery](crash_recovery.png)

A 200-task job (each task one agent run whose tool writes one fsynced line
to a side-effect log) runs in its own process group; the whole group (the
job and anything it started) is killed with SIGKILL when 100 side effects
are logged, then the same command is started again. "Done twice" counts
tasks whose side effect ran more than once (a real agent would have, say,
sent the e-mail twice). Recovery used:

* Polis: the board (SQLite in the job's workspace) with leases (2 s TTL
  here; the default is 30 s, sized for real model calls), fencing and the
  verifier gate; 4 worker identities claim tasks and run a Polis agent each
  under `keep_alive` heartbeats, through `polis.run_task`, which records
  each run's session in the task's journal. On restart, tasks already done
  stay done, the dead process's leases expire and are reclaimed, and the
  new holder continues the dead holder's transcript from the durable
  session log, so a tool whose result was logged is not called again.
* LangGraph: a durable checkpointer with one thread per task. On restart a
  finished thread is skipped, an interrupted one resumed with
  `ainvoke(None, config)`, others started. LangGraph's docs recommend
  `SqliteSaver` for this, but it is in the separate package
  `langgraph-checkpoint-sqlite`, which was not on this benchmark's install
  list; we used a small file-backed `InMemorySaver` (`lg_filesaver.py`,
  every checkpoint fsynced before LangGraph continues). Resume semantics are
  LangGraph's own; the storage is ours.
* OpenCode: its own session storage on disk (every message, tool call and
  tool result). It has no notion of a job, so, as for LangGraph, the job
  decides per task on restart (`crashjob.opencode_job`): a session whose
  last assistant message finished with text is done; one whose tool call
  completed but has no answer is continued with a new prompt in the same
  session; anything else is started again in a new session.
* DeepSeek Harness: its own session files (JSONL, the profile's default). Same
  rule as OpenCode (`crashjob.dsh_job`): a session whose file ends in a final
  answer is done; one whose tool result is on disk but has no answer is resumed
  with the SDK's `resumeSession` and a new prompt; anything else starts again.
* AutoGen, CrewAI, Agents SDK, plain: no built-in durable execution for a
  job of many tasks (AutoGen's `save_state` and the Agents SDK's Sessions
  persist one conversation; CrewAI 1.15 has crew checkpoints, which we did
  not test), so the restart runs the whole job again.

{crash}

## 6. Zombie worker

{zombie}

## 7. Model over HTTP: Polis, OpenCode and DeepSeek Harness on the same stub

The rows that matter for comparing these harnesses, side by side (all from the
tables above):

{http}

## Network

{network}

## What we changed in Polis, and why

{changes}

In the first published run Polis's full stack was slower than LangGraph,
AutoGen and the Agents SDK on every timing, while doing more durable work
per step than any of them. We profiled the default run path (cProfile, a
wall-clock stack sampler, and `perf_counter` wrappers around every plugin
hook, at 0 ms and 50 ms model latency, 1,000 to 10,000 agents) and asked
of each cost whether the guarantee it pays for needs it. The guarantees
stayed: every session event is in the OS before it is published, writes
are fenced, identities are signed and durable before use, leases and the
verifier gate are unchanged, and telemetry and the per-turn memory section
produce the same output as before. Each change has a test in
`tests/plugins/test_fast_paths.py`.

* **Engram's per-turn context is reused until something the agent may read
  changes.** It was rebuilt (a hybrid search over all of memory) on every
  turn. The plugin now keeps change counters fed by Engram's change feed:
  one for every scope agents may share, one per private agent scope, and it
  also counts ttl expiries and feed overflow. A turn whose counters, query,
  pushed records and scope chain match the last one gets the same text
  without a search. This is most of the drop in the cost per extra step.
* **The wide context search leaves out other agents' private scopes.** The
  engine dropped records an agent may not read after scoring them; in a
  swarm, other agents' private records are most of the index (each finished
  agent leaves one), so every first turn scored thousands of records only
  to throw them away, and they could crowd readable ones out of the
  over-fetched candidates. The plugin now passes the readable scopes (its
  own agent scope plus every shared scope the access policy lets it read).
  With a capability that reaches other agents' scopes, or an open policy,
  it searches everything as before.
* **The end-of-run memory write no longer blocks the event loop.** The
  episode each finished agent writes waited for Engram's group commit
  (about 2 ms) on the loop thread, one agent after another. It now runs on
  a writer thread; `run()` still returns only once it is committed, and
  concurrent agents share commits.
* **Identities are group-committed.** `identity_for` took one asyncio lock
  and two fsync'd SQLite transactions per agent (about 11 ms under load), so
  a fan-out of 1,000 subagents spent most of its time making identities one
  at a time. Requests that arrive together are now made in one transaction
  (a savepoint each, so one refused request does not undo the others), and
  a batch of new subagents is written with a few multi-row statements; the
  rows, keys and events are the same as one-by-one spawns (tested).
* **The guard's per-step identity-budget check reads from memory.** It was
  a SQLite read on the event loop before every step. The registry now
  versions each identity's budget columns (bumped after commit by every
  creation, spawn reservation, charge and retire in the process) and
  re-reads the row when the version moved, or at least every 5 s for
  changes made by another process.
* **The session log stays one write per event, but cheaper.** With other
  threads busy, `FileIO.write` (which releases the GIL) took about 0.5 ms
  per 300-byte append instead of 1 us, waiting to get the GIL back. Small
  appends now call libc `write()` through `ctypes.PyDLL`, which keeps the
  GIL for the syscall (fsync mode and large lines use the old path). A new
  session file is created with one `O_EXCL` open instead of a stat plus an
  open; the handle cache is half the open-files limit instead of 128, so
  thousands of concurrent sessions keep their handles; and the log line is
  encoded without `dataclasses.asdict`'s deep copy. The bytes on disk are
  the same.
* **Telemetry encodes plain payloads once.** Each trace line walked its
  payload in Python to cut long strings and mask secrets. Plain JSON that
  needs neither is now encoded once and checked on its text (same output,
  checked against the old code on random payloads), and session events
  reuse the session log's encoding.
* **Smaller ones.** Ids come from a pooled `os.urandom` (the same 48
  random bits each; reset after `fork`); an unchanged system prompt is not
  hashed again (`sha256` releases the GIL above 2 KiB); a workspace with no
  `POLIS.md`/`AGENTS.md`/`CLAUDE.md` costs one directory stat per turn
  instead of three.
* **Crash recovery resumes transcripts.** `polis.run_task` (also used by
  the orchestrator's workers) records each run's session in the task
  journal, fenced; a worker that takes over a task copies the dead
  holder's transcript into a new session and continues it, instead of
  starting again. Work the verifier rejected is never resumed.

Costs of round 1: peak memory at 10,000 agents was about 9% higher in its
paired run. The session handle cache keeps one open file per live session
(about 1 KB of Python objects each, plus the kernel's file entry) instead of
reopening files, and agents progress faster, so more of them are in flight
at once; the memory each finished agent leaves behind is the same as before
(measured with `tracemalloc` at 2,000 agents: 30 KB per agent old, 31 KB
new).

What round 1 did not change: the Lex prompt section, then the largest
single cost left (round 2 below), and Engram's engine, which spends about
1 ms of CPU per finished agent on its episode record (hashing, signing,
indexing). We kept one durable write per session event rather than
deferring writes past the point where listeners see the event. Everything
runs in one Python process, so all of this CPU is serialised by the GIL;
more processes (the board server already supports them) is the way past it.

## Round 2: the Lex prompt cache, cheaper access checks

Round 2 was about the memory layer (see [GOAL.md](GOAL.md), "Round 2"), but
two of its changes are on the harness path every agent takes:

* **The Lex prompt section no longer searches on every agent's first turn.**
  `LexStore.search` depends only on the query tokens that some definition is
  indexed under, and on the store. The section now keeps its hits per
  (those tokens, `LexStore.generation()`), a counter in the database moved
  in the same transaction as every write that can change a search result (a
  definition, a state, feedback, a verdict on a task that used a
  definition), in this process or another. Agents whose tasks differ only in
  ids and numbers share one search, agents that start together wait for the
  same in-flight search, and a task with no word Lex knows costs no search
  and no hop to a worker thread. The text is the same as a direct render
  (tested). Measured on the section alone, 300 agents started together:
  5.9 ms of CPU per agent before, 0.10 ms after (10.1 and 0.06 ms with a GST
  task text).
* **Engram's read filter is a dictionary lookup per scope.** The automatic
  context passes the scopes an agent may read as a search filter; the engine
  re-checked each one with `AccessPolicy.can_read` (a capability match) on
  every search, and the index looked each candidate's scope up in that list
  with `list.index`. `AccessPolicy.readable` now memoises read decisions
  per capability set, the engine filters hits by the allowed set, and the
  filter no longer doubles as the index's scope-proximity chain
  (`Query.chain`).

**Paired before/after** (`bench/results/harnesses/polis_round2_paired.json`:
the tree before round 2 and the tree after it, each with its own benchmark
workers, interleaved measurement by measurement, two repetitions each in
alternating order):

{round2}

Attribution: the tree before round 2 with only the two Lex files of round 2
swapped in (`polis/plugins/lex.py`, `polis/lex/store.py`) ran 1,000 agents
in 3.0 s (twice) and fan-out K = 1,000 in 3.5 s, so the Lex cache accounts
for the scale and fan-out gains; the Engram changes matter for agents that
search a large memory (see MEMORY.md).

## Where Polis loses in this run

Generated from the results files of this run:

{losses}

## Which "DeepSeek Harness" this is

{deepseek}

## Caveats

* **Harness only.** The model is a script, so the numbers are what each
  framework adds around model calls. With real models (hundreds of ms to
  seconds per call) these overheads matter less for one agent and more for
  thousands of agents sharing one machine.
* **One process, one event loop.** The Python frameworks are not designed
  for 5,000 or 10,000 agents in one Python process; they scale out with
  more processes or a server (for example LangGraph Platform or AutoGen's
  distributed runtime), which we did not test. OpenCode and DeepSeek Harness ran as one server process each. The scale numbers say what one process does, nothing more.
* **OpenCode and DeepSeek Harness are coding-agent runtimes, not multi-agent
  frameworks**, and neither was built for thousands of concurrent sessions in
  one process. OpenCode is built for a person (or a program) working in a repository through a few
  sessions: its system prompt, its session storage (every message part
  persisted), its file watcher and its tools are for coding. We measured
  what it can do here (sessions, prompts, tool calls through MCP, many
  concurrent sessions, sub-agents through `task`, its session storage for
  crash recovery) through its official SDK; it has no shared-state primitive
  and no task ownership. The rows of both include the HTTP and MCP round trips
  (every tool call is an MCP request) that the in-process rows do not pay;
  "Polis (HTTP)" shows what the model hop alone costs Polis. The run time
  also includes the hop from the Python worker to the SDK driver (one line
  on a pipe each way). DeepSeek Harness is a release candidate (0.4.0-rc.2),
  with every tool of its own turned off here.
  {oc_provenance}
* **Polis is measured with its full default stack** (`profile="test"`: a
  durable JSONL session log per agent, Engram memory and its per-turn
  context section, approvals, guard, compaction, telemetry). LangGraph runs
  without a checkpointer in benchmarks 1-4 (its default), so Polis does
  durable work per step that LangGraph skips. The "Polis (core bundle
  only)" row in benchmark 1 shows the agent loop without the Polis bundle.
* **Polis (HTTP) raises one setting**: `llm_openai`'s `max_concurrency`
  (the size of its request thread pool, default 64) is 512, so 10,000
  agents are not held to 64 requests in flight; the HTTP clients of OpenCode and
  DeepSeek Harness have no such limit.
* **CrewAI's throughput stays low at every N** (its agents barely overlap
  under `asyncio.gather` with `Crew.akickoff`), and its time grows faster
  than N. We did not profile why. CrewAI also logs a token-count notice per
  call, which we silenced.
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
  (2 s here). A task whose tool was still running when the process died
  (its side effect written, its result not yet in the session log) is
  still done twice: the successor sees a tool call without a result, gives
  it an `interrupted` result, the scripted model answers with that, the
  verifier rejects it and the task is redone. Only a tool that is
  idempotent (or reports what it already did) can close that window; no
  harness can from the outside. OpenCode has the same window (the job
  starts such a task again, since its tool call never completed).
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
    la, lb = m.get("loadavg_at_start"), m.get("loadavg_at_end")
    if la:
        hi = max(la[0], (lb or la)[0])
        if hi >= 1.5:
            noise = (f"Other engineers' benchmarks shared the 4 vCPUs during this run (1-minute load average "
                     f"{la[0]:.1f} at the start{f' and {lb[0]:.1f} at the end' if lb else ''}, before our own "
                     "worker is counted), so absolute times are noisy; compare frameworks within one table "
                     "rather than across runs.")
        else:
            noise = (f"The machine was otherwise quiet (1-minute load average {la[0]:.1f} at the start"
                     f"{f' and {lb[0]:.1f} at the end' if lb else ''}).")
    if m.get("noise_note"):
        noise = m["noise_note"]
    text = TEXT_TOP.format(machine=machine_section(), noise=noise, overhead=overhead_section(),
                           scale=scale_section(), fanout=fanout_section(), contention=contention_section(),
                           crash=crash_section(), zombie=zombie_section(), changes=changes_table(),
                           http=http_section(), network=network_section(), round2=round2_table(),
                           losses=losses_section(), deepseek=deepseek_section(), oc_provenance=opencode_provenance())
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)
    print(f"wrote {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
