"""Benchmark 2: N concurrent agents, each 2 model calls + 1 tool call,
50 ms simulated model latency, all started at once with asyncio.gather in
one process (one fresh process per framework and N).

Recorded: wall time, throughput (agent runs per second), peak RSS, peak RSS
growth per agent, failures and wrong answers. A framework stops at the
first N where it exceeds 10 minutes or 12 GB (the watchdog in proc.py);
larger N are recorded as not run.
"""

from __future__ import annotations

import argparse

from .proc import log, run_worker, save_merged, selected

FRAMEWORKS = ["polis", "polis-http", "langgraph", "autogen", "crewai", "agents", "plain", "opencode", "dsh"]


def run(quick: bool, latency: float = 0.05, frameworks=None) -> dict:
    sizes = [10, 100, 1000] if quick else [10, 100, 1000, 5000, 10000]
    out = {"latency": latency, "sizes": sizes, "results": {}}
    for fw in selected(FRAMEWORKS, frameworks):
        rows, stopped = [], None
        for n in sizes:
            if stopped:
                rows.append({"n": n, "ok": False, "skipped": f"not run: stopped at a smaller N ({stopped})"})
                continue
            log(f"scale {fw} N={n}")
            r = run_worker([fw, "scale", "--n", str(n), "--latency", str(latency)])
            r.setdefault("n", n)
            rows.append(r)
            if not r.get("ok"):
                stopped = r.get("stopped") or r.get("error")
            elif r.get("failures"):
                log(f"  {r['failures']} failures")
            if r.get("ok"):
                log(f"  {r['wall_s']:.2f}s, {r['runs_per_s']:.0f} runs/s, peak {r['peak_rss_mb']:.0f} MB")
        out["results"][fw] = rows
    save_merged("scale", out, frameworks)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
