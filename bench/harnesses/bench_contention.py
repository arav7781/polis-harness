"""Benchmark 4: N agents each add 1 to a shared counter and append their id
to a shared list, through each framework's idiomatic shared state.

10 ms model latency; all N agents start at once. "naive" is a
read-modify-write over two agent steps (read tool, model turn, write tool);
the other modes use the framework's best primitive (see each adapter's
``contention`` docstring). Lost updates = N - final counter (and N - unique
ids in the final list). "rejected" counts writes the framework refused
(compare-and-set conflicts): the agent was told, so they are not silent.
"""

from __future__ import annotations

import argparse

from .proc import log, run_worker, save_merged, selected

#: framework -> [(mode, sizes it runs at)]; None = every size
MODES = {
    "polis": [("naive", None), ("cas_noretry", None), ("crdt", None), ("cas_retry", [100]), ("board_cas", [100])],
    "langgraph": [("naive", None), ("lastvalue", None), ("reducer", None)],
    "autogen": [("naive", None), ("memory", None)],
    "crewai": [("naive", None), ("lock", None)],
    "agents": [("naive", None), ("lock", None)],
    "plain": [("naive", None), ("lock", None)],
    "opencode": [("naive", None), ("lock", None)],
    "dsh": [("naive", None), ("lock", None)],
}
NAIVE = {"naive"}


def run(quick: bool, latency: float = 0.01, frameworks=None) -> dict:
    sizes = [100] if quick else [100, 1000]
    out = {"latency": latency, "sizes": sizes, "results": {}}
    for fw in selected(MODES, frameworks):
        modes = MODES[fw]
        rows = []
        for mode, only in modes:
            for n in sizes:
                if only is not None and n not in only:
                    continue
                log(f"contention {fw} {mode} N={n}")
                r = run_worker([fw, "contention", "--n", str(n), "--mode", mode, "--latency", str(latency)])
                r.setdefault("n", n)
                r.setdefault("mode", mode)
                r["kind"] = "naive" if mode in NAIVE else "best"
                rows.append(r)
                log(f"  counter={r.get('counter')} lost={r.get('lost_counter')} rejected={r.get('rejected')} "
                    f"{r.get('error') or ''}")
        out["results"][fw] = rows
    save_merged("contention", out, frameworks)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
