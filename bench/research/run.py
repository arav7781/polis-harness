"""Deep research in teams: every harness runs the same research projects over the same documents.

    python -m bench.research.run --model ollama/<served name> --seeds <a,b,c>              # HotpotQA
    python -m bench.research.run --model ollama/<served name> --seeds dev --projects 6 --only polis,plain

A run is a department of ``--projects`` questions at once, with one shared memory. For each question a lead plans,
researchers look things up with the one search tool and share findings, the lead plans again from what its harness
puts in front of it, researchers fill the gaps, and the lead answers from memory. Phases are in step: nobody
plans before all findings of the round are in. Every harness gets the same model, prompts, search tool,
documents, steps and 1,500 tokens of memory, through the adapters and setups of the goal benchmark
(``bench/goal/setups.py``). Harnesses run in a shuffled order.

Two rows are not harnesses: ``search`` and ``plain`` keep the team but use a shared list; ``alone`` is one search
with the question itself and one model call, no team at all.

Results: bench/results/slm/research.json, every run and every answer.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import warnings

from bench.goal.setups import SETUPS, split
from bench.goal.world import tokens
from bench.harnesses.common import NET_ATTEMPTS, install_net_guard, machine_info, offline_env, package_versions
from bench.slm.common import DEFAULT_MODEL, DEFAULT_URL, REPO, require_server, results_dir

from .world import DEV, FILES, Ask, Library, Task, World, load, normalize, opaque, pick, score

HARNESSES = ["polis", "langgraph", "autogen", "crewai", "agents", "opencode", "dsh", "plain", "search", "alone"]
PER_PLAN = 2


def lookups(text: str, fallback: str | None) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip(' "')
        if len(line.split()) >= 3 and not re.match(r"done\b", line, re.I):
            out.append(line[:300])
    return list(dict.fromkeys(out))[:PER_PLAN] or ([fallback] if fallback else [])


async def one_run(fw: str, name: str, seed: str, projects: int, model: str, base_url: str, conc: int,
                  data=None, client=None) -> dict:
    from bench.official.llm import local_client

    from .policy import ASK, LEAD, ResearchPolicy, again
    items, docs = data or load(name)
    chosen = pick(items, seed, projects)
    library = Library(docs)
    install_net_guard()
    world = World(chosen, library)
    client = client or local_client(model, base_url=base_url, temperature=0.0, max_tokens=200, concurrency=conc)
    t0, errors, answers, contexts = time.time(), [], {}, {}

    if fw == "alone":
        async def alone(p: int) -> None:
            ids = library.search(chosen[p].question)
            world.found[p] = set(ids)
            q = Ask(opaque(seed, "answer", p), p, "answer")
            full = library.show(ids) + "\n" + world.question_prompt(q)
            r = await client.complete([{"role": "system", "content": LEAD},
                                       {"role": "user", "content": full + again(world, q) + ASK["answer"]}],
                                      None, purpose="answer", max_tokens=48)
            answers[p], contexts[p] = (r.content or "").strip(), full
        await asyncio.gather(*(alone(p) for p in range(projects)))
        notes, stats, setup = {"memory": "none: one search with the question, one call"}, {}, ""
    else:
        from bench.goal.worker import FRAMEWORKS
        base, setup = split(fw)
        mod, _, cls = FRAMEWORKS[base].partition(":")
        a = getattr(importlib.import_module(f"bench.goal.{mod}"), cls or "Adapter")()
        a.setup = setup
        await a.start(world, 0.0, tempfile.mkdtemp(prefix=f"research-{base}-"))
        a.reports = world                                   # its "observe" tool searches the library
        a.model_policy = policy = ResearchPolicy(client, world)
        policy.adapter = a
        sem = asyncio.Semaphore(64)

        async def guarded(what: str, coro) -> None:
            async with sem:
                try:
                    await coro
                except Exception as e:  # noqa: BLE001 - a failed agent must not stop the department
                    errors.append(f"{what}: {type(e).__name__}: {str(e)[:200]}")

        async def lead(kind: str) -> None:
            asks = [Ask(opaque(seed, kind, p), p, kind) for p in range(projects)]
            world.asks.update({q.id: q for q in asks})
            await asyncio.gather(*(guarded(q.id, a.ask(q)) for q in asks))

        async def research(kind: str) -> None:
            todo = []
            for p in range(projects):
                said = (a.seen.get(opaque(seed, kind, p)) or {}).get("answer", "")
                for i, ask in enumerate(lookups(said, chosen[p].question if kind == "plan1" else None)):
                    t = Task(opaque(seed, kind, p, i, "task"), p, ask)
                    world.tasks[t.id] = t
                    todo.append(t)
            await asyncio.gather(*(guarded(t.id, a.run_worker(t)) for t in todo))
            await a.settle()

        for kind in ("plan1", "plan2"):
            await lead(kind)
            await research(kind)
        await lead("answer")
        for p in range(projects):
            s = a.seen.get(opaque(seed, "answer", p)) or {}
            answers[p], contexts[p] = s.get("answer", ""), s.get("input", "")
        notes, stats = a.notes(), policy.stats()
        await a.stop()
    await client.aclose()

    rows = []
    for p, it in enumerate(chosen):
        said, ctx = answers.get(p, ""), contexts.get(p, "")
        pred = "" if re.match(r"unknown\b", said, re.I) else said.splitlines()[0].strip() if said else ""
        em, f = score(pred, it.golds) if pred else (0.0, 0.0)
        read = world.found.get(p, set())
        mine = [world.shared[t] for t, x in world.tasks.items() if x.project == p and t in world.shared]
        others = [world.shared[t] for t, x in world.tasks.items() if x.project != p and t in world.shared]
        n = normalize(pred)
        body = normalize(" ".join(f"{docs[d][0]} {docs[d][1]}" for d in read))
        rows.append({
            "id": it.id, "kind": it.kind, "answer": pred, "em": em, "f1": round(f, 4),
            "support": len(it.support), "support_read": len(read & set(it.support)),
            "support_shared": len({s["doc"] for s in mine} & set(it.support)),
            "support_in_context": len({s["doc"] for s in mine if s["text"] in ctx} & set(it.support)),
            "findings": len(mine), "findings_in_context": sum(s["text"] in ctx for s in mine),
            "others_in_context": sum(s["text"] in ctx for s in others),
            "answered": bool(pred), "unsupported": bool(pred) and n not in ("yes", "no") and n not in body,
            "context_tokens": max(0, tokens(ctx) - tokens(it.question))})
    tot = lambda k: sum(r[k] for r in rows)  # noqa: E731
    rate = lambda x, y: round(x / y, 4) if y else None  # noqa: E731
    return {"ok": True, "fw": fw, "setup": setup, "set": name, "seed": seed, "projects": projects,
            "em": rate(tot("em"), len(rows)), "f1": rate(tot("f1"), len(rows)),
            "support_read": rate(tot("support_read"), tot("support")),
            "support_in_context": rate(tot("support_in_context"), tot("support")),
            "findings_kept": rate(tot("findings_in_context"), tot("findings")),
            "others_in_context_avg": rate(tot("others_in_context"), len(rows)),
            "unsupported": rate(tot("unsupported"), tot("answered")), "answered": rate(tot("answered"), len(rows)),
            "findings": tot("findings"), "lookups": len(world.tasks), "context_tokens_avg": rate(tot("context_tokens"), len(rows)),
            "model": stats, "notes": notes, "errors": errors[:10], "n_errors": len(errors), "rows": rows,
            "documents": len(docs), "net_attempts": list(NET_ATTEMPTS), "seconds": round(time.time() - t0, 1)}


def child(a) -> int:
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    sys.setrecursionlimit(10_000)
    try:
        res = asyncio.run(one_run(a.only, a.sets, a.seeds, a.projects, a.model, a.base_url, a.model_concurrency))
    except Exception as e:  # noqa: BLE001
        import traceback
        res = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    print("RESULT " + json.dumps(res, default=str), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--only", default=",".join(HARNESSES))
    ap.add_argument("--sets", default="hotpot", help=f"comma list of {', '.join(FILES)}; the 1.5B model gets nothing "
                                                       "right on musique, with or without a team")
    ap.add_argument("--seeds", required=True, help=f"comma list; each draws other questions. '{DEV}' is the development "
                                                   "sample, which no other seed can draw from")
    ap.add_argument("--projects", type=int, default=16, help="questions a department works on at once")
    ap.add_argument("--model-concurrency", type=int, default=8)
    ap.add_argument("--run-minutes", type=float, default=60.0)
    ap.add_argument("--append", action="store_true", help="resume: keep the finished runs in the results file")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default="research.json")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        return child(a)
    info = require_server(a.model, a.base_url)
    out = results_dir(a.model, a.results_dir) / a.out
    from bench.goal.run import source_fingerprint
    names = a.only.split(",")
    doc = {"kind": "research-slm", "model": a.model, "server": info, "machine": machine_info(), "packages": package_versions(),
           "code": source_fingerprint(), "seeds": a.seeds, "projects": a.projects, "data": FILES,
           "setups": {f: SETUPS[split(f)[0]][split(f)[1]] for f in names if f != "alone"},
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "runs": []}
    if a.append and out.exists():
        prev = json.loads(out.read_text())
        doc["runs"] = [r for r in prev["runs"] if r.get("ok")]
        doc["replaced_failures"] = (prev.get("replaced_failures") or []) + [r for r in prev["runs"] if not r.get("ok")]
        doc["started"] = prev["started"]
    done = {(r["set"], r["seed"], r["fw"]) for r in doc["runs"]}
    for name in a.sets.split(","):
        load(name)                          # fetched once, before the children close the network
        for seed in a.seeds.split(","):
            order = list(names)
            random.Random(f"{name}/{seed}").shuffle(order)
            for fw in order:
                if (name, seed, fw) in done:
                    continue
                t0 = time.time()
                cmd = [sys.executable, "-m", "bench.research.run", "--child", "--only", fw, "--sets", name, "--seeds", seed,
                       "--projects", str(a.projects), "--model", a.model, "--base-url", a.base_url,
                       "--model-concurrency", str(a.model_concurrency)]
                try:
                    p = subprocess.run(cmd, cwd=str(REPO), env=offline_env(), capture_output=True, text=True,
                                       timeout=a.run_minutes * 60)
                    line = next((x for x in reversed(p.stdout.splitlines()) if x.startswith("RESULT ")), None)
                    r = json.loads(line[7:]) if line else {"ok": False, "error": f"exit {p.returncode}: {p.stderr[-800:]}"}
                except subprocess.TimeoutExpired:
                    r = {"ok": False, "error": f"stopped after {a.run_minutes:.0f} min"}
                r.update({"fw": fw, "set": name, "seed": seed, "wall_s": round(time.time() - t0, 1)})
                doc["runs"].append(r)
                out.write_text(json.dumps(doc, indent=1, default=str))
                print(f"[{time.strftime('%H:%M:%S')}] {name:8} seed {seed} {fw:16} " + (
                    f"em {r['em']} f1 {r['f1']} read {r['support_read']} kept {r['findings_kept']} in context "
                    f"{r['support_in_context']} unsupported {r['unsupported']} answered {r['answered']} errors {r['n_errors']} "
                    f"({r['wall_s']:.0f}s)" if r.get("ok") else f"FAILED {r.get('error')}"), flush=True)
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    out.write_text(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    raise SystemExit(main())
