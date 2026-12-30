"""(c) Trigger flows from your systems: a queue consumer and a cron job.

One loop that takes jobs from a queue, starts a Polis run for each (up to
``--parallel`` at a time), and acknowledges a job only once its result is
safely written back. A crash before the ack leaves the job in the queue, so
it is retried: make your flow idempotent per job id (Polis memory writes can
be keyed by the job id).

The queue here is a spool directory (one JSON file per job; ``*.json`` ->
``*.done``) so the example runs anywhere. Swap ``SpoolQueue`` for your queue:
the same three methods map to SQS (receive / delete), Redis streams
(XREADGROUP / XACK), Kafka (poll / commit), RabbitMQ (basic_get / basic_ack),
Celery or Cloud Tasks.

    POLIS_URL=... POLIS_TOKEN=... python examples/integrate/05_queue_worker.py --spool ./jobs          # forever
    POLIS_URL=... POLIS_TOKEN=... python examples/integrate/05_queue_worker.py --spool ./jobs --once   # cron

Cron (every night at 02:00, drain the queue and exit):
    0 2 * * *  cd /srv/app && POLIS_URL=... POLIS_TOKEN=... python 05_queue_worker.py --spool /srv/jobs --once
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polis_client import StudioClient  # noqa: E402

MODEL = os.environ.get("MODEL", "demo/scripted")

ENRICH_FLOW = {
    "name": "Lead enrichment (queue)",
    "settings": {"memory_team": "sales"},
    "nodes": [
        {"id": "lead", "type": "input", "label": "Lead",
         "config": {"fields": [{"name": "company", "type": "text", "required": True},
                               {"name": "job_id", "type": "text", "required": True}]}},
        {"id": "enrich", "type": "agent", "label": "Researcher",
         "config": {"model": MODEL, "instructions": "Summarise what the company does and who to contact.",
                    "prompt": "Company: {{input.company}}",
                    "memory": {"read": ["team"], "write": "team", "recall_budget": 600}}},
        {"id": "remember", "type": "memory", "label": "Remember the lead",
         "config": {"op": "remember", "scope": "team", "key": "lead/{{input.job_id}}",
                    "value": "{{enrich.output}}"}},
        {"id": "result", "type": "output", "label": "Result", "config": {"template": "{{enrich.output}}"}}],
    "edges": [{"id": "e1", "source": "lead", "target": "enrich"},
              {"id": "e2", "source": "enrich", "target": "remember"},
              {"id": "e3", "source": "remember", "target": "result"}],
}


class SpoolQueue:
    """receive() -> (handle, job) ; ack(handle, result) ; a job file is done when it is renamed."""

    def __init__(self, path: str):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)

    def receive(self) -> Iterator[tuple[Path, dict]]:
        for f in sorted(self.dir.glob("*.json")):
            claimed = f.with_suffix(".working")
            try:
                f.rename(claimed)                     # atomic claim: two workers never take one job
            except FileNotFoundError:
                continue
            yield claimed, json.loads(claimed.read_text())

    def ack(self, handle: Path, result: dict) -> None:
        handle.with_suffix(".result").write_text(json.dumps(result))
        handle.rename(handle.with_suffix(".done"))

    def release(self, handle: Path) -> None:           # put it back for a retry
        handle.rename(handle.with_suffix(".json"))


def handle_job(polis: StudioClient, flow_id: str, q: SpoolQueue, handle: Path, job: dict) -> dict:
    try:
        run = polis.start_run(flow_id, {"company": job["company"], "job_id": job["id"]})
        done = polis.wait(run["id"], timeout=900)
    except Exception:
        q.release(handle)
        raise
    result = {"job_id": job["id"], "run_id": run["id"], "status": done["status"],
              "summary": done["outputs"].get("result"), "error": done.get("error", "")}
    q.ack(handle, result)
    return result


def work(polis: StudioClient, q: SpoolQueue, parallel: int, once: bool, poll: float = 2.0,
         stop_after: Optional[int] = None) -> list[dict]:
    flow_id = polis.ensure_flow(ENRICH_FLOW)["id"]
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        while True:
            futures = [pool.submit(handle_job, polis, flow_id, q, h, job) for h, job in q.receive()]
            for f in futures:
                try:
                    results.append(f.result())
                except Exception as e:  # noqa: BLE001 - the job was released; log and go on
                    print("job failed, released for retry:", e, file=sys.stderr)
            if once or (stop_after is not None and len(results) >= stop_after):
                return results
            if not futures:
                time.sleep(poll)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spool", default=None, help="queue directory (default: a temp dir with 5 sample jobs)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--once", action="store_true", help="drain the queue and exit (cron)")
    a = ap.parse_args(argv)
    polis = StudioClient(os.environ.get("POLIS_URL", "http://127.0.0.1:8080"), os.environ.get("POLIS_TOKEN", ""))
    sample = a.spool is None
    q = SpoolQueue(a.spool or tempfile.mkdtemp(prefix="polis-jobs-"))
    if sample:                                         # what your producer would enqueue
        for i, company in enumerate(["Acme Ltd", "Globex", "Initech", "Umbrella", "Stark Industries"]):
            (q.dir / f"job-{i:03d}.json").write_text(json.dumps({"id": f"job-{i:03d}", "company": company}))
    results = work(polis, q, a.parallel, once=a.once or sample)
    for r in results:
        print(r["job_id"], r["status"], "|", (r["summary"] or "")[:60])
    if sample:
        assert len(results) == 5 and all(r["status"] == "succeeded" for r in results)
        assert len(list(q.dir.glob("*.done"))) == 5 and not list(q.dir.glob("*.json"))
        # the flow remembered every lead in the sales team's memory, readable by anyone with the API
        hits = polis.recall("Initech contact", scopes=["team:sales"], budget_tokens=400)["hits"]
        print("recall 'Initech contact' ->", [h["record"]["key"] for h in hits][:3])
        assert any("Initech" in json.dumps(h["record"]["content"]) for h in hits)
        print("OK 05_queue_worker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
