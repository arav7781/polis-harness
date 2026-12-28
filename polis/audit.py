"""Check a finished run against the invariants in docs/SPEC.md."""

from __future__ import annotations

from . import gst
from .board import Board
from .cv import CV
from .journal import Journal
from .memory import Memory
from .store import Store


def audit(store: Store, data: dict, board: Board, memory: Memory, journal: Journal, cv: CV) -> dict:
    tasks = board.tasks()
    counts = board.counts()
    bad_journals = [t["task_id"] for t in tasks if not journal.verify(t["task_id"])]
    facts = memory.latest("gst/")
    mem_bad = gst.memory_errors(data, facts)
    check = gst.make_check(data)
    wrong_results = [t["task_id"] for t in tasks
                     if t["state"] == "done" and not check(t["payload"], t["result"])[0]]
    # writes accepted under a fence older than the task's newest claim
    stale_mem = store._conn().execute(
        "SELECT COUNT(*) FROM memory m JOIN tasks t ON m.task_id=t.task_id"
        " WHERE m.fence < (SELECT MAX(e.fence) FROM events e WHERE e.kind='claim' AND e.task_id=m.task_id)"
        " AND m.written_at > (SELECT MIN(e.at) FROM events e WHERE e.kind='claim' AND e.task_id=m.task_id"
        "   AND e.fence = m.fence + 1)").fetchone()[0]
    agents = [r[0] for r in store._conn().execute(
        "SELECT agent_id FROM identities WHERE role='worker' ORDER BY agent_id")]
    cvs = []
    for a in agents:
        rec = cv.record_for(a)
        t = rec.by_type.get("gst.reconcile")
        status = store._conn().execute("SELECT status, epoch FROM identities WHERE agent_id=?", (a,)).fetchone()
        cvs.append(dict(agent=a, passed=t.passed if t else 0, attempted=t.attempted if t else 0,
                        stale=rec.stale, status=status["status"], epoch=status["epoch"]))
    r = dict(
        tasks=len(tasks), done=counts["done"], not_done=len(tasks) - counts["done"],
        wrong_results=len(wrong_results),
        stale_commits_rejected=_count_op(store, "submit"),
        stale_memory_writes_rejected=_count_op(store, "memory"),
        stale_commits_accepted=store.count_events("stale_accepted"),
        stale_memory_writes_accepted=stale_mem,
        protocol_rejections=store.count_events("protocol_rejected"),
        reclaimed=store.count_events("reclaimed") + store.count_events("reaped"),
        duplicate_commits_ignored=store.count_events("duplicate_commit"),
        memory_conflicts=store.count_events("memory_conflict"),
        resumed_from_checkpoint=store._conn().execute(
            "SELECT COUNT(*) FROM journal WHERE kind='resumed'").fetchone()[0],
        suppliers_with_corrupted_memory=len(mem_bad),
        corrupted_suppliers=mem_bad,
        journals_broken=len(bad_journals),
        cv_signatures_valid=cv.verify_entries(),
        cvs=cvs,
    )
    r["invariants_hold"] = (r["not_done"] == 0 and r["wrong_results"] == 0 and r["stale_commits_accepted"] == 0
                            and r["stale_memory_writes_accepted"] == 0
                            and r["suppliers_with_corrupted_memory"] == 0 and r["journals_broken"] == 0
                            and r["cv_signatures_valid"])
    return r


def _count_op(store: Store, op: str) -> int:
    return store._conn().execute(
        "SELECT COUNT(*) FROM events WHERE kind='stale_rejected' AND json_extract(detail,'$.op')=?",
        (op,)).fetchone()[0]


def print_report(r: dict) -> None:
    line = "=" * 64
    print(line)
    print(f" {r.get('mode', '')}   ({r.get('seconds', '?')}s)")
    print(line)
    rows = [
        ("tasks verified done", f"{r['done']} / {r['tasks']}"),
        ("tasks lost", r["not_done"]),
        ("wrong results accepted", r["wrong_results"]),
        ("tasks reclaimed after a crash or freeze", r["reclaimed"]),
        ("stale commits rejected (fenced)", r["stale_commits_rejected"]),
        ("stale commits ACCEPTED", r["stale_commits_accepted"]),
        ("stale memory writes rejected (fenced)", r["stale_memory_writes_rejected"]),
        ("stale memory writes ACCEPTED", r["stale_memory_writes_accepted"]),
        ("tasks resumed from a dead agent's checkpoint", r["resumed_from_checkpoint"]),
        ("duplicate commits ignored", r["duplicate_commits_ignored"]),
        ("memory write conflicts caught", r["memory_conflicts"]),
        ("suppliers with corrupted memory", r["suppliers_with_corrupted_memory"]),
        ("broken journal chains", r["journals_broken"]),
        ("CV signatures valid", r["cv_signatures_valid"]),
    ]
    for k, v in rows:
        print(f"  {k:<46} {v}")
    print("  agent CVs (gst.reconcile): passed/attempted, stale, status")
    for c in r["cvs"]:
        flag = ""
        if c["agent"] == r.get("killed"):
            flag = "  <- killed with -9, restarted"
        elif c["agent"] == r.get("crasher"):
            flag = "  <- died after a checkpoint, not restarted"
        elif c["agent"] == r.get("frozen"):
            flag = "  <- frozen with SIGSTOP"
        print(f"    {c['agent']}  {c['passed']:>3}/{c['attempted']:<3}  stale {c['stale']}  "
              f"{c['status']}, epoch {c['epoch']}{flag}")
    print(line)
    print(" INVARIANTS HOLD" if r["invariants_hold"] else " INVARIANTS BROKEN")
    print(line)
