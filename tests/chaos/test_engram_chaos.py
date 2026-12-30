"""kill -9 the Engram writer at random moments (marked ``chaos``).

For each seed and each durability mode (``sync``, ``group``) a writer
process (tests/chaos/engram_writer.py) appends batches from four threads to
an on-disk store and acknowledges each record in a side file only after
``append`` returned. The test SIGKILLs it at a random moment, reopens the
store and checks:

* every acknowledged record is present, with the seq it was acknowledged at;
* no torn or invented record is visible: each record's content is the pure
  function of its id the writer used, and every batch is all-or-nothing;
* each shard's seqs are strictly increasing and gap-free;
* every segment passes its CRC check.

Then it restarts the writer on the same store and does it again (three
kill rounds per seed). ``POLIS_CHAOS_SEEDS`` sets the number of seeds
(default 10; the nightly job runs 50).
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import pytest

from polis.engram.storage import open_store

from .engram_writer import SHARDS, content_for
from .report import record

pytestmark = pytest.mark.chaos

SEEDS = int(os.environ.get("POLIS_CHAOS_SEEDS", "10"))
ROUNDS = 3
WRITER = Path(__file__).with_name("engram_writer.py")


def _acks(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass          # the line being written when the process died
    return out


def _check(store_dir: Path, ack_path: Path) -> dict:
    acks = _acks(ack_path)
    store = open_store(str(store_dir), shards=SHARDS, durability="sync")
    try:
        crc_records = store.verify()
        seen: dict[str, dict] = {}
        batches: dict[str, list[dict]] = defaultdict(list)
        for s in range(SHARDS):
            seqs = []
            for r in store.scan(s):
                assert r["content"] == content_for(r["id"]), f"torn or invented record {r['id']}"
                assert r["id"] not in seen, f"record {r['id']} appears twice"
                seen[r["id"]] = r
                batches[r["batch"]].append(r)
                seqs.append(r["seq"])
            assert seqs == list(range(1, len(seqs) + 1)), f"shard {s}: seqs not gap-free"
        for bid, recs in batches.items():
            assert len(recs) == recs[0]["size"], f"batch {bid} is partly visible ({len(recs)}/{recs[0]['size']})"
        missing = [a["id"] for a in acks if a["id"] not in seen]
        assert not missing, f"{len(missing)} acknowledged records lost, e.g. {missing[:3]}"
        for a in acks:
            assert seen[a["id"]]["seq"] == a["seq"] and seen[a["id"]]["shard"] == a["shard"]
        return {"acked": len(acks), "stored": len(seen), "segment_records": crc_records}
    finally:
        store.close()


@pytest.mark.parametrize("durability", ["sync", "group"])
@pytest.mark.parametrize("seed", range(SEEDS))
def test_kill9_never_loses_an_acknowledged_record(tmp_path, seed, durability):
    rng = random.Random(seed)
    store_dir, ack_path = tmp_path / "store", tmp_path / "acks.jsonl"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    rounds = []
    for rnd in range(ROUNDS):
        p = subprocess.Popen([sys.executable, str(WRITER), str(store_dir), str(ack_path), durability,
                              str(seed * 100 + rnd)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        try:
            line = p.stdout.readline()
            assert line.strip() == b"ready", p.stderr.read().decode()[-2000:]
            delay = rng.uniform(0.02, 0.8)
            time.sleep(delay)
            os.kill(p.pid, signal.SIGKILL)
        finally:
            p.wait(timeout=10)
            p.stdout.close()
            p.stderr.close()
        got = _check(store_dir, ack_path)
        assert got["acked"] > 0 or delay < 0.1, "the writer acknowledged nothing"
        rounds.append({"round": rnd, "kill_after_s": round(delay, 3), **got})
    record("engram_kill9", {"seed": seed, "durability": durability, "rounds": rounds,
                            "kills": ROUNDS, "lost": 0, "torn": 0})
