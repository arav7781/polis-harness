"""Writer process for the Engram kill -9 test (tests/chaos/test_engram_chaos.py).

    python tests/chaos/engram_writer.py STORE_DIR ACK_FILE DURABILITY SEED

Opens a ShardedLogStore on local disk and appends batches of 1-4 records
from four threads, forever, with small memtables (so segment flushes and
MANIFEST rewrites happen all the time) and a compaction now and then. After
each ``append`` returns, the thread writes one line per record to ACK_FILE:
an acknowledgement. The parent kills this process with SIGKILL at a random
moment and then checks that every acknowledged record is in the store.

Every record's content is a pure function of its id, so the checker can
tell a torn or invented record from a real one.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from polis.engram.storage import open_store  # noqa: E402

SHARDS = 4


def content_for(rid: str) -> dict:
    return {"rid": rid, "check": sum(map(ord, rid)) * 31 % 9973, "pad": "x" * (len(rid) * 7 % 50)}


def main() -> None:
    store_dir, ack_path, durability, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    store = open_store(store_dir, shards=SHARDS, durability=durability, flush_records=37, group_ms=1.0,
                       compact_records=60)
    pid = os.getpid()
    ack = open(ack_path, "a", buffering=1)
    ack_lock = threading.Lock()

    def writer(t: int) -> None:
        rng = random.Random(f"{seed}-{pid}-{t}")
        n = 0
        while True:
            n += 1
            bid = f"{pid}-{t}-{n}"
            size = rng.randint(1, 4)
            shard = rng.randrange(SHARDS)
            recs = [{"id": f"{bid}.{i}", "scope": f"team:{shard}", "key": f"k{rng.randrange(5)}",
                     "batch": bid, "size": size, "content": content_for(f"{bid}.{i}")} for i in range(size)]
            out = store.append(shard, recs)
            with ack_lock:     # written only after append returned: the record is acknowledged
                ack.write("".join(json.dumps({"id": r["id"], "shard": shard, "seq": r["seq"]}) + "\n" for r in out))
            if rng.random() < 0.01:
                store.compact(shard)

    for t in range(4):
        threading.Thread(target=writer, args=(t,), daemon=True).start()
    print("ready", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
