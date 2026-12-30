"""A minimal durable checkpointer for LangGraph, written for this benchmark.

Why it exists: LangGraph's docs recommend ``SqliteSaver`` for local durable
runs, but it lives in the separate package ``langgraph-checkpoint-sqlite``,
which was not on the list of packages this benchmark was allowed to
install. LangGraph documents writing your own checkpointer by implementing
``BaseCheckpointSaver``; this one is ``InMemorySaver`` plus an append-only
log on disk:

* every ``put`` / ``put_writes`` is applied to the in-memory saver and then
  appended to the log as one length-prefixed pickle frame, written with one
  ``os.write`` on an ``O_APPEND`` descriptor and fsynced before returning
  (so a SIGKILL never loses an acknowledged checkpoint);
* on open, the log is replayed in order through the same methods; a torn
  final frame (killed mid-write) is ignored.

Resume semantics are LangGraph's own (per thread, from the latest
checkpoint, ``ainvoke(None, config)``). Like ``InMemorySaver`` (and, as far
as we know, ``SqliteSaver``) it does not check that a new checkpoint's
parent is still the thread's latest, so two processes writing one thread
both succeed; the zombie benchmark measures what that means.
"""

from __future__ import annotations

import os
import pickle
import struct
from typing import Any, Sequence

from langgraph.checkpoint.memory import InMemorySaver


_PLAIN = (str, int, float, bool, type(None))


def _plain_config(config: dict) -> dict:
    """The part of a RunnableConfig a checkpointer uses (thread id, namespace,
    checkpoint id, plain metadata); runtime objects in it cannot be pickled."""
    conf = config.get("configurable") or {}
    meta = config.get("metadata") or {}
    return {"configurable": {k: v for k, v in conf.items() if isinstance(v, _PLAIN)},
            "metadata": {k: v for k, v in meta.items() if isinstance(v, _PLAIN)}}


class FileLogSaver(InMemorySaver):
    def __init__(self, path: str, fsync: bool = True):
        super().__init__()
        self.path = path
        self.fsync = fsync
        self._replaying = False
        self.replayed = 0
        if os.path.exists(path):
            self._replay()
        self._fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)

    def _replay(self) -> None:
        with open(self.path, "rb") as f:
            data = f.read()
        pos, self._replaying = 0, True
        try:
            while pos + 4 <= len(data):
                (n,) = struct.unpack(">I", data[pos:pos + 4])
                if pos + 4 + n > len(data):
                    break                              # torn final frame
                op, args = pickle.loads(data[pos + 4:pos + 4 + n])
                getattr(super(), op)(*args)
                self.replayed += 1
                pos += 4 + n
        finally:
            self._replaying = False

    def _log(self, op: str, args: tuple) -> None:
        if self._replaying:
            return
        blob = pickle.dumps((op, args), protocol=pickle.HIGHEST_PROTOCOL)
        os.write(self._fd, struct.pack(">I", len(blob)) + blob)
        if self.fsync:
            os.fsync(self._fd)

    def put(self, config, checkpoint, metadata, new_versions):
        out = super().put(config, checkpoint, metadata, new_versions)
        self._log("put", (_plain_config(config), checkpoint, metadata, new_versions))
        return out

    def put_writes(self, config, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = "") -> None:
        super().put_writes(config, writes, task_id, task_path)
        self._log("put_writes", (_plain_config(config), list(writes), task_id, task_path))

    def close(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass
