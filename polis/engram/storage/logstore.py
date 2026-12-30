"""ShardedLogStore: the :class:`~polis.engram.model.LogStore` implementation.

A store is ``shards`` independent :class:`~.shard.Shard` objects over one
:class:`~.backends.Backend`, each under ``shard-XX/``, plus a small header
file ``ENGRAM`` recording the shard count (reopening with a different count
is refused: records are placed by shard, so the count is part of the data).

The engine picks the shard (records of one scope live in one shard, so a
scope's compare-and-set needs only that shard's lock); the store never
routes by itself. Shards share nothing but the backend, so appends to
different shards run in parallel and each shard has its own group-commit
flusher.

:func:`open_store` opens a store from a URL:

* ``mem://`` - a fresh in-memory store; ``mem://<name>`` - a named
  in-memory backend shared within this process (handy in tests);
* a path, or ``file:///path`` - files on local disk;
* ``s3://bucket/prefix?endpoint=https://...&region=...&cache=/dir`` -
  segments and manifests in an S3-compatible bucket, the WAL in ``cache``.
  Credentials come from ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY``
  (and ``AWS_SESSION_TOKEN`` if set); ``endpoint`` defaults to AWS's
  regional endpoint, ``region`` to ``AWS_REGION`` or ``us-east-1``.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.parse
from typing import Callable, Iterator, Optional, Sequence

from . import framing
from .backends import Backend, LocalBackend, MemoryBackend, ObjectBackend
from .s3 import S3Client
from .shard import DURABILITY, Shard, StorageError

HEADER_NAME = "ENGRAM"


class ShardedLogStore:
    """Durable, sharded, append-only record log. See
    :class:`polis.engram.model.LogStore` for the contract."""

    def __init__(self, backend: Backend, shards: int = 16, durability: str = "group", flush_records: int = 4096,
                 group_ms: float = 2.0, clock: Callable[[], float] = time.time, compact_records: int = 65536):
        if durability not in DURABILITY:
            raise ValueError(f"durability must be one of {DURABILITY}")
        if shards < 1 or shards > 4096:
            raise ValueError("shards must be between 1 and 4096")
        self.backend = backend
        self.durability = durability
        if backend.exists(HEADER_NAME):
            head = json.loads(backend.read(HEADER_NAME))
            if int(head["shards"]) != shards:
                raise ValueError(f"this store was created with {head['shards']} shards, not {shards}")
        else:
            backend.write_atomic(HEADER_NAME, framing.dumps({"format": 1, "shards": shards}))
        self.shards = shards
        self._shards = [Shard(backend, i, f"shard-{i:02d}/", durability, flush_records, group_ms, clock,
                              compact_records) for i in range(shards)]
        self._closed = False
        self._lock = threading.Lock()

    def _s(self, shard: int) -> Shard:
        if self._closed:
            raise StorageError("store is closed")
        if not isinstance(shard, int) or not 0 <= shard < self.shards:
            raise IndexError(f"shard {shard!r} out of range 0..{self.shards - 1}")
        return self._shards[shard]

    # ---- LogStore ----
    def append(self, shard: int, records: Sequence[dict]) -> list[dict]:
        return self._s(shard).append(records)

    def append_nowait(self, shard: int, records: Sequence[dict]):
        """Sequence and write without waiting for the fsync: ``(stored, ticket)``;
        see :meth:`Shard.append_nowait`. Pass the ticket to :meth:`wait_durable`."""
        return self._s(shard).append_nowait(records)

    def wait_durable(self, shard: int, ticket) -> None:
        """Wait until an :meth:`append_nowait` is durable (raises StorageError on failure)."""
        self._shards[shard].wait_durable(ticket)

    def get(self, shard: int, record_id: str) -> Optional[dict]:
        return self._s(shard).get(record_id)

    def scan(self, shard: int, since_seq: int = 0) -> Iterator[dict]:
        return self._s(shard).scan(since_seq)

    def by_key(self, shard: int, scope: str, key: str) -> list[dict]:
        return self._s(shard).by_key(scope, key)

    def last_seq(self, shard: int) -> int:
        return self._s(shard).last_seq()

    def compact(self, shard: int, drop=None) -> dict:
        return self._s(shard).compact(drop)

    def flush(self) -> None:
        """Write every shard's memtable to a segment."""
        for s in self._shards:
            s.flush()

    def close(self) -> None:
        """Flush memtables, stop flushers, release file handles. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            for s in self._shards:
                s.close()
        finally:
            self.backend.close()

    # ---- extras ----
    def shard(self, i: int) -> Shard:
        """The :class:`Shard` object (for stats, verify, tests)."""
        return self._s(i)

    def sync(self) -> None:
        """fsync every shard's WAL now."""
        for s in self._shards:
            s.sync()

    def verify(self) -> int:
        """CRC-check every segment of every shard; returns the record count."""
        return sum(s.verify() for s in self._shards)

    def stats(self) -> dict:
        per = [s.stats() for s in self._shards]
        total = {k: sum(p[k] for p in per) for k in ("records", "appends", "wal_syncs", "flushes", "compactions",
                                                     "segments", "memtable", "segment_records")}
        try:
            nbytes = sum(self.backend.size(n) for n in self.backend.list(""))
        except Exception:  # a backend that can't list cheaply reports 0
            nbytes = 0
        return {"shards": self.shards, "durability": self.durability, "fsyncs": self.backend.fsyncs,
                "bytes": nbytes, **total, "per_shard": per}

    def __enter__(self) -> "ShardedLogStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# -- opening by URL ------------------------------------------------------------

_NAMED_MEM: dict[str, MemoryBackend] = {}
_NAMED_LOCK = threading.Lock()


def backend_for(url_or_path: str, cache_dir: Optional[str] = None) -> Backend:
    """Build the backend :func:`open_store` would use for ``url_or_path``."""
    u = str(url_or_path)
    if u.startswith("mem://"):
        name = u[len("mem://"):]
        if not name:
            return MemoryBackend()
        with _NAMED_LOCK:
            return _NAMED_MEM.setdefault(name, MemoryBackend())
    if u.startswith("s3://"):
        p = urllib.parse.urlsplit(u)
        q = dict(urllib.parse.parse_qsl(p.query))
        bucket, prefix = p.netloc, p.path.strip("/")
        if not bucket:
            raise ValueError("s3:// URL needs a bucket: s3://bucket/prefix")
        region = q.get("region") or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") \
            or "us-east-1"
        endpoint = q.get("endpoint") or f"https://s3.{region}.amazonaws.com"
        key, secret = os.environ.get("AWS_ACCESS_KEY_ID"), os.environ.get("AWS_SECRET_ACCESS_KEY")
        if not key or not secret:
            raise ValueError("s3:// stores need AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in the environment")
        client = S3Client(endpoint, bucket, key, secret, region, os.environ.get("AWS_SESSION_TOKEN"))
        cache = q.get("cache") or cache_dir or os.path.join(
            tempfile.gettempdir(), "polis-engram", bucket, prefix.replace("/", "_") or "_root")
        return ObjectBackend(client, prefix, cache)
    if u.startswith("file://"):
        u = urllib.parse.unquote(urllib.parse.urlsplit(u).path)
    return LocalBackend(u)


def open_store(url_or_path: str, **kw) -> ShardedLogStore:
    """Open (or create) a :class:`ShardedLogStore` from a URL or path. Keyword
    arguments go to :class:`ShardedLogStore` (``shards``, ``durability``,
    ``flush_records``, ``group_ms``, ...); ``cache_dir`` sets the local
    directory for s3:// stores."""
    cache_dir = kw.pop("cache_dir", None)
    return ShardedLogStore(backend_for(url_or_path, cache_dir), **kw)
