"""Engram storage engine: a sharded, append-only record log. No SQLite.

Layers, bottom up:

* :mod:`.backends` - byte storage (memory with crash simulation, local disk,
  S3-compatible object storage with a local WAL);
* :mod:`.framing` - ``[u32 length][u32 crc32][json]`` frames and a reader
  that stops at the first torn or corrupt one;
* :mod:`.segment` - immutable sorted segment files with id / key indexes and
  bloom filters;
* :mod:`.shard` - WAL + memtable + segments + MANIFEST, group commit,
  recovery and compaction;
* :mod:`.logstore` - :class:`ShardedLogStore`, the
  :class:`polis.engram.model.LogStore` implementation, and :func:`open_store`.

See docs/ENGRAM.md, section "Storage engine".
"""

from .backends import (Backend, FakeObjectClient, LocalBackend, MemoryBackend, NoSuchKey, ObjectBackend,
                       ObjectClient, S3Client, SigV4)
from .framing import FrameError
from .logstore import ShardedLogStore, backend_for, open_store
from .segment import Bloom, CorruptSegment, Segment, segment_name
from .shard import DURABILITY, Shard, StorageError

__all__ = ["Backend", "MemoryBackend", "LocalBackend", "ObjectBackend", "ObjectClient", "FakeObjectClient",
           "S3Client", "SigV4", "NoSuchKey", "FrameError", "ShardedLogStore", "open_store", "backend_for",
           "Bloom", "CorruptSegment", "Segment", "segment_name", "DURABILITY", "Shard", "StorageError"]
