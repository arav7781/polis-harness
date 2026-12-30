"""Byte storage under the Engram log: memory, local disk and object storage.

A :class:`Backend` stores named byte files. Names are relative, use ``/``
as separator (``"shard-03/wal.log"``) and never contain ``..``. The log
needs only a handful of operations:

* ``append`` + ``sync``: the write-ahead log. ``append`` returns once the
  bytes are written (not durable); ``sync`` makes every byte appended so far
  durable (fsync). The WAL is the only file that is ever appended to.
* ``write_atomic``: replace a whole file durably and atomically (segments,
  MANIFEST). After a crash the reader sees the old or the new content, never
  a mix.
* ``read``, ``read_range``, ``size``, ``exists``, ``list``, ``truncate``,
  ``delete``.

Every backend counts its fsyncs in ``fsyncs`` (group-commit tests use it)
and its reads in ``reads``.

Implementations:

* :class:`MemoryBackend` - dicts of bytes for tests. It remembers how much of
  each appended file was synced, and :meth:`MemoryBackend.crash` throws away
  what was not (optionally keeping part of it, to simulate a torn write).
* :class:`LocalBackend` - files under a root directory. Appends go through a
  cached ``O_APPEND`` descriptor; atomic writes use temp file + fsync +
  ``os.replace`` + directory fsync; reads use ``os.pread`` on cached
  descriptors.
* :class:`ObjectBackend` - segments and manifests as objects in an
  S3-compatible bucket (any :class:`~.s3.ObjectClient`), the WAL on a local
  backend (object stores cannot append). Segments are immutable, so they are
  cached whole on local disk the first time they are read; a fresh process
  with an empty cache can mount the same bucket and read everything that was
  flushed. ``shared`` is True: the log engine then never garbage-collects
  unknown segment objects on open, since another process may be writing one.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

from .s3 import FakeObjectClient, NoSuchKey, ObjectClient, S3Client, SigV4  # re-exported


def _check_name(name: str) -> str:
    if not name or name.startswith("/") or "\\" in name or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError(f"bad storage name {name!r}")
    return name


class Backend:
    """Interface for byte storage. See the module docstring for semantics."""

    #: True when other processes may read and write the same storage
    shared = False
    #: True when the bytes do not outlive the process (nothing is worth snapshotting there)
    volatile = False

    def __init__(self):
        self.fsyncs = 0
        self.reads = 0
        self._stat_lock = threading.Lock()

    def _count_fsync(self, n: int = 1) -> None:
        with self._stat_lock:
            self.fsyncs += n

    def _count_read(self) -> None:
        with self._stat_lock:
            self.reads += 1

    # -- interface --
    def append(self, name: str, data: bytes) -> None:
        raise NotImplementedError

    def sync(self, name: str) -> None:
        raise NotImplementedError

    def write_atomic(self, name: str, data: bytes) -> None:
        raise NotImplementedError

    def read(self, name: str) -> bytes:
        raise NotImplementedError

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        raise NotImplementedError

    def size(self, name: str) -> int:
        raise NotImplementedError

    def exists(self, name: str) -> bool:
        raise NotImplementedError

    def list(self, prefix: str = "") -> list[str]:
        raise NotImplementedError

    def truncate(self, name: str, length: int) -> None:
        """Cut a file to ``length`` bytes, durably."""
        raise NotImplementedError

    def delete(self, name: str) -> None:
        """Remove a file durably; a missing file is not an error."""
        raise NotImplementedError

    def close(self) -> None:
        pass


# -- memory --------------------------------------------------------------------

class MemoryBackend(Backend):
    """In-memory files with crash simulation.

    Each file has its bytes and a *synced length*: how much of it would
    survive a power cut. ``append`` grows the bytes only; ``sync`` moves the
    synced length to the end; ``write_atomic``, ``truncate`` and ``delete``
    are durable at once (like the real backends, which fsync for them)."""

    volatile = True

    def __init__(self):
        super().__init__()
        self.files: dict[str, bytearray] = {}
        self.synced: dict[str, int] = {}
        self._lock = threading.Lock()

    def append(self, name: str, data: bytes) -> None:
        _check_name(name)
        with self._lock:
            buf = self.files.get(name)
            if buf is None:
                buf = self.files[name] = bytearray()
                self.synced[name] = 0
            buf += data

    def sync(self, name: str) -> None:
        with self._lock:
            if name in self.files:
                self.synced[name] = len(self.files[name])
        self._count_fsync()

    def write_atomic(self, name: str, data: bytes) -> None:
        _check_name(name)
        with self._lock:
            self.files[name] = bytearray(data)
            self.synced[name] = len(data)
        self._count_fsync()

    def read(self, name: str) -> bytes:
        self._count_read()
        with self._lock:
            if name not in self.files:
                raise FileNotFoundError(name)
            return bytes(self.files[name])

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        self._count_read()
        with self._lock:
            if name not in self.files:
                raise FileNotFoundError(name)
            return bytes(self.files[name][offset:offset + length])

    def size(self, name: str) -> int:
        with self._lock:
            if name not in self.files:
                raise FileNotFoundError(name)
            return len(self.files[name])

    def exists(self, name: str) -> bool:
        with self._lock:
            return name in self.files

    def list(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(n for n in self.files if n.startswith(prefix))

    def truncate(self, name: str, length: int) -> None:
        with self._lock:
            if name in self.files:
                del self.files[name][length:]
                self.synced[name] = len(self.files[name])
        self._count_fsync()

    def delete(self, name: str) -> None:
        with self._lock:
            self.files.pop(name, None)
            self.synced.pop(name, None)
        self._count_fsync()

    # -- test helpers --
    def unsynced(self, name: str) -> int:
        """Bytes of ``name`` that a crash would lose."""
        with self._lock:
            return len(self.files.get(name, b"")) - self.synced.get(name, 0)

    def crash(self, keep_unsynced: int = 0) -> None:
        """Simulate a power cut: every file goes back to its synced length,
        plus at most ``keep_unsynced`` of its unsynced bytes (a torn write)."""
        with self._lock:
            for name, buf in self.files.items():
                keep = min(len(buf), self.synced[name] + max(0, keep_unsynced))
                del buf[keep:]
                self.synced[name] = len(buf)


# -- local disk ----------------------------------------------------------------

class LocalBackend(Backend):
    """Files under ``root``. Descriptors are cached: one ``O_APPEND`` write
    descriptor per appended file, one read descriptor per read file."""

    def __init__(self, root: str):
        super().__init__()
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._wfds: dict[str, int] = {}
        self._rfds: dict[str, int] = {}
        self._lock = threading.Lock()

    def _path(self, name: str) -> str:
        return os.path.join(self.root, *_check_name(name).split("/"))

    def _fsync_dir(self, path: str) -> None:
        try:
            fd = os.open(os.path.dirname(path), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass   # some file systems refuse fsync on directories
        finally:
            os.close(fd)
        self._count_fsync()

    def _wfd(self, name: str) -> int:
        with self._lock:
            fd = self._wfds.get(name)
            if fd is not None:
                return fd
            path = self._path(name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            created = not os.path.exists(path)
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            self._wfds[name] = fd
        if created:
            self._fsync_dir(path)    # make the new directory entry durable
        return fd

    def _rfd(self, name: str) -> int:
        with self._lock:
            fd = self._rfds.get(name)
            if fd is None:
                fd = os.open(self._path(name), os.O_RDONLY)
                self._rfds[name] = fd
            return fd

    def _forget(self, name: str) -> None:
        """Close cached descriptors of ``name`` (it is being replaced or removed)."""
        with self._lock:
            for d in (self._wfds, self._rfds):
                fd = d.pop(name, None)
                if fd is not None:
                    os.close(fd)

    def append(self, name: str, data: bytes) -> None:
        fd = self._wfd(name)
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]

    def sync(self, name: str) -> None:
        fd = self._wfds.get(name)
        if fd is not None:
            os.fsync(fd)
        else:
            path = self._path(name)
            if not os.path.exists(path):
                return
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._count_fsync()

    def write_atomic(self, name: str, data: bytes) -> None:
        path = self._path(name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        self._count_fsync()
        self._forget(name)
        os.replace(tmp, path)
        self._fsync_dir(path)

    def read(self, name: str) -> bytes:
        self._count_read()
        with open(self._path(name), "rb") as f:
            return f.read()

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        self._count_read()
        fd = self._rfd(name)
        out = bytearray()
        while len(out) < length:
            chunk = os.pread(fd, length - len(out), offset + len(out))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def size(self, name: str) -> int:
        return os.path.getsize(self._path(name))

    def exists(self, name: str) -> bool:
        return os.path.exists(self._path(name))

    def list(self, prefix: str = "") -> list[str]:
        # walk only the directory the prefix points into
        base = prefix.rsplit("/", 1)[0] if "/" in prefix else ""
        top = os.path.join(self.root, *base.split("/")) if base else self.root
        out = []
        for dirpath, _dirs, files in os.walk(top):
            rel = os.path.relpath(dirpath, self.root)
            for f in files:
                if ".tmp-" in f:
                    continue
                n = f if rel == "." else f"{rel.replace(os.sep, '/')}/{f}"
                if n.startswith(prefix):
                    out.append(n)
        return sorted(out)

    def truncate(self, name: str, length: int) -> None:
        fd = self._wfds.get(name)
        if fd is not None:
            os.ftruncate(fd, length)
            os.fsync(fd)
        else:
            path = self._path(name)
            if not os.path.exists(path):
                return
            with open(path, "r+b") as f:
                f.truncate(length)
                f.flush()
                os.fsync(f.fileno())
        self._count_fsync()   # cached read descriptors stay valid after a truncate

    def delete(self, name: str) -> None:
        self._forget(name)
        path = self._path(name)
        try:
            os.unlink(path)
        except FileNotFoundError:
            return
        self._fsync_dir(path)

    def close(self) -> None:
        with self._lock:
            for d in (self._wfds, self._rfds):
                for fd in d.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                d.clear()


# -- object storage --------------------------------------------------------------

def _is_object_name(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return base.endswith(".eng") or base in ("MANIFEST", "ENGRAM")


class ObjectBackend(Backend):
    """Segments, manifests and the store header in an object store; the WAL
    (and anything else that is appended) on ``wal`` (default: a
    :class:`LocalBackend` at ``local_cache_dir/wal``).

    Objects are stored at ``prefix/<name>``. Segment objects are immutable,
    so the first read of one downloads it whole into
    ``local_cache_dir/cache`` and every later read is a local ``pread``.
    MANIFEST and ENGRAM are mutable and always read from the bucket.

    One writer per shard: two processes appending to the same shard of the
    same bucket would both write manifests. Readers may be many."""

    shared = True

    def __init__(self, client: ObjectClient, prefix: str = "", local_cache_dir: str = ".engram-cache",
                 wal: Optional[Backend] = None):
        super().__init__()
        self.client = client
        self.prefix = prefix.strip("/")
        self.cache = LocalBackend(os.path.join(local_cache_dir, "cache"))
        self.wal = wal or LocalBackend(os.path.join(local_cache_dir, "wal"))
        self._fetch_lock = threading.Lock()

    def _key(self, name: str) -> str:
        _check_name(name)
        return f"{self.prefix}/{name}" if self.prefix else name

    def _ensure_cached(self, name: str) -> None:
        if self.cache.exists(name):
            return
        with self._fetch_lock:
            if not self.cache.exists(name):
                data = self.client.get_object(self._key(name))
                self.cache.write_atomic(name, data)

    @staticmethod
    def _immutable(name: str) -> bool:
        return name.endswith(".eng")

    # -- appended files go to the WAL backend --
    def append(self, name: str, data: bytes) -> None:
        if _is_object_name(name):
            raise ValueError(f"{name} lives in object storage and cannot be appended to")
        self.wal.append(name, data)

    def sync(self, name: str) -> None:
        if _is_object_name(name):
            return    # objects are durable once put
        self.wal.sync(name)
        self._count_fsync()

    def truncate(self, name: str, length: int) -> None:
        if _is_object_name(name):
            raise ValueError(f"{name} lives in object storage and cannot be truncated")
        self.wal.truncate(name, length)
        self._count_fsync()

    # -- objects --
    def write_atomic(self, name: str, data: bytes) -> None:
        if not _is_object_name(name):
            self.wal.write_atomic(name, data)
            self._count_fsync()
            return
        self.client.put_object(self._key(name), bytes(data))   # a PUT is atomic and durable
        if self._immutable(name):
            self.cache.write_atomic(name, data)

    def read(self, name: str) -> bytes:
        self._count_read()
        if not _is_object_name(name):
            return self.wal.read(name)
        if self._immutable(name):
            self._ensure_cached(name)
            return self.cache.read(name)
        return self.client.get_object(self._key(name))

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        self._count_read()
        if not _is_object_name(name):
            return self.wal.read_range(name, offset, length)
        if self._immutable(name):
            self._ensure_cached(name)
            return self.cache.read_range(name, offset, length)
        return self.client.get_object(self._key(name), (offset, length))

    def size(self, name: str) -> int:
        if not _is_object_name(name):
            return self.wal.size(name)
        if self._immutable(name):
            self._ensure_cached(name)
            return self.cache.size(name)
        return len(self.client.get_object(self._key(name)))

    def exists(self, name: str) -> bool:
        if not _is_object_name(name):
            return self.wal.exists(name)
        key = self._key(name)
        return key in self.client.list_objects(key)

    def list(self, prefix: str = "") -> list[str]:
        strip = len(self.prefix) + 1 if self.prefix else 0
        objs = [k[strip:] for k in self.client.list_objects(self._key_prefix(prefix))]
        return sorted(set(objs) | set(self.wal.list(prefix)))

    def _key_prefix(self, prefix: str) -> str:
        return f"{self.prefix}/{prefix}" if self.prefix else prefix

    def delete(self, name: str) -> None:
        if not _is_object_name(name):
            self.wal.delete(name)
            return
        self.client.delete_object(self._key(name))
        self.cache.delete(name)

    def close(self) -> None:
        self.cache.close()
        self.wal.close()


__all__ = ["Backend", "MemoryBackend", "LocalBackend", "ObjectBackend", "ObjectClient", "FakeObjectClient",
           "S3Client", "SigV4", "NoSuchKey"]
