"""Durable session event logs (service ``sessions``).

A session is an append-only stream of :class:`SessionEvent` records, not a
message list. Everything an agent sees (``session.messages()``) is a
*projection* of that log, computed by ``polis.testing.project_messages``, so a
crashed run can always be rebuilt and resumed from disk.

Design
------
* **One writer per session.** ``Sessions`` keeps a registry of open
  ``DurableSession`` objects; ``create``/``open`` always hand back the same
  object for a given id inside a process, so every agent, thread and asyncio
  task appending to a session shares one lock and one sequence counter.
  Sequence numbers are assigned under that lock: they are unique and gapless.
  (Two *processes* writing the same session are not supported.)
* **Write-ahead, then publish.** ``append`` serialises the event, writes it to
  the backend, and only then adds it to the in-memory cache and emits
  ``session/event``. Listeners therefore only ever see durable events, and
  see them in ``seq`` order (the emit happens under the session lock; the lock
  is re-entrant so a listener may append to the same session).
* **Backends** are small stores behind one interface:

  - ``jsonl`` (default): one file per session, ``<dir>/<id>.jsonl``, one JSON
    object per line, flushed to the OS on every append (``fsync=True`` also
    fsyncs). File handles are kept in a bounded LRU (``max_open_files``) so
    thousands of sessions do not exhaust descriptors; a handle being written
    is never evicted.
  - ``sqlite``: one database ``<dir>/<sqlite_file>`` in WAL mode, a single
    ``events`` table keyed by ``(session_id, seq)``.

* **Crash tolerance.** A process killed mid-write leaves a torn last line.
  On ``open`` it is skipped with a warning, its bytes are moved to
  ``<id>.jsonl.torn`` and the file is truncated back to the last complete
  line, so the next append starts on a clean line. Corrupt lines in the
  middle are skipped with a warning. Nothing here crashes on bad data.
* **Metadata** is the data of the ``session/meta`` events, merged in order
  (the first one is written by ``create``; ``session.update_meta`` appends
  more). ``list(parent)`` filters on ``meta["parent_session"]`` and
  ``tree(id)`` nests children, which is how subagent sessions hang off their
  parent.
* ``session/flush`` (``parallel(session_id)``) fsyncs one session, or all of
  them when called without an id, in a worker thread.

Config keys (``[[plugins]] id = "session"`` config, or settings ``session.*``
when the plugin is loaded without a config): ``backend`` (``"jsonl"`` |
``"sqlite"``), ``dir`` (default ``<workspace>/.polis/sessions``), ``fsync``
(bool), ``sqlite_file`` (default ``"sessions.db"``), ``max_open_files``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any, Iterator, Optional

from polis.kernel import Plugin
from polis.kernel.types import EV_META, Message, SessionEvent, new_id
from polis.testing import project_messages

log = logging.getLogger("polis.session")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_META_PREFIX = b'{"type": "session/meta"'


def _check_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not _ID_RE.match(session_id) or ".." in session_id:
        raise ValueError(f"invalid session id {session_id!r}")
    return session_id


def _jsonable(o: Any) -> Any:
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def _dumps(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, default=_jsonable)


class _NotPlain(Exception):
    pass


def _plain_default(o: Any) -> Any:
    # objects that asdict() would expand differently from _jsonable: take the slow path
    if is_dataclass(o) or hasattr(o, "to_dict"):
        raise _NotPlain
    return _jsonable(o)


def _encode_event(ev: SessionEvent) -> tuple[str, Optional[str]]:
    """``(_dumps(ev.to_dict()), data_json)``: the event's log line, built
    without ``asdict``'s deep copy of ``data`` when the data is plain JSON
    (the common case; anything holding a dataclass or a ``to_dict`` object
    takes the old path). ``data_json`` is the encoded ``data`` (None on the
    slow path); the line is byte-for-byte what ``json.dumps`` of the
    dataclass's dict gives (same keys, same order, same separators)."""
    try:
        data_json = json.dumps(ev.data, ensure_ascii=False, default=_plain_default)
    except _NotPlain:
        return _dumps(ev.to_dict()), None
    d = json.dumps
    line = (f'{{"type": {d(ev.type, ensure_ascii=False)}, "data": {data_json}, '
            f'"session_id": {d(ev.session_id, ensure_ascii=False)}, "seq": {d(ev.seq)}, '
            f'"ts": {d(ev.ts)}, "id": {d(ev.id, ensure_ascii=False)}}}')
    return line, data_json


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------

class StoreClosed(RuntimeError):
    pass


# Small appends to the OS page cache take a microsecond or two, but
# ``FileIO.write`` releases the GIL around the syscall, and getting it back
# waits for whatever other thread holds it (up to the 5 ms switch interval):
# with a few busy threads (model clients, thread-pool work) one 300-byte
# append measured 470 us instead of 0.7 us. libc's write() called through
# ``ctypes.PyDLL`` keeps the GIL for the syscall, so an append costs what
# the syscall costs. Used only for unsynced appends up to _GIL_WRITE_MAX
# bytes on POSIX; anything else (fsync=True, big lines) goes through FileIO.
_GIL_WRITE_MAX = 1 << 16


def _make_gil_write() -> Optional[Any]:
    if os.name != "posix" or os.environ.get("POLIS_SESSION_GIL_WRITE", "1") == "0":
        return None
    try:
        import ctypes
        import errno as _errno
        libc = ctypes.PyDLL(None, use_errno=True)
        cwrite = libc.write
        cwrite.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        cwrite.restype = ctypes.c_ssize_t
    except Exception:  # pragma: no cover - no libc symbol table: use FileIO
        return None

    def write_all(fd: int, data: bytes) -> None:
        off, n = 0, len(data)
        while off < n:
            r = cwrite(fd, data[off:] if off else data, n - off)
            if r < 0:
                e = ctypes.get_errno()
                if e == _errno.EINTR:
                    continue
                raise OSError(e, os.strerror(e))
            off += r
    return write_all


_gil_write = _make_gil_write()


class _Handle:
    __slots__ = ("f", "busy")

    def __init__(self, f: Any):
        self.f = f
        self.busy = 0


def default_max_open_files() -> int:
    """Size of the jsonl handle cache when none is configured: half of this
    process's soft open-files limit (so thousands of concurrent sessions keep
    their handles instead of reopening a file on every append), at least 128
    and at most 16,384."""
    try:
        import resource
        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ImportError, OSError, ValueError):
        return 128
    if soft == getattr(resource, "RLIM_INFINITY", -1) or soft <= 0:
        return 16384
    return max(128, min(16384, int(soft) // 2))


class JsonlStore:
    """One ``<id>.jsonl`` file per session."""

    kind = "jsonl"

    def __init__(self, directory: str, fsync: bool = False, max_open_files: Optional[int] = None):
        self.dir = directory
        self.fsync = fsync
        self.max_open = max(1, int(max_open_files)) if max_open_files else default_max_open_files()
        os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._handles: "OrderedDict[str, _Handle]" = OrderedDict()
        self.closed = False

    def path(self, sid: str) -> str:
        return os.path.join(self.dir, f"{_check_id(sid)}.jsonl")

    def exists(self, sid: str) -> bool:
        return os.path.exists(self.path(sid))

    # -- writing --------------------------------------------------------
    def create(self, sid: str) -> None:
        """Create the file of a new session; ``FileExistsError`` if it exists.

        One ``open(O_CREAT | O_EXCL)`` both checks and creates (no separate
        ``exists`` stat, and no window between the check and the create),
        and its handle goes straight into the cache for the first append."""
        with self._lock:
            if self.closed:
                raise StoreClosed("session store is closed")
            f = open(self.path(sid), "xb", buffering=0)
            if sid in self._handles:  # pragma: no cover - a stale handle of a deleted file
                self._handles.pop(sid).f.close()
            self._handles[sid] = _Handle(f)
            self._evict_locked()

    def _acquire(self, sid: str) -> _Handle:
        with self._lock:
            if self.closed:
                raise StoreClosed("session store is closed")
            h = self._handles.get(sid)
            if h is None:
                h = _Handle(open(self.path(sid), "ab", buffering=0))
                self._handles[sid] = h
            self._handles.move_to_end(sid)
            h.busy += 1
            return h

    def _evict_locked(self) -> None:
        # oldest first; a handle being written is skipped, never closed
        over = len(self._handles) - self.max_open
        if over <= 0:
            return
        victims = []
        for key, cand in self._handles.items():
            if cand.busy == 0:
                victims.append(key)
                if len(victims) >= over:
                    break
        for key in victims:
            self._handles.pop(key).f.close()

    def _release(self, h: _Handle) -> None:
        with self._lock:
            h.busy -= 1
            if len(self._handles) > self.max_open:
                self._evict_locked()

    def write(self, sid: str, line: str, ev: Optional[SessionEvent] = None) -> None:
        # Caller holds the session lock, so one writer per handle at a time.
        h = self._acquire(sid)
        try:
            data = line.encode("utf-8") + b"\n"
            if _gil_write is not None and not self.fsync and len(data) <= _GIL_WRITE_MAX:
                _gil_write(h.f.fileno(), data)         # one write syscall, GIL kept
            else:
                h.f.write(data)                        # unbuffered: one write syscall
                if self.fsync:
                    os.fsync(h.f.fileno())
        finally:
            self._release(h)

    def flush(self, sid: Optional[str] = None) -> None:
        with self._lock:
            keys = [sid] if sid is not None else list(self._handles)
            hs = [self._handles[k] for k in keys if k in self._handles]
            for h in hs:
                h.busy += 1
        try:
            for h in hs:
                try:
                    os.fsync(h.f.fileno())
                except (OSError, ValueError):  # pragma: no cover - closed underneath
                    log.warning("fsync failed", exc_info=True)
        finally:
            for h in hs:
                self._release(h)

    def evict(self, sid: str) -> None:
        with self._lock:
            h = self._handles.get(sid)
            if h is not None and h.busy == 0:
                del self._handles[sid]
                h.f.close()

    def close(self) -> None:
        with self._lock:
            self.closed = True
            hs = list(self._handles.values())
            self._handles.clear()
        for h in hs:
            try:
                if self.fsync:
                    os.fsync(h.f.fileno())
                h.f.close()
            except (OSError, ValueError):  # pragma: no cover
                pass

    # -- reading --------------------------------------------------------
    def load(self, sid: str) -> list[SessionEvent]:
        """Read a session, repairing a torn tail. Raises KeyError if absent."""
        path = self.path(sid)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            raise KeyError(sid) from None
        events: list[SessionEvent] = []
        lines = data.split(b"\n")
        tail = lines.pop()  # bytes after the last newline ("" when clean)
        for n, raw in enumerate(lines, 1):
            if not raw.strip():
                continue
            ev = self._parse(raw)
            if ev is None:
                log.warning("session %s: skipping corrupt line %d", sid, n)
            else:
                events.append(ev)
        if tail.strip():
            ev = self._parse(tail)
            if ev is not None:  # complete record, only the newline was lost
                events.append(ev)
                with open(path, "ab") as f:
                    f.write(b"\n")
            else:
                log.warning("session %s: skipping torn last line (%d bytes); kept in %s.torn",
                            sid, len(tail), os.path.basename(path))
                with open(path + ".torn", "ab") as f:
                    f.write(tail + b"\n")
                with open(path, "r+b") as f:
                    f.truncate(len(data) - len(tail))
        elif tail:  # whitespace only
            with open(path, "r+b") as f:
                f.truncate(len(data) - len(tail))
        return events

    @staticmethod
    def _parse(raw: bytes) -> Optional[SessionEvent]:
        try:
            d = json.loads(raw)
            if not isinstance(d, dict) or "type" not in d:
                return None
            return SessionEvent.from_dict(d)
        except (ValueError, KeyError, TypeError):
            return None

    def summaries(self) -> Iterator[dict]:
        """Yield ``{id, meta, events, updated}`` for every session on disk,
        reading only meta lines and the last line of each file."""
        try:
            names = os.listdir(self.dir)
        except FileNotFoundError:
            return
        for name in names:
            if not name.endswith(".jsonl"):
                continue
            sid = name[:-6]
            if not _ID_RE.match(sid):
                continue
            path = os.path.join(self.dir, name)
            try:
                with open(path, "rb") as f:
                    data = f.read()
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            meta: dict = {}
            count = 0
            last: Optional[SessionEvent] = None
            for raw in data.split(b"\n"):
                if not raw.strip():
                    continue
                if raw.startswith(_META_PREFIX):
                    ev = self._parse(raw)
                    if ev is not None:
                        meta.update(ev.data)
                count += 1
            for raw in reversed(data.split(b"\n")):
                if raw.strip():
                    last = self._parse(raw)
                    if last is None:
                        count -= 1  # torn tail
                    break
            yield {"id": sid, "meta": meta, "events": count,
                   "updated": last.ts if last is not None else mtime}


class SqliteStore:
    """All sessions in one SQLite database (WAL, one table)."""

    kind = "sqlite"

    def __init__(self, path: str, fsync: bool = False):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.fsync = fsync
        self._lock = threading.Lock()
        self.closed = False
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None,
                                   timeout=30.0)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(f"PRAGMA synchronous={'FULL' if fsync else 'NORMAL'}")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            " session_id TEXT NOT NULL, seq INTEGER NOT NULL, type TEXT NOT NULL,"
            " data TEXT NOT NULL, ts REAL NOT NULL, id TEXT NOT NULL,"
            " PRIMARY KEY (session_id, seq)) WITHOUT ROWID")
        self._db.execute("CREATE INDEX IF NOT EXISTS events_type ON events(type, session_id)")

    def exists(self, sid: str) -> bool:
        with self._lock:
            self._check()
            return self._db.execute("SELECT 1 FROM events WHERE session_id=? LIMIT 1",
                                    (sid,)).fetchone() is not None

    def _check(self) -> None:
        if self.closed:
            raise StoreClosed("session store is closed")

    def write(self, sid: str, line: str, ev: SessionEvent) -> None:
        with self._lock:
            self._check()
            self._db.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
                             (sid, ev.seq, ev.type, _dumps(ev.data), ev.ts, ev.id))

    def flush(self, sid: Optional[str] = None) -> None:
        with self._lock:
            if not self.closed:
                self._db.execute("PRAGMA wal_checkpoint(FULL)")

    def evict(self, sid: str) -> None:
        pass

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            try:
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                self._db.close()

    def load(self, sid: str) -> list[SessionEvent]:
        with self._lock:
            self._check()
            rows = self._db.execute("SELECT type, data, seq, ts, id FROM events WHERE session_id=?"
                                    " ORDER BY seq", (sid,)).fetchall()
        if not rows:
            raise KeyError(sid)
        out = []
        for t, data, seq, ts, eid in rows:
            try:
                d = json.loads(data)
            except ValueError:
                log.warning("session %s: skipping corrupt event seq %s", sid, seq)
                continue
            out.append(SessionEvent(t, d, sid, seq, ts, eid))
        return out

    def summaries(self) -> Iterator[dict]:
        with self._lock:
            self._check()
            stats = self._db.execute("SELECT session_id, COUNT(*), MAX(ts) FROM events"
                                     " GROUP BY session_id").fetchall()
            metas = self._db.execute("SELECT session_id, data FROM events WHERE type=?"
                                     " ORDER BY session_id, seq", (EV_META,)).fetchall()
        merged: dict[str, dict] = {}
        for sid, data in metas:
            try:
                merged.setdefault(sid, {}).update(json.loads(data))
            except ValueError:
                pass
        for sid, n, ts in stats:
            yield {"id": sid, "meta": merged.get(sid, {}), "events": n, "updated": ts}


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------

class DurableSession:
    """One session: an append-only, durable, thread-safe event log."""

    def __init__(self, owner: "SessionStore", session_id: str, events: list[SessionEvent]):
        self.id = session_id
        self._owner = owner
        self._lock = threading.RLock()
        self._events: list[SessionEvent] = list(events)
        self._seq = max((e.seq for e in events), default=0)
        self._meta: dict = {}
        for e in events:
            if e.type == EV_META:
                self._meta.update(e.data)

    @property
    def meta(self) -> dict:
        with self._lock:
            return dict(self._meta)

    @property
    def last_seq(self) -> int:
        return self._seq

    def __len__(self) -> int:
        return len(self._events)

    def append(self, type: str, data: Optional[dict] = None) -> SessionEvent:
        """Durably append one event and emit ``session/event``.

        Safe from any thread or asyncio task; seqs are unique and gapless."""
        if not isinstance(type, str) or not type:
            raise ValueError("event type must be a non-empty string")
        with self._lock:
            seq = self._seq + 1
            ev = SessionEvent(type, dict(data or {}), self.id, seq)
            line, data_json = _encode_event(ev)
            # what is kept in memory is exactly what a reload will read back
            if data_json is not None:
                ev.data = json.loads(data_json)
                ev._data_json = data_json     # for listeners that re-encode it (telemetry)
            else:
                ev.data = json.loads(line)["data"]
            self._owner._write(self.id, line, ev)
            self._seq = seq
            self._events.append(ev)
            if type == EV_META:
                self._meta.update(ev.data)
            try:
                self._owner._emit(ev)
            finally:
                # listeners ran (synchronously); don't keep a second copy of
                # the data in memory for the life of the session
                ev.__dict__.pop("_data_json", None)
        return ev

    async def aappend(self, type: str, data: Optional[dict] = None) -> SessionEvent:
        """``append`` that moves the write off the event loop when fsyncing."""
        if self._owner.store.fsync:
            return await asyncio.to_thread(self.append, type, data)
        return self.append(type, data)

    def update_meta(self, **changes: Any) -> SessionEvent:
        """Append a ``session/meta`` event; later meta events override earlier keys."""
        return self.append(EV_META, changes)

    def events(self, since_seq: int = 0) -> list[SessionEvent]:
        with self._lock:
            evs = self._events
            # fast path: gapless log, seq == index + 1
            if evs and 0 <= since_seq < len(evs) and evs[since_seq].seq == since_seq + 1 \
                    and evs[-1].seq == len(evs):
                return evs[since_seq:]
            return [e for e in evs if e.seq > since_seq]

    def messages(self) -> list[Message]:
        with self._lock:
            evs = list(self._events)
        return project_messages(evs)

    def flush(self) -> None:
        self._owner.store.flush(self.id)

    def __repr__(self) -> str:
        return f"<DurableSession {self.id} seq={self._seq} {self._owner.store.kind}>"


class SessionStore:
    """The ``sessions`` service."""

    def __init__(self, store: Any, ctx: Any = None):
        self.store = store
        self.ctx = ctx
        self._open: dict[str, DurableSession] = {}
        self._lock = threading.Lock()

    # internal hooks used by DurableSession
    def _write(self, sid: str, line: str, ev: SessionEvent) -> None:
        self.store.write(sid, line, ev)

    def _emit(self, ev: SessionEvent) -> None:
        if self.ctx is not None:
            self.ctx.emit("session/event", ev)

    # -- protocol -------------------------------------------------------
    def create(self, meta: Optional[dict] = None, session_id: Optional[str] = None) -> DurableSession:
        sid = _check_id(session_id or new_id("ses"))
        m = dict(meta or {})
        m.setdefault("created_at", time.time())
        if self.ctx is not None:
            ws = getattr(self.ctx.root(), "workspace", None)
            m.setdefault("cwd", ws or os.getcwd())
        with self._lock:
            if sid in self._open:
                raise ValueError(f"session {sid!r} already exists")
            make = getattr(self.store, "create", None)
            if make is not None:
                try:
                    make(sid)
                except FileExistsError:
                    raise ValueError(f"session {sid!r} already exists") from None
            elif self.store.exists(sid):
                raise ValueError(f"session {sid!r} already exists")
            s = DurableSession(self, sid, [])
            self._open[sid] = s
        try:
            s.append(EV_META, m)
        except BaseException:
            with self._lock:
                self._open.pop(sid, None)
            raise
        return s

    def open(self, session_id: str) -> DurableSession:
        """Return the live session, loading (resuming) it from disk if needed.
        Raises KeyError when no such session exists."""
        sid = _check_id(session_id)
        with self._lock:
            s = self._open.get(sid)
            if s is None:
                s = DurableSession(self, sid, self.store.load(sid))
                self._open[sid] = s
            return s

    def exists(self, session_id: str) -> bool:
        try:
            sid = _check_id(session_id)
        except ValueError:
            return False
        return sid in self._open or self.store.exists(sid)

    def close(self, session_id: str) -> None:
        """Forget a session from memory (it stays on disk; ``open`` reloads it)."""
        with self._lock:
            s = self._open.pop(session_id, None)
        if s is not None:
            with s._lock:
                self.store.evict(session_id)

    def list(self, parent: Optional[str] = None) -> list[dict]:
        """``[{id, **meta, events, updated}]`` newest first, optionally only
        the sessions whose ``meta.parent_session == parent``."""
        rows: dict[str, dict] = {r["id"]: r for r in self.store.summaries()}
        with self._lock:
            live = list(self._open.values())
        for s in live:  # in-process sessions are authoritative
            # lock-free snapshot (atomic under the GIL): list() may be called
            # from a session/event listener that already holds another lock
            evs = s._events
            n = len(evs)
            if not n:
                continue
            rows[s.id] = {"id": s.id, "meta": s._meta.copy(), "events": n,
                          "updated": evs[n - 1].ts}
        out = []
        for r in rows.values():
            if parent is not None and r["meta"].get("parent_session") != parent:
                continue
            d = {"id": r["id"]}
            d.update({k: v for k, v in r["meta"].items() if k not in ("id", "events", "updated")})
            d["events"] = r["events"]
            d["updated"] = r["updated"]
            out.append(d)
        out.sort(key=lambda d: d["updated"] or 0, reverse=True)
        return out

    def tree(self, session_id: str) -> dict:
        """``{id, ...meta, children: [...]}`` nested through ``parent_session``."""
        rows = self.list()
        by_id = {r["id"]: r for r in rows}
        kids: dict[str, list[dict]] = {}
        for r in rows:
            p = r.get("parent_session")
            if p:
                kids.setdefault(p, []).append(r)
        if session_id not in by_id:
            raise KeyError(session_id)

        def build(sid: str, seen: frozenset) -> dict:
            node = dict(by_id[sid])
            node["children"] = [build(c["id"], seen | {sid})
                                for c in sorted(kids.get(sid, []), key=lambda r: r.get("created_at") or 0)
                                if c["id"] not in seen and c["id"] != sid]
            return node
        return build(session_id, frozenset())

    def flush(self, session_id: Optional[str] = None) -> None:
        self.store.flush(session_id)

    def close_all(self) -> None:
        with self._lock:
            self._open.clear()
        self.store.close()


# ---------------------------------------------------------------------------
# plugin
# ---------------------------------------------------------------------------

def tree(sessions: Any, session_id: str) -> dict:
    """Module helper: nested children of ``session_id`` for any ``Sessions``
    implementation (uses ``.tree`` when available, else ``.list``)."""
    if hasattr(sessions, "tree"):
        return sessions.tree(session_id)

    def build(sid: str, seen: frozenset) -> dict:
        meta = next((r for r in sessions.list() if r["id"] == sid), {"id": sid})
        return {**meta, "children": [build(c["id"], seen | {sid}) for c in sessions.list(parent=sid)
                                     if c["id"] not in seen]}
    return build(session_id, frozenset())


class Plugin(Plugin):  # type: ignore[no-redef]
    name = "session"
    provides = ("sessions",)

    @dataclass
    class Config:
        backend: str = "jsonl"            # "jsonl" | "sqlite"
        dir: Optional[str] = None         # default <workspace>/.polis/sessions
        fsync: bool = False               # fsync every append
        sqlite_file: str = "sessions.db"  # file name inside dir (sqlite backend)
        max_open_files: int = 0           # jsonl handle cache size; 0 = half the open-files limit

    def _config(self) -> "Plugin.Config":
        cfg = self.config
        if isinstance(cfg, self.Config):
            return cfg
        if isinstance(cfg, dict):
            known = {f.name for f in fields(self.Config)}
            return self.Config(**{k: v for k, v in cfg.items() if k in known})
        c = self.Config()
        settings = self.ctx.get("settings")
        if settings is not None:
            for f in fields(c):
                try:
                    v = settings.get(f"session.{f.name}", None)
                except Exception:  # pragma: no cover - a broken settings service
                    v = None
                if v is not None:
                    setattr(c, f.name, v)
        return c

    def setup(self) -> None:
        cfg = self._config()
        ws = getattr(self.ctx.root(), "workspace", None) or os.getcwd()
        directory = os.path.abspath(cfg.dir or os.path.join(ws, ".polis", "sessions"))
        if cfg.backend == "jsonl":
            store: Any = JsonlStore(directory, bool(cfg.fsync), cfg.max_open_files)
        elif cfg.backend == "sqlite":
            store = SqliteStore(os.path.join(directory, cfg.sqlite_file), bool(cfg.fsync))
        else:
            raise ValueError(f"session: unknown backend {cfg.backend!r} (use 'jsonl' or 'sqlite')")
        self.store = store
        self.sessions = SessionStore(store, self.ctx)
        # effects unwind in reverse: the service goes first, then the store closes
        self.ctx.effect(self.sessions.close_all)
        self.ctx.provide("sessions", self.sessions)

        async def on_flush(session_id: Optional[str] = None, *_: Any) -> None:
            await asyncio.to_thread(self.sessions.flush, session_id)
        self.ctx.on("session/flush", on_flush)
