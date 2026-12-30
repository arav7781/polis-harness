"""The durable store: one SQLite database in WAL mode.

Every harness operation runs as one ``BEGIN IMMEDIATE`` transaction, so it is
atomic across threads and processes on one machine. SQLite was chosen on
purpose: it is a write-ahead log with crash recovery that every OS ships, and
it lets a kill -9 at any instant leave the records consistent.
"""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS identities (
    agent_id   TEXT PRIMARY KEY,
    parent_id  TEXT,
    role       TEXT NOT NULL,
    caps       TEXT NOT NULL,          -- JSON list
    budget     REAL NOT NULL,
    spent      REAL NOT NULL DEFAULT 0,
    reserved   REAL NOT NULL DEFAULT 0,  -- budget handed to children
    depth      INTEGER NOT NULL,
    deadline   REAL,                    -- NULL = no deadline
    epoch      INTEGER NOT NULL DEFAULT 0,
    pubkey     BLOB,                    -- Ed25519 key of the current epoch
    status     TEXT NOT NULL,           -- active | retired
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS epoch_keys (
    agent_id TEXT NOT NULL,
    epoch    INTEGER NOT NULL,
    pubkey   BLOB NOT NULL,
    woken_at REAL NOT NULL,
    PRIMARY KEY (agent_id, epoch)
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id       TEXT PRIMARY KEY,
    type          TEXT NOT NULL,
    payload       TEXT NOT NULL,        -- JSON
    parent_task   TEXT,
    state         TEXT NOT NULL,        -- open | claimed | submitted | done | failed
    attempts      INTEGER NOT NULL DEFAULT 0,
    fence         INTEGER NOT NULL DEFAULT 0,
    holder        TEXT,
    holder_epoch  INTEGER,
    lease_expires REAL,
    assigned_to   TEXT,
    assign_expires REAL,
    probation_ok  INTEGER NOT NULL DEFAULT 1,
    result        TEXT,
    result_hash   TEXT,
    result_fence  INTEGER,
    result_by     TEXT,
    cost          REAL,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    deps          TEXT NOT NULL DEFAULT '[]',  -- JSON list of task ids that must be done first
    fail_reason   TEXT                         -- why the task was given up (state 'failed')
);
CREATE INDEX IF NOT EXISTS tasks_state ON tasks(state, type);

CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    at       REAL NOT NULL,
    kind     TEXT NOT NULL,
    agent_id TEXT,
    epoch    INTEGER,
    task_id  TEXT,
    fence    INTEGER,
    detail   TEXT
);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind);

CREATE TABLE IF NOT EXISTS journal (
    task_id   TEXT NOT NULL,
    seq       INTEGER NOT NULL,
    agent_id  TEXT NOT NULL,
    epoch     INTEGER NOT NULL,
    fence     INTEGER NOT NULL,
    kind      TEXT NOT NULL,
    body      TEXT NOT NULL,
    at        REAL NOT NULL,
    prev_hash TEXT NOT NULL,
    hash      TEXT NOT NULL,
    PRIMARY KEY (task_id, seq)
);

CREATE TABLE IF NOT EXISTS memory (
    key        TEXT NOT NULL,
    version    INTEGER NOT NULL,
    value      TEXT NOT NULL,
    writer     TEXT NOT NULL,
    epoch      INTEGER NOT NULL,
    task_id    TEXT,
    fence      INTEGER,
    source     TEXT NOT NULL,          -- JSON
    replaces   INTEGER NOT NULL,        -- version this write replaced (0 = new)
    written_at REAL NOT NULL,
    PRIMARY KEY (key, version)
);

CREATE TABLE IF NOT EXISTS cv (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    agent_id    TEXT NOT NULL,
    task_id     TEXT,
    task_type   TEXT,
    outcome     TEXT NOT NULL,          -- pass | fail | stale | over_budget
    cost        REAL NOT NULL DEFAULT 0,
    verifier_id TEXT NOT NULL,
    verifier_epoch INTEGER NOT NULL,
    at          REAL NOT NULL,
    event_id    INTEGER UNIQUE,         -- board event this entry came from, if any
    sig         BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS cv_agent ON cv(agent_id, task_type);

CREATE TRIGGER IF NOT EXISTS cv_append_only_update
BEFORE UPDATE ON cv BEGIN SELECT RAISE(ABORT, 'cv is append-only'); END;
CREATE TRIGGER IF NOT EXISTS cv_append_only_delete
BEFORE DELETE ON cv BEGIN SELECT RAISE(ABORT, 'cv is append-only'); END;
CREATE TRIGGER IF NOT EXISTS journal_append_only_update
BEFORE UPDATE ON journal BEGIN SELECT RAISE(ABORT, 'journal is append-only'); END;
CREATE TRIGGER IF NOT EXISTS memory_append_only_update
BEFORE UPDATE ON memory BEGIN SELECT RAISE(ABORT, 'memory versions are immutable'); END;
"""

# Columns added after v0.1. A database created by an older version gets them
# with ``ALTER TABLE`` when it is opened (see ``Store._migrate``). New columns
# must be nullable or have a default, so old rows stay valid.
MIGRATIONS: list[tuple[str, str, str]] = [
    ("tasks", "deps", "TEXT NOT NULL DEFAULT '[]'"),
    ("tasks", "fail_reason", "TEXT"),
]


def dumps(obj: Any) -> str:
    """Canonical JSON: sorted keys, no spaces. Used for hashing and signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Store:
    """A handle on the durable store. One per thread or process.

    ``clock`` returns seconds as a float; tests pass a fake clock so lease
    expiry can be driven exactly.
    """

    def __init__(self, path: str, clock: Optional[Callable[[], float]] = None):
        self.path = path
        self.clock = clock or time.time
        self._local = threading.local()
        self._conn().executescript(SCHEMA)
        self._migrate()

    # -- connections --------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def _migrate(self) -> None:
        """Add columns that an older database lacks. Safe to run from several
        processes at once: each check-and-alter is one ``BEGIN IMMEDIATE``."""
        conn = self._conn()
        for table, column, decl in MIGRATIONS:
            have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            if column in have:
                continue
            with self.tx() as c:
                have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
                if column not in have:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """One atomic, serialised transaction (``BEGIN IMMEDIATE``)."""
        conn = self._conn()
        if conn.in_transaction:  # nested use joins the outer transaction
            yield conn
            return
        for attempt in range(50):
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as e:  # pragma: no cover - contention
                if "locked" not in str(e) and "busy" not in str(e):
                    raise
                time.sleep(min(0.5, 0.01 * (2 ** attempt)) * random.random())
        else:  # pragma: no cover
            raise sqlite3.OperationalError("could not start transaction")
        self._local.after_commit = []
        try:
            yield conn
        except BaseException:
            self._local.after_commit = []
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")
            hooks, self._local.after_commit = self._local.after_commit, []
            for fn in hooks:
                try:
                    fn()
                except Exception:  # pragma: no cover - a hook must not undo a commit
                    pass

    def after_commit(self, fn: Callable[[], Any]) -> None:
        """Run ``fn`` once the current transaction on this thread commits (not
        if it rolls back). Outside a transaction it runs now."""
        hooks = getattr(self._local, "after_commit", None)
        conn = getattr(self._local, "conn", None)
        if hooks is None or conn is None or not conn.in_transaction:
            fn()
        else:
            hooks.append(fn)

    def now(self) -> float:
        return self.clock()

    # -- events -------------------------------------------------------------
    def event(self, conn: sqlite3.Connection, kind: str, agent_id: Optional[str] = None,
              epoch: Optional[int] = None, task_id: Optional[str] = None,
              fence: Optional[int] = None, **detail: Any) -> int:
        cur = conn.execute(
            "INSERT INTO events(at, kind, agent_id, epoch, task_id, fence, detail) VALUES (?,?,?,?,?,?,?)",
            (self.now(), kind, agent_id, epoch, task_id, fence, dumps(detail)),
        )
        return int(cur.lastrowid)

    def count_events(self, kind: str) -> int:
        row = self._conn().execute("SELECT COUNT(*) FROM events WHERE kind=?", (kind,)).fetchone()
        return int(row[0])

    def events(self, kind: Optional[str] = None) -> list[sqlite3.Row]:
        conn = self._conn()
        if kind:
            return conn.execute("SELECT * FROM events WHERE kind=? ORDER BY id", (kind,)).fetchall()
        return conn.execute("SELECT * FROM events ORDER BY id").fetchall()
