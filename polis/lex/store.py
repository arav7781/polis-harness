"""LexStore: versioned business definitions in the Polis SQLite database.

Tables (all created with ``CREATE TABLE IF NOT EXISTS`` on the store's
connection, so they share its WAL durability):

* ``lex_defs`` - one immutable row per ``key@version`` (the definition's
  JSON snapshot at write time). UPDATE and DELETE are refused by triggers.
* ``lex_terms`` - the search index (weighted term frequencies per version),
  immutable like ``lex_defs``.
* ``lex_state`` - the mutable lifecycle of each version (``status``, ``tier``).
  Readers merge it into the Definition they return.
* ``lex_reviews`` - append-only log of every lifecycle change (``put``,
  ``state``, ``deprecate``, ``import``). UPDATE and DELETE are refused.
* ``lex_uses`` - which task/agent pinned which ``key@version`` (one row per
  distinct ``(task, agent, key, version)``; the first purpose is kept).
* ``lex_outcomes`` - the latest verifier verdict per task (a second verdict
  for the same task replaces the first).
* ``lex_feedback`` - "was it useful" signals from agents (append-only rows;
  only the latest per agent and ``key@version`` counts).
* ``lex_gen`` - one counter, moved by every write that can change a search
  result (see :meth:`LexStore.generation`), so readers can cache searches.

Every write is one ``with store.tx()`` transaction (``BEGIN IMMEDIATE``), so
the compare-and-set in :meth:`LexStore.put` is safe across threads and
processes.

Outcome score (see :meth:`LexStore.scores`)::

    raw   = (passed - failed) + 0.5 * (useful - not_useful)
    score = raw / (passed + failed + 0.5 * (useful + not_useful) + 1)

``passed``/``failed`` count distinct tasks that used the definition, by the
task's latest verdict; ``useful``/``not_useful`` count agents by their latest
feedback. ``score`` lies in ``(-1, 1)``; the ``+1`` keeps one lucky task from
reading as certainty.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Callable, Iterable, Optional

from ..memory import Conflict, Fact
from ..store import Store, dumps
from . import search as _search
from .model import KINDS, STATUSES, TIER_RANK, TIERS, Definition

LEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS lex_defs (
    key        TEXT NOT NULL,
    version    INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    domain     TEXT NOT NULL,
    json       TEXT NOT NULL,
    author     TEXT NOT NULL,
    created_at REAL NOT NULL,
    doclen     REAL NOT NULL DEFAULT 0,   -- weighted length for BM25
    PRIMARY KEY (key, version)
);
CREATE INDEX IF NOT EXISTS lex_defs_domain ON lex_defs(domain, kind);

CREATE TABLE IF NOT EXISTS lex_terms (
    key     TEXT NOT NULL,
    version INTEGER NOT NULL,
    token   TEXT NOT NULL,
    tf      REAL NOT NULL,
    PRIMARY KEY (key, version, token)
);
CREATE INDEX IF NOT EXISTS lex_terms_token ON lex_terms(token);

CREATE TABLE IF NOT EXISTS lex_state (
    key        TEXT NOT NULL,
    version    INTEGER NOT NULL,
    status     TEXT NOT NULL,
    tier       TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (key, version)
);
CREATE INDEX IF NOT EXISTS lex_state_status ON lex_state(status, tier);

CREATE TABLE IF NOT EXISTS lex_reviews (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    key     TEXT NOT NULL,
    version INTEGER NOT NULL,
    action  TEXT NOT NULL,
    actor   TEXT NOT NULL,
    note    TEXT NOT NULL DEFAULT '',
    status  TEXT,
    tier    TEXT,
    at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS lex_reviews_key ON lex_reviews(key, version);

CREATE TABLE IF NOT EXISTS lex_uses (
    task_id  TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    key      TEXT NOT NULL,
    version  INTEGER NOT NULL,
    purpose  TEXT NOT NULL DEFAULT '',
    at       REAL NOT NULL,
    UNIQUE (task_id, agent_id, key, version)
);
CREATE INDEX IF NOT EXISTS lex_uses_key ON lex_uses(key, version);

CREATE TABLE IF NOT EXISTS lex_outcomes (
    task_id TEXT PRIMARY KEY,
    passed  INTEGER NOT NULL,
    at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS lex_gen (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    n  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS lex_feedback (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    key      TEXT NOT NULL,
    version  INTEGER NOT NULL,
    agent_id TEXT NOT NULL,
    useful   INTEGER NOT NULL,
    note     TEXT NOT NULL DEFAULT '',
    at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS lex_feedback_key ON lex_feedback(key, version);

CREATE TRIGGER IF NOT EXISTS lex_defs_immutable_update
BEFORE UPDATE ON lex_defs BEGIN SELECT RAISE(ABORT, 'lex versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS lex_defs_immutable_delete
BEFORE DELETE ON lex_defs BEGIN SELECT RAISE(ABORT, 'lex versions are immutable'); END;
CREATE TRIGGER IF NOT EXISTS lex_terms_immutable_update
BEFORE UPDATE ON lex_terms BEGIN SELECT RAISE(ABORT, 'lex index is immutable'); END;
CREATE TRIGGER IF NOT EXISTS lex_terms_immutable_delete
BEFORE DELETE ON lex_terms BEGIN SELECT RAISE(ABORT, 'lex index is immutable'); END;
CREATE TRIGGER IF NOT EXISTS lex_reviews_append_only_update
BEFORE UPDATE ON lex_reviews BEGIN SELECT RAISE(ABORT, 'lex_reviews is append-only'); END;
CREATE TRIGGER IF NOT EXISTS lex_reviews_append_only_delete
BEFORE DELETE ON lex_reviews BEGIN SELECT RAISE(ABORT, 'lex_reviews is append-only'); END;
CREATE TRIGGER IF NOT EXISTS lex_feedback_append_only_update
BEFORE UPDATE ON lex_feedback BEGIN SELECT RAISE(ABORT, 'lex_feedback is append-only'); END;
"""

EXPORT_FORMAT = "polis-lex/1"
# Fields that make up a definition's content (compared by import_).
CONTENT_FIELDS = ("key", "kind", "title", "spec", "body", "synonyms", "examples", "sources",
                  "depends_on", "meta")
MAX_USE_DEPTH = 32


class _Default:
    def __repr__(self) -> str:  # pragma: no cover
        return "<default>"


_DEFAULT: Any = _Default()


def _validate_key(key: str) -> None:
    if not isinstance(key, str) or "/" not in key or key.startswith("/") or key.endswith("/"):
        raise ValueError(f"lex key must look like 'domain/name', got {key!r}")


def _validate_status(status: Optional[str]) -> None:
    if status is not None and status not in STATUSES:
        raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")


def _validate_tier(tier: Optional[str]) -> None:
    if tier is not None and tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")


def _content(d: dict) -> str:
    return dumps({f: d.get(f) for f in CONTENT_FIELDS})


def _eval_error(msg: str) -> Exception:
    """An ``ExprError`` if the expression module is available, else LookupError."""
    try:
        from .expr import ExprError  # lazy: written in parallel
        return ExprError(msg)
    except Exception:  # pragma: no cover - expr.py missing or broken
        return LookupError(msg)


class Resolver:
    """Callable used by ``use("domain/name", *args)`` in Lex expressions.

    It evaluates ``key`` at its pinned version (from ``pins``) or, for a key
    without a pin, at the version that was active the first time the resolver
    met it; that version is then kept for the resolver's life so a whole
    evaluation sees one consistent set. ``used`` maps every key resolved to
    the version used (handy for ``record_use``).

    Argument binding: function -> ``params`` zipped with ``args``; metric ->
    ``rows=args[0]`` then ``params`` zipped with the rest; rule ->
    ``row=args[0]`` then ``params``; fact -> ``spec["value"]`` (args ignored).
    """

    def __init__(self, lex: "LexStore", pins: Optional[dict[str, int]] = None):
        self.lex = lex
        self.pins = dict(pins or {})
        self.used: dict[str, int] = {}
        self._cache: dict[str, Definition] = {}
        self._depth = 0

    def definition(self, key: str) -> Definition:
        if key in self._cache:
            return self._cache[key]
        if key in self.pins:
            defn = self.lex.get(key, version=self.pins[key], status=None)
        else:
            defn = self.lex.get(key)
        if defn is None:
            where = f"@{self.pins[key]}" if key in self.pins else " (no active version)"
            raise _eval_error(f"use(): unknown definition {key}{where}")
        self._cache[key] = defn
        self.used[key] = defn.version
        return defn

    def __call__(self, key: str, args: Iterable[Any] = ()) -> Any:
        defn = self.definition(key)
        spec = defn.spec or {}
        args = list(args)
        if defn.kind == "fact":
            return spec.get("value")
        params = list(spec.get("params") or [])
        env: dict[str, Any] = {}
        if defn.kind in ("metric", "rule"):
            if not args:
                raise _eval_error(f"use({key!r}): a {defn.kind} needs its "
                                  f"{'rows' if defn.kind == 'metric' else 'row'} as first argument")
            env["rows" if defn.kind == "metric" else "row"] = args[0]
            args = args[1:]
        if len(args) != len(params):
            raise _eval_error(f"use({key!r}): expected {len(params)} argument(s) {params}, got {len(args)}")
        env.update(zip(params, args))
        if self._depth >= MAX_USE_DEPTH:
            raise _eval_error(f"use({key!r}): nesting deeper than {MAX_USE_DEPTH} (a cycle?)")
        from .runtime import evaluate_definition  # lazy: written in parallel
        self._depth += 1
        try:
            return evaluate_definition(defn, env, resolver=self)
        finally:
            self._depth -= 1


class LexStore:
    """Definitions, their lifecycle, usage and outcomes. See docs/LEX.md."""

    def __init__(self, store: Store):
        self.store = store
        self.store._conn().executescript(LEX_SCHEMA)

    @staticmethod
    def _bump(c: sqlite3.Connection) -> None:
        """Move the search generation, inside the writer's transaction."""
        c.execute("INSERT INTO lex_gen(id, n) VALUES (1, 1) ON CONFLICT(id) DO UPDATE SET n = n + 1")

    def generation(self) -> int:
        """A version of everything :meth:`search` reads: it moves, in the same
        transaction, with every write that can change a search result (a
        definition, a state, feedback, a verdict on a task that used a
        definition, a use by a task that already has a verdict), in this
        process or any other sharing the database. Equal generations mean
        equal results."""
        row = self._conn().execute("SELECT n FROM lex_gen WHERE id = 1").fetchone()
        return int(row[0]) if row else 0

    def vocabulary(self) -> frozenset:
        """Every token any stored version is indexed under: a query token
        outside it matches nothing, so leaving it out changes no result."""
        return frozenset(r[0] for r in self._conn().execute("SELECT DISTINCT token FROM lex_terms"))

    # -- helpers ------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        return self.store._conn()

    @staticmethod
    def _row_defn(row: sqlite3.Row) -> Definition:
        d = json.loads(row["json"])
        d["status"] = row["status"]
        d["tier"] = row["tier"]
        return Definition.from_dict(d)

    _SELECT = ("SELECT d.key, d.version, d.json, d.created_at, s.status, s.tier "
               "FROM lex_defs d JOIN lex_state s ON s.key=d.key AND s.version=d.version ")

    def _current_fact(self, conn: sqlite3.Connection, key: str) -> Optional[Fact]:
        row = conn.execute(self._SELECT + "WHERE d.key=? ORDER BY d.version DESC LIMIT 1",
                           (key,)).fetchone()
        if row is None:
            return None
        defn = self._row_defn(row)
        return Fact(key, defn.version, defn.to_dict(), defn.author, 0, None,
                    [s.__dict__ for s in defn.sources], defn.version - 1, defn.created_at)

    def _review(self, conn: sqlite3.Connection, key: str, version: int, action: str, actor: str,
                note: str = "", status: Optional[str] = None, tier: Optional[str] = None) -> None:
        conn.execute("INSERT INTO lex_reviews(key, version, action, actor, note, status, tier, at) "
                     "VALUES (?,?,?,?,?,?,?,?)",
                     (key, version, action, actor or "", note or "", status, tier, self.store.now()))

    def _deprecate_others(self, conn: sqlite3.Connection, key: str, version: int, actor: str) -> None:
        now = self.store.now()
        rows = conn.execute("SELECT version, tier FROM lex_state WHERE key=? AND status='active' "
                            "AND version<>?", (key, version)).fetchall()
        for r in rows:
            conn.execute("UPDATE lex_state SET status='deprecated', updated_at=? WHERE key=? AND version=?",
                         (now, key, r["version"]))
            self._review(conn, key, r["version"], "deprecate", actor,
                         f"superseded by {key}@{version}", "deprecated", r["tier"])

    # -- writes -------------------------------------------------------------
    def put(self, defn: Definition, expected_version: int, actor: str, note: str = "") -> Definition:
        """Write a new immutable version of ``defn.key`` if the key's latest
        version is ``expected_version`` (0 for a new key), else raise
        :class:`polis.memory.Conflict` whose ``current`` is a ``Fact`` holding
        the latest definition (``.version``, ``.value`` = its dict).

        The initial state comes from ``defn.status``/``defn.tier``; writing an
        ``active`` version deprecates any other active version of the key.
        ``author`` defaults to ``actor``; ``note`` goes into the review log."""
        _validate_key(defn.key)
        if defn.kind not in KINDS:
            raise ValueError(f"unknown kind {defn.kind!r}; expected one of {KINDS}")
        _validate_status(defn.status)
        _validate_tier(defn.tier)
        with self.store.tx() as c:
            row = c.execute("SELECT COALESCE(MAX(version), 0) FROM lex_defs WHERE key=?",
                            (defn.key,)).fetchone()
            current = int(row[0])
            if current != expected_version:
                raise Conflict(defn.key, expected_version, self._current_fact(c, defn.key))
            now = self.store.now()
            d = defn.to_dict()
            d["version"] = current + 1
            d["created_at"] = now
            d["author"] = defn.author or actor or ""
            stored = Definition.from_dict(d)
            tf, length = _search.term_frequencies(stored)
            c.execute("INSERT INTO lex_defs(key, version, kind, domain, json, author, created_at, doclen) "
                      "VALUES (?,?,?,?,?,?,?,?)",
                      (stored.key, stored.version, stored.kind, stored.domain, dumps(stored.to_dict()),
                       stored.author, now, length))
            c.executemany("INSERT INTO lex_terms(key, version, token, tf) VALUES (?,?,?,?)",
                          [(stored.key, stored.version, t, f) for t, f in tf.items()])
            c.execute("INSERT INTO lex_state(key, version, status, tier, updated_at) VALUES (?,?,?,?,?)",
                      (stored.key, stored.version, stored.status, stored.tier, now))
            self._review(c, stored.key, stored.version, "put", actor, note, stored.status, stored.tier)
            self._bump(c)
            if stored.status == "active":
                self._deprecate_others(c, stored.key, stored.version, actor)
            self.store.event(c, "lex.put", agent_id=actor or None, key=stored.key,
                             version=stored.version, status=stored.status, tier=stored.tier)
        return stored

    def set_state(self, key: str, version: int, status: Optional[str] = None,
                  tier: Optional[str] = None, actor: str = "", note: str = "") -> Definition:
        """Change a version's lifecycle. Activating a version deprecates the
        key's other active version(s). Logged in ``lex_reviews``."""
        _validate_status(status)
        _validate_tier(tier)
        with self.store.tx() as c:
            row = c.execute("SELECT status, tier FROM lex_state WHERE key=? AND version=?",
                            (key, version)).fetchone()
            if row is None:
                raise KeyError(f"{key}@{version}")
            new_status = status or row["status"]
            new_tier = tier or row["tier"]
            c.execute("UPDATE lex_state SET status=?, tier=?, updated_at=? WHERE key=? AND version=?",
                      (new_status, new_tier, self.store.now(), key, version))
            self._bump(c)
            self._review(c, key, version, "state", actor, note, new_status, new_tier)
            if new_status == "active":
                self._deprecate_others(c, key, version, actor)
            self.store.event(c, "lex.state", agent_id=actor or None, key=key, version=version,
                             status=new_status, tier=new_tier)
            out = c.execute(self._SELECT + "WHERE d.key=? AND d.version=?", (key, version)).fetchone()
        return self._row_defn(out)

    # -- reads --------------------------------------------------------------
    def get(self, key: str, version: Optional[int] = None, as_of: Optional[float] = None,
            status: Optional[str] = _DEFAULT) -> Optional[Definition]:
        """The definition of ``key``, or None.

        * no ``version``: the highest version whose *current* status is
          ``status`` (default ``"active"``; ``status=None`` = any status);
        * ``version`` given: exactly that version; the status filter applies
          only if passed explicitly;
        * ``as_of``: only versions created at or before that timestamp are
          considered (the status filter still reads the current state).
        """
        if status is _DEFAULT:
            status = None if version is not None else "active"
        sql = self._SELECT + "WHERE d.key=?"
        args: list[Any] = [key]
        if version is not None:
            sql += " AND d.version=?"
            args.append(version)
        if as_of is not None:
            sql += " AND d.created_at<=?"
            args.append(as_of)
        if status is not None:
            sql += " AND s.status=?"
            args.append(status)
        row = self._conn().execute(sql + " ORDER BY d.version DESC LIMIT 1", args).fetchone()
        return self._row_defn(row) if row else None

    def latest(self, key: str) -> Optional[Definition]:
        """The newest version of ``key`` in any status."""
        return self.get(key, status=None)

    def history(self, key: str) -> list[Definition]:
        """Every version of ``key``, oldest first, with its current state."""
        rows = self._conn().execute(self._SELECT + "WHERE d.key=? ORDER BY d.version", (key,)).fetchall()
        return [self._row_defn(r) for r in rows]

    def reviews(self, key: str, version: Optional[int] = None) -> list[dict]:
        sql = "SELECT * FROM lex_reviews WHERE key=?"
        args: list[Any] = [key]
        if version is not None:
            sql += " AND version=?"
            args.append(version)
        return [dict(r) for r in self._conn().execute(sql + " ORDER BY id", args).fetchall()]

    def list(self, domain: Optional[str] = None, kind: Optional[str] = None,
             tier: Optional[str] = None, status: Optional[str] = None) -> list[Definition]:
        """The latest version per key among the versions matching the filters,
        sorted by key (``status="active"`` gives each key's active version)."""
        where, args = ["1=1"], []
        for col, val in (("d.domain", domain), ("d.kind", kind), ("s.tier", tier), ("s.status", status)):
            if val is not None:
                where.append(f"{col}=?")
                args.append(val)
        sql = (self._SELECT + "WHERE " + " AND ".join(where) +
               " AND d.version = (SELECT MAX(d2.version) FROM lex_defs d2 JOIN lex_state s2 "
               "ON s2.key=d2.key AND s2.version=d2.version WHERE d2.key=d.key AND " +
               " AND ".join(w.replace("d.", "d2.").replace("s.", "s2.") for w in where) +
               ") ORDER BY d.key")
        rows = self._conn().execute(sql, args + args).fetchall()
        return [self._row_defn(r) for r in rows]

    # -- search -------------------------------------------------------------
    def search(self, query: str, k: int = 10, domain: Optional[str] = None,
               kinds: Optional[Iterable[str]] = None, min_tier: Optional[str] = None,
               include_inactive: bool = False) -> list[tuple[Definition, float]]:
        """BM25 over key, title, synonyms and body (see :mod:`polis.lex.search`),
        boosted by tier and outcome score. Only ``active`` versions unless
        ``include_inactive``, in which case every version is a candidate and
        the best-scoring version of each key is returned."""
        tokens = sorted(set(_search.tokenize(query)))
        if not tokens or k <= 0:
            return []
        _validate_tier(min_tier)
        where, args = ["1=1"], []
        if not include_inactive:
            where.append("s.status='active'")
        if domain is not None:
            where.append("d.domain=?")
            args.append(domain)
        kinds = list(kinds) if kinds is not None else None
        if kinds is not None:
            if not kinds:
                return []
            where.append(f"d.kind IN ({','.join('?' * len(kinds))})")
            args += kinds
        if min_tier is not None:
            tiers = [t for t in TIERS if TIER_RANK[t] >= TIER_RANK[min_tier]]
            where.append(f"s.tier IN ({','.join('?' * len(tiers))})")
            args += tiers
        cond = " AND ".join(where)
        base = "FROM lex_defs d JOIN lex_state s ON s.key=d.key AND s.version=d.version "
        conn = self._conn()
        stats = conn.execute(f"SELECT COUNT(*), AVG(d.doclen) {base} WHERE {cond}", args).fetchone()
        n_docs, avgdl = int(stats[0]), float(stats[1] or 0.0)
        if n_docs == 0:
            return []
        rows = conn.execute(
            f"SELECT d.key, d.version, d.doclen, s.tier, t.token, t.tf {base} "
            f"JOIN lex_terms t ON t.key=d.key AND t.version=d.version "
            f"WHERE {cond} AND t.token IN ({','.join('?' * len(tokens))})", args + tokens).fetchall()
        docs: dict[tuple[str, int], dict[str, Any]] = {}
        df: dict[str, int] = {}
        for r in rows:
            doc = docs.setdefault((r["key"], r["version"]), {"tf": {}, "len": r["doclen"], "tier": r["tier"]})
            doc["tf"][r["token"]] = r["tf"]
            df[r["token"]] = df.get(r["token"], 0) + 1
        outcome = self._score_map(docs.keys())
        best: dict[str, tuple[int, float]] = {}
        for (key, version), doc in docs.items():
            s = _search.bm25(tokens, doc["tf"], doc["len"], df, n_docs, avgdl)
            s = _search.final_score(s, doc["tier"], outcome.get((key, version), 0.0))
            if s > 0 and (key not in best or s > best[key][1]):
                best[key] = (version, s)
        ranked = sorted(best.items(), key=lambda kv: (-kv[1][1], kv[0]))[:k]
        out = []
        for key, (version, s) in ranked:
            defn = self.get(key, version=version)
            if defn is not None:
                out.append((defn, s))
        return out

    # -- usage, outcomes, feedback -----------------------------------------
    def record_use(self, task_id: str, agent_id: str, key: str, version: int, purpose: str = "") -> bool:
        """Pin ``key@version`` to a task. Returns False if that agent already
        recorded the same pin for the task (the first purpose is kept)."""
        with self.store.tx() as c:
            cur = c.execute("INSERT OR IGNORE INTO lex_uses(task_id, agent_id, key, version, purpose, at) "
                            "VALUES (?,?,?,?,?,?)",
                            (task_id, agent_id, key, version, purpose or "", self.store.now()))
            added = cur.rowcount > 0
            if added and c.execute("SELECT 1 FROM lex_outcomes WHERE task_id=?", (task_id,)).fetchone():
                self._bump(c)               # a judged task's use moves the definition's outcome score
            return added

    def uses(self, key: Optional[str] = None, version: Optional[int] = None,
             task_id: Optional[str] = None) -> list[dict]:
        where, args = ["1=1"], []
        for col, val in (("key", key), ("version", version), ("task_id", task_id)):
            if val is not None:
                where.append(f"{col}=?")
                args.append(val)
        rows = self._conn().execute(f"SELECT task_id, agent_id, key, version, purpose, at FROM lex_uses "
                                    f"WHERE {' AND '.join(where)} ORDER BY rowid", args).fetchall()
        return [dict(r) for r in rows]

    def record_outcome(self, task_id: str, passed: bool) -> list[str]:
        """Record the task's verdict (replacing an earlier one). Every
        ``key@version`` the task used is scored by it; their refs are returned."""
        with self.store.tx() as c:
            c.execute("INSERT OR REPLACE INTO lex_outcomes(task_id, passed, at) VALUES (?,?,?)",
                      (task_id, 1 if passed else 0, self.store.now()))
            rows = c.execute("SELECT DISTINCT key, version FROM lex_uses WHERE task_id=? "
                             "ORDER BY key, version", (task_id,)).fetchall()
            if rows:
                self._bump(c)               # the outcome scores of the definitions it used moved
        return [f"{r['key']}@{r['version']}" for r in rows]

    def record_feedback(self, key: str, version: int, agent_id: str, useful: bool, note: str = "") -> None:
        with self.store.tx() as c:
            c.execute("INSERT INTO lex_feedback(key, version, agent_id, useful, note, at) VALUES (?,?,?,?,?,?)",
                      (key, version, agent_id, 1 if useful else 0, note or "", self.store.now()))
            self._bump(c)

    def scores(self, key: str, version: Optional[int] = None) -> dict:
        """``{"uses", "passed", "failed", "useful", "not_useful", "score"}`` for
        ``key@version`` (or all versions of ``key``). See the module docstring
        for the formula."""
        conn = self._conn()
        vcond, args = ("AND u.version=?", [key, version]) if version is not None else ("", [key])
        row = conn.execute(
            "SELECT COUNT(DISTINCT u.task_id) AS uses, "
            "COUNT(DISTINCT CASE WHEN o.passed=1 THEN u.task_id END) AS passed, "
            "COUNT(DISTINCT CASE WHEN o.passed=0 THEN u.task_id END) AS failed "
            f"FROM lex_uses u LEFT JOIN lex_outcomes o ON o.task_id=u.task_id WHERE u.key=? {vcond}",
            args).fetchone()
        fcond = "AND f.version=?" if version is not None else ""
        fb = conn.execute(
            "SELECT SUM(f.useful=1) AS useful, SUM(f.useful=0) AS not_useful FROM lex_feedback f "
            "WHERE f.id IN (SELECT MAX(id) FROM lex_feedback f WHERE f.key=? "
            f"{fcond} GROUP BY f.agent_id, f.version)", args).fetchone()
        uses, passed, failed = int(row["uses"]), int(row["passed"]), int(row["failed"])
        useful, not_useful = int(fb["useful"] or 0), int(fb["not_useful"] or 0)
        return {"uses": uses, "passed": passed, "failed": failed, "useful": useful,
                "not_useful": not_useful, "score": _outcome_score(passed, failed, useful, not_useful)}

    def _score_map(self, refs: Iterable[tuple[str, int]]) -> dict[tuple[str, int], float]:
        """Outcome scores for many ``(key, version)`` pairs in two queries."""
        refs = list(refs)
        if not refs:
            return {}
        keys = sorted({k for k, _ in refs})
        ph = ",".join("?" * len(keys))
        conn = self._conn()
        counts: dict[tuple[str, int], list[int]] = {}
        for r in conn.execute(
                "SELECT u.key, u.version, "
                "COUNT(DISTINCT CASE WHEN o.passed=1 THEN u.task_id END), "
                "COUNT(DISTINCT CASE WHEN o.passed=0 THEN u.task_id END) "
                f"FROM lex_uses u JOIN lex_outcomes o ON o.task_id=u.task_id WHERE u.key IN ({ph}) "
                "GROUP BY u.key, u.version", keys):
            counts[(r[0], r[1])] = [r[2], r[3], 0, 0]
        for r in conn.execute(
                "SELECT key, version, SUM(useful=1), SUM(useful=0) FROM lex_feedback WHERE id IN "
                f"(SELECT MAX(id) FROM lex_feedback WHERE key IN ({ph}) GROUP BY key, version, agent_id) "
                "GROUP BY key, version", keys):
            c = counts.setdefault((r[0], r[1]), [0, 0, 0, 0])
            c[2], c[3] = int(r[2] or 0), int(r[3] or 0)
        return {ref: _outcome_score(*c) for ref, c in counts.items()}

    # -- pins and evaluation ------------------------------------------------
    def pins(self, keys: Iterable[str]) -> dict[str, int]:
        """``{key: active version}`` for the keys that have an active version."""
        keys = list(dict.fromkeys(keys))
        if not keys:
            return {}
        rows = self._conn().execute(
            f"SELECT key, MAX(version) FROM lex_state WHERE status='active' AND key IN "
            f"({','.join('?' * len(keys))}) GROUP BY key", keys).fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def resolver(self, pins: Optional[dict[str, int]] = None) -> Callable[[str, Any], Any]:
        """A :class:`Resolver` for ``use(key, *args)``: pinned versions from
        ``pins``, otherwise the active version (fixed at first use)."""
        return Resolver(self, pins)

    # -- lineage ------------------------------------------------------------
    def lineage(self, key: str, version: Optional[int] = None) -> Optional[dict]:
        """Where a definition comes from and what rests on it.

        ``version=None`` means the active version, else the latest. ``depends_on``
        gives each dependency's currently active version (None if none);
        ``used_by`` lists active definitions whose ``depends_on`` names the key;
        ``tasks`` are tasks that pinned this version; ``reviews`` its review log."""
        defn = self.get(key, version=version) if version is not None else (self.get(key) or self.latest(key))
        if defn is None:
            return None
        pinned = self.pins(defn.depends_on)
        used_by = [d.ref for d in self.list(status="active") if key in (d.depends_on or []) and d.key != key]
        tasks = sorted({u["task_id"] for u in self.uses(key=key, version=defn.version)})
        return {
            "definition": defn.ref,
            "status": defn.status,
            "tier": defn.tier,
            "author": defn.author,
            "sources": [dict(s.__dict__) for s in defn.sources],
            "depends_on": [{"key": k, "version": pinned.get(k)} for k in defn.depends_on],
            "used_by": used_by,
            "tasks": tasks,
            "reviews": self.reviews(key, defn.version),
        }

    # -- export / import ----------------------------------------------------
    def export(self, domain: Optional[str] = None, governed_only: bool = False) -> dict:
        """Active definitions (only governed ones if ``governed_only``) with
        their current state, in the portable ``polis-lex/1`` format."""
        defs = self.list(domain=domain, status="active", tier="governed" if governed_only else None)
        return {"format": EXPORT_FORMAT, "exported_at": self.store.now(), "domain": domain,
                "definitions": [d.to_dict() for d in defs]}

    def import_(self, data: dict, actor: str, status: str = "active", tier: Optional[str] = None) -> int:
        """Load an export. For each definition: if the key's latest version has
        identical content (see ``CONTENT_FIELDS``) it is not rewritten (its
        state is moved to ``status``/``tier`` if different); otherwise a new
        version is written with compare-and-set (retried on a race). Returns
        the number of new versions written."""
        if not isinstance(data, dict) or data.get("format") != EXPORT_FORMAT:
            raise ValueError(f"not a {EXPORT_FORMAT} export")
        _validate_status(status)
        _validate_tier(tier)
        written = 0
        for raw in data.get("definitions") or []:
            incoming = Definition.from_dict(raw)
            want_tier = tier or incoming.tier
            for _ in range(10):
                cur = self.latest(incoming.key)
                if cur is not None and _content(cur.to_dict()) == _content(incoming.to_dict()):
                    if (cur.status, cur.tier) != (status, want_tier):
                        self.set_state(cur.key, cur.version, status=status, tier=want_tier,
                                       actor=actor, note="import")
                    break
                incoming.status, incoming.tier = status, want_tier
                incoming.author = incoming.author or actor
                try:
                    self.put(incoming, cur.version if cur else 0, actor, note="import")
                except Conflict:
                    continue
                written += 1
                break
            else:  # pragma: no cover - pathological contention
                raise RuntimeError(f"import of {incoming.key} kept conflicting")
        return written


def _outcome_score(passed: int, failed: int, useful: int, not_useful: int) -> float:
    raw = (passed - failed) + 0.5 * (useful - not_useful)
    return raw / (passed + failed + 0.5 * (useful + not_useful) + 1.0)
