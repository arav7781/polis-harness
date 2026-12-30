"""The JSON document store Polis Studio keeps its state in (no SQLite).

Studio's own state is small and document-shaped: flows, runs, and one
append-only event log per run. :class:`DocStore` keeps each document as one
JSON file and each log as one JSON-lines file under a root directory::

    <root>/<collection>/<id>.json     # put/get/list/delete
    <root>/<collection>/<id>.jsonl    # append/lines

Why files and not a database: a document is read and written whole, by one
process, a few times a second at most, and people like to be able to open
their flows in an editor, diff them, copy them between machines and back
them up with ``cp``. The properties that matter are kept:

* **Atomic writes.** ``put`` writes a temporary file in the same directory,
  flushes (and by default fsyncs) it, then ``os.replace``-s it over the
  target, so a reader or a crash sees the old document or the new one,
  never half of one.
* **Crash-tolerant logs.** ``append`` writes one line per record. A torn
  last line (the process died mid-write) and any corrupt line are skipped on
  read, so a log never stops a server from starting.
* **Safe ids.** Collection names and ids are restricted to
  ``[A-Za-z0-9_.-]`` (and may not start with a dot), so an id from an HTTP
  path can never escape the root.
* **Thread safety.** One lock per store serialises writes, so the API's
  worker threads and the event loop can share a store.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from typing import Any, Iterator, Optional

log = logging.getLogger("polis.studio.state")

_NAME = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}$")


def _check(kind: str, name: str) -> str:
    if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
        raise ValueError(f"invalid {kind} {name!r}: use letters, digits, '_', '-' and '.'")
    return name


def _dumps(obj: Any, indent: Optional[int] = None) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, indent=indent)


class DocStore:
    """JSON documents by ``(collection, id)`` plus JSON-lines logs.

    ``fsync`` (default True) makes ``put`` durable against power loss as
    well as against a crashed process; tests may turn it off."""

    def __init__(self, root: str, fsync: bool = True):
        self.root = os.path.abspath(root)
        self.fsync = fsync
        self._lock = threading.RLock()
        os.makedirs(self.root, exist_ok=True)

    # -- paths ----------------------------------------------------------------
    def _dir(self, collection: str, create: bool = False) -> str:
        path = os.path.join(self.root, _check("collection", collection))
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    def path(self, collection: str, doc_id: str, ext: str = ".json") -> str:
        """The file a document (``.json``) or a log (``.jsonl``) lives in."""
        return os.path.join(self._dir(collection), _check("id", doc_id) + ext)

    # -- documents --------------------------------------------------------------
    def put(self, collection: str, doc_id: str, doc: dict) -> None:
        """Write ``doc`` atomically (temp file + ``os.replace``)."""
        target = self.path(collection, doc_id)
        text = _dumps(doc, indent=1)
        with self._lock:
            d = self._dir(collection, create=True)
            fd, tmp = tempfile.mkstemp(prefix=f".{doc_id}.", suffix=".tmp", dir=d)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(text)
                    f.flush()
                    if self.fsync:
                        os.fsync(f.fileno())
                os.replace(tmp, target)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

    def get(self, collection: str, doc_id: str) -> dict:
        """The document; ``KeyError`` when there is none (or it is unreadable)."""
        path = self.path(collection, doc_id)
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise KeyError(f"{collection}/{doc_id} not found") from None
        except (OSError, ValueError) as e:
            log.warning("unreadable document %s: %s", path, e)
            raise KeyError(f"{collection}/{doc_id} is unreadable") from None

    def has(self, collection: str, doc_id: str) -> bool:
        return os.path.exists(self.path(collection, doc_id))

    def ids(self, collection: str) -> list[str]:
        """Ids of the documents in a collection, sorted."""
        d = self._dir(collection)
        try:
            names = os.listdir(d)
        except FileNotFoundError:
            return []
        return sorted(n[:-5] for n in names if n.endswith(".json") and not n.startswith("."))

    def list(self, collection: str) -> list[dict]:
        """Every readable document in a collection (unreadable ones are
        logged and skipped), in id order."""
        out = []
        for doc_id in self.ids(collection):
            try:
                out.append(self.get(collection, doc_id))
            except KeyError:
                continue
        return out

    def delete(self, collection: str, doc_id: str) -> bool:
        """Remove a document and its log. Returns whether a document existed."""
        with self._lock:
            existed = False
            for ext in (".json", ".jsonl"):
                try:
                    os.unlink(self.path(collection, doc_id, ext))
                    existed = existed or ext == ".json"
                except FileNotFoundError:
                    pass
            return existed

    # -- append-only logs -------------------------------------------------------
    def append(self, collection: str, doc_id: str, record: dict) -> None:
        """Append one record as a JSON line to ``<collection>/<id>.jsonl``."""
        line = json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
        with self._lock:
            self._dir(collection, create=True)
            with open(self.path(collection, doc_id, ".jsonl"), "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def iter_lines(self, collection: str, doc_id: str) -> Iterator[dict]:
        """The log's records in order; torn or corrupt lines are skipped."""
        path = self.path(collection, doc_id, ".jsonl")
        try:
            f = open(path, encoding="utf-8")
        except FileNotFoundError:
            return
        with f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    log.warning("skipping a corrupt line %d in %s", n, path)
                    continue
                if isinstance(rec, dict):
                    yield rec

    def lines(self, collection: str, doc_id: str) -> list[dict]:
        return list(self.iter_lines(collection, doc_id))
