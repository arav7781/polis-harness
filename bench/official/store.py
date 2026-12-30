"""Resumable result files: one JSONL file per (benchmark, model, harness), one line per finished item.

``bench/results/official/<bench>/<model slug>/<harness>.jsonl``. A line is
written (and fsynced) as soon as an item finishes, so a run that stops (the
spending cap, Ctrl-C, a crash) loses at most the items in flight. A later
run with the same arguments skips every key already in the file. Dry runs
write to ``.../<bench>/dry-run/<harness>.jsonl`` and are never mixed with
real results. A torn last line (the process died mid-write) is ignored.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Iterable, Optional

from .llm import slug

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(REPO, "bench", "results", "official")


def result_path(bench: str, model: str, harness: str, dry_run: bool, root: Optional[str] = None) -> str:
    base = root or RESULTS
    sub = "dry-run" if dry_run else slug(model)
    return os.path.join(base, slug(bench), sub, f"{slug(harness)}.jsonl")


def read_rows(path: str) -> list[dict]:
    rows: list[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue          # a torn last line
    return rows


class ResultFile:
    def __init__(self, path: str, meta: Optional[dict] = None):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.Lock()
        self.rows = read_rows(path)
        self.done = {r["key"] for r in self.rows if "key" in r}
        meta_path = path[:-len(".jsonl")] + ".meta.json"
        if meta is not None:
            old = {}
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, encoding="utf-8") as f:
                        old = json.load(f)
                except ValueError:
                    old = {}
            fixed = ("bench", "harness", "model", "temperature", "max_tokens", "settings")
            changed = [k for k in fixed if k in old and old.get(k) != meta.get(k)]
            if changed and self.rows:
                raise SystemExit(f"{path} was made with different settings ({', '.join(changed)}); "
                                 "use --results-dir for a new set or delete that file to start over")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=1, sort_keys=True)

    def has(self, key: str) -> bool:
        return key in self.done

    def append(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.rows.append(row)
            self.done.add(row["key"])


def iter_result_files(root: Optional[str] = None) -> Iterable[tuple[str, str, str, str]]:
    """(bench, model_dir, harness, path) for every result file under ``root``."""
    base = root or RESULTS
    if not os.path.isdir(base):
        return
    for bench in sorted(os.listdir(base)):
        bdir = os.path.join(base, bench)
        if not os.path.isdir(bdir):
            continue
        for model in sorted(os.listdir(bdir)):
            mdir = os.path.join(bdir, model)
            if not os.path.isdir(mdir):
                continue
            for name in sorted(os.listdir(mdir)):
                if name.endswith(".jsonl") and name != "runs.jsonl":
                    yield bench, model, name[:-len(".jsonl")], os.path.join(mdir, name)


def read_meta(path: str) -> dict[str, Any]:
    meta_path = path[:-len(".jsonl")] + ".meta.json"
    if not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        return {}
