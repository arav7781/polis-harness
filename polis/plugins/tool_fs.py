"""Filesystem tools: read_file, write_file, edit_file, list_dir, glob, grep.

Design
------
These are the tools a coding agent uses most, so they are built for many
agents sharing one workspace at once:

* **Confinement.** Every path goes through ``sandbox.resolve(workspace, path,
  write)`` when the ``sandbox`` service exists. Without it an internal
  resolver does the same job: the real path (symlinks resolved) must stay
  inside the real workspace, so ``..``, absolute paths elsewhere and symlinks
  pointing out are refused with ``ToolDenied``. Writes into ``.git/`` are
  always refused. The workspace is ``inv.workspace``, else the agent's
  workspace, else ``ctx.root().workspace``, else the current directory.

* **Read before write.** An agent may only overwrite or edit a file it has
  read in this session, and only if nobody changed the file since that read
  (the mtime recorded at read time must still match). That is the cheap
  optimistic-concurrency check that stops one of a thousand agents from
  blindly clobbering another one's work: a stale writer is told to read the
  file again. New files may be created freely. The record is kept per agent
  id (``path -> mtime_ns``) and dropped when the agent finishes.

* **Atomic, serialised writes.** Writes go to a temporary file in the same
  directory followed by ``os.replace``, under a per-path ``asyncio.Lock``, so
  readers never see half a file and two writers to the same path in one
  harness never interleave. After a write the plugin emits
  ``fs/changed(path, agent_id)`` (absolute path) so other plugins (watchers,
  the board, telemetry) can react.

* **Non-blocking.** Disk work runs in ``asyncio.to_thread`` so a large grep
  in one agent does not stall the event loop that drives the others.

* **Bounded output.** Line, entry and result caps keep a tool result from
  flooding the model's context; truncation is always stated in the output.

Tools (all registered on the ``tools`` service and unregistered on dispose):

``read_file(path, offset=1, limit=2000)``                         permission read
``write_file(path, content)``                                     permission write
``edit_file(path, old_string, new_string, replace_all=False)``    permission write
``list_dir(path=".", depth=1)``                                   permission read
``glob(pattern, path=".")``                                       permission read
``grep(pattern, path=".", glob=None, ignore_case=False, context=0, max_results=200)``  permission read
"""

from __future__ import annotations

import asyncio
import difflib
import fnmatch
import mimetypes
import os
import re
import stat
import struct
import tempfile
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.services import Tool, ToolDenied, ToolInvocation
from polis.kernel.types import ToolResult

SKIP_DIRS = (".git", "node_modules", "__pycache__", ".polis")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif", ".tiff"}
DOC_EXT = {".pdf"}
SNIFF_BYTES = 8192


@dataclass
class Config:
    max_lines: int = 2000              # default and maximum `limit` of read_file
    max_line_chars: int = 2000         # longer lines are cut
    max_list_entries: int = 1000       # list_dir cap
    max_depth: int = 10                # list_dir depth cap
    max_glob_results: int = 500
    max_grep_results: int = 1000       # upper bound for grep's max_results
    max_grep_file_bytes: int = 10_000_000  # grep skips bigger files
    max_grep_line_chars: int = 500
    require_read_before_write: bool = True
    skip_dirs: list[str] = field(default_factory=lambda: list(SKIP_DIRS))


class FsError(Exception):
    """A usage error the model should read and fix (not a policy denial)."""


# --------------------------------------------------------------------------
# path helpers
# --------------------------------------------------------------------------

def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives
        return False


def resolve_in_workspace(workspace: str, path: str, write: bool = False) -> str:
    """Internal equivalent of ``sandbox.resolve``: an absolute real path
    inside ``workspace`` or ``ToolDenied``."""
    if not isinstance(path, str) or not path:
        raise ToolDenied("path must be a non-empty string")
    if "\x00" in path:
        raise ToolDenied("path contains a NUL byte")
    root = os.path.realpath(workspace)
    candidate = path if os.path.isabs(path) else os.path.join(root, path)
    real = os.path.realpath(candidate)
    if not _inside(real, root):
        raise ToolDenied(f"path {path!r} is outside the workspace")
    if write:
        _refuse_git(real, root)
    return real


def _refuse_git(real: str, root: str) -> None:
    rel = os.path.relpath(real, root)
    if ".git" in rel.split(os.sep):
        raise ToolDenied("writing inside .git/ is not allowed")


def glob_to_regex(pattern: str) -> "re.Pattern[str]":
    """Translate a pathlib-style glob (``*``, ``?``, ``[...]``, ``**``) on
    '/'-separated relative paths to a compiled regex."""
    i, n, out = 0, len(pattern), []
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**", i):
                at_start = i == 0 or pattern[i - 1] == "/"
                j = i + 2
                if at_start and j < n and pattern[j] == "/":
                    out.append("(?:.*/)?")
                    i = j + 1
                    continue
                if at_start and j == n:
                    out.append(".*")
                    i = j
                    continue
                out.append("[^/]*")  # '**' not a whole segment acts like '*'
                i = j
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = i + 1
            if j < n and pattern[j] in "!^":
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1:j]
                if body[:1] in ("!", "^"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("(?s:" + "".join(out) + r")\Z")


def _is_binary(head: bytes) -> bool:
    return b"\x00" in head


def _image_size(path: str, ext: str) -> Optional[tuple[int, int]]:
    try:
        with open(path, "rb") as f:
            head = f.read(32)
        if ext == ".png" and head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
            return struct.unpack(">II", head[16:24])
        if ext == ".gif" and head[:3] == b"GIF" and len(head) >= 10:
            return struct.unpack("<HH", head[6:10])
    except OSError:
        pass
    return None


def _diff_snippet(before: str, after: str, name: str, max_lines: int = 60) -> str:
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                      f"a/{name}", f"b/{name}", n=2, lineterm=""))
    if len(lines) > max_lines:
        extra = len(lines) - max_lines
        lines = lines[:max_lines] + [f"... ({extra} more diff lines)"]
    return "\n".join(lines)


def _int(v: Any, name: str, default: int) -> int:
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        raise FsError(f"{name} must be an integer, got {v!r}") from None


def _bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


# --------------------------------------------------------------------------
# the tool set
# --------------------------------------------------------------------------

class FsTools:
    """The implementation behind the tools; usable directly in tests."""

    def __init__(self, ctx: Any, config: Config):
        self.ctx = ctx
        self.config = config
        self.skip = set(config.skip_dirs)
        self.reads: dict[str, dict[str, int]] = {}   # agent id -> {real path: mtime_ns at read}
        self._locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

    # -- context helpers -------------------------------------------------
    def workspace(self, inv: Optional[ToolInvocation]) -> str:
        ws = getattr(inv, "workspace", None) if inv is not None else None
        if not ws and inv is not None:
            ws = getattr(getattr(inv, "agent", None), "workspace", None)
        if not ws:
            ws = getattr(self.ctx.root(), "workspace", None)
        return os.path.realpath(ws or os.getcwd())

    @staticmethod
    def agent_id(inv: Optional[ToolInvocation]) -> str:
        agent = getattr(inv, "agent", None) if inv is not None else None
        aid = getattr(agent, "id", None)
        if aid:
            return str(aid)
        sid = getattr(inv, "session_id", "") if inv is not None else ""
        return f"session:{sid}" if sid else "anonymous"

    def resolve(self, inv: Optional[ToolInvocation], path: Any, write: bool = False) -> tuple[str, str]:
        """-> (real absolute path, workspace)."""
        ws = self.workspace(inv)
        if not isinstance(path, str) or not path:
            raise ToolDenied("path must be a non-empty string")
        sandbox = self.ctx.get("sandbox")
        if sandbox is not None:
            # the sandbox owns the policy (including whether .git is writable)
            real = os.path.realpath(sandbox.resolve(ws, path, write))
        else:
            real = resolve_in_workspace(ws, path, write)
        return real, ws

    @staticmethod
    def display(real: str, ws: str) -> str:
        if _inside(real, ws):
            rel = os.path.relpath(real, ws)
            return "." if rel == "." else rel.replace(os.sep, "/")
        return real

    def lock(self, real: str) -> asyncio.Lock:
        lk = self._locks.get(real)
        if lk is None:
            lk = asyncio.Lock()
            self._locks[real] = lk
        return lk

    def _remember(self, aid: str, real: str) -> None:
        try:
            self.reads.setdefault(aid, {})[real] = os.stat(real).st_mtime_ns
        except OSError:
            pass

    def forget_agent(self, aid: str) -> None:
        self.reads.pop(aid, None)

    def _check_read(self, aid: str, real: str, shown: str) -> None:
        """Raise FsError unless ``aid`` read ``real`` and it is unchanged."""
        if not self.config.require_read_before_write:
            return
        seen = self.reads.get(aid, {}).get(real)
        if seen is None:
            raise FsError(f"{shown} exists and you have not read it in this session; "
                          f"call read_file on it first")
        try:
            now = os.stat(real).st_mtime_ns
        except OSError:
            return
        if now != seen:
            raise FsError(f"{shown} was modified since you read it (perhaps by another agent); "
                          f"read it again before changing it")

    def _changed(self, real: str, aid: str) -> None:
        self.ctx.emit("fs/changed", real, aid)

    # -- read_file -------------------------------------------------------
    async def read_file(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        real, ws = self.resolve(inv, args.get("path"))
        shown = self.display(real, ws)
        offset = max(1, _int(args.get("offset"), "offset", 1))
        limit = _int(args.get("limit"), "limit", self.config.max_lines)
        limit = max(1, min(limit, self.config.max_lines))
        res = await asyncio.to_thread(self._read_sync, real, shown, offset, limit)
        if not res.is_error:
            self._remember(self.agent_id(inv), real)
        return res

    def _read_sync(self, real: str, shown: str, offset: int, limit: int) -> ToolResult:
        if not os.path.exists(real):
            raise FsError(f"{shown} does not exist")
        if os.path.isdir(real):
            raise FsError(f"{shown} is a directory; use list_dir")
        size = os.path.getsize(real)
        ext = os.path.splitext(real)[1].lower()
        if ext in IMAGE_EXT or ext in DOC_EXT:
            mime = mimetypes.guess_type(real)[0] or ("application/pdf" if ext == ".pdf" else "image")
            meta: dict = {"kind": "pdf" if ext in DOC_EXT else "image", "mime": mime, "size": size}
            dims = _image_size(real, ext) if ext in IMAGE_EXT else None
            text = f"{shown}: {mime}, {size} bytes"
            if dims:
                meta["width"], meta["height"] = dims
                text += f", {dims[0]}x{dims[1]}"
            return ToolResult(text + " (content not shown as text)", data=meta, meta={"path": real})
        with open(real, "rb") as f:
            head = f.read(SNIFF_BYTES)
        if _is_binary(head):
            return ToolResult(f"{shown} is a binary file ({size} bytes); not shown",
                              data={"kind": "binary", "size": size}, meta={"path": real})
        cap = self.config.max_line_chars
        out: list[str] = []
        total = 0
        cut = 0
        with open(real, "r", encoding="utf-8", errors="replace") as f:
            for total, line in enumerate(f, 1):
                if offset <= total < offset + limit:
                    line = line.rstrip("\r\n")
                    if len(line) > cap:
                        line = line[:cap] + f"... [line cut at {cap} chars]"
                        cut += 1
                    out.append(f"{total:>6}\t{line}")
        if total == 0:
            return ToolResult(f"{shown} is empty", data={"lines": 0}, meta={"path": real})
        if offset > total:
            raise FsError(f"offset {offset} is past the end of {shown} ({total} lines)")
        last = offset + len(out) - 1
        text = "\n".join(out)
        notes = []
        if offset > 1 or last < total:
            notes.append(f"[showing lines {offset}-{last} of {total} total; use offset/limit to read more]")
        if cut:
            notes.append(f"[{cut} long line(s) cut]")
        if notes:
            text += "\n" + "\n".join(notes)
        return ToolResult(text, data={"lines": total, "first": offset, "last": last},
                          meta={"path": real, "truncated": last < total or offset > 1})

    # -- write_file ------------------------------------------------------
    async def write_file(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        real, ws = self.resolve(inv, args.get("path"), write=True)
        shown = self.display(real, ws)
        content = args.get("content")
        if content is None:
            raise FsError("content is required")
        if not isinstance(content, str):
            content = str(content)
        aid = self.agent_id(inv)
        async with self.lock(real):
            existed = os.path.lexists(real)
            if existed:
                if os.path.isdir(real):
                    raise FsError(f"{shown} is a directory")
                self._check_read(aid, real, shown)
            data = content.encode("utf-8")
            await asyncio.to_thread(_atomic_write, real, data)
            self._remember(aid, real)
        self._changed(real, aid)
        n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        verb = "updated" if existed else "created"
        return ToolResult(f"{verb} {shown} ({len(data)} bytes, {n_lines} lines)",
                          data={"path": shown, "bytes": len(data), "created": not existed},
                          meta={"path": real})

    # -- edit_file -------------------------------------------------------
    async def edit_file(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        real, ws = self.resolve(inv, args.get("path"), write=True)
        shown = self.display(real, ws)
        old = args.get("old_string")
        new = args.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str):
            raise FsError("old_string and new_string must be strings")
        if old == "":
            raise FsError("old_string is empty; use write_file to create or replace a whole file")
        if old == new:
            raise FsError("old_string and new_string are identical; nothing to change")
        replace_all = _bool(args.get("replace_all", False))
        aid = self.agent_id(inv)
        async with self.lock(real):
            if not os.path.exists(real):
                raise FsError(f"{shown} does not exist; use write_file to create it")
            if os.path.isdir(real):
                raise FsError(f"{shown} is a directory")
            self._check_read(aid, real, shown)
            before = await asyncio.to_thread(_read_exact, real)
            if "\r\n" in before and "\r" not in old:
                old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
            count = before.count(old)
            if count == 0:
                hint = ""
                if old.strip() and old.strip() in before:
                    hint = " (it matches if leading/trailing whitespace is ignored; check indentation)"
                raise FsError(f"old_string not found in {shown}{hint}")
            if count > 1 and not replace_all:
                lines = _match_lines(before, old)
                shown_lines = ", ".join(map(str, lines[:20])) + (" ..." if len(lines) > 20 else "")
                raise FsError(f"old_string occurs {count} times in {shown} (lines {shown_lines}); "
                              f"add surrounding context to make it unique, or set replace_all")
            after = before.replace(old, new) if replace_all else before.replace(old, new, 1)
            await asyncio.to_thread(_atomic_write, real, after.encode("utf-8"))
            self._remember(aid, real)
        self._changed(real, aid)
        n = count if replace_all else 1
        diff = _diff_snippet(before, after, shown)
        return ToolResult(f"edited {shown}: {n} replacement(s)\n{diff}",
                          data={"path": shown, "replacements": n}, meta={"path": real})

    # -- list_dir --------------------------------------------------------
    async def list_dir(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        real, ws = self.resolve(inv, args.get("path") or ".")
        shown = self.display(real, ws)
        depth = max(1, min(_int(args.get("depth"), "depth", 1), self.config.max_depth))
        if not os.path.isdir(real):
            raise FsError(f"{shown} is not a directory" if os.path.exists(real) else f"{shown} does not exist")
        lines, capped = await asyncio.to_thread(self._list_sync, real, depth)
        head = (shown.rstrip("/") + "/") if shown != "." else "./"
        text = "\n".join([head] + lines) if lines else head + "\n(empty)"
        if capped:
            text += f"\n[listing cut at {self.config.max_list_entries} entries]"
        return ToolResult(text, data={"entries": len(lines), "truncated": capped}, meta={"path": real})

    def _list_sync(self, root: str, depth: int) -> tuple[list[str], bool]:
        cap = self.config.max_list_entries
        out: list[str] = []

        def walk(d: str, level: int) -> bool:
            try:
                with os.scandir(d) as it:
                    entries = [e for e in it if e.name not in self.skip]
            except OSError as e:
                out.append("  " * level + f"[unreadable: {e.strerror}]")
                return True
            entries.sort(key=lambda e: (not _is_dir(e), e.name.lower(), e.name))
            for e in entries:
                if len(out) >= cap:
                    return False
                pad = "  " * level
                if e.is_symlink():
                    out.append(f"{pad}{e.name}@")
                elif _is_dir(e):
                    out.append(f"{pad}{e.name}/")
                    if level + 1 < depth and not walk(e.path, level + 1):
                        return False
                else:
                    out.append(f"{pad}{e.name}")
            return True

        complete = walk(root, 0)
        return out, not complete

    # -- glob ------------------------------------------------------------
    async def glob(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise FsError("pattern is required")
        if os.path.isabs(pattern) or pattern.startswith("~"):
            raise ToolDenied("pattern must be relative; pass a base directory as path")
        if ".." in pattern.replace("\\", "/").split("/"):
            raise ToolDenied("pattern may not contain '..'")
        real, ws = self.resolve(inv, args.get("path") or ".")
        if not os.path.isdir(real):
            raise FsError(f"{self.display(real, ws)} is not a directory")
        pat = pattern.replace("\\", "/")
        while pat.startswith("./"):
            pat = pat[2:]
        rx = glob_to_regex(pat or "*")
        matches, total = await asyncio.to_thread(self._glob_sync, real, ws, rx)
        if not matches:
            return ToolResult(f"no files match {pattern!r}", data={"matches": []})
        lines = [self.display(p, ws) + ("/" if is_dir else "") for p, _, is_dir in matches]
        text = "\n".join(lines)
        if total > len(matches):
            text += f"\n[{total} matches; showing the {len(matches)} most recently modified]"
        return ToolResult(text, data={"matches": lines, "total": total}, meta={"truncated": total > len(matches)})

    def _glob_sync(self, base: str, ws: str, rx: "re.Pattern[str]") -> tuple[list[tuple[str, float, bool]], int]:
        found: list[tuple[str, float, bool]] = []
        for d, dirs, files in os.walk(base):
            dirs[:] = sorted(x for x in dirs if x not in self.skip)
            rel_d = os.path.relpath(d, base)
            prefix = "" if rel_d == "." else rel_d.replace(os.sep, "/") + "/"
            for name, is_dir in [(x, True) for x in dirs] + [(x, False) for x in files]:
                if not rx.match(prefix + name):
                    continue
                p = os.path.join(d, name)
                rp = os.path.realpath(p)
                if not _inside(rp, ws):
                    continue  # a symlink pointing out of the workspace
                try:
                    mt = os.stat(p).st_mtime
                except OSError:
                    continue
                found.append((p, mt, is_dir))
        found.sort(key=lambda t: (-t[1], t[0]))
        return found[: self.config.max_glob_results], len(found)

    # -- grep ------------------------------------------------------------
    async def grep(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise FsError("pattern is required")
        flags = re.IGNORECASE if _bool(args.get("ignore_case", False)) else 0
        try:
            rx = re.compile(pattern, flags)
        except re.error as e:
            raise FsError(f"invalid regex {pattern!r}: {e}") from None
        context = max(0, min(_int(args.get("context"), "context", 0), 20))
        max_results = max(1, min(_int(args.get("max_results"), "max_results", 200),
                                 self.config.max_grep_results))
        file_glob = args.get("glob") or None
        real, ws = self.resolve(inv, args.get("path") or ".")
        if not os.path.exists(real):
            raise FsError(f"{self.display(real, ws)} does not exist")
        lines, hits, files, capped = await asyncio.to_thread(
            self._grep_sync, real, ws, rx, file_glob, context, max_results)
        if not hits:
            return ToolResult(f"no matches for {pattern!r}", data={"matches": 0, "files": 0})
        text = "\n".join(lines)
        if capped:
            text += f"\n[stopped at {max_results} matches; narrow the pattern, path or glob]"
        return ToolResult(text, data={"matches": hits, "files": files, "truncated": capped},
                          meta={"truncated": capped})

    def _iter_files(self, root: str) -> Any:
        if os.path.isfile(root):
            yield root
            return
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x not in self.skip)
            for name in sorted(files):
                yield os.path.join(d, name)

    def _grep_sync(self, root: str, ws: str, rx: "re.Pattern[str]", file_glob: Optional[str],
                   context: int, max_results: int) -> tuple[list[str], int, int, bool]:
        glob_rx = None
        if file_glob and "/" in file_glob:
            glob_rx = glob_to_regex(file_glob)
        base = root if os.path.isdir(root) else os.path.dirname(root)
        out: list[str] = []
        hits = 0
        nfiles = 0
        cap = self.config.max_grep_line_chars
        for p in self._iter_files(root):
            if file_glob:
                if glob_rx is not None:
                    if not glob_rx.match(os.path.relpath(p, base).replace(os.sep, "/")):
                        continue
                elif not fnmatch.fnmatchcase(os.path.basename(p), file_glob):
                    continue
            rp = os.path.realpath(p)
            if not _inside(rp, ws):
                continue
            try:
                st = os.stat(rp)
                if not stat.S_ISREG(st.st_mode) or st.st_size > self.config.max_grep_file_bytes:
                    continue
                with open(rp, "rb") as f:
                    raw = f.read()
            except OSError:
                continue
            if _is_binary(raw[:SNIFF_BYTES]):
                continue
            text_lines = raw.decode("utf-8", errors="replace").splitlines()
            matched = [i for i, line in enumerate(text_lines) if rx.search(line)]
            if not matched:
                continue
            capped = hits + len(matched) > max_results
            matched = matched[: max_results - hits]
            hits += len(matched)
            nfiles += 1
            shown = self.display(os.path.abspath(p), ws)
            match_set = set(matched)
            wanted: list[int] = []
            for i in matched:
                for j in range(max(0, i - context), min(len(text_lines), i + context + 1)):
                    if not wanted or j > wanted[-1]:
                        wanted.append(j)
            if context and out:
                out.append("--")
            prev = None
            for j in wanted:
                if context and prev is not None and j > prev + 1:
                    out.append("--")
                sep = ":" if j in match_set else "-"
                line = text_lines[j]
                if len(line) > cap:
                    line = line[:cap] + "..."
                out.append(f"{shown}{sep}{j + 1}{sep}{line}")
                prev = j
            if capped:
                return out, hits, nfiles, True
        return out, hits, nfiles, False


def _is_dir(e: "os.DirEntry[str]") -> bool:
    try:
        return e.is_dir(follow_symlinks=False)
    except OSError:
        return False


def _match_lines(text: str, needle: str) -> list[int]:
    lines, start = [], 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            return lines
        lines.append(text.count("\n", 0, i) + 1)
        start = i + 1


def _read_exact(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    if _is_binary(raw[:SNIFF_BYTES]):
        raise FsError("cannot edit a binary file")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise FsError("file is not valid UTF-8; cannot edit it safely") from None


def _atomic_write(path: str, data: bytes) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    mode = None
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".polis-tmp-", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------
# tool specs
# --------------------------------------------------------------------------

def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
    async def handler(args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        try:
            return await fn(args or {}, inv)
        except FsError as e:
            return ToolResult(f"error: {e}", is_error=True)
    handler.__name__ = getattr(fn, "__name__", "handler")
    return handler


def build_tools(fs: FsTools) -> list[Tool]:
    c = fs.config
    path_prop = {"type": "string", "description": "Path relative to the workspace (or absolute inside it)."}
    return [
        Tool("read_file",
             f"Read a text file. Returns numbered lines (cat -n style) starting at `offset` (1-based), "
             f"at most `limit` lines (max {c.max_lines}); lines longer than {c.max_line_chars} chars are cut. "
             "Binary files, images and PDFs return metadata only. You must read a file before "
             "write_file or edit_file may change it.",
             _schema({"path": path_prop,
                      "offset": {"type": "integer", "minimum": 1, "default": 1,
                                 "description": "First line to show (1-based)."},
                      "limit": {"type": "integer", "minimum": 1, "maximum": c.max_lines, "default": c.max_lines,
                                "description": "Maximum number of lines."}}, ["path"]),
             _wrap(fs.read_file), permission="read"),
        Tool("write_file",
             "Write a whole file (UTF-8), creating parent directories. Overwriting an existing file "
             "requires that you read it first in this session and that it has not changed since. "
             "Prefer edit_file for small changes.",
             _schema({"path": path_prop,
                      "content": {"type": "string", "description": "The full new file content."}},
                     ["path", "content"]),
             _wrap(fs.write_file), permission="write"),
        Tool("edit_file",
             "Replace an exact string in a file you have read. `old_string` must match exactly once "
             "(including whitespace) unless `replace_all` is true. Returns a short diff.",
             _schema({"path": path_prop,
                      "old_string": {"type": "string", "description": "Exact text to replace."},
                      "new_string": {"type": "string", "description": "Replacement text."},
                      "replace_all": {"type": "boolean", "default": False,
                                      "description": "Replace every occurrence."}},
                     ["path", "old_string", "new_string"]),
             _wrap(fs.edit_file), permission="write"),
        Tool("list_dir",
             f"List a directory as an indented tree (directories end with '/', symlinks with '@'), "
             f"skipping {', '.join(sorted(fs.skip))}. At most {c.max_list_entries} entries.",
             _schema({"path": {**path_prop, "default": "."},
                      "depth": {"type": "integer", "minimum": 1, "maximum": c.max_depth, "default": 1,
                                "description": "How many levels to descend."}}, []),
             _wrap(fs.list_dir), permission="read"),
        Tool("glob",
             f"Find paths matching a glob pattern such as '**/*.py' or 'src/*.ts' under `path`, "
             f"newest first, at most {c.max_glob_results}.",
             _schema({"pattern": {"type": "string", "description": "Glob pattern; '**' matches any depth."},
                      "path": {**path_prop, "default": ".", "description": "Directory to search from."}},
                     ["pattern"]),
             _wrap(fs.glob), permission="read"),
        Tool("grep",
             "Search file contents with a Python regular expression. Output lines are "
             "'path:line:text' (context lines use '-'). Skips binary files and "
             f"{', '.join(sorted(fs.skip))}.",
             _schema({"pattern": {"type": "string", "description": "Regular expression (Python syntax)."},
                      "path": {**path_prop, "default": ".", "description": "File or directory to search."},
                      "glob": {"type": ["string", "null"], "default": None,
                               "description": "Only files whose name matches this glob, e.g. '*.py'."},
                      "ignore_case": {"type": "boolean", "default": False},
                      "context": {"type": "integer", "minimum": 0, "maximum": 20, "default": 0,
                                  "description": "Lines of context around each match."},
                      "max_results": {"type": "integer", "minimum": 1, "maximum": c.max_grep_results,
                                      "default": 200}},
                     ["pattern"]),
             _wrap(fs.grep), permission="read"),
    ]


class Plugin(_BasePlugin):
    name = "tool_fs"
    requires = ("tools",)
    provides = ()
    Config = Config

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = Config()
        elif isinstance(cfg, dict):
            cfg = Config(**cfg)
        self.fs = FsTools(self.ctx, cfg)
        registry = self.ctx.tools
        for t in build_tools(self.fs):
            self.ctx.effect(registry.register(t))
        self.ctx.on("agent/finish", self._on_finish)

    def _on_finish(self, agent: Any, result: Any = None) -> None:
        aid = getattr(agent, "id", None)
        if aid:
            self.fs.forget_agent(str(aid))
