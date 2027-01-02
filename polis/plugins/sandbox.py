"""Path confinement and command execution (service ``sandbox``).

``resolve(workspace, path, write=False)`` turns a tool's path argument into
an absolute path inside the workspace or raises ``ToolDenied``:

* relative paths are taken from the workspace, ``~`` is expanded first;
* after normalisation the path must stay inside the workspace (``..``
  escapes and absolute paths elsewhere are refused);
* symlinks are followed (``os.path.realpath``, which also resolves the
  existing prefix of a path that does not exist yet) and the real target must
  still be inside the workspace's real path;
* for writes, any path with a ``.git`` component is refused unless
  ``Config.allow_git_writes``;
* NUL bytes are refused.

The returned path keeps the workspace prefix as given (so a workspace that is
itself reached through a symlink still produces readable paths) with inner
symlinks resolved.

``run(argv | str, cwd, timeout, env=None, shell=False)`` runs a command:

* ``cwd`` is confined like a path (relative to the workspace). The
  workspace is the ``workspace=`` keyword (an extension of the protocol;
  callers such as the shell tool should pass ``inv.workspace``), else
  ``ctx.root().workspace``; when neither is known an absolute ``cwd`` is
  its own confinement root and a relative one is taken from ``os.getcwd()``;
* the child starts in a new session / process group; on timeout or
  cancellation the whole group gets SIGTERM, then SIGKILL after
  ``Config.kill_grace`` seconds, so background children die too. After a
  normal exit, leftover processes of the group are killed as well
  (``Config.kill_stragglers``) so they cannot hold the output pipes open;
* the environment is scrubbed: only ``PATH, HOME, LANG, LC_*, TERM, TMPDIR``
  (plus ``Config.env_keep``) are inherited, then ``env`` is merged in, and
  any name looking like a secret (``*_KEY``, ``*_TOKEN``, ``*SECRET*``,
  ``*PASSWORD*``, ``AWS_*`` ...) is dropped, unless listed in
  ``Config.env_passthrough``;
* stdout and stderr are each capped at ``Config.max_output_bytes``; the rest
  is drained and discarded and a truncation marker is appended;
* the result is ``{exit_code, stdout, stderr, timed_out, duration,
  truncated, sandbox}``. A missing program gives exit code 127, a
  non-executable one 126 (no exception).

``Config.mode = "bwrap"`` wraps the command with bubblewrap when the
``bwrap`` binary exists: read-only bind of ``/``, writable bind of the
workspace, fresh ``/dev``, ``/proc`` and ``/tmp``, a new PID namespace, and
``--unshare-net`` unless ``Config.allow_network``. If ``bwrap`` is missing
the plugin logs a warning and falls back to ``"none"`` (plain subprocess).
This reduces risk; it is not a security boundary guarantee.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
import shlex
import shutil
import signal
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from polis.kernel import Context, KernelError, Plugin as BasePlugin, ToolDenied
from polis.plugins._proc import exited

log = logging.getLogger("polis.plugins.sandbox")

ENV_KEEP = ("PATH", "HOME", "LANG", "LC_*", "TERM", "TMPDIR")
ENV_DROP = ("*_KEY", "*_TOKEN", "*SECRET*", "AWS_*", "*PASSWORD*", "*_CREDENTIALS", "*APIKEY*")
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"
_CHUNK = 65536


def _match_any(name: str, patterns: tuple[str, ...] | list[str]) -> bool:
    up = name.upper()
    return any(fnmatch.fnmatchcase(up, p.upper()) for p in patterns)


def scrub_env(base: Optional[dict] = None, extra: Optional[dict] = None,
              keep: tuple[str, ...] | list[str] = ENV_KEEP,
              drop: tuple[str, ...] | list[str] = ENV_DROP,
              passthrough: tuple[str, ...] | list[str] = ()) -> dict:
    """The environment a sandboxed command sees."""
    base = os.environ if base is None else base
    out = {k: v for k, v in base.items() if _match_any(k, keep)}
    for k, v in (extra or {}).items():
        out[str(k)] = str(v)
    out = {k: v for k, v in out.items() if k in passthrough or not _match_any(k, drop)}
    out.setdefault("PATH", DEFAULT_PATH)
    return out


class _Capped:
    """Reads a stream to EOF, keeping at most ``cap`` bytes."""

    def __init__(self, cap: int):
        self.cap = cap
        self.buf = bytearray()
        self.total = 0

    async def drain(self, stream: Optional[asyncio.StreamReader]) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(_CHUNK)
            if not chunk:
                return
            self.total += len(chunk)
            room = self.cap - len(self.buf)
            if room > 0:
                self.buf += chunk[:room]

    def text(self) -> str:
        s = self.buf.decode("utf-8", errors="replace")
        if self.total > len(self.buf):
            s += f"\n[... output truncated: {self.total - len(self.buf)} more bytes omitted ...]"
        return s

    @property
    def truncated(self) -> bool:
        return self.total > len(self.buf)


def _killpg(pgid: int, sig: int) -> bool:
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class SandboxService:
    """The ``sandbox`` service."""

    def __init__(self, mode: str = "none", allow_network: bool = False, allow_git_writes: bool = False,
                 max_output_bytes: int = 1_000_000, default_timeout: float = 120.0,
                 kill_grace: float = 0.5, kill_stragglers: bool = True,
                 env_keep: Optional[list[str]] = None, env_passthrough: Optional[list[str]] = None,
                 ctx: Optional[Context] = None, bwrap_path: Optional[str] = None):
        if mode not in ("none", "bwrap"):
            raise KernelError(f"sandbox mode must be 'none' or 'bwrap', got {mode!r}")
        self.ctx = ctx
        self.requested_mode = mode
        self.allow_network = allow_network
        self.allow_git_writes = allow_git_writes
        self.max_output_bytes = int(max_output_bytes)
        self.default_timeout = float(default_timeout)
        self.kill_grace = float(kill_grace)
        self.kill_stragglers = kill_stragglers
        self.env_keep = tuple(ENV_KEEP) + tuple(env_keep or ())
        self.env_passthrough = tuple(env_passthrough or ())
        self.bwrap = None
        self.mode = mode
        if mode == "bwrap":
            self.bwrap = bwrap_path or shutil.which("bwrap")
            if not self.bwrap:
                log.warning("sandbox mode 'bwrap' requested but bwrap is not installed; "
                            "falling back to mode 'none' (no isolation)")
                self.mode = "none"

    # -- paths ----------------------------------------------------------------
    def _root_workspace(self) -> Optional[str]:
        if self.ctx is None:
            return None
        return getattr(self.ctx.root(), "workspace", None) or None

    def _workspace(self, workspace: Optional[str]) -> str:
        if workspace:
            return os.path.abspath(workspace)
        return os.path.abspath(self._root_workspace() or os.getcwd())

    def resolve(self, workspace: Optional[str], path: str, write: bool = False) -> str:
        ws = self._workspace(workspace)
        if not isinstance(path, str) or path == "":
            raise ToolDenied("empty path")
        if "\x00" in path:
            raise ToolDenied("path contains a NUL byte")
        p = os.path.expanduser(path)
        full = os.path.normpath(p if os.path.isabs(p) else os.path.join(ws, p))
        if not _inside(full, ws):
            raise ToolDenied(f"path {path!r} is outside the workspace {ws}")
        ws_real = os.path.realpath(ws)
        real = os.path.realpath(full)
        if not _inside(real, ws_real):
            raise ToolDenied(f"path {path!r} resolves (through a symlink) to {real}, outside the workspace")
        rel = os.path.relpath(real, ws_real)
        if write and not self.allow_git_writes:
            parts = [] if rel == "." else rel.split(os.sep)
            lexical = os.path.relpath(full, ws).split(os.sep)
            if ".git" in parts or ".git" in lexical:
                raise ToolDenied(f"writing under .git/ is not allowed ({path!r})")
        return ws if rel == "." else os.path.join(ws, rel)

    # -- commands -------------------------------------------------------------
    def build_argv(self, argv: list[str] | str, shell: bool) -> list[str]:
        if isinstance(argv, str):
            cmd = ["/bin/sh", "-c", argv] if shell else shlex.split(argv)
        else:
            cmd = [str(a) for a in argv]
            if shell:
                cmd = ["/bin/sh", "-c", shlex.join(cmd)]
        if not cmd:
            raise ToolDenied("empty command")
        return cmd

    def bwrap_argv(self, cmd: list[str], workspace: str, cwd: str) -> list[str]:
        """The bubblewrap command line wrapping ``cmd``."""
        out = [self.bwrap or "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
               "--tmpfs", "/tmp", "--bind", workspace, workspace, "--chdir", cwd,
               "--unshare-pid", "--die-with-parent"]
        if not self.allow_network:
            out.append("--unshare-net")
        return out + ["--"] + cmd

    async def run(self, argv: list[str] | str, cwd: Optional[str] = None, timeout: Optional[float] = None,
                  env: Optional[dict] = None, shell: bool = False, workspace: Optional[str] = None,
                  stdin: Optional[bytes] = None) -> dict:
        if workspace is None and self._root_workspace() is None and cwd and os.path.isabs(cwd):
            workspace = cwd  # no workspace known anywhere: the cwd is the confinement root
        ws = self._workspace(workspace)
        wd = self.resolve(ws, cwd or ws)
        if not os.path.isdir(wd):
            raise ToolDenied(f"cwd {cwd!r} is not a directory")
        cmd = self.build_argv(argv, shell)
        if self.mode == "bwrap":
            cmd = self.bwrap_argv(cmd, os.path.realpath(ws), os.path.realpath(wd))
        run_env = scrub_env(extra=env, keep=self.env_keep, passthrough=self.env_passthrough)
        limit = self.default_timeout if timeout is None or timeout <= 0 else float(timeout)
        start = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=wd, env=run_env, start_new_session=True,
                stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except FileNotFoundError as e:
            return self._result(127, "", f"command not found: {cmd[0]} ({e})", False, start)
        except PermissionError as e:
            return self._result(126, "", f"permission denied: {cmd[0]} ({e})", False, start)
        pgid = proc.pid  # start_new_session: the child leads its own group
        out, err = _Capped(self.max_output_bytes), _Capped(self.max_output_bytes)
        readers = asyncio.gather(out.drain(proc.stdout), err.drain(proc.stderr))
        timed_out = False
        try:
            if stdin is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(stdin)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    proc.stdin.close()
            try:
                await asyncio.wait_for(exited(proc), timeout=max(0.0, limit - (time.monotonic() - start)))
            except asyncio.TimeoutError:
                timed_out = True
                await self._kill_group(pgid, proc)
            else:
                if self.kill_stragglers:
                    _killpg(pgid, signal.SIGKILL)
            # Pipes close once every holder is dead; a process that escaped the
            # group could keep them open, so the wait is bounded.
            try:
                await asyncio.wait_for(asyncio.shield(readers), timeout=2.0)
            except asyncio.TimeoutError:
                readers.cancel()
        except asyncio.CancelledError:
            await self._kill_group(pgid, proc)
            readers.cancel()
            raise
        finally:
            if not readers.done():
                readers.cancel()
            try:
                await readers
            except (asyncio.CancelledError, Exception):
                pass
        code = proc.returncode
        return self._result(code if code is not None else -1, out, err, timed_out, start)

    async def _kill_group(self, pgid: int, proc: "asyncio.subprocess.Process") -> None:
        _killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + self.kill_grace
        while time.monotonic() < deadline and _group_alive(pgid):
            await asyncio.sleep(0.02)
        _killpg(pgid, signal.SIGKILL)
        try:
            await asyncio.wait_for(exited(proc), timeout=5.0)
        except asyncio.TimeoutError:  # pragma: no cover - the kernel did not reap it
            log.warning("process %s did not exit after SIGKILL", proc.pid)

    def _result(self, code: int, out: Any, err: Any, timed_out: bool, start: float) -> dict:
        def txt(x: Any) -> str:
            return x.text() if isinstance(x, _Capped) else str(x)
        stderr = txt(err)
        if timed_out:
            stderr += ("\n" if stderr and not stderr.endswith("\n") else "") + "[timed out; process group killed]"
        return {"exit_code": code, "stdout": txt(out), "stderr": stderr, "timed_out": timed_out,
                "duration": round(time.monotonic() - start, 4),
                "truncated": any(isinstance(x, _Capped) and x.truncated for x in (out, err)),
                "sandbox": self.mode}


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives
        return False


class Plugin(BasePlugin):
    name = "sandbox"
    provides = ("sandbox",)

    @dataclass
    class Config:
        mode: str = "none"                # "none" | "bwrap"
        allow_network: bool = False       # bwrap only
        allow_git_writes: bool = False
        max_output_bytes: int = 1_000_000
        default_timeout: float = 120.0
        kill_grace: float = 0.5
        kill_stragglers: bool = True
        env_keep: list = field(default_factory=list)         # extra inherited names (globs)
        env_passthrough: list = field(default_factory=list)  # names exempt from secret scrubbing

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = self.Config()
        elif isinstance(cfg, dict):
            cfg = self.Config(**cfg)
        self.service = SandboxService(
            mode=cfg.mode, allow_network=cfg.allow_network, allow_git_writes=cfg.allow_git_writes,
            max_output_bytes=cfg.max_output_bytes, default_timeout=cfg.default_timeout,
            kill_grace=cfg.kill_grace, kill_stragglers=cfg.kill_stragglers,
            env_keep=list(cfg.env_keep), env_passthrough=list(cfg.env_passthrough), ctx=self.ctx)
        self.ctx.provide("sandbox", self.service)
