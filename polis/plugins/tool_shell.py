"""Shell tools: ``bash`` for one-shot commands and ``bash_start`` /
``bash_output`` / ``bash_kill`` for background jobs.

Design
------
* **One seam, two runners.** A one-shot ``bash`` call goes through the
  ``sandbox`` service (``sandbox.run(cmd, cwd, timeout, env, shell=True)``)
  when one is loaded, so a stricter isolation plugin (containers, seccomp,
  remote executors) can be swapped in by configuration. Without a sandbox the
  plugin uses its own asyncio runner (``run_command``): the command runs in
  ``bash -c`` (``sh -c`` if bash is missing) in a **new process group**, with
  stdin closed, a **scrubbed environment** (``*_KEY``, ``*_TOKEN``,
  ``*SECRET*``, ``*PASSWORD*`` dropped) and **capped capture** (head and tail
  of each stream kept, the middle counted and dropped). On timeout, on
  cancellation (agent cancelled, pipeline timeout) and after the command
  exits, the whole process group is killed, so no grandchild outlives the
  call. Use ``bash_start`` for things that must keep running.
* **What the model sees** is ``exit code N`` and both streams, each cut to
  ``max_chars`` keeping head and tail (errors are usually at the end, the
  command echo at the start). ``ToolResult.data`` keeps the captured dict.
* **Confinement.** ``cwd`` is resolved against the workspace and checked with
  ``realpath`` (no ``..`` or symlink escape). A small regex denylist
  (``deny_patterns``) refuses obviously destructive commands with
  ``ToolDenied``. Neither is a security boundary; approvals (permission
  ``exec``) and the sandbox plugin are.
* **Background jobs** run in their own process group with stdout and stderr
  merged into a ring buffer addressed by absolute character offsets, so
  ``bash_output(job_id, since=next_since)`` returns only new output and says
  how much was dropped if the reader fell behind the ring. A job belongs to
  the agent that started it (and is visible to that agent's ancestors). Jobs
  are killed when their agent finishes (``agent/finish``, unless
  ``keep_jobs``) and always when the plugin is disposed.

Events: listens to ``agent/finish`` (serial); emits ``shell/job``
(``{"event": "started"|"exited"|"killed", "job_id", "owner", ...}``).
"""

from __future__ import annotations

import asyncio
import codecs
import fnmatch
import itertools
import os
import re
import shutil
import signal
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from polis.kernel import Plugin as _Plugin
from polis.kernel.services import Tool, ToolDenied, ToolInvocation
from polis.kernel.types import ToolResult
from polis.plugins._proc import exited

DEFAULT_DENY = [
    r"rm\s+-rf\s+/(\s|$)",
    r":\(\)\s*\{\s*:\|:&\s*\};:",
    r"mkfs",
    r"dd\s+if=.*of=/dev/",
]
DEFAULT_SCRUB = ["*_KEY", "*_TOKEN", "*SECRET*", "*PASSWORD*"]


# ---------------------------------------------------------------- helpers
def scrub_env(env: Optional[dict] = None, patterns: Iterable[str] = DEFAULT_SCRUB) -> dict:
    """Copy of ``env`` (default ``os.environ``) without credential-like names."""
    src = dict(os.environ if env is None else env)
    pats = [p.upper() for p in patterns]
    return {k: v for k, v in src.items()
            if not any(fnmatch.fnmatchcase(k.upper(), p) for p in pats)}


def truncate_middle(text: str, max_chars: int) -> tuple[str, bool]:
    """Keep the head and tail of ``text`` within ``max_chars``."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    head = max_chars // 2
    tail = max_chars - head
    dropped = len(text) - head - tail
    return (f"{text[:head]}\n... [{dropped} characters truncated] ...\n{text[len(text) - tail:]}", True)


def check_denied(command: str, patterns: Iterable[str]) -> None:
    for p in patterns:
        if re.search(p, command):
            raise ToolDenied(f"command matches denylist pattern {p!r}")


def resolve_cwd(workspace: str, cwd: Optional[str]) -> str:
    """Absolute, real directory for ``cwd`` inside ``workspace`` or ToolDenied."""
    root = os.path.realpath(workspace)
    target = os.path.realpath(os.path.join(root, os.path.expanduser(cwd or ".")))
    if target != root and not target.startswith(root.rstrip(os.sep) + os.sep):
        raise ToolDenied(f"cwd {cwd!r} is outside the workspace {root}")
    if not os.path.isdir(target):
        raise ToolDenied(f"cwd {cwd!r} is not a directory")
    return target


def _shell_argv(command: str) -> list[str]:
    sh = shutil.which("bash") or "/bin/sh"
    return [sh, "-c", command]


def _kill_group(pid: Optional[int], sig: int = signal.SIGKILL) -> None:
    if pid is None:
        return
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


class HeadTail:
    """Byte capture that keeps the first and last ``cap // 2`` bytes."""

    def __init__(self, cap: int):
        self.half = max(cap // 2, 1)
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    def add(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self.half - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        if chunk:
            self.tail += chunk
            if len(self.tail) > self.half:
                del self.tail[:len(self.tail) - self.half]

    def text(self) -> str:
        kept = len(self.head) + len(self.tail)
        if kept >= self.total:
            return (bytes(self.head) + bytes(self.tail)).decode("utf-8", "replace")
        return (bytes(self.head).decode("utf-8", "replace")
                + f"\n... [{self.total - kept} bytes not captured] ...\n"
                + bytes(self.tail).decode("utf-8", "replace"))


async def _pump(stream: Optional[asyncio.StreamReader], sink: HeadTail) -> None:
    if stream is None:
        return
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return
        sink.add(chunk)


async def run_command(command: str, cwd: str, timeout: float, env: Optional[dict] = None,
                      max_capture_bytes: int = 4_000_000, drain_timeout: float = 1.0,
                      kill_stragglers: bool = True) -> dict:
    """Run ``command`` in a new process group. Returns
    ``{exit_code, stdout, stderr, timed_out}``. The group is killed on
    timeout, on cancellation and (``kill_stragglers``) after the command."""
    proc = await asyncio.create_subprocess_exec(
        *_shell_argv(command), cwd=cwd, env=env, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
    out, err = HeadTail(max_capture_bytes), HeadTail(max_capture_bytes)
    readers = [asyncio.ensure_future(_pump(proc.stdout, out)),
               asyncio.ensure_future(_pump(proc.stderr, err))]
    timed_out = False
    try:
        try:
            await asyncio.wait_for(exited(proc), timeout)
        except asyncio.TimeoutError:
            timed_out = True
            _kill_group(proc.pid)
            await exited(proc)
        # grandchildren may still hold the pipes open; give them a moment
        _, pending = await asyncio.wait(readers, timeout=drain_timeout)
        if pending or kill_stragglers:
            _kill_group(proc.pid)
            if pending:
                await asyncio.wait(pending, timeout=1.0)
    finally:
        if proc.returncode is None or kill_stragglers or timed_out:
            _kill_group(proc.pid)
        for r in readers:
            if not r.done():
                r.cancel()
        if proc.returncode is None:
            try:
                await asyncio.shield(exited(proc))
            except BaseException:
                pass
    return {"exit_code": proc.returncode, "stdout": out.text(), "stderr": err.text(),
            "timed_out": timed_out}


# ---------------------------------------------------------------- jobs
class Ring:
    """Text ring buffer addressed by absolute character offsets."""

    def __init__(self, cap: int):
        self.cap = max(cap, 1)
        self.buf = ""
        self.start = 0  # absolute offset of buf[0]

    @property
    def end(self) -> int:
        return self.start + len(self.buf)

    def add(self, text: str) -> None:
        self.buf += text
        if len(self.buf) > self.cap:
            cut = len(self.buf) - self.cap
            self.buf = self.buf[cut:]
            self.start += cut

    def read(self, since: int) -> tuple[str, int, int]:
        """-> (text, next_since, dropped chars before the returned text)."""
        since = max(0, since)
        dropped = max(0, self.start - since)
        frm = max(since, self.start) - self.start
        return self.buf[frm:], self.end, dropped


@dataclass
class Job:
    id: str
    command: str
    cwd: str
    owner: Optional[str]
    owner_chain: list[str]
    proc: Any
    ring: Ring
    started: float = field(default_factory=time.time)
    exit_code: Optional[int] = None
    killed: bool = False
    finished: Optional[float] = None
    reader: Optional[asyncio.Task] = None
    waiter: Optional[asyncio.Task] = None

    @property
    def running(self) -> bool:
        return self.exit_code is None and self.proc.returncode is None

    def status(self) -> str:
        if self.running:
            return "running"
        code = self.exit_code if self.exit_code is not None else self.proc.returncode
        return f"killed (exit code {code})" if self.killed else f"exited with code {code}"


_job_ids = itertools.count(1)


def _agent_id(inv: Optional[ToolInvocation]) -> Optional[str]:
    a = getattr(inv, "agent", None)
    return getattr(a, "id", None) if a is not None else None


def _agent_chain(inv: Optional[ToolInvocation]) -> list[str]:
    chain, a, seen = [], getattr(inv, "agent", None), 0
    while a is not None and seen < 64:
        aid = getattr(a, "id", None)
        if aid:
            chain.append(aid)
        a, seen = getattr(a, "parent", None), seen + 1
    return chain


# ---------------------------------------------------------------- plugin
class Plugin(_Plugin):
    name = "tool_shell"
    requires = ("tools",)
    provides = ()

    @dataclass
    class Config:
        max_timeout: int = 600          # seconds, upper bound for bash(timeout=...)
        default_timeout: int = 120
        max_chars: int = 30000          # per stream, what the model sees
        max_capture_bytes: int = 4_000_000  # per stream, what is captured
        drain_timeout: float = 1.0      # wait for pipes after the command exits
        kill_stragglers: bool = True    # kill the group after a foreground command
        deny_patterns: list = field(default_factory=lambda: list(DEFAULT_DENY))
        scrub_patterns: list = field(default_factory=lambda: list(DEFAULT_SCRUB))
        extra_env: dict = field(default_factory=lambda: {"PAGER": "cat", "GIT_PAGER": "cat"})
        use_sandbox: bool = True        # route bash through ctx.get("sandbox") when present
        keep_jobs: bool = False         # keep an agent's jobs running after it finishes
        max_jobs: int = 16
        job_buffer_chars: int = 200_000
        kill_grace: float = 2.0         # SIGTERM -> SIGKILL delay for jobs

    def setup(self) -> None:
        cfg = self.config
        if cfg is None:
            cfg = self.Config()
        elif isinstance(cfg, dict):
            cfg = self.Config(**cfg)
        self.cfg: "Plugin.Config" = cfg
        self.jobs: dict[str, Job] = {}
        ctx = self.ctx
        ctx.effect(self.kill_all)  # registered first, so undone last
        ctx.on("agent/finish", self._on_agent_finish)
        tools = ctx.require("tools")
        for t in self._tools():
            ctx.effect(tools.register(t))

    # -- environment ---------------------------------------------------
    def workspace(self, inv: Optional[ToolInvocation]) -> str:
        ws = getattr(inv, "workspace", None)
        if not ws:
            ws = getattr(getattr(inv, "agent", None), "workspace", None)
        if not ws:
            ws = getattr(self.ctx.root(), "workspace", None)
        return ws or os.getcwd()

    def env(self) -> dict:
        env = scrub_env(None, self.cfg.scrub_patterns)
        for k, v in (self.cfg.extra_env or {}).items():
            env.setdefault(str(k), str(v))
        return env

    def _prepare(self, args: dict, inv: Optional[ToolInvocation]) -> tuple[str, str]:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        check_denied(command, self.cfg.deny_patterns)
        cwd = resolve_cwd(self.workspace(inv), args.get("cwd") or ".")
        return command, cwd

    # -- bash ----------------------------------------------------------
    async def bash(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        command, cwd = self._prepare(args, inv)
        try:
            timeout = int(args.get("timeout") or self.cfg.default_timeout)
        except (TypeError, ValueError):
            timeout = self.cfg.default_timeout
        timeout = max(1, min(timeout, self.cfg.max_timeout))
        env = self.env()
        sandbox = self.ctx.get("sandbox") if self.cfg.use_sandbox else None
        if sandbox is not None:
            raw = await sandbox.run(command, cwd, float(timeout), env=env, shell=True)
            raw = dict(raw or {})
        else:
            raw = await run_command(command, cwd, float(timeout), env, self.cfg.max_capture_bytes,
                                    self.cfg.drain_timeout, self.cfg.kill_stragglers)
        code = raw.get("exit_code")
        timed_out = bool(raw.get("timed_out"))
        out, t1 = truncate_middle(str(raw.get("stdout") or ""), self.cfg.max_chars)
        err, t2 = truncate_middle(str(raw.get("stderr") or ""), self.cfg.max_chars)
        head = f"exit code {code}"
        if timed_out:
            head += f" (timed out after {timeout}s; process group killed)"
        text = f"{head}\n--- stdout ---\n{out}\n--- stderr ---\n{err}"
        data = dict(raw, cwd=cwd, command=command)
        if args.get("description"):
            data["description"] = str(args["description"])
        meta = {"truncated": True} if (t1 or t2) else {}
        return ToolResult(text, is_error=timed_out or code != 0, data=data, meta=meta)

    # -- background jobs -------------------------------------------------
    async def bash_start(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        command, cwd = self._prepare(args, inv)
        live = sum(1 for j in self.jobs.values() if j.running)
        if live >= self.cfg.max_jobs:
            return ToolResult(f"too many running jobs ({live}); kill one with bash_kill first", is_error=True)
        proc = await asyncio.create_subprocess_exec(
            *_shell_argv(command), cwd=cwd, env=self.env(), stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        job = Job(f"job_{next(_job_ids)}", command, cwd, _agent_id(inv), _agent_chain(inv), proc,
                  Ring(self.cfg.job_buffer_chars))
        self.jobs[job.id] = job
        job.reader = self.ctx.task(self._read_job(job), name=f"tool_shell:{job.id}:read")
        job.waiter = self.ctx.task(self._wait_job(job), name=f"tool_shell:{job.id}:wait")
        self.ctx.emit("shell/job", {"event": "started", "job_id": job.id, "owner": job.owner,
                                    "command": command, "pid": proc.pid})
        return ToolResult(f"started {job.id} (pid {proc.pid}) in {cwd}; read output with "
                          f"bash_output(job_id={job.id!r}), stop it with bash_kill",
                          data={"job_id": job.id, "pid": proc.pid, "cwd": cwd})

    async def _read_job(self, job: Job) -> None:
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        stream = job.proc.stdout
        while stream is not None:
            chunk = await stream.read(65536)
            if not chunk:
                job.ring.add(dec.decode(b"", final=True))
                return
            job.ring.add(dec.decode(chunk))

    async def _wait_job(self, job: Job) -> None:
        code = await exited(job.proc)
        job.exit_code = code
        job.finished = time.time()
        if job.reader is not None and not job.reader.done():
            try:  # flush what the pipe still holds; grandchildren may keep it open
                await asyncio.wait_for(asyncio.shield(job.reader), self.cfg.drain_timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        self.ctx.emit("shell/job", {"event": "killed" if job.killed else "exited",
                                    "job_id": job.id, "owner": job.owner, "exit_code": code})

    def _job_for(self, args: dict, inv: Optional[ToolInvocation]) -> Job:
        jid = str(args.get("job_id") or "")
        job = self.jobs.get(jid)
        caller = _agent_id(inv)
        if job is None or (job.owner is not None and caller is not None and caller not in job.owner_chain):
            raise ValueError(f"no such job {jid!r}")
        return job

    async def bash_output(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        job = self._job_for(args, inv)
        try:
            since = int(args.get("since") or 0)
        except (TypeError, ValueError):
            since = 0
        if not job.running and job.reader is not None and not job.reader.done():
            await asyncio.wait([job.reader], timeout=0.2)
        text, nxt, dropped = job.ring.read(since)
        shown, truncated = truncate_middle(text, self.cfg.max_chars)
        status = job.status()
        lines = [f"{job.id}: {status}", f"--- output ({since}..{nxt}; next since={nxt}) ---"]
        if dropped:
            lines.append(f"[{dropped} earlier characters dropped from the buffer]")
        lines.append(shown)
        exit_code = None if job.running else (job.exit_code if job.exit_code is not None
                                               else job.proc.returncode)
        return ToolResult("\n".join(lines),
                          data={"job_id": job.id, "running": job.running, "exit_code": exit_code,
                                "killed": job.killed, "output": text, "next_since": nxt,
                                "dropped": dropped},
                          meta={"truncated": True} if truncated else {})

    async def bash_kill(self, args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
        job = self._job_for(args, inv)
        was_running = job.running
        await self.kill_job(job)
        msg = f"killed {job.id}" if was_running else f"{job.id} was not running ({job.status()})"
        return ToolResult(msg, data={"job_id": job.id, "exit_code": job.proc.returncode,
                                     "was_running": was_running})

    async def kill_job(self, job: Job, grace: Optional[float] = None) -> None:
        """SIGTERM the job's process group, SIGKILL it after ``grace``."""
        grace = self.cfg.kill_grace if grace is None else grace
        # sweep the group only while it may still exist (leader running or the
        # pipe still held open by a grandchild), to avoid hitting a reused pid
        sweep = job.running or (job.reader is not None and not job.reader.done())
        if job.running:
            job.killed = True
            _kill_group(job.proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(asyncio.shield(exited(job.proc)), grace)
            except asyncio.TimeoutError:
                pass
        if sweep:  # grandchildren may survive the leader
            _kill_group(job.proc.pid, signal.SIGKILL)
        if job.proc.returncode is None:
            try:
                await asyncio.wait_for(exited(job.proc), 5.0)
            except asyncio.TimeoutError:  # pragma: no cover
                pass
        if job.exit_code is None:
            job.exit_code = job.proc.returncode

    async def kill_all(self, owner: Optional[str] = None) -> int:
        targets = [j for j in self.jobs.values() if owner is None or j.owner == owner]
        await asyncio.gather(*(self.kill_job(j) for j in targets), return_exceptions=True)
        for j in targets:
            for t in (j.reader, j.waiter):
                if t is not None and not t.done():
                    t.cancel()
        return len(targets)

    async def _on_agent_finish(self, agent: Any, result: Any = None) -> None:
        if self.cfg.keep_jobs:
            return
        aid = getattr(agent, "id", None)
        if aid is not None and any(j.owner == aid and j.running for j in self.jobs.values()):
            await self.kill_all(owner=aid)

    # -- tool specs ------------------------------------------------------
    def _tools(self) -> list[Tool]:
        mt = self.cfg.max_timeout
        cwd_prop = {"type": "string", "default": ".",
                    "description": "Working directory relative to the workspace (must stay inside it)."}
        job_prop = {"type": "string", "description": "Job id returned by bash_start."}
        return [
            Tool("bash",
                 "Run a shell command (bash -c) in the workspace and return its exit code, stdout and "
                 f"stderr (each cut to {self.cfg.max_chars} characters, head and tail kept). The whole "
                 "process group is killed when the command ends or times out, so use bash_start for "
                 "servers and other long-running processes. Non-interactive: stdin is closed.",
                 {"type": "object", "properties": {
                     "command": {"type": "string", "description": "The command to run."},
                     "timeout": {"type": "integer", "default": self.cfg.default_timeout, "minimum": 1,
                                 "maximum": mt, "description": f"Seconds before the command is killed (max {mt})."},
                     "cwd": cwd_prop,
                     "description": {"type": "string",
                                     "description": "Five to ten words on what this command does."}},
                  "required": ["command"], "additionalProperties": False},
                 self.bash, permission="exec", timeout=mt + 30),
            Tool("bash_start",
                 "Start a shell command in the background (dev servers, watchers, long builds). Returns a "
                 "job id; read its combined output with bash_output and stop it with bash_kill. Jobs "
                 "are stopped when the agent that started them finishes.",
                 {"type": "object", "properties": {
                     "command": {"type": "string", "description": "The command to run."},
                     "cwd": cwd_prop},
                  "required": ["command"], "additionalProperties": False},
                 self.bash_start, permission="exec", timeout=30),
            Tool("bash_output",
                 "Read new output of a background job and whether it is still running. Pass "
                 "since=<next since from the previous call> to get only output you have not seen.",
                 {"type": "object", "properties": {
                     "job_id": job_prop,
                     "since": {"type": "integer", "default": 0, "minimum": 0,
                               "description": "Character offset to read from."}},
                  "required": ["job_id"], "additionalProperties": False},
                 self.bash_output, permission="exec", timeout=30),
            Tool("bash_kill",
                 "Stop a background job (SIGTERM, then SIGKILL) together with its child processes.",
                 {"type": "object", "properties": {"job_id": job_prop},
                  "required": ["job_id"], "additionalProperties": False},
                 self.bash_kill, permission="exec", timeout=30),
        ]
