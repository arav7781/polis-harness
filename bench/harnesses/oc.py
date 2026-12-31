"""Start and talk to an OpenCode server through the official SDK, offline.

Used by ``bench/harnesses/fw_opencode.py`` and ``bench/goal/fw_opencode.py``.

* ``opencode serve`` (npm ``opencode-ai``) is started by ``createOpencodeServer``
  of ``@opencode-ai/sdk`` inside ``bench/harnesses/opencode/driver.mjs`` (Node);
  this module talks to the driver over its stdin/stdout, one JSON line per
  request, many requests in flight.
* The model is a custom provider in OpenCode's config (``@ai-sdk/openai-compatible``,
  bundled in the opencode binary) whose ``baseURL`` is our scripted OpenAI-compatible
  stub on 127.0.0.1 (``http_stub.py``); the benchmark tools are an MCP server
  (``type: remote``) on the same stub. Agents are defined in the config with only
  the benchmark's tools enabled.
* Offline: every OpenCode directory (config, data, cache, state, HOME) is a fresh
  temporary directory, so no user config, credentials or earlier sessions are read;
  the documented switches for autoupdate, sharing, the models.dev fetch, LSP
  downloads, default plugins and Claude Code imports are set; and HTTP(S)_PROXY
  points at a refusing, logging proxy (``netproxy.py``) while a sampler lists any
  non-loopback socket of the server's process tree. Both are reported.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Optional

import psutil

from .netproxy import RefusingProxy, connections_of

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "opencode" / "driver.mjs"
OPENCODE_ENV = Path(os.environ.get("OPENCODE_ENV", "/home/claude/opencodeenv"))
NODE = shutil.which("node") or "/opt/node22/bin/node"

#: documented OpenCode switches (environment variables), all set to true
OFFLINE_FLAGS = ("OPENCODE_DISABLE_AUTOUPDATE", "OPENCODE_DISABLE_MODELS_FETCH", "OPENCODE_DISABLE_LSP_DOWNLOAD",
                 "OPENCODE_DISABLE_DEFAULT_PLUGINS", "OPENCODE_DISABLE_CLAUDE_CODE",
                 "OPENCODE_DISABLE_EXTERNAL_SKILLS")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def versions() -> dict:
    out = {}
    for name in ("@opencode-ai/sdk", "opencode-ai"):
        try:
            with open(OPENCODE_ENV / "node_modules" / name / "package.json") as f:
                out[name] = json.load(f)["version"]
        except (OSError, ValueError, KeyError):
            out[name] = None
    out["node"] = os.popen(f"{NODE} --version").read().strip() or None
    return out


def config(stub_port: int, agents: dict, extra: Optional[dict] = None) -> dict:
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "share": "disabled",
        "provider": {"bench": {"npm": "@ai-sdk/openai-compatible", "name": "Scripted benchmark model",
                               "options": {"baseURL": f"http://127.0.0.1:{stub_port}/v1", "apiKey": "none"},
                               "models": {"scripted": {"name": "scripted", "tool_call": True}}}},
        "model": "bench/scripted",
        "small_model": "bench/scripted",
        "mcp": {"bench": {"type": "remote", "url": f"http://127.0.0.1:{stub_port}/mcp", "enabled": True}},
        "agent": agents,
    }
    if extra:
        cfg.update(extra)
    return cfg


class OpenCode:
    """One OpenCode server (one process) plus the SDK driver."""

    def __init__(self):
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.pending: dict = {}
        self.next_id = 0
        self.proxy = RefusingProxy()
        self.root = None
        self.peak_rss_mb = 0.0
        self.rss_now_mb = 0.0
        self.foreign: list = []
        self.server_pid = None
        self.ready = {}

    async def start(self, cfg: dict, project: Optional[str] = None, extra_env: Optional[dict] = None,
                    root: Optional[str] = None) -> dict:
        """``root``: keep OpenCode's directories (its session storage) there and do not
        delete them on stop (the crash benchmark restarts on the same storage)."""
        await self.proxy.start()
        self.keep_root = root is not None
        self.root = root or tempfile.mkdtemp(prefix="opencode-bench-")
        os.makedirs(self.root, exist_ok=True)
        self.project = project or os.path.join(self.root, "project")
        os.makedirs(self.project, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and "proxy" not in k.lower()}
        env.update(self.proxy.env())
        for x in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "HOME"):
            d = os.path.join(self.root, x.lower())
            os.makedirs(d, exist_ok=True)
            env[x] = d
        env.update({f: "true" for f in OFFLINE_FLAGS})
        env["OPENCODE_ENV"] = str(OPENCODE_ENV)
        env["PATH"] = f"{OPENCODE_ENV / 'node_modules' / '.bin'}:{os.path.dirname(NODE)}:{env.get('PATH', '')}"
        env.update(extra_env or {})
        self.env = env
        opts = {"port": free_port(), "config": cfg, "cwd": self.project}
        return await self._spawn([NODE, str(DRIVER), json.dumps(opts)], env, "opencode")

    async def _spawn(self, cmd: list, env: dict, server_name: str) -> dict:
        """Start the SDK driver, wait for its ready line, and start the reader and samplers."""
        self.server_name = server_name
        self.proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=self.project, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=64 * 1024 * 1024)
        line = await asyncio.wait_for(self.proc.stdout.readline(), 180)
        if not line:
            err = (await self.proc.stderr.read()).decode()[-2000:]
            raise RuntimeError(f"{server_name} driver did not start: {err}")
        self.ready = json.loads(line)
        for c in psutil.Process(self.proc.pid).children(recursive=True):
            try:
                if server_name in " ".join(c.cmdline()):
                    self.server_pid = c.pid
            except psutil.Error:
                pass
        self._reader = asyncio.create_task(self._read())
        self._errtask = asyncio.create_task(self._drain_err())
        self._sampler = asyncio.create_task(self._sample())
        return self.ready

    async def _drain_err(self):
        self.stderr_tail = b""
        while True:
            chunk = await self.proc.stderr.read(65536)
            if not chunk:
                return
            self.stderr_tail = (self.stderr_tail + chunk)[-8000:]

    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                for fut in self.pending.values():
                    if not fut.done():
                        fut.set_exception(RuntimeError(f"{self.server_name} driver exited"))
                return
            try:
                m = json.loads(line)
            except ValueError:
                continue
            fut = self.pending.pop(m.get("id"), None)
            if fut is None or fut.done():
                continue
            if m.get("ok"):
                fut.set_result(m.get("result"))
            else:
                fut.set_exception(RuntimeError(m.get("error")))

    def tree_rss_mb(self) -> float:
        """RSS of the harness side: the SDK driver (Node) and the OpenCode server."""
        total = 0.0
        try:
            procs = [psutil.Process(self.proc.pid)] + psutil.Process(self.proc.pid).children(recursive=True)
        except psutil.Error:
            return self.rss_now_mb
        for p in procs:
            try:
                total += p.memory_info().rss / (1024 * 1024)
            except psutil.Error:
                pass
        return total

    async def _sample(self):
        i = 0
        while True:
            self.rss_now_mb = self.tree_rss_mb()
            self.peak_rss_mb = max(self.peak_rss_mb, self.rss_now_mb)
            if i % 10 == 0:
                for c in connections_of(self.proc.pid):
                    if c not in self.foreign:
                        self.foreign.append(c)
            i += 1
            await asyncio.sleep(0.1)

    async def request(self, op: str, **kw):
        self.next_id += 1
        rid = self.next_id
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        self.proc.stdin.write((json.dumps({"id": rid, "op": op, **kw}) + "\n").encode())
        await self.proc.stdin.drain()
        return await fut

    def network_report(self) -> dict:
        return {"proxy_attempts": [f"{a['method']} {a['target']}" for a in self.proxy.attempts],
                "foreign_sockets": list(self.foreign)}

    async def stop(self) -> None:
        for t in (getattr(self, "_sampler", None),):
            if t:
                t.cancel()
        if self.proc and self.proc.returncode is None:
            try:
                await asyncio.wait_for(self.request("stop"), 10)
            except Exception:  # noqa: BLE001
                pass
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.proc.kill()
        # the server is the driver's child: make sure it is gone (by pid)
        if self.server_pid:
            try:
                p = psutil.Process(self.server_pid)
                p.terminate()
                p.wait(5)
            except psutil.NoSuchProcess:
                pass
            except psutil.TimeoutExpired:
                p.kill()
        await self.proxy.stop()
        if self.root and not self.keep_root:
            shutil.rmtree(self.root, ignore_errors=True)


async def start_stub_process(latency: float) -> tuple[asyncio.subprocess.Process, int]:
    """The scripted model + tools server (http_stub.py) in its own process."""
    import sys

    from .common import offline_env
    repo = HERE.parents[1]
    p = await asyncio.create_subprocess_exec(sys.executable, "-m", "bench.harnesses.http_stub", "--latency",
                                             str(latency), cwd=str(repo), env=offline_env(),
                                             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    line = (await asyncio.wait_for(p.stdout.readline(), 60)).decode()
    if not line.startswith("LISTENING"):
        raise RuntimeError(f"stub did not start: {line} {(await p.stderr.read()).decode()[-1500:]}")
    return p, int(line.split()[1])


async def stop_process(p) -> None:
    if p and p.returncode is None:
        p.terminate()
        try:
            await asyncio.wait_for(p.wait(), 10)
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()


async def http_json(port: int, method: str, path: str, body=None):
    """A tiny loopback HTTP client for the stub's /stats and /policy."""
    import httpx
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as c:
        r = await c.request(method, path, json=body)
        return r.json()
