"""Start and talk to a DeepSeek Harness runtime through its official SDK, offline.

Used by ``bench/harnesses/fw_dsh.py`` and ``bench/goal/fw_dsh.py``.

* The runtime is ``dsh --profile sdk-minimal`` (npm ``@deepseek-ai/dsh``), the profile the
  project's own ``BENCHMARK.md`` names for benchmark runs, started and driven by
  ``@deepseek-ai/dsh-sdk-client`` inside ``bench/harnesses/dsh/driver.mjs``. It needs
  Node 24.22.3 or newer (``DSH_NODE``). One runtime process serves every session.
* The model is a hand-declared OpenAI-compatible route of its ``dsh-llm-pi-ai`` plugin
  whose ``baseURL`` is a server on 127.0.0.1 (the scripted stub or a local model). The
  benchmark's tools are an MCP server (``dsh-mcp-client``, streamable HTTP) on the same
  stub. :func:`patch` turns the profile's own model-facing tools (the persistent shell and
  image reading) off, so an agent has the benchmark's tools only, as in every other row.
* Offline: a fresh ``DSH_HOME``, HOME and workspace per process; the session-log upload and
  plugin inventory that the official DeepSeek adapter adds are off (no DeepSeek route is
  used); HTTP(S)_PROXY points at a refusing, logging proxy and non-loopback sockets of the
  process tree are sampled, as for OpenCode. Both are reported.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from .oc import OpenCode

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "dsh" / "driver.mjs"
DSH_ENV = Path(os.environ.get("DSH_ENV", "/home/claude/dshenv"))
NODE = os.environ.get("DSH_NODE") or "/home/claude/node24/bin/node"
PROVIDER, MODEL = "bench", "scripted"

#: rows of the sdk-minimal profile the benchmarks turn off: its model-facing tools, and what the
#: official DeepSeek route would send home
OFF = ("persistent-bash", "terminal-bash", "tool-fs", "session-log-deepseek", "plugin-package-inventory-deepseek",
       "deepseek-llm-api-extensions", "llm-deepseek")


def versions() -> dict:
    out = {}
    for name in ("@deepseek-ai/dsh", "@deepseek-ai/dsh-sdk-client"):
        try:
            with open(DSH_ENV / "node_modules" / name / "package.json") as f:
                out[name] = json.load(f)["version"]
        except (OSError, ValueError, KeyError):
            out[name] = None
    out["node (dsh)"] = os.popen(f"{NODE} --version 2>/dev/null").read().strip() or None
    return out


def patch(port: int, persona: str, insert: Optional[list] = None, model: str = MODEL, mcp: bool = True,
          max_tokens: int = 4096) -> list:
    """The profile patch (the list ``dsh --patch`` takes; JSON is YAML)."""
    rows = [{"id": "llm-pi-ai", "name": "@deepseek-ai/dsh-llm-pi-ai", "config": {"providers": {PROVIDER: {
        "displayName": "Benchmark model", "api": "openai-completions", "baseURL": f"http://127.0.0.1:{port}/v1",
        "apiKeyEnv": "BENCH_KEY", "streamIdleTimeoutMs": 3_600_000, "timeoutMs": 3_600_000,
        "models": [{"id": model, "contextWindow": 32768, "maxTokens": max_tokens, "reasoningEfforts": False}]}}}}]
    if mcp:
        rows.append({"id": "mcp-bench", "name": "@deepseek-ai/dsh-mcp-client",
                     "config": {"serverName": "bench", "transport": "streamable-http",
                                "url": f"http://127.0.0.1:{port}/mcp", "toolCallTimeoutMs": 3_600_000,
                                "failOnStartupError": True}})
    return ([{"id": i, "disabled": True} for i in OFF]
            + [{"id": "system-prompt", "config": {"includeHarnessIdentity": False, "includeRuntimeContext": False,
                                                  "personaPrefix": persona}},
               {"insert": rows + (insert or [])}])


class DSH(OpenCode):
    """One DeepSeek Harness runtime (one process) plus the SDK driver."""

    async def start(self, rows: list, project: Optional[str] = None, extra_env: Optional[dict] = None,
                    root: Optional[str] = None, model: str = MODEL, max_tokens: int = 4096) -> dict:
        await self.proxy.start()
        self.keep_root = root is not None
        self.root = root or tempfile.mkdtemp(prefix="dsh-bench-")
        self.project = project or os.path.join(self.root, "project")
        home = os.path.join(self.root, "home")
        for d in (self.project, home, os.path.join(self.root, "dsh")):
            os.makedirs(d, exist_ok=True)
        path = os.path.join(self.root, "bench.patch.yml")
        with open(path, "w") as f:
            json.dump(rows, f, indent=1)
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and "proxy" not in k.lower()}
        env.update(self.proxy.env())
        env.update({"HOME": home, "BENCH_KEY": "none", "DSH_ENV": str(DSH_ENV), "TZ": "UTC",
                    "PATH": f"{os.path.dirname(NODE)}:{env.get('PATH', '')}"})
        env.update(extra_env or {})
        opts = {"dshHome": os.path.join(self.root, "dsh"), "cwd": self.project, "patches": [path],
                "provider": PROVIDER, "model": model, "maxTokens": max_tokens}
        return await self._spawn([NODE, str(DRIVER), json.dumps(opts)], env, "sdk-minimal")


def available() -> bool:
    return shutil.which(NODE) is not None and (DSH_ENV / "node_modules" / "@deepseek-ai" / "dsh").is_dir()
