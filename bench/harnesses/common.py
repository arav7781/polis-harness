"""Shared pieces for the harness comparison: the one scripted model behaviour
every framework gets, the tool, a network guard, timers and memory readings.

Every framework under test is driven by the SAME deterministic behaviour:

* the user message names a task, ``task <id>`` (plus ``tools=<k>`` when an
  agent should make k tool calls; default 1);
* while fewer than k tool results are in the conversation, the model answers
  with one tool call ``work(task=<id>, i=<n>)``;
* then it answers with the final text ``done <id>: <last tool result>``.

The tool ``work`` returns ``<id>:<i>:ok``. Each framework adapter translates
this behaviour into its own model-client interface (a LangChain chat model,
an AutoGen ChatCompletionClient, a CrewAI BaseLLM, an Agents SDK Model, a
Polis scripted-LLM policy). Model latency is ``await asyncio.sleep(latency)``
inside every model call, so concurrent agents overlap the way they would
against a real provider. No model API is ever called.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import resource
import socket
import statistics
import sys
import time
from typing import Any, Optional

TASK_RE = re.compile(r"task (\S+) tools=\d+")
TOOLS_RE = re.compile(r"task \S+ tools=(\d+)")


def prompt_for(task: str, n_tools: int = 1) -> str:
    """The user message every framework's agent receives."""
    return f"Please handle task {task} tools={n_tools}. Call the work tool, then answer."


def parse_prompt(text: str) -> tuple[str, int]:
    m = TASK_RE.search(text or "")
    k = TOOLS_RE.search(text or "")
    return (m.group(1) if m else "?"), (int(k.group(1)) if k else 1)


def decide(user_text: str, tool_results: list[str]) -> tuple[str, Any]:
    """The scripted model. Returns ("tool", (name, args)) or ("final", text)."""
    task, k = parse_prompt(user_text)
    if len(tool_results) < k:
        return "tool", ("work", {"task": task, "i": len(tool_results)})
    return "final", f"done {task}: {tool_results[-1] if tool_results else ''}"


def work(task: str, i: int) -> str:
    """The tool every framework registers.

    In the crash and zombie benchmarks (only there) the environment turns on
    two extras: ``BENCH_EFFECTS`` names a file to which every call appends
    one line, fsynced, so tasks done twice can be counted (an external side
    effect, like sending an e-mail); ``BENCH_MARK`` names a file written
    when a call starts (with the pid) and ``BENCH_TOOL_SLEEP`` holds the tool
    that long, so a test can freeze the process mid-task."""
    eff = os.environ.get("BENCH_EFFECTS")
    if eff:
        mark = os.environ.get("BENCH_MARK")
        if mark:
            with open(mark, "a") as f:
                f.write(f"{os.getpid()} {task}\n")
        nap = float(os.environ.get("BENCH_TOOL_SLEEP") or 0)
        if nap:
            time.sleep(nap)
        fd = os.open(eff, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, f"{task} {os.getpid()}\n".encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.environ.get("BENCH_TAG_PID"):
            return f"{task}:{int(i)}:ok:pid{os.getpid()}"
    return f"{task}:{int(i)}:ok"


def expected_output(task: str, n_tools: int = 1) -> str:
    """The right final answer (computed directly, never through ``work``,
    so checking an answer is not counted as a side effect)."""
    return f"done {task}: {task}:{n_tools - 1}:ok"


# -- network guard -------------------------------------------------------------
#
# An audit hook that refuses every outbound connection to a non-loopback
# address and records it. Installed in every benchmark process, so a
# framework that tries to phone home (telemetry, a model API) fails loudly
# instead of silently making a call, and the attempt shows in the results.

NET_ATTEMPTS: list[str] = []
_ALLOWED_PREFIXES = ("127.", "::1", "localhost", "/")   # loopback and unix sockets


def _net_hook(event: str, args: tuple) -> None:
    if event == "socket.connect":
        addr = args[1]
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if not str(host).startswith(_ALLOWED_PREFIXES):
            NET_ATTEMPTS.append(f"connect {host}")
            raise ConnectionRefusedError(f"benchmark network guard: outbound connection to {host} refused")
    elif event == "socket.getaddrinfo":
        host = args[0]
        if host is not None and not str(host).startswith(_ALLOWED_PREFIXES) and host not in ("", b""):
            NET_ATTEMPTS.append(f"dns {host!r}")


def install_net_guard() -> None:
    sys.addaudithook(_net_hook)


def offline_env() -> dict:
    """Environment variables set for every benchmark subprocess: each
    framework's documented telemetry/tracing opt-outs, and no API keys."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update({
        "CREWAI_DISABLE_TELEMETRY": "true",
        "CREWAI_DISABLE_TRACKING": "true",
        "CREWAI_TRACING_ENABLED": "false",
        "OTEL_SDK_DISABLED": "true",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGSMITH_TRACING": "false",
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "AUTOGEN_DISABLE_TELEMETRY": "1",
        "ANONYMIZED_TELEMETRY": "False",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONHASHSEED": "0",
    })
    return env


# -- measurement helpers ------------------------------------------------------

def peak_rss_mb() -> float:
    """Peak resident set size of this process so far, in MiB (Linux: KiB units)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def current_rss_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except OSError:
        return float("nan")


def pct(values: list[float], q: float) -> float:
    """q-th percentile (0-100) with linear interpolation."""
    if not values:
        return float("nan")
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summary(values: list[float]) -> dict:
    return {"n": len(values), "median": statistics.median(values) if values else float("nan"),
            "p95": pct(values, 95), "mean": statistics.fmean(values) if values else float("nan"),
            "min": min(values) if values else float("nan"), "max": max(values) if values else float("nan")}


def machine_info() -> dict:
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_gb = None
    try:
        with open("/proc/meminfo") as f:
            mem_gb = round(int(f.readline().split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return {"cpu": cpu, "cpus": os.cpu_count(), "ram_gb": mem_gb, "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}", "hostname_hash": hash(socket.gethostname()) % 10000}


def package_versions() -> dict:
    from importlib import metadata
    out = {}
    for name in ("polis-harness", "langgraph", "langgraph-checkpoint", "langgraph-prebuilt", "langchain-core",
                 "autogen-agentchat", "autogen-core", "autogen-ext", "crewai", "openai-agents", "openai",
                 "pydantic", "matplotlib", "psutil", "starlette", "uvicorn", "httpx"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    # OpenCode (npm, in /home/claude/opencodeenv) and the Node that runs its SDK
    try:
        from .oc import versions
        out.update(versions())
    except Exception:  # noqa: BLE001
        pass
    # DeepSeek Harness (npm, in /home/claude/dshenv) and its own Node 24
    try:
        from .ds import versions as dsh_versions
        out.update(dsh_versions())
    except Exception:  # noqa: BLE001
        pass
    return out


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


def dump(obj: Any) -> str:
    return json.dumps(obj, default=str)


async def sleep_latency(latency: float) -> None:
    """The simulated model time. 0 still yields to the event loop once, the
    same in every framework."""
    await asyncio.sleep(latency)
