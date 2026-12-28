"""Tests for polis.plugins.tool_shell (no network, no model).

Denylist tests never let a dangerous string reach a real shell: they go
through ``check_denied`` directly or through a recording fake sandbox that
executes nothing, so a broken denylist fails the test instead of running.
"""

from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from polis.kernel.services import ToolDenied, ToolInvocation
from polis.kernel.types import AgentResult, ToolCall, ToolResult
from polis.plugins import tool_shell
from polis.testing import SimpleTools, make_ctx


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover
        return True
    try:  # a zombie waiting to be reaped counts as gone
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _wait_gone(pid: int, timeout: float = 3.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


class RecordingSandbox:
    """Executes nothing; records what it was asked to run."""

    def __init__(self, result: Optional[dict] = None):
        self.calls: list[dict] = []
        self.result = result or {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

    async def run(self, argv, cwd, timeout, env=None, shell=False):
        self.calls.append({"argv": argv, "cwd": cwd, "timeout": timeout, "env": env, "shell": shell})
        return dict(self.result)

    def resolve(self, workspace, path, write=False):  # pragma: no cover
        return os.path.join(workspace, path)


async def _setup(tmp_path, sandbox: Any = None, **cfg: Any):
    services: dict = {"tools": SimpleTools()}
    if sandbox is not None:
        services["sandbox"] = sandbox
    root = await make_ctx(**services)
    root.workspace = str(tmp_path)
    child = await root.plugin(tool_shell.Plugin, tool_shell.Plugin.Config(**cfg))
    return root, child.instance


async def _call(root, name: str, agent: Any = None, ws: Optional[str] = None, **args: Any) -> ToolResult:
    tools = root.tools
    inv = ToolInvocation(ToolCall("c1", name, args), tools.get(name), agent=agent,
                         workspace=ws or root.workspace)
    return await tools.execute(inv)


def test_echo_and_tools_registered(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path)
        assert {"bash", "bash_start", "bash_output", "bash_kill"} <= set(root.tools.tools)
        assert all(root.tools.get(n).permission == "exec"
                   for n in ("bash", "bash_start", "bash_output", "bash_kill"))
        r = await _call(root, "bash", command="echo hello; echo oops >&2", description="say hi")
        assert not r.is_error
        assert r.content.startswith("exit code 0\n--- stdout ---\nhello\n")
        assert "--- stderr ---\noops" in r.content
        assert r.data["exit_code"] == 0 and r.data["timed_out"] is False
        r = await _call(root, "bash", command="pwd")
        assert r.data["stdout"].strip() == os.path.realpath(tmp_path)
        tools = root.tools
        await root._plugins["tool_shell"].dispose()  # unloading the plugin unregisters its tools
        assert not ({"bash", "bash_start", "bash_output", "bash_kill"} & set(tools.tools))
        await root.dispose()
    asyncio.run(main())


def test_nonzero_exit_is_error(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path)
        r = await _call(root, "bash", command="echo bad >&2; exit 3")
        assert r.is_error and r.content.startswith("exit code 3")
        assert r.data["exit_code"] == 3
        await root.dispose()
    asyncio.run(main())


def test_timeout_kills_grandchildren(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path)
        pidfile = tmp_path / "gc.pid"
        t0 = time.time()
        r = await _call(root, "bash", timeout=1, command=f"sleep 60 & echo $! > {pidfile}; sleep 60")
        assert time.time() - t0 < 5
        assert r.is_error and r.data["timed_out"] is True
        assert "timed out after 1s" in r.content
        assert _wait_gone(int(pidfile.read_text().strip())), "grandchild survived the timeout"
        await root.dispose()
    asyncio.run(main())


def test_lingering_background_child_does_not_hang(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path, drain_timeout=0.2)
        pidfile = tmp_path / "bg.pid"
        t0 = time.time()
        r = await _call(root, "bash", timeout=30, command=f"sleep 60 & echo $! > {pidfile}; echo done")
        assert time.time() - t0 < 5
        assert not r.is_error and "done" in r.data["stdout"]
        assert _wait_gone(int(pidfile.read_text().strip()))
        await root.dispose()
    asyncio.run(main())


def test_timeout_is_capped(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path, max_timeout=1)
        r = await _call(root, "bash", timeout=9999, command="sleep 10")
        assert r.data["timed_out"] and "timed out after 1s" in r.content
        await root.dispose()
    asyncio.run(main())


def test_truncation_keeps_head_and_tail(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path, max_chars=200)
        r = await _call(root, "bash",
                        command="echo START; for i in $(seq 1 2000); do echo line$i; done; echo END")
        assert r.meta.get("truncated") is True
        assert "START" in r.content and "END" in r.content
        assert "characters truncated" in r.content and len(r.content) < 600
        assert "line1000" in r.data["stdout"]  # raw capture keeps everything under the cap
        await root.dispose()
    asyncio.run(main())

    text, cut = tool_shell.truncate_middle("a" * 50 + "b" * 50, 20)
    assert cut and text.startswith("a" * 10) and text.endswith("b" * 10)
    ht = tool_shell.HeadTail(10)
    ht.add(b"0123456789abcdefghij")
    assert ht.text().startswith("01234") and ht.text().endswith("fghij") and "10 bytes" in ht.text()


def test_cwd_escape_denied(tmp_path):
    async def main():
        ws = tmp_path / "ws"
        (ws / "sub").mkdir(parents=True)
        (tmp_path / "outside").mkdir()
        os.symlink(tmp_path / "outside", ws / "link")
        root, _ = await _setup(ws)
        r = await _call(root, "bash", command="pwd", cwd="sub")
        assert not r.is_error and r.data["stdout"].strip().endswith("/ws/sub")
        for bad in ("..", "../outside", "link", "/", "sub/../../outside"):
            r = await _call(root, "bash", command="pwd", cwd=bad)
            assert r.is_error and "outside the workspace" in r.content, bad
        r = await _call(root, "bash_start", command="pwd", cwd="..")
        assert r.is_error and "outside the workspace" in r.content
        await root.dispose()
    asyncio.run(main())


def test_env_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("FOO_TOKEN", "t0ken")
    monkeypatch.setenv("BAR_API_KEY", "k3y")
    monkeypatch.setenv("MY_SECRET_THING", "s3cret")
    monkeypatch.setenv("POLIS_HARMLESS", "visible")

    async def main():
        root, _ = await _setup(tmp_path)
        r = await _call(root, "bash", command="env")
        out = r.data["stdout"]
        assert "FOO_TOKEN" not in out and "t0ken" not in out
        assert "BAR_API_KEY" not in out and "MY_SECRET_THING" not in out
        assert "POLIS_HARMLESS=visible" in out and "PAGER=cat" in out
        await root.dispose()
    asyncio.run(main())
    assert tool_shell.scrub_env({"FOO_TOKEN": "x", "foo_key": "y", "A": "1"}) == {"A": "1"}


DANGEROUS = ["rm -rf /", "sudo rm -rf / ", ":(){ :|:& };:", "mkfs.ext4 /dev/sdz9",
             "dd if=/dev/zero of=/dev/sdz9"]


def test_denylist_helper():
    for cmd in DANGEROUS:
        with pytest.raises(ToolDenied):
            tool_shell.check_denied(cmd, tool_shell.DEFAULT_DENY)
    tool_shell.check_denied("rm -rf ./build", tool_shell.DEFAULT_DENY)
    tool_shell.check_denied("ls /", tool_shell.DEFAULT_DENY)


def test_denylist_blocks_before_running(tmp_path):
    async def main():
        sb = RecordingSandbox()
        root, _ = await _setup(tmp_path, sandbox=sb)
        for cmd in DANGEROUS:
            r = await _call(root, "bash", command=cmd)
            assert r.is_error and "denylist" in r.content, cmd
        assert sb.calls == []  # nothing reached the runner
        r = await _call(root, "bash", command="rm -rf ./build")
        assert not r.is_error and len(sb.calls) == 1
        r = await _call(root, "bash_start", command="mkfs /dev/sdz9")
        assert r.is_error and "denylist" in r.content
        await root.dispose()
    asyncio.run(main())


def test_uses_sandbox_when_present(tmp_path, monkeypatch):
    monkeypatch.setenv("FOO_TOKEN", "t0ken")

    async def main():
        sb = RecordingSandbox({"exit_code": 7, "stdout": "x" * 500, "stderr": "from sandbox",
                               "timed_out": False})
        root, _ = await _setup(tmp_path, sandbox=sb, max_chars=100)
        r = await _call(root, "bash", command="make test", timeout=5)
        call = sb.calls[0]
        assert call["argv"] == "make test" and call["shell"] is True
        assert call["timeout"] == 5.0 and call["cwd"] == os.path.realpath(tmp_path)
        assert "FOO_TOKEN" not in call["env"]
        assert r.is_error and r.content.startswith("exit code 7")
        assert "from sandbox" in r.content and r.meta.get("truncated")
        assert r.data["stdout"] == "x" * 500
        sb.result = {"exit_code": -9, "stdout": "", "stderr": "", "timed_out": True}
        r = await _call(root, "bash", command="sleep 5", timeout=1)
        assert r.is_error and "timed out" in r.content
        await root.dispose()
    asyncio.run(main())


def test_background_job_lifecycle(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path, kill_grace=0.5)
        agent = SimpleNamespace(id="agent_a", parent=None, workspace=str(tmp_path))
        r = await _call(root, "bash_start", agent=agent,
                        command="echo first; sleep 0.3; echo second; sleep 60")
        assert not r.is_error
        jid, pid = r.data["job_id"], r.data["pid"]
        await asyncio.sleep(0.6)
        r = await _call(root, "bash_output", agent=agent, job_id=jid)
        assert r.data["running"] is True and r.data["exit_code"] is None
        assert "first" in r.data["output"] and "second" in r.data["output"]
        r = await _call(root, "bash_output", agent=agent, job_id=jid, since=r.data["next_since"])
        assert r.data["output"] == ""
        other = SimpleNamespace(id="agent_b", parent=None)
        r = await _call(root, "bash_output", agent=other, job_id=jid)
        assert r.is_error and "no such job" in r.content
        r = await _call(root, "bash_kill", agent=agent, job_id=jid)
        assert not r.is_error and r.data["was_running"] is True
        assert _wait_gone(pid)
        r = await _call(root, "bash_output", agent=agent, job_id=jid)
        assert r.data["running"] is False and r.data["killed"] is True and "killed" in r.content

        r = await _call(root, "bash_start", agent=agent, command="echo bye; exit 4")
        jid2 = r.data["job_id"]
        for _ in range(100):
            r = await _call(root, "bash_output", agent=agent, job_id=jid2)
            if not r.data["running"]:
                break
            await asyncio.sleep(0.05)
        assert r.data["exit_code"] == 4 and "bye" in r.data["output"]
        assert "exited with code 4" in r.content
        r = await _call(root, "bash_output", agent=agent, job_id="job_nope")
        assert r.is_error
        await root.dispose()
    asyncio.run(main())


def test_ring_buffer_drops_old_output():
    ring = tool_shell.Ring(10)
    ring.add("0123456789")
    ring.add("abcde")
    assert ring.read(0) == ("56789abcde", 15, 5)
    assert ring.read(12) == ("cde", 15, 0)


def test_jobs_killed_on_agent_finish_and_dispose(tmp_path):
    async def main():
        root, plugin = await _setup(tmp_path, kill_grace=0.5)
        a = SimpleNamespace(id="agent_a", parent=None)
        child = SimpleNamespace(id="agent_c", parent=a)
        b = SimpleNamespace(id="agent_b", parent=None)
        ra = await _call(root, "bash_start", agent=a, command="sleep 60")
        rc = await _call(root, "bash_start", agent=child, command="sleep 60")
        rb = await _call(root, "bash_start", agent=b, command="sleep 60")
        r = await _call(root, "bash_output", agent=a, job_id=rc.data["job_id"])  # parent sees child's job
        assert not r.is_error and r.data["running"]
        await root.serial("agent/finish", a, AgentResult("", "completed", "ses_x"))
        assert _wait_gone(ra.data["pid"])
        assert plugin.jobs[ra.data["job_id"]].running is False
        assert plugin.jobs[rb.data["job_id"]].running is True
        assert plugin.jobs[rc.data["job_id"]].running is True  # child still working
        await root.serial("agent/finish", child, AgentResult("", "completed", "ses_y"))
        assert _wait_gone(rc.data["pid"])
        await root.dispose()  # kills the rest
        assert _wait_gone(rb.data["pid"])
    asyncio.run(main())


def test_keep_jobs(tmp_path):
    async def main():
        root, plugin = await _setup(tmp_path, keep_jobs=True, kill_grace=0.5)
        a = SimpleNamespace(id="agent_a", parent=None)
        r = await _call(root, "bash_start", agent=a, command="sleep 60")
        await root.serial("agent/finish", a, AgentResult("", "completed", "ses_x"))
        await asyncio.sleep(0.1)
        assert plugin.jobs[r.data["job_id"]].running
        await root.dispose()
        assert _wait_gone(r.data["pid"])
    asyncio.run(main())


def test_cancellation_kills_group(tmp_path):
    async def main():
        root, _ = await _setup(tmp_path)
        pidfile = tmp_path / "c.pid"
        t = asyncio.ensure_future(_call(root, "bash", timeout=60,
                                        command=f"sleep 60 & echo $! > {pidfile}; sleep 60"))
        for _ in range(200):
            if pidfile.exists() and pidfile.read_text().strip():
                break
            await asyncio.sleep(0.02)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert _wait_gone(int(pidfile.read_text().strip()))
        await root.dispose()
    asyncio.run(main())
