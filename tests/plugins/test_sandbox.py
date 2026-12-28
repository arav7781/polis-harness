import asyncio
import logging
import os
import sys
import time

import pytest

from polis.kernel import KernelError, ToolDenied
from polis.plugins import sandbox as sb
from polis.testing import make_ctx

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")


def run(coro):
    return asyncio.run(coro)


def svc(**kw):
    return sb.SandboxService(**kw)


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    (w / "a.txt").write_text("hi")
    (w / "sub").mkdir()
    return str(w)


# -- resolve ------------------------------------------------------------------

def test_resolve_relative_and_absolute_inside(ws):
    s = svc()
    assert s.resolve(ws, "a.txt") == os.path.join(ws, "a.txt")
    assert s.resolve(ws, os.path.join(ws, "sub", "new.txt"), write=True) == os.path.join(ws, "sub", "new.txt")
    assert s.resolve(ws, "sub/../a.txt") == os.path.join(ws, "a.txt")  # .. that stays inside is fine
    assert s.resolve(ws, ".") == ws


@pytest.mark.parametrize("path", ["../x", "sub/../../x", "/etc/passwd", "~/x", ""])
def test_resolve_rejects_escapes(ws, path):
    with pytest.raises(ToolDenied):
        svc().resolve(ws, path)


def test_resolve_rejects_sibling_prefix(ws):
    sibling = ws + "-evil"
    os.mkdir(sibling)
    with pytest.raises(ToolDenied):
        svc().resolve(ws, sibling + "/f")


def test_resolve_rejects_nul(ws):
    with pytest.raises(ToolDenied):
        svc().resolve(ws, "a\x00b")


def test_resolve_symlink_escape(ws, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("s")
    os.symlink(str(outside), os.path.join(ws, "link"))
    os.symlink(str(outside / "secret"), os.path.join(ws, "filelink"))
    os.symlink(str(outside / "missing"), os.path.join(ws, "dangling"))
    s = svc()
    for p in ("link/secret", "filelink", "link/newfile", "dangling"):
        with pytest.raises(ToolDenied):
            s.resolve(ws, p, write=True)
    # an inside symlink is fine and resolves to its target
    os.symlink(os.path.join(ws, "sub"), os.path.join(ws, "inner"))
    assert s.resolve(ws, "inner/x") == os.path.join(ws, "sub", "x")


def test_resolve_workspace_behind_symlink(tmp_path, ws):
    alias = tmp_path / "alias"
    os.symlink(ws, str(alias))
    assert svc().resolve(str(alias), "a.txt") == os.path.join(str(alias), "a.txt")


def test_git_writes_denied_unless_allowed(ws):
    os.mkdir(os.path.join(ws, ".git"))
    s = svc()
    assert s.resolve(ws, ".git/config") == os.path.join(ws, ".git", "config")  # reads ok
    for p in (".git/config", ".git", "sub/.git/hooks/pre-commit"):
        with pytest.raises(ToolDenied):
            s.resolve(ws, p, write=True)
    os.symlink(os.path.join(ws, ".git"), os.path.join(ws, "g"))
    with pytest.raises(ToolDenied):
        s.resolve(ws, "g/HEAD", write=True)  # via a symlink into .git
    assert s.resolve(ws, ".gitignore", write=True).endswith(".gitignore")
    assert svc(allow_git_writes=True).resolve(ws, ".git/config", write=True)


def test_workspace_defaults_to_root_then_cwd(ws, monkeypatch):
    async def main():
        root = await make_ctx()
        child = await root.plugin(sb.Plugin)
        assert root.sandbox.resolve(None, "a.txt") == os.path.join(os.getcwd(), "a.txt")
        root.workspace = ws
        assert root.sandbox.resolve(None, "a.txt") == os.path.join(ws, "a.txt")
        await child.dispose()
        assert not root.has("sandbox")
    monkeypatch.chdir(ws)
    run(main())


# -- env ------------------------------------------------------------------------

def test_scrub_env():
    base = {"PATH": "/bin", "HOME": "/h", "LANG": "C", "LC_ALL": "C", "TERM": "x", "TMPDIR": "/t",
            "USER": "me", "OPENAI_API_KEY": "k", "GH_TOKEN": "t", "AWS_REGION": "r", "MY_SECRET_X": "s"}
    env = sb.scrub_env(base, {"FOO": "1", "DEEPSEEK_API_KEY": "leak", "aws_session": "x"})
    assert env == {"PATH": "/bin", "HOME": "/h", "LANG": "C", "LC_ALL": "C", "TERM": "x", "TMPDIR": "/t",
                   "FOO": "1"}
    assert sb.scrub_env({}, {"X_TOKEN": "t"}, passthrough=["X_TOKEN"])["X_TOKEN"] == "t"
    assert sb.scrub_env({})["PATH"]


def test_run_env_is_scrubbed(ws, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "leak1")
    monkeypatch.setenv("UNRELATED_VAR", "leak2")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "leak3")
    r = run(svc().run(["env"], ws, 10, env={"MINE": "yes", "X_TOKEN": "leak4"}))
    assert r["exit_code"] == 0
    assert "MINE=yes" in r["stdout"] and "PATH=" in r["stdout"]
    for leak in ("leak1", "leak2", "leak3", "leak4"):
        assert leak not in r["stdout"]


# -- run --------------------------------------------------------------------------

def test_run_basic_shapes(ws):
    s = svc()
    r = run(s.run(["sh", "-c", "echo out; echo err >&2; exit 3"], ws, 10))
    assert r["exit_code"] == 3 and r["stdout"] == "out\n" and r["stderr"] == "err\n"
    assert r["timed_out"] is False and r["duration"] >= 0 and r["sandbox"] == "none"
    assert run(s.run("echo 'a b'", ws, 10))["stdout"] == "a b\n"                  # str, no shell
    assert run(s.run("echo $((1+2)) | cat", ws, 10, shell=True))["stdout"] == "3\n"
    r = run(s.run("pwd", "sub", 10, workspace=ws))
    assert os.path.realpath(r["stdout"].strip()) == os.path.realpath(os.path.join(ws, "sub"))
    r = run(s.run(["definitely-not-a-program-xyz"], ws, 10))
    assert r["exit_code"] == 127


def test_run_cwd_must_be_inside(ws, tmp_path):
    s = svc()
    with pytest.raises(ToolDenied):
        run(s.run(["true"], str(tmp_path), 5, workspace=ws))
    with pytest.raises(ToolDenied):
        run(s.run(["true"], "../", 5, workspace=ws))
    with pytest.raises(ToolDenied):
        run(s.run(["true"], "a.txt", 5, workspace=ws))  # not a directory


def test_run_output_cap(ws):
    r = run(svc(max_output_bytes=100).run(["sh", "-c", "head -c 5000 /dev/zero | tr '\\0' x"], ws, 10))
    assert r["stdout"].startswith("x" * 100)
    assert "output truncated: 4900 more bytes omitted" in r["stdout"]
    assert r["truncated"] is True and r["exit_code"] == 0


def _dead(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/status") as f:
            return any(line.startswith("State:") and "Z" in line.split()[1] for line in f)
    except FileNotFoundError:
        return True
    except OSError:  # no /proc: fall back to signal 0
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True


def _wait_dead(pid: int, limit: float = 3.0) -> bool:
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if _dead(pid):
            return True
        time.sleep(0.02)
    return _dead(pid)


def test_timeout_kills_whole_process_group(ws):
    t0 = time.monotonic()
    r = run(svc(kill_grace=0.2).run("sleep 30 & echo $!; sleep 30", ws, 0.5, shell=True))
    assert time.monotonic() - t0 < 5
    assert r["timed_out"] is True and r["exit_code"] != 0
    assert "timed out" in r["stderr"]
    bg = int(r["stdout"].split()[0])
    assert _wait_dead(bg), "background child survived the timeout"


def test_exact_sh_c_sleep_pattern_times_out(ws):
    t0 = time.monotonic()
    r = run(svc(kill_grace=0.1).run(["sh", "-c", "sleep 30 & sleep 30"], ws, 0.3))
    assert r["timed_out"] and time.monotonic() - t0 < 4


def test_stragglers_do_not_hold_the_pipe(ws):
    t0 = time.monotonic()
    r = run(svc().run("sleep 30 & echo $!", ws, 10, shell=True))
    assert time.monotonic() - t0 < 4 and r["exit_code"] == 0 and not r["timed_out"]
    assert _wait_dead(int(r["stdout"].split()[0]))


def test_cancellation_kills_group(ws):
    async def main():
        s = svc(kill_grace=0.1)
        marker = os.path.join(ws, "pid")
        t = asyncio.ensure_future(s.run(f"sleep 30 & echo $! > {marker}; sleep 30", ws, 30, shell=True))
        for _ in range(200):
            await asyncio.sleep(0.02)
            if os.path.exists(marker) and open(marker).read().strip():
                break
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        return int(open(marker).read())
    assert _wait_dead(run(main()))


def test_stdin(ws):
    assert run(svc().run(["cat"], ws, 5, stdin=b"hello"))["stdout"] == "hello"


# -- bwrap ---------------------------------------------------------------------

def test_bwrap_missing_falls_back(caplog, monkeypatch):
    monkeypatch.setattr(sb.shutil, "which", lambda name: None)
    with caplog.at_level(logging.WARNING, logger="polis.plugins.sandbox"):
        s = svc(mode="bwrap")
    assert s.mode == "none" and s.requested_mode == "bwrap"
    assert "falling back" in caplog.text


def test_bwrap_argv(ws):
    s = svc(mode="bwrap", bwrap_path="/usr/bin/bwrap")
    assert s.mode == "bwrap"
    argv = s.bwrap_argv(["ls"], ws, ws)
    assert argv[0] == "/usr/bin/bwrap"
    assert argv[argv.index("--ro-bind"):argv.index("--ro-bind") + 3] == ["--ro-bind", "/", "/"]
    i = argv.index("--bind")
    assert argv[i + 1:i + 3] == [ws, ws]
    assert "--unshare-net" in argv and argv[-2:] == ["--", "ls"]
    assert "--unshare-net" not in svc(mode="bwrap", bwrap_path="/b", allow_network=True).bwrap_argv(["ls"], ws, ws)


def test_bad_mode_and_plugin_config(ws):
    with pytest.raises(KernelError):
        svc(mode="docker")

    async def main():
        root = await make_ctx()
        await root.plugin(sb.Plugin, sb.Plugin.Config(max_output_bytes=10, allow_git_writes=True))
        assert root.sandbox.max_output_bytes == 10 and root.sandbox.allow_git_writes
    run(main())


def test_run_confined_to_root_workspace(ws, tmp_path):
    async def main():
        root = await make_ctx()
        root.workspace = ws
        await root.plugin(sb.Plugin)
        r = await root.sandbox.run(["pwd"], "sub", 5)
        assert os.path.realpath(r["stdout"].strip()) == os.path.realpath(os.path.join(ws, "sub"))
        with pytest.raises(ToolDenied):
            await root.sandbox.run(["pwd"], str(tmp_path), 5)
    run(main())
