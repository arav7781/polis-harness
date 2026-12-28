"""Tests for polis.plugins.tool_fs."""

from __future__ import annotations

import asyncio
import os
import struct
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from polis.kernel.services import ToolDenied, ToolInvocation
from polis.kernel.types import ToolCall, ToolResult
from polis.plugins import tool_fs
from polis.testing import SimpleTools, make_ctx


class Env:
    def __init__(self, ctx: Any, plugin_ctx: Any, tools: SimpleTools, ws: str):
        self.ctx, self.plugin_ctx, self.tools, self.ws = ctx, plugin_ctx, tools, ws
        self.events: list[tuple] = []
        ctx.on("fs/changed", lambda path, aid: self.events.append((path, aid)))

    async def call(self, name: str, agent: str = "a1", workspace: Optional[str] = None, **args: Any) -> ToolResult:
        inv = ToolInvocation(ToolCall("c1", name, args), self.tools.get(name),
                             agent=SimpleNamespace(id=agent), workspace=workspace or self.ws)
        return await self.tools.execute(inv)


async def setup(ws: str, sandbox: Any = None) -> Env:
    tools = SimpleTools()
    services: dict = {"tools": tools}
    if sandbox is not None:
        services["sandbox"] = sandbox
    ctx = await make_ctx(**services)
    ctx.workspace = ws
    pctx = await ctx.plugin(tool_fs.Plugin)
    return Env(ctx, pctx, tools, ws)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    return str(w)


def write(ws: str, rel: str, text: str | bytes) -> str:
    p = os.path.join(ws, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text.encode() if isinstance(text, str) else text)
    return p


# --------------------------------------------------------------------- tools

def test_registers_all_tools_with_schemas_and_permissions(ws):
    async def main():
        env = await setup(ws)
        perms = {n: env.tools.get(n).permission for n in
                 ("read_file", "write_file", "edit_file", "list_dir", "glob", "grep")}
        assert perms == {"read_file": "read", "write_file": "write", "edit_file": "write",
                         "list_dir": "read", "glob": "read", "grep": "read"}
        for n in perms:
            schema = env.tools.get(n).parameters
            assert schema["type"] == "object" and "properties" in schema
        assert env.tools.get("edit_file").parameters["required"] == ["path", "old_string", "new_string"]
    run(main())


def test_read_file_numbered_offset_limit_and_long_lines(ws):
    write(ws, "a.txt", "\n".join(f"line {i}" for i in range(1, 11)) + "\n" + "x" * 2500 + "\n")

    async def main():
        env = await setup(ws)
        r = await env.call("read_file", path="a.txt")
        assert not r.is_error
        assert r.content.splitlines()[0] == "     1\tline 1"
        assert "[line cut at 2000 chars]" in r.content
        r = await env.call("read_file", path="a.txt", offset=3, limit=2)
        lines = r.content.splitlines()
        assert lines[0] == "     3\tline 3" and lines[1] == "     4\tline 4"
        assert "of 11 total" in r.content
        r = await env.call("read_file", path="a.txt", offset=50)
        assert r.is_error and "past the end" in r.content
        r = await env.call("read_file", path="missing.txt")
        assert r.is_error and "does not exist" in r.content
        r = await env.call("read_file", path=".")
        assert r.is_error and "directory" in r.content
    run(main())


def test_read_binary_image_pdf_and_empty(ws):
    write(ws, "bin.dat", b"abc\x00def")
    png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 32, 16) + b"\x08\x02\x00\x00\x00"
    write(ws, "img.png", png)
    write(ws, "doc.pdf", b"%PDF-1.4\n...")
    write(ws, "empty.txt", b"")

    async def main():
        env = await setup(ws)
        r = await env.call("read_file", path="bin.dat")
        assert not r.is_error and "binary file" in r.content and "\x00" not in r.content
        r = await env.call("read_file", path="img.png")
        assert "image/png" in r.content and "32x16" in r.content and r.data["width"] == 32
        r = await env.call("read_file", path="doc.pdf")
        assert "application/pdf" in r.content and r.data["kind"] == "pdf"
        r = await env.call("read_file", path="empty.txt")
        assert "empty" in r.content
    run(main())


def test_write_creates_parents_and_requires_read_to_overwrite(ws):
    async def main():
        env = await setup(ws)
        r = await env.call("write_file", path="new/dir/f.txt", content="hello\n")
        assert not r.is_error and "created" in r.content
        assert open(os.path.join(ws, "new/dir/f.txt")).read() == "hello\n"
        # the creator may overwrite what it just wrote
        r = await env.call("write_file", path="new/dir/f.txt", content="v2\n")
        assert not r.is_error and "updated" in r.content
        # another agent has not read it
        r = await env.call("write_file", agent="a2", path="new/dir/f.txt", content="clobber")
        assert r.is_error and "not read" in r.content
        assert open(os.path.join(ws, "new/dir/f.txt")).read() == "v2\n"
        # after reading it may
        await env.call("read_file", agent="a2", path="new/dir/f.txt")
        r = await env.call("write_file", agent="a2", path="new/dir/f.txt", content="v3")
        assert not r.is_error
        # a1's read is now stale
        r = await env.call("write_file", agent="a1", path="new/dir/f.txt", content="v4")
        assert r.is_error and "modified since you read it" in r.content
        real = os.path.realpath(os.path.join(ws, "new/dir/f.txt"))
        assert (real, "a1") in env.events and (real, "a2") in env.events
        assert not [n for n in os.listdir(os.path.join(ws, "new/dir")) if n.startswith(".polis-tmp-")]
    run(main())


def test_existing_file_not_read_is_refused(ws):
    write(ws, "old.txt", "keep me")

    async def main():
        env = await setup(ws)
        r = await env.call("write_file", path="old.txt", content="gone")
        assert r.is_error
        r = await env.call("edit_file", path="old.txt", old_string="keep", new_string="lose")
        assert r.is_error and "read_file" in r.content
        assert open(os.path.join(ws, "old.txt")).read() == "keep me"
    run(main())


def test_edit_file_unique_ambiguous_replace_all_and_diff(ws):
    write(ws, "c.py", "a = 1\nb = 2\na = 1\nc = 3\n")

    async def main():
        env = await setup(ws)
        await env.call("read_file", path="c.py")
        r = await env.call("edit_file", path="c.py", old_string="a = 1", new_string="a = 9")
        assert r.is_error and "2 times" in r.content and "lines 1, 3" in r.content
        r = await env.call("edit_file", path="c.py", old_string="zzz", new_string="y")
        assert r.is_error and "not found" in r.content
        r = await env.call("edit_file", path="c.py", old_string="b = 2", new_string="b = 20")
        assert not r.is_error and "-b = 2" in r.content and "+b = 20" in r.content
        r = await env.call("edit_file", path="c.py", old_string="a = 1", new_string="a = 9", replace_all=True)
        assert not r.is_error and "2 replacement" in r.content
        assert open(os.path.join(ws, "c.py")).read() == "a = 9\nb = 20\na = 9\nc = 3\n"
        r = await env.call("edit_file", path="c.py", old_string="c", new_string="c")
        assert r.is_error
        r = await env.call("edit_file", path="nope.py", old_string="x", new_string="y")
        assert r.is_error and "does not exist" in r.content
    run(main())


def test_edit_preserves_crlf(ws):
    write(ws, "w.txt", b"one\r\ntwo\r\nthree\r\n")

    async def main():
        env = await setup(ws)
        await env.call("read_file", path="w.txt")
        r = await env.call("edit_file", path="w.txt", old_string="one\ntwo", new_string="1\n2")
        assert not r.is_error
        assert open(os.path.join(ws, "w.txt"), "rb").read() == b"1\r\n2\r\nthree\r\n"
    run(main())


def test_list_dir_tree_and_skips(ws):
    write(ws, "src/main.py", "x")
    write(ws, "src/pkg/mod.py", "x")
    write(ws, "README.md", "x")
    for skip in (".git/config", "node_modules/m/index.js", "__pycache__/a.pyc", ".polis/s.jsonl"):
        write(ws, skip, "x")

    async def main():
        env = await setup(ws)
        r = await env.call("list_dir")
        assert r.content.splitlines() == ["./", "src/", "README.md"]
        r = await env.call("list_dir", path=".", depth=3)
        assert "  pkg/" in r.content and "    mod.py" in r.content and "  main.py" in r.content
        for skip in (".git", "node_modules", "__pycache__", ".polis"):
            assert skip not in r.content
        r = await env.call("list_dir", path="README.md")
        assert r.is_error
    run(main())


def test_list_dir_cap(ws):
    for i in range(30):
        write(ws, f"f{i:02}.txt", "x")

    async def main():
        tools = SimpleTools()
        ctx = await make_ctx(tools=tools)
        ctx.workspace = ws
        await ctx.plugin(tool_fs.Plugin, tool_fs.Config(max_list_entries=10))
        inv = ToolInvocation(ToolCall("c", "list_dir", {}), tools.get("list_dir"), workspace=ws)
        r = await tools.execute(inv)
        assert len(r.content.splitlines()) == 12 and "cut at 10" in r.content
    run(main())


def test_glob_recursive_sorted_by_mtime_and_skips(ws):
    a = write(ws, "a.py", "x")
    b = write(ws, "pkg/sub/b.py", "x")
    write(ws, "pkg/c.txt", "x")
    write(ws, "node_modules/x.py", "x")
    write(ws, ".git/hook.py", "x")
    os.utime(a, (1000, 1000))
    os.utime(b, (2000, 2000))

    async def main():
        env = await setup(ws)
        r = await env.call("glob", pattern="**/*.py")
        assert r.content.splitlines() == ["pkg/sub/b.py", "a.py"]
        r = await env.call("glob", pattern="*.py")
        assert r.content.splitlines() == ["a.py"]
        r = await env.call("glob", pattern="*.txt", path="pkg")
        assert r.content.splitlines() == ["pkg/c.txt"]
        r = await env.call("glob", pattern="./pkg/*")
        assert set(r.content.splitlines()) == {"pkg/sub/", "pkg/c.txt"}
        r = await env.call("glob", pattern="*.none")
        assert "no files" in r.content
        r = await env.call("glob", pattern="../*")
        assert r.is_error and "denied" in r.content
        r = await env.call("glob", pattern="/etc/*")
        assert r.is_error
    run(main())


def test_glob_to_regex():
    rx = tool_fs.glob_to_regex
    assert rx("**/*.py").match("a.py") and rx("**/*.py").match("x/y/a.py")
    assert not rx("*.py").match("x/a.py")
    assert rx("src/**").match("src/a/b") and rx("a?c").match("abc")
    assert rx("[ab].txt").match("b.txt") and not rx("[!ab].txt").match("a.txt")


def test_grep_matches_context_glob_and_case(ws):
    write(ws, "a.py", "import os\nx = 1\ndef foo():\n    return x\n\n\n\ny = foo()\n")
    write(ws, "b.txt", "FOO bar\n")
    write(ws, "bin.dat", b"foo\x00foo")
    write(ws, "node_modules/n.py", "foo\n")

    async def main():
        env = await setup(ws)
        r = await env.call("grep", pattern=r"foo")
        assert r.content.splitlines() == ["a.py:3:def foo():", "a.py:8:y = foo()"]
        r = await env.call("grep", pattern="foo", ignore_case=True)
        assert "b.txt:1:FOO bar" in r.content
        r = await env.call("grep", pattern="foo", ignore_case=True, glob="*.txt")
        assert r.content.splitlines() == ["b.txt:1:FOO bar"]
        r = await env.call("grep", pattern="foo", context=1)
        assert r.content.splitlines() == ["a.py-2-x = 1", "a.py:3:def foo():", "a.py-4-    return x",
                                          "--", "a.py-7-", "a.py:8:y = foo()"]
        r = await env.call("grep", pattern="x", max_results=1)
        assert r.content.splitlines()[0] == "a.py:2:x = 1" and "stopped at 1" in r.content
        r = await env.call("grep", pattern="nothing-here")
        assert "no matches" in r.content
        r = await env.call("grep", pattern="(")
        assert r.is_error and "invalid regex" in r.content
        r = await env.call("grep", pattern="foo", path="a.py")
        assert len(r.content.splitlines()) == 2
    run(main())


# ------------------------------------------------------------------ security

def test_workspace_escapes_are_denied(ws, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    os.symlink(str(outside), os.path.join(ws, "link.txt"))
    os.symlink(str(tmp_path), os.path.join(ws, "linkdir"))

    async def main():
        env = await setup(ws)
        for name, args in [("read_file", {"path": "../secret.txt"}),
                           ("read_file", {"path": str(outside)}),
                           ("read_file", {"path": "link.txt"}),
                           ("read_file", {"path": "linkdir/secret.txt"}),
                           ("write_file", {"path": "../evil.txt", "content": "x"}),
                           ("write_file", {"path": "linkdir/evil.txt", "content": "x"}),
                           ("write_file", {"path": ".git/config", "content": "x"}),
                           ("edit_file", {"path": "sub/../../secret.txt", "old_string": "s", "new_string": "t"}),
                           ("list_dir", {"path": ".."}),
                           ("glob", {"pattern": "*", "path": "/"}),
                           ("grep", {"pattern": "secret", "path": "linkdir"})]:
            r = await env.call(name, **args)
            assert r.is_error and "denied" in r.content, (name, args, r.content)
        assert not (tmp_path / "evil.txt").exists()
        assert not os.path.exists(os.path.join(ws, ".git"))
        # symlinks to the outside never leak through grep or glob of the workspace
        r = await env.call("grep", pattern="secret")
        assert "no matches" in r.content
        r = await env.call("glob", pattern="**/*.txt")
        assert "secret" not in r.content and "link.txt" not in r.content
        # absolute paths inside the workspace are fine
        r = await env.call("write_file", path=os.path.join(ws, "ok.txt"), content="ok")
        assert not r.is_error
    run(main())


def test_resolver_unit(tmp_path):
    ws = str(tmp_path)
    assert tool_fs.resolve_in_workspace(ws, "a/b.txt") == os.path.join(os.path.realpath(ws), "a", "b.txt")
    with pytest.raises(ToolDenied):
        tool_fs.resolve_in_workspace(ws, "../x")
    with pytest.raises(ToolDenied):
        tool_fs.resolve_in_workspace(ws, ".git/HEAD", write=True)
    assert tool_fs.resolve_in_workspace(ws, ".git/HEAD")  # reading .git is allowed
    with pytest.raises(ToolDenied):
        tool_fs.resolve_in_workspace(ws, "")


def test_uses_sandbox_service_when_present(ws):
    class Sandbox:
        def __init__(self):
            self.calls: list = []

        def resolve(self, workspace: str, path: str, write: bool = False) -> str:
            self.calls.append((workspace, path, write))
            if path.startswith("forbidden"):
                raise ToolDenied("sandbox says no")
            return os.path.join(workspace, path)

        async def run(self, *a, **k):  # pragma: no cover
            return {}

    sb = Sandbox()

    async def main():
        env = await setup(ws, sandbox=sb)
        r = await env.call("write_file", path="ok.txt", content="hi")
        assert not r.is_error
        r = await env.call("read_file", path="forbidden.txt")
        assert r.is_error and "sandbox says no" in r.content
        assert (os.path.realpath(ws), "ok.txt", True) in sb.calls
        assert (os.path.realpath(ws), "forbidden.txt", False) in sb.calls
    run(main())


# --------------------------------------------------------------- concurrency

def test_concurrent_edits_serialise_per_path(ws):
    write(ws, "counter.txt", "".join(f"k{i}=0\n" for i in range(20)))

    async def main():
        env = await setup(ws)
        await env.call("read_file", path="counter.txt")
        rs = await asyncio.gather(*(env.call("edit_file", path="counter.txt",
                                             old_string=f"k{i}=0", new_string=f"k{i}=1")
                                    for i in range(20)))
        assert all(not r.is_error for r in rs), [r.content for r in rs if r.is_error]
        assert open(os.path.join(ws, "counter.txt")).read() == "".join(f"k{i}=1\n" for i in range(20))
        assert len(env.events) == 20
    run(main())


def test_workspace_fallbacks(tmp_path):
    ws = str(tmp_path)

    async def main():
        tools = SimpleTools()
        ctx = await make_ctx(tools=tools)
        ctx.workspace = ws
        await ctx.plugin(tool_fs.Plugin)
        # no inv.workspace: falls back to the agent's, then the root's
        agent = SimpleNamespace(id="x", workspace=ws)
        inv = ToolInvocation(ToolCall("c", "write_file", {"path": "f.txt", "content": "1"}),
                             tools.get("write_file"), agent=agent)
        assert not (await tools.execute(inv)).is_error
        inv = ToolInvocation(ToolCall("c", "read_file", {"path": "f.txt"}), tools.get("read_file"))
        r = await tools.execute(inv)
        assert "1" in r.content
    run(main())


# ------------------------------------------------------------------- dispose

def test_dispose_unregisters_tools_and_listeners(ws):
    async def main():
        env = await setup(ws)
        assert env.tools.get("read_file") is not None
        fs = env.plugin_ctx.instance.fs
        await env.call("read_file", path=".", agent="z")  # error, nothing recorded
        write(ws, "r.txt", "x")
        await env.call("read_file", path="r.txt", agent="z")
        assert "z" in fs.reads
        await env.ctx.serial("agent/finish", SimpleNamespace(id="z"), None)
        assert "z" not in fs.reads
        await env.plugin_ctx.dispose()
        for n in ("read_file", "write_file", "edit_file", "list_dir", "glob", "grep"):
            assert env.tools.get(n) is None
        assert env.ctx.bus.listeners("agent/finish") == []
    run(main())
