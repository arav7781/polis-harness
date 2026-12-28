"""Tests for the durable session plugin (both backends)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading

import pytest

from polis.kernel import Context
from polis.kernel.types import (EV_ASSISTANT, EV_COMPACTION, EV_META, EV_TOOL_RESULT, EV_USER, Message,
                                ToolCall)
from polis.plugins import session as session_mod
from polis.testing import project_messages

BACKENDS = ["jsonl", "sqlite"]


async def _load(tmp_path, backend="jsonl", **cfg):
    root = Context()
    root.workspace = str(tmp_path)  # type: ignore[attr-defined]
    Cfg = session_mod.Plugin.Config
    child = await root.plugin(session_mod.Plugin, Cfg(backend=backend, **cfg))
    return root, child


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("backend", BACKENDS)
def test_create_append_and_resume(tmp_path, backend):
    async def main():
        root, _ = await _load(tmp_path, backend)
        s = root.sessions.create({"title": "t", "agent": "general"})
        assert s.events()[0].type == EV_META and s.events()[0].seq == 1
        assert s.meta["title"] == "t" and "created_at" in s.meta
        s.append(EV_USER, Message("user", "hi").to_dict())
        s.append(EV_ASSISTANT, {**Message("assistant", "", [ToolCall("c1", "read", {"p": 1})]).to_dict(),
                                "usage": {"input_tokens": 3}})
        s.append(EV_TOOL_RESULT, {**Message("tool", "ok", tool_call_id="c1", name="read").to_dict(),
                                  "is_error": False})
        before = [e.to_dict() for e in s.events()]
        msgs_before = s.messages()
        sid = s.id
        await root.dispose()

        # a new plugin instance on the same directory resumes the session
        root2, _ = await _load(tmp_path, backend)
        s2 = root2.sessions.open(sid)
        assert s2 is not s
        assert [e.to_dict() for e in s2.events()] == before
        assert s2.messages() == msgs_before
        assert [m.role for m in s2.messages()] == ["user", "assistant", "tool"]
        assert s2.messages()[1].tool_calls[0].arguments == {"p": 1}
        ev = s2.append(EV_USER, Message("user", "again").to_dict())
        assert ev.seq == 5
        assert s2.events(since_seq=3)[0].seq == 4
        assert root2.sessions.open(sid) is s2  # one live object per id
        with pytest.raises(KeyError):
            root2.sessions.open("ses_missing")
        with pytest.raises(ValueError):
            root2.sessions.open("../etc/passwd")
        await root2.dispose()
    run(main())


def test_default_dir_is_workspace(tmp_path):
    async def main():
        root, _ = await _load(tmp_path)
        s = root.sessions.create()
        assert os.path.exists(tmp_path / ".polis" / "sessions" / f"{s.id}.jsonl")
        line = (tmp_path / ".polis" / "sessions" / f"{s.id}.jsonl").read_text().splitlines()[0]
        assert json.loads(line)["type"] == EV_META
        await root.dispose()
    run(main())


def test_torn_last_line_is_skipped(tmp_path, caplog):
    async def main():
        root, _ = await _load(tmp_path)
        s = root.sessions.create({"title": "x"})
        s.append(EV_USER, Message("user", "one").to_dict())
        sid = s.id
        await root.dispose()
        path = tmp_path / ".polis" / "sessions" / f"{sid}.jsonl"
        with open(path, "ab") as f:  # process killed mid-write
            f.write(b'{"type": "message/user", "data": {"role": "us')

        root2, _ = await _load(tmp_path)
        with caplog.at_level(logging.WARNING, logger="polis.session"):
            s2 = root2.sessions.open(sid)
        assert any("torn" in r.message for r in caplog.records)
        assert [e.seq for e in s2.events()] == [1, 2]
        ev = s2.append(EV_USER, Message("user", "two").to_dict())
        assert ev.seq == 3
        assert os.path.exists(str(path) + ".torn")
        # the file is clean again: every line parses
        for line in path.read_text().splitlines():
            json.loads(line)
        assert root2.sessions.list()[0]["events"] == 3
        await root2.dispose()

        # a corrupt middle line is skipped too, never crashes
        with open(path, "rb") as f:
            lines = f.read().split(b"\n")
        lines[1] = b"{garbage"
        with open(path, "wb") as f:
            f.write(b"\n".join(lines))
        root3, _ = await _load(tmp_path)
        s3 = root3.sessions.open(sid)
        assert [e.seq for e in s3.events()] == [1, 3]
        assert s3.append(EV_USER, {"role": "user", "content": "x"}).seq == 4
        await root3.dispose()
    run(main())


def test_missing_newline_but_complete_record_is_kept(tmp_path):
    async def main():
        root, _ = await _load(tmp_path)
        s = root.sessions.create()
        s.append(EV_USER, Message("user", "one").to_dict())
        sid = s.id
        await root.dispose()
        path = tmp_path / ".polis" / "sessions" / f"{sid}.jsonl"
        data = path.read_bytes()
        path.write_bytes(data.rstrip(b"\n"))
        root2, _ = await _load(tmp_path)
        s2 = root2.sessions.open(sid)
        assert len(s2.events()) == 2
        s2.append(EV_USER, Message("user", "two").to_dict())
        assert len(path.read_text().splitlines()) == 3
        await root2.dispose()
    run(main())


@pytest.mark.parametrize("backend", BACKENDS)
def test_concurrent_appends_unique_gapless(tmp_path, backend):
    async def main():
        root, _ = await _load(tmp_path, backend, max_open_files=4)
        s = root.sessions.create({"title": "busy"})
        seen: list[int] = []
        lock = threading.Lock()

        def listener(ev):
            if ev.session_id == s.id:
                with lock:
                    seen.append(ev.seq)
        root.on("session/event", listener)

        def worker(i: int):
            for j in range(10):
                s.append(EV_USER, {"role": "user", "content": f"t{i}-{j}"})

        async def atask(i: int):
            for j in range(10):
                s.append("custom/x", {"i": i, "j": j})
                await asyncio.sleep(0)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        await asyncio.gather(*(atask(i) for i in range(20)),
                             *(s.aappend("custom/y", {"k": k}) for k in range(10)))
        for t in threads:
            t.join()

        # other sessions in parallel exercise the bounded handle cache
        others = [root.sessions.create({"parent_session": s.id}) for _ in range(10)]

        def other_worker(o):
            for j in range(20):
                o.append("custom/z", {"j": j})
        ts = [threading.Thread(target=other_worker, args=(o,)) for o in others]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

        total = 1 + 500 + 200 + 10
        seqs = [e.seq for e in s.events()]
        assert seqs == list(range(1, total + 1))
        assert seen == list(range(2, total + 1))  # emitted in seq order
        sid = s.id
        await root.parallel("session/flush", sid)
        await root.parallel("session/flush", None)
        await root.dispose()

        root2, _ = await _load(tmp_path, backend)
        s2 = root2.sessions.open(sid)
        assert [e.seq for e in s2.events()] == list(range(1, total + 1))
        for o in others:
            assert [e.seq for e in root2.sessions.open(o.id).events()] == list(range(1, 22))
        await root2.dispose()
    run(main())


@pytest.mark.parametrize("backend", BACKENDS)
def test_compaction_projection(tmp_path, backend):
    async def main():
        root, _ = await _load(tmp_path, backend)
        s = root.sessions.create()
        for i in range(4):
            s.append(EV_USER, Message("user", f"u{i}").to_dict())
            s.append(EV_ASSISTANT, Message("assistant", f"a{i}").to_dict())
        s.append(EV_COMPACTION, {"summary": "talked", "through_seq": 7})
        s.append(EV_USER, Message("user", "after").to_dict())
        msgs = s.messages()
        assert msgs == project_messages(s.events())
        assert msgs[0].meta.get("compaction") and "talked" in msgs[0].content
        assert [m.content for m in msgs[1:]] == ["u3", "a3", "after"]
        sid = s.id
        await root.dispose()
        root2, _ = await _load(tmp_path, backend)
        assert root2.sessions.open(sid).messages() == msgs
        await root2.dispose()
    run(main())


@pytest.mark.parametrize("backend", BACKENDS)
def test_list_filter_and_tree(tmp_path, backend):
    async def main():
        root, _ = await _load(tmp_path, backend)
        sessions = root.sessions
        top = sessions.create({"title": "top"})
        c1 = sessions.create({"title": "c1", "parent_session": top.id})
        c2 = sessions.create({"title": "c2", "parent_session": top.id})
        g = sessions.create({"title": "g", "parent_session": c1.id})
        c2.append(EV_USER, {"role": "user", "content": "latest"})
        top.update_meta(title="renamed")

        rows = sessions.list()
        assert {r["id"] for r in rows} == {top.id, c1.id, c2.id, g.id}
        assert rows[0]["id"] == top.id  # newest first (meta update was last)
        assert all({"events", "updated"} <= set(r) for r in rows)
        assert {r["id"] for r in sessions.list(parent=top.id)} == {c1.id, c2.id}
        assert [r["id"] for r in sessions.list(parent=c1.id)] == [g.id]
        assert sessions.list(parent="nope") == []

        t = sessions.tree(top.id)
        assert t["title"] == "renamed"
        assert [c["id"] for c in t["children"]] == [c1.id, c2.id]
        assert t["children"][0]["children"][0]["id"] == g.id
        assert session_mod.tree(sessions, c1.id)["children"][0]["id"] == g.id
        await root.dispose()

        # list from disk only (fresh process view)
        root2, _ = await _load(tmp_path, backend)
        rows2 = root2.sessions.list()
        by = {r["id"]: r for r in rows2}
        assert by[top.id]["title"] == "renamed"
        assert by[c2.id]["events"] == 2
        assert {r["id"] for r in root2.sessions.list(parent=top.id)} == {c1.id, c2.id}
        assert root2.sessions.tree(top.id)["children"][0]["children"][0]["id"] == g.id
        await root2.dispose()
    run(main())


@pytest.mark.parametrize("backend", BACKENDS)
def test_dispose_unwinds(tmp_path, backend):
    async def main():
        root, child = await _load(tmp_path, backend)
        assert root.has("sessions")
        s = root.sessions.create()
        assert root.bus.listeners("session/flush")
        await child.dispose()
        assert not root.has("sessions")
        assert not root.bus.listeners("session/flush")
        with pytest.raises(session_mod.StoreClosed):
            s.append(EV_USER, {"role": "user", "content": "late"})
        await root.dispose()
    run(main())


def test_settings_and_fsync(tmp_path):
    class Settings:
        def get(self, key, default=None):
            return {"session.backend": "sqlite", "session.fsync": True,
                    "session.dir": str(tmp_path / "custom")}.get(key, default)

        def section(self, name):
            return {}

    async def main():
        root = Context()
        root.workspace = str(tmp_path)  # type: ignore[attr-defined]
        root.provide("settings", Settings())
        await root.plugin(session_mod.Plugin, None)
        s = root.sessions.create()
        await s.aappend(EV_USER, {"role": "user", "content": "x"})
        assert os.path.exists(tmp_path / "custom" / "sessions.db")
        assert root.sessions.store.fsync
        await root.dispose()
    run(main())


def test_unknown_backend_fails_cleanly(tmp_path):
    async def main():
        root = Context()
        root.workspace = str(tmp_path)  # type: ignore[attr-defined]
        with pytest.raises(ValueError):
            await root.plugin(session_mod.Plugin, session_mod.Plugin.Config(backend="nope"))
        assert not root.has("sessions")
    run(main())


def test_loaded_by_harness_bundle_row(tmp_path):
    from polis.kernel import Harness

    async def main():
        h = Harness([{"id": "session", "use": "polis.plugins.session",
                      "config": {"backend": "jsonl", "fsync": False}}], workspace=str(tmp_path))
        await h.start()
        s = h.ctx.sessions.create({"title": "h"})
        assert h.ctx.sessions.list()[0]["id"] == s.id
        await h.stop()
    run(main())
