"""Tests for polis.plugins.skills (service ``skills``, tool ``skill``)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Callable

import pytest

from polis.kernel.services import ToolInvocation
from polis.kernel.types import AgentSpec, ToolCall
from polis.plugins import skills as sk
from polis.testing import SimpleTools, make_ctx


def write_skill(root: Path, folder: str, name: str | None, desc: str = "d", body: str = "Body.\n",
                extra: dict | None = None) -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    fm = ["---"]
    if name is not None:
        fm.append(f"name: {name}")
    fm.append(f"description: {desc}")
    fm.append("---")
    (d / "SKILL.md").write_text("\n".join(fm) + "\n" + body, encoding="utf-8")
    for rel, text in (extra or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return d


class FakePrompt:
    def __init__(self) -> None:
        self.sections: dict[str, tuple[Any, int]] = {}

    def add(self, key: str, text: str | Callable[[Any], str], order: int = 50) -> Callable[[], None]:
        self.sections[key] = (text, order)
        return lambda: self.sections.pop(key, None)

    async def assemble(self, agent: Any) -> str:
        out = []
        for _, (t, _o) in sorted(self.sections.items(), key=lambda kv: kv[1][1]):
            out.append(t(agent) if callable(t) else t)
        return "\n\n".join(x for x in out if x)


class FakeAgent:
    def __init__(self, tools=None):
        self.spec = AgentSpec(tools=tools)


async def setup(tmp_path: Path, builtin: bool = False, **cfg: Any):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    tools, prompt = SimpleTools(), FakePrompt()
    root = await make_ctx(tools=tools, system_prompt=prompt)
    root.workspace = str(ws)
    cfg.setdefault("user_dir", str(tmp_path / "home" / "skills"))
    child = await root.plugin(sk.Plugin, sk.Config(builtin=builtin, **cfg))
    return root, child, tools, prompt, ws


async def run_tool(tools: SimpleTools, **args: Any):
    return await tools.execute(ToolInvocation(ToolCall("c1", "skill", args), None))


# -- frontmatter ---------------------------------------------------------------

def test_frontmatter_basic_and_quotes():
    meta, body = sk.parse_frontmatter(
        '\ufeff---\r\nname: "my-skill"\r\ndescription: \'It\'\'s: useful\'  \r\n'
        'tags: [a, "b, c", 3]\r\nflag: true\r\nnote: plain # comment\r\n---\r\n\r\n# Title\r\ntext\r\n')
    assert meta["name"] == "my-skill"
    assert meta["description"] == "It's: useful"
    assert meta["tags"] == ["a", "b, c", 3]
    assert meta["flag"] is True
    assert meta["note"] == "plain"
    assert body == "# Title\ntext\n"


def test_frontmatter_lists_blocks_and_continuations():
    text = ("---\nname: x\nallowed:\n  - read\n  - 'write'\n"
            "description: >\n  folded line one\n  line two\n\n  para two\n"
            "literal: |\n  keep\n  lines\n"
            "summary: starts here\n  and continues\n"
            "empty:\n# a comment\nescaped: \"a\\\"b\\nc\"\n---\nbody")
    meta, body = sk.parse_frontmatter(text)
    assert meta["allowed"] == ["read", "write"]
    assert meta["description"] == "folded line one line two\npara two"
    assert meta["literal"] == "keep\nlines"
    assert meta["summary"] == "starts here and continues"
    assert meta["empty"] == ""
    assert meta["escaped"] == 'a"b\nc'
    assert body == "body"


def test_frontmatter_missing_or_unterminated():
    assert sk.parse_frontmatter("# just markdown\n") == ({}, "# just markdown\n")
    meta, body = sk.parse_frontmatter("---\nname: x\nno end\n")
    assert meta == {} and body.startswith("---")
    meta, body = sk.parse_frontmatter("---\n---\nbody")
    assert meta == {} and body == "body"
    # url values keep their colons; "#" without a space is not a comment
    meta, _ = sk.parse_frontmatter("---\nurl: https://x.test/a#b\n---\n")
    assert meta["url"] == "https://x.test/a#b"


# -- discovery -------------------------------------------------------------------

def test_discovery_precedence_and_clashes(tmp_path: Path):
    async def go():
        user = tmp_path / "home" / "skills"
        extra = tmp_path / "extra"
        write_skill(user, "a", "alpha", "from user")
        write_skill(user, "b", "beta", "from user")
        write_skill(user, "nameless", None, "folder name used")
        root, child, tools, prompt, ws = await setup(tmp_path, builtin=True, extra_dirs=[str(extra)])
        write_skill(ws / "skills", "a", "alpha", "from workspace")
        write_skill(ws / ".polis" / "skills", "a2", "alpha", "from dot-polis")
        write_skill(extra, "b", "beta", "from extra")
        write_skill(user, "pb", "polis-board", "user override of builtin")
        plug = tmp_path / "plug"
        write_skill(plug, "g", "gst-reconciliation", "plugin override of builtin")
        write_skill(plug, "p", "plugonly", "only from plugin")
        write_skill(user, "p", "plugonly", "user beats plugin")
        svc = root.get("skills")
        remove = svc.add(plug)
        by = {s["name"]: s for s in svc.list()}
        assert by["alpha"]["description"] == "from dot-polis" and by["alpha"]["source"] == "workspace"
        assert by["beta"]["description"] == "from extra" and by["beta"]["source"] == "extra"
        assert by["nameless"]["description"] == "folder name used"
        assert by["polis-board"]["source"] == "user"
        assert by["gst-reconciliation"]["source"] == "plugin"
        assert by["plugonly"]["description"] == "user beats plugin"
        assert by["plugin-development"]["source"] == "builtin"
        names = {(c["name"], c["shadowed_source"], c["kept_source"]) for c in svc.clashes()}
        assert ("alpha", "user", "workspace") in names
        assert ("alpha", "workspace", "workspace") in names
        assert ("beta", "user", "extra") in names
        assert ("polis-board", "builtin", "user") in names
        remove()
        assert svc.get("gst-reconciliation").source == "builtin"
        assert svc.get("plugonly").source == "user"
        await child.dispose()
        assert root.get("skills") is None and tools.get("skill") is None
        assert "skills" not in prompt.sections
    asyncio.run(go())


def test_lazy_rescan_and_refresh(tmp_path: Path):
    async def go():
        root, child, tools, prompt, ws = await setup(tmp_path)
        svc = root.get("skills")
        assert svc.list() == []
        d = write_skill(ws / "skills", "late", "late", "v1")
        assert [s["name"] for s in svc.list()] == ["late"]
        f = d / "SKILL.md"
        f.write_text("---\nname: late\ndescription: v2\n---\nnew body\n")
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        assert svc.get("late").description == "v2"
        assert "new body" in svc.load("late")
        assert [s["name"] for s in svc.refresh()] == ["late"]
        await child.dispose()
    asyncio.run(go())


def test_disabled_and_single_skill_root(tmp_path: Path):
    async def go():
        single = write_skill(tmp_path / "solo", "one", "solo-skill", "a lone skill")
        root, child, *_ = await setup(tmp_path, builtin=True, extra_dirs=[str(single)],
                                      disabled=["plugin-development"])
        names = root.get("skills").names()
        assert "solo-skill" in names and "plugin-development" not in names
        await child.dispose()
    asyncio.run(go())


# -- load and the tool ---------------------------------------------------------

def test_load_body_footer_and_tool(tmp_path: Path):
    async def go():
        root, child, tools, prompt, ws = await setup(tmp_path)
        write_skill(ws / "skills", "rich", "rich", "has files", body="# Do it\nsteps\n",
                    extra={"reference.md": "ref text", "scripts/check.py": "print(1)",
                           ".hidden": "x"})
        svc = root.get("skills")
        text = svc.load("rich")
        assert text.startswith("# Do it\nsteps")
        assert "---\nname" not in text
        assert "- reference.md" in text and "- scripts/check.py" in text and ".hidden" not in text
        res = await run_tool(tools, name="rich")
        assert not res.is_error and res.content == text
        assert res.data["name"] == "rich"
        res = await run_tool(tools, name="rich", file="scripts/check.py")
        assert res.content == "print(1)"
        res = await run_tool(tools, name="rich", file="../../../etc/passwd")
        assert res.is_error and "outside" in res.content
        res = await run_tool(tools, name="rich", file="nope.md")
        assert res.is_error
        assert tools.get("skill").permission == "read"
        await child.dispose()
    asyncio.run(go())


def test_unknown_skill_lists_available(tmp_path: Path):
    async def go():
        root, child, tools, prompt, ws = await setup(tmp_path, builtin=True)
        res = await run_tool(tools, name="does-not-exist")
        assert res.is_error
        assert "Unknown skill 'does-not-exist'" in res.content
        for n in ("polis-board", "gst-reconciliation", "plugin-development"):
            assert n in res.content
        with pytest.raises(KeyError):
            root.get("skills").load("does-not-exist")
        await child.dispose()
    asyncio.run(go())


# -- system prompt ---------------------------------------------------------------

def test_system_prompt_section(tmp_path: Path):
    async def go():
        root, child, tools, prompt, ws = await setup(tmp_path, max_listed=3)
        assert prompt.sections["skills"][1] == 55
        assert await prompt.assemble(FakeAgent()) == ""  # no skills, no section
        for i in range(5):
            write_skill(ws / "skills", f"s{i}", f"s{i}", f"does thing {i}")
        text = await prompt.assemble(FakeAgent())
        assert "call the `skill` tool" in text
        assert "- s0: does thing 0" in text and "- s2: does thing 2" in text
        assert "- s3" not in text and "- s4" not in text
        assert "2 more" in text
        # agents without the skill tool get no section
        assert await prompt.assemble(FakeAgent(tools=["read_file"])) == ""
        assert await prompt.assemble(FakeAgent(tools=["sk*"])) != ""
        await child.dispose()
        assert "skills" not in prompt.sections
    asyncio.run(go())


def test_late_services_and_missing_services(tmp_path: Path):
    async def go():
        root = await make_ctx()
        root.workspace = str(tmp_path)
        child = await root.plugin(sk.Plugin, sk.Config(builtin=False, user_dir=None))
        assert root.get("skills") is not None  # no tools / prompt: still fine
        tools, prompt = SimpleTools(), FakePrompt()
        from polis.testing import fake_plugin
        await root.plugin(fake_plugin(tools=tools, system_prompt=prompt), name="late")
        assert tools.get("skill") is not None and "skills" in prompt.sections
        await child.dispose()
        assert tools.get("skill") is None and "skills" not in prompt.sections
    asyncio.run(go())


def test_config_from_dict_via_loader(tmp_path: Path):
    from polis.kernel.loader import build_config
    cfg = build_config(sk.Plugin, {"max_listed": 7, "builtin": False})
    assert isinstance(cfg, sk.Config) and cfg.max_listed == 7


# -- built-ins ------------------------------------------------------------------

def test_builtin_skills_load(tmp_path: Path):
    async def go():
        root, child, tools, prompt, ws = await setup(tmp_path, builtin=True)
        svc = root.get("skills")
        by = {s["name"]: s for s in svc.list()}
        for name, needle in (("polis-board", "expected_version"),
                             ("gst-reconciliation", "gst/<GSTIN>/pending"),
                             ("plugin-development", "ctx.provide")):
            assert by[name]["source"] == "builtin"
            assert len(by[name]["description"]) > 30
            body = svc.load(name)
            assert needle in body and not body.startswith("---")
        assert "fenced" in svc.load("polis-board")
        gst = svc.load("gst-reconciliation")
        for fld in ("itc_now", "itc_held", "itc_late", "late_cleared", "labels"):
            assert fld in gst
        assert svc.clashes() == [] and svc.errors() == []
        await child.dispose()
    asyncio.run(go())


def test_gst_skill_fields_match_reconcile():
    from polis import gst
    data = gst.generate(seed=1, suppliers=1, months=1)
    payload = next(iter(data["tasks"].values()))
    result, _ = gst.reconcile(payload, None)
    body = (sk.BUILTIN_DIR / "gst-reconciliation" / "SKILL.md").read_text()
    for key in result:
        assert f'"{key}"' in body
    assert gst.memory_key("X") == "gst/X/pending"
