"""Tests for polis.plugins.settings (settings + credentials)."""

from __future__ import annotations

import asyncio
import logging
import os

import pytest

from polis.kernel import Context, Harness
from polis.plugins import settings as S


async def _load(config: dict | None, plugin_cfg: dict | None = None) -> Context:
    root = Context(config=config)
    root.workspace = None  # type: ignore[attr-defined]
    await root.plugin(S.Plugin, S.Plugin.Config(**(plugin_cfg or {})))
    return root


def _write(path, text: str, mode: int = 0o600):
    path.write_text(text)
    os.chmod(path, mode)
    return path


def test_dotted_get_section_and_copy():
    async def main():
        root = await _load({"llm": {"model": "deepseek-chat", "opts": {"t": 1}}, "x": 3})
        s = root.settings
        assert s.get("llm.model") == "deepseek-chat"
        assert s.get("llm.opts.t") == 1
        assert s.get("llm.nope", "d") == "d"
        assert s.get("x.y", 7) == 7  # walking through a scalar
        sec = s.section("llm")
        sec["model"] = "mutated"
        sec["opts"]["t"] = 99
        assert s.get("llm.model") == "deepseek-chat"
        assert s.get("llm.opts.t") == 1
        assert s.section("missing") == {} and s.section("x") == {}
        await root.dispose()
    asyncio.run(main())


def test_set_overrides_merge_and_unset():
    async def main():
        base = {"llm": {"model": "a", "temp": 0.1}}
        root = await _load(base)
        s = root.settings
        seen = []
        root.on("settings/changed", lambda k, v: seen.append((k, v)))
        s.set("llm.model", "b")
        s.set("new.deep.key", [1])
        assert s.get("llm.model") == "b"
        assert s.get("llm") == {"model": "b", "temp": 0.1}
        assert s.get("new.deep.key") == [1]
        assert base["llm"]["model"] == "a"  # base table untouched
        base["llm"]["temp"] = 0.5            # base stays live
        assert s.get("llm.temp") == 0.5
        s.set("llm", "scalar")
        assert s.get("llm.temp", "gone") == "gone"
        assert s.unset("llm") is True
        assert s.get("llm.model") == "a"
        assert s.unset("nope.x") is False
        assert seen[0] == ("llm.model", "b")
        assert "new.deep" in s and "zzz" not in s
        with pytest.raises(ValueError):
            s.set("", 1)
        await root.dispose()
        assert root.get("settings") is None and root.get("credentials") is None
    asyncio.run(main())


def test_settings_without_root_config():
    async def main():
        root = await _load(None)
        assert root.settings.get("a.b", 1) == 1
        assert root.settings.as_dict() == {}
        root.settings.set("a.b", 2)
        assert root.settings.as_dict() == {"a": {"b": 2}}
        await root.dispose()
    asyncio.run(main())


def test_credentials_env_first_then_file(tmp_path, monkeypatch):
    f = _write(tmp_path / "c.toml", 'MY_KEY = "file-secret-1"\nOTHER = "other-secret"\n'
               '[credentials]\nNESTED = "nested-secret"\n')
    monkeypatch.setenv("MY_KEY", "env-secret-9")
    monkeypatch.delenv("OTHER", raising=False)
    monkeypatch.delenv("NESTED", raising=False)

    async def main():
        root = await _load({}, {"credentials_file": str(f)})
        c = root.credentials
        assert c.get("MY_KEY") == "env-secret-9"
        assert c.get("OTHER") == "other-secret"
        assert c.get("NESTED") == "nested-secret"
        assert c.get("ABSENT_ABC") is None
        assert c.names() == ["MY_KEY", "NESTED", "OTHER"]
        assert "secret" not in repr(c)
        await root.dispose()
    asyncio.run(main())


def test_use_env_false_and_empty_env(tmp_path, monkeypatch):
    f = _write(tmp_path / "c.toml", 'K = "from-file"\n')
    monkeypatch.setenv("K", "")
    c = S.Credentials(f)
    assert c.get("K") == "from-file"  # empty env var does not shadow
    monkeypatch.setenv("K", "from-env")
    assert S.Credentials(f, use_env=False).get("K") == "from-file"


def test_missing_and_broken_file(tmp_path, caplog):
    assert S.Credentials(tmp_path / "none.toml").get("X_NOT_SET_ANYWHERE") is None
    bad = _write(tmp_path / "bad.toml", 'K = "leaky-value\n')
    with caplog.at_level(logging.WARNING, logger="polis.settings"):
        assert S.Credentials(bad, use_env=False).get("K") is None
    assert "leaky-value" not in caplog.text
    assert "could not be parsed" in caplog.text


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_mode_warning_never_logs_values(tmp_path, caplog):
    f = _write(tmp_path / "c.toml", 'K = "super-secret-value"\n', mode=0o644)
    with caplog.at_level(logging.DEBUG, logger="polis.settings"):
        c = S.Credentials(f, use_env=False)
        assert c.get("K") == "super-secret-value"
    assert "0600" in caplog.text and "644" in caplog.text
    assert "super-secret-value" not in caplog.text
    caplog.clear()
    g = _write(tmp_path / "ok.toml", 'K = "v-v-v-v"\n', mode=0o600)
    with caplog.at_level(logging.WARNING, logger="polis.settings"):
        S.Credentials(g, use_env=False).get("K")
    assert caplog.text == ""


def test_redact(tmp_path, monkeypatch):
    f = _write(tmp_path / "c.toml", 'A = "sk-abcdef123"\nB = "sk-abcdef123456"\nSHORT = "ab"\n')
    monkeypatch.setenv("ENV_TOKEN_T", "tok-envvalue")
    c = S.Credentials(f)
    # file values are known as soon as redact loads the file
    txt = "key sk-abcdef123456 and sk-abcdef123 ab tok-envvalue"
    out = c.redact(txt)
    assert "sk-abcdef" not in out
    assert out.startswith("key *** and *** ab")  # longest first; short values kept
    assert "tok-envvalue" in out                 # env value not loaded yet
    c.get("ENV_TOKEN_T")
    assert c.redact("x tok-envvalue y") == "x *** y"
    assert c.redact("") == ""


def test_reload(tmp_path):
    f = _write(tmp_path / "c.toml", 'K = "one-1"\n')
    c = S.Credentials(f, use_env=False)
    assert c.get("K") == "one-1"
    _write(f, 'K = "two-2"\n')
    assert c.get("K") == "one-1"
    c.reload()
    assert c.get("K") == "two-2"


def test_loads_through_harness(tmp_path):
    f = _write(tmp_path / "c.toml", 'Q = "qqqq"\n')

    async def main():
        rows = [{"id": "settings", "use": "polis.plugins.settings",
                 "config": {"credentials_file": str(f), "use_env": False}}]
        h = Harness(rows, settings={"llm": {"model": "m"}}, workspace=str(tmp_path))
        async with h:
            assert h.ctx.settings.get("llm.model") == "m"
            assert h.ctx.credentials.get("Q") == "qqqq"
        assert not h.ctx.has("settings")
    asyncio.run(main())
