"""Tests for the ``polis`` command line (polis.cli), on test-only fixtures."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import sys

import pytest

from polis import cli
from polis.kernel import Harness
from polis.kernel.types import ApprovalRequest, StreamChunk, SessionEvent, EV_ASSISTANT, EV_TOOL_RESULT
from tests.plugins import cli_fixtures as fx

FIX = "tests.plugins.cli_fixtures"


@pytest.fixture(autouse=True)
def _reset():
    fx.reset()
    yield


def factory(*extra_rows: dict):
    """A harness_factory building only the fixtures (plus extra rows),
    with the CLI's settings and patches applied like the default factory."""
    def make(args):
        rows = [{"id": "fakes", "use": FIX}, *extra_rows]
        from polis.kernel import apply_patch
        if args.patch:
            rows = apply_patch(rows, args.patch)
        return Harness(rows, cli.build_settings(args), args.workspace)
    return make


def run_cli(argv, capsys, fac=None):
    code = cli.main(argv, harness_factory=fac or factory())
    out, err = capsys.readouterr()
    return code, out, err


# -- run ------------------------------------------------------------------------

def test_run_prints_output_and_stops_harness(capsys):
    code, out, err = run_cli(["run", "hello", "world"], capsys)
    assert code == 0
    assert out.strip() == "echo: hello world"
    assert fx.STATE["started"] == 1 and fx.STATE["stopped"] == 1


def test_run_streams_tool_lines(capsys):
    code, out, err = run_cli(["run", "use a tool"], capsys)
    assert code == 0
    assert out.strip() == "used echo: hi"
    assert '→ echo(text="hi")' in err
    assert "← ok 2B" in err


def test_run_tool_error_line(capsys):
    code, out, err = run_cli(["run", "please fail"], capsys)
    assert code == 0
    assert "← error RuntimeError: boom" in err
    assert "second line" not in err


def test_run_json(capsys):
    code, out, err = run_cli(["--json", "run", "use a tool"], capsys)
    assert code == 0
    data = json.loads(out)
    assert data["status"] == "completed"
    assert data["output"] == "used echo: hi"
    assert data["steps"] == 2
    assert data["session_id"].startswith("ses_")
    assert data["usage"]["input_tokens"] == 20
    assert "→" not in err  # quiet in --json mode


def test_global_options_after_command(capsys):
    code, out, err = run_cli(["run", "hi", "--json", "--set", "x.y=1"], capsys)
    assert code == 0
    assert json.loads(out)["output"] == "echo: hi"
    assert fx.STATE["settings"]["x"] == {"y": 1}


def test_run_max_steps_exit_code(capsys):
    code, out, err = run_cli(["run", "loop forever", "--max-steps", "3"], capsys)
    assert code == 1
    assert "max_steps" in err
    assert err.count("→ echo") == 3


def test_run_unknown_preset_is_usage_error(capsys):
    code, out, err = run_cli(["run", "hi", "--agent", "nope"], capsys)
    assert code == 2
    assert "unknown agent preset" in err and "general" in err
    assert fx.STATE["stopped"] == 1


@pytest.mark.skipif(os.name != "posix", reason="needs SIGINT")
def test_ctrl_c_cancels_agent_and_stops_harness(capsys):
    code, out, err = run_cli(["run", "hang please"], capsys)
    assert code == 130
    assert fx.STATE["cancelled"] == 1
    assert fx.STATE["stopped"] == 1
    assert "cancelling" in err
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


# -- parsing ----------------------------------------------------------------------

def test_parse_patch_rows():
    assert cli.parse_patch("llm=polis.plugins.llm_scripted") == {"id": "llm", "use": "polis.plugins.llm_scripted"}
    assert cli.parse_patch("x=pkg.mod:Thing") == {"id": "x", "use": "pkg.mod:Thing"}
    assert cli.parse_patch("tool_web=off") == {"id": "tool_web", "disable": True}
    for bad in ("nomodule", "=x", "a=", "a=not a module", "a=mod:bad attr"):
        with pytest.raises(Exception):
            cli.parse_patch(bad)


def test_parse_set_and_settings():
    args = cli.parse_args(["--set", "llm.temperature=0.2", "--set", "a.b.c=[1, 2]", "--set", "name=plain text",
                           "--set", "flag=true", "--model", "deepseek-reasoner", "--yes", "run", "x"])
    s = cli.build_settings(args)
    assert s["llm"] == {"temperature": 0.2, "model": "deepseek-reasoner"}
    assert s["a"] == {"b": {"c": [1, 2]}}
    assert s["name"] == "plain text"
    assert s["flag"] is True
    assert s["approval"] == {"default_preset": "full-auto"}


def test_patch_lists_merge_before_and_after_command():
    args = cli.parse_args(["--patch", "a=m.a", "run", "x", "--patch", "b=off", "-v"])
    assert args.patch == [{"id": "a", "use": "m.a"}, {"id": "b", "disable": True}]
    assert args.verbose == 1 and args.profile == "headless"


def test_patch_applies_to_harness(capsys):
    code, out, err = run_cli(["--patch", f"orchestrator={FIX}:OrchestratorPlugin", "plugins"], capsys)
    assert code == 0
    assert "orchestrator" in out and "OrchestratorPlugin" in out
    code, out, err = run_cli(["--json", "--patch", "fakes=off", "plugins"], capsys)
    assert code == 0
    assert json.loads(out)["plugins"] == []


def test_default_factory_uses_profile_patches_and_settings(tmp_path):
    args = cli.parse_args(["--profile", "test", "--patch", "tool_shell=off", "--patch", "extra=my.mod",
                           "--model", "m1", "--workspace", str(tmp_path), "plugins"])
    h = cli.default_harness_factory(args)
    ids = [r["id"] for r in h.rows]
    assert "tool_shell" not in ids and ids[-1] == "extra"
    assert next(r for r in h.rows if r["id"] == "llm")["use"] == "polis.plugins.llm_scripted"
    assert h.settings["llm"]["model"] == "m1"
    assert h.workspace == str(tmp_path)


@pytest.mark.parametrize("argv", [[], ["bogus"], ["run"], ["--patch", "broken", "plugins"],
                                  ["--set", "novalue", "plugins"], ["run", "x", "--max-steps", "many"],
                                  ["sessions"], ["plugins", "--nope"]])
def test_bad_args_exit_2(argv, capsys):
    code = cli.main(argv, harness_factory=factory())
    assert code == 2
    assert fx.STATE["started"] == 0


def test_help_exits_0(capsys):
    assert cli.main(["--help"]) == 0
    assert "swarm" in capsys.readouterr().out


# -- sessions / plugins / swarm / web ------------------------------------------------

def test_sessions_list_and_show(capsys):
    code, out, err = run_cli(["--json", "run", "use a tool"], capsys)
    sid = json.loads(out)["session_id"]
    reuse = None

    code, out, err = run_cli(["sessions", "list"], capsys, reuse)
    assert code == 0 and sid in out and "general" in out
    code, out, err = run_cli(["--json", "sessions", "list"], capsys, reuse)
    assert [r["id"] for r in json.loads(out)] == [sid]
    code, out, err = run_cli(["sessions", "show", sid], capsys, reuse)
    assert code == 0
    assert "[user] use a tool" in out and '→ echo(text="hi")' in out and "[tool echo] hi" in out
    code, out, err = run_cli(["sessions", "show", sid, "--events"], capsys, reuse)
    assert "message/user" in out and "message/tool" in out
    code, out, err = run_cli(["--json", "sessions", "show", sid, "--events"], capsys, reuse)
    assert [e["type"] for e in json.loads(out)["events"]][0] == "message/user"
    code, out, err = run_cli(["sessions", "show", "ses_missing"], capsys, reuse)
    assert code == 1 and "no session" in err


def test_plugins_lists_rows_and_services(capsys):
    code, out, err = run_cli(["plugins"], capsys)
    assert code == 0
    assert FIX in out and "llm, sessions, tools, agents" in out
    assert "services: agents, llm, sessions, tools" in out
    code, out, err = run_cli(["--json", "plugins"], capsys)
    data = json.loads(out)
    assert data["plugins"][0] == {"id": "fakes", "module": FIX, "loaded": True,
                                  "provides": ["llm", "sessions", "tools", "agents"]}


def test_swarm_runs_orchestrator(capsys, tmp_path):
    fac = factory({"id": "orchestrator", "use": f"{FIX}:OrchestratorPlugin"})
    code, out, err = run_cli(["swarm", "reconcile", "March", "--workers", "4"], capsys, fac)
    assert code == 0
    assert fx.STATE["orchestrator_calls"] == [{"goal": "reconcile March", "workers": 4, "tasks": None}]
    assert "status: completed" in out and "id=t0" in out
    tf = tmp_path / "tasks.json"
    tf.write_text(json.dumps({"tasks": [{"id": "a"}, {"id": "b"}]}))
    code, out, err = run_cli(["--json", "swarm", "g", "--task-file", str(tf)], capsys, fac)
    assert code == 0 and len(json.loads(out)["tasks"]) == 2
    tf.write_text("[1, 2]")
    code, out, err = run_cli(["swarm", "g", "--task-file", str(tf)], capsys, fac)
    assert code == 2 and "task file" in err


def test_swarm_without_orchestrator(capsys):
    code, out, err = run_cli(["swarm", "g"], capsys)
    assert code == 1 and "no orchestrator" in err


def test_web(capsys):
    code, out, err = run_cli(["web", "--port", "8123"], capsys, factory({"id": "web", "use": f"{FIX}:WebPlugin"}))
    assert code == 0 and "http://127.0.0.1:9999/" in out
    assert fx.STATE["served"] == [8123]
    assert fx.STATE["settings"]["web"] == {"port": 8123}
    code, out, err = run_cli(["web"], capsys)
    assert code == 1 and "no web service" in err


@pytest.mark.skipif(os.name != "posix", reason="needs SIGINT")
def test_web_start_then_ctrl_c(capsys):
    fac = factory({"id": "web", "use": f"{FIX}:StartableWebPlugin"})
    code, out, err = run_cli(["web", "--port", "7777"], capsys, fac)
    assert code == 0
    assert "http://127.0.0.1:7777/?token=t" in out and "stopped" in out
    assert fx.STATE["served"] == ["start"] and fx.STATE["stopped"] == 1


def test_demo_delegates(monkeypatch, capsys):
    import polis.demo
    calls = []

    def fake_main(argv=None):
        calls.append(argv)
        sys.exit(0)
    monkeypatch.setattr(polis.demo, "main", fake_main)
    assert cli.main(["demo", "--naive", "--workers", "2"]) == 0
    assert calls == [["--naive", "--workers", "2"]]


# -- chat ---------------------------------------------------------------------------

def test_chat_repl(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hello\n/cost\n/new\nuse a tool\n/sessions\n/what\n/exit\nignored\n"))
    code, out, err = run_cli(["chat"], capsys)
    assert code == 0
    assert "echo: hello" in out
    assert "tokens in 10" in out
    assert "new session ses_" in out
    assert "used echo: hi" in out
    assert out.count("ses_") >= 4
    assert "unknown command /what" in out
    assert "ignored" not in out
    assert fx.STATE["stopped"] == 1


def test_chat_resume_and_eof(monkeypatch, capsys):
    code, out, err = run_cli(["--json", "run", "first"], capsys)
    sid = json.loads(out)["session_id"]
    monkeypatch.setattr(sys, "stdin", io.StringIO("second\n"))  # then EOF
    code, out, err = run_cli(["chat", "--resume", sid], capsys)
    assert code == 0 and f"session {sid}" in out and "echo: second" in out
    assert [m.content for m in fx.STATE["sessions"][sid].messages() if m.role == "user"] == ["first", "second"]
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    code, out, err = run_cli(["chat", "--resume", "ses_missing"], capsys)
    assert code == 1 and "cannot open session" in err


@pytest.mark.skipif(os.name != "posix", reason="needs SIGINT")
def test_chat_ctrl_c_cancels_turn_and_keeps_repl(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("hang\n/new\nstill here\n/exit\n"))
    code, out, err = run_cli(["chat"], capsys)
    assert code == 0
    assert "(cancelled)" in err and fx.STATE["cancelled"] == 1
    assert "echo: still here" in out
    assert fx.STATE["stopped"] == 1
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


# -- rendering and approval ---------------------------------------------------------

def test_renderer_live_stream_not_printed_twice():
    out, err = io.StringIO(), io.StringIO()
    r = cli.Renderer(out, err, live=True)
    r.watch("ses_a")
    r.on_stream(StreamChunk(text="Hel"), {"session_id": "ses_a"})
    r.on_stream(StreamChunk(text="lo"), {"session_id": "ses_a"})
    r.on_stream(StreamChunk(text="other"), {"session_id": "ses_b"})  # not ours
    r.final("Hello")
    assert out.getvalue() == "Hello\n"
    r.on_event(SessionEvent(EV_ASSISTANT, {"tool_calls": [{"name": "read", "arguments": {"path": "x" * 200}}]},
                            "ses_a"))
    r.on_event(SessionEvent(EV_TOOL_RESULT, {"content": "y" * 1300, "is_error": False}, "ses_a"))
    r.on_event(SessionEvent(EV_TOOL_RESULT, {"content": "z", "is_error": False}, "ses_b"))
    lines = err.getvalue().splitlines()
    assert lines[0].startswith('→ read(path="xxx') and lines[0].endswith("…)") and len(lines[0]) < 100
    assert lines[1] == "← ok 1.3KB" and len(lines) == 2


def test_renderer_verbose_shows_other_sessions():
    err = io.StringIO()
    r = cli.Renderer(io.StringIO(), err, live=False, verbose=1)
    r.watch("ses_a")
    r.on_event(SessionEvent(EV_TOOL_RESULT, {"content": "e", "is_error": True}, "ses_child123"))
    assert err.getvalue() == "[ild123] ← error e\n"


def test_asker_answers():
    async def scenario(answers):
        it = iter(answers)
        written = []

        async def read(prompt):
            written.append(prompt)
            return next(it, None)
        ask = cli.make_asker(read, written.append)
        d = await ask(ApprovalRequest("shell", {"cmd": "ls -la"}, "exec"))
        return d, "".join(written)

    d, text = asyncio.run(scenario(["y"]))
    assert d.verdict == "allow" and "shell (exec)" in text and 'cmd="ls -la"' in text
    d, _ = asyncio.run(scenario(["maybe", "a"]))
    assert d.verdict == "allow" and d.by == "always"
    d, _ = asyncio.run(scenario(["n"]))
    assert d.verdict == "deny"
    d, _ = asyncio.run(scenario([]))  # EOF
    assert d.verdict == "deny"


def test_asker_not_installed_when_unattended_or_yes(monkeypatch):
    class FakeApproval:
        asker = None

        def set_asker(self, fn):
            self.asker = fn
            return lambda: None

    class TTY(io.StringIO):
        def isatty(self):
            return True

    async def scenario(argv, stdin):
        monkeypatch.setattr(sys, "stdin", stdin)
        h = factory()(cli.parse_args(argv))
        await h.start()
        ap = FakeApproval()
        h.ctx.provide("approval", ap)
        cli.install_asker(h, cli.parse_args(argv))
        await h.stop()
        return ap.asker

    assert asyncio.run(scenario(["plugins"], io.StringIO())) is None
    assert asyncio.run(scenario(["--yes", "plugins"], TTY())) is None
    assert asyncio.run(scenario(["plugins"], TTY())) is not None


def test_human_size():
    assert cli.human_size(10) == "10B"
    assert cli.human_size(1229) == "1.2KB"
    assert cli.human_size(3 * 1024 * 1024) == "3.0MB"


# -- version, banner, mascot ----------------------------------------------------------

def test_version_command_and_flag(capsys):
    import platform
    from polis import __version__
    for argv in (["version"], ["--version"]):
        code, out, err = run_cli(argv, capsys)
        assert code == 0
        assert out.splitlines()[0] == f"polis {__version__}"
        assert f"python {platform.python_version()}" in out and "profile headless" in out
        assert "\x1b[" not in out  # not a terminal: no banner, no colour
    assert fx.STATE["started"] == 0  # no harness started, no model called


def test_version_short(capsys):
    from polis import __version__
    for argv in (["version", "--short"], ["--version", "--short"]):
        code, out, err = run_cli(argv, capsys)
        assert code == 0 and out == f"{__version__}\n"


def test_version_json_lists_plugins_without_starting(capsys):
    from polis import __version__
    code, out, err = run_cli(["--json", "version"], capsys,
                             factory({"id": "orchestrator", "use": f"{FIX}:OrchestratorPlugin"}))
    assert code == 0
    data = json.loads(out)
    assert data["version"] == __version__ and data["python"]
    assert [p["id"] for p in data["plugins"]] == ["fakes", "orchestrator"]
    assert fx.STATE["started"] == 0
    code, out, err = run_cli(["--version", "--json"], capsys)
    assert json.loads(out)["plugins"][0] == {"id": "fakes", "module": FIX}


def test_version_banner_on_a_tty(monkeypatch, capsys):
    class TTY(io.StringIO):
        def isatty(self):
            return True
    buf = TTY()
    monkeypatch.setattr(sys, "stdout", buf)
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli.main(["version"], harness_factory=factory()) == 0
    text = buf.getvalue()
    assert "agents that coordinate, remember, and keep their word" in text and "polis " in text


def test_no_command_prints_banner_and_help(capsys):
    code, out, err = run_cli([], capsys)
    assert code == 2
    assert "agents that coordinate, remember, and keep their word" in out
    assert "usage: polis" in out and "lex" in out and "mascot" in out
    assert fx.STATE["started"] == 0


def test_mascot_command_writes_png_and_svg(tmp_path, capsys):
    from tests.plugins.test_mascot import decode_png
    png, svg = tmp_path / "a" / "owl.png", tmp_path / "owl.svg"
    code, out, err = run_cli(["mascot", "--png", str(png), "--svg", str(svg), "--scale", "3"], capsys)
    assert code == 0 and f"wrote {png}" in out and f"wrote {svg}" in out
    data = png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR" and struct_unpack_size(data) == (60, 60)
    w, h, rows = decode_png(data)
    assert len(rows) * len(rows[0]) == 60 * 60
    assert svg.read_text().count("<rect") > 100 and "crispEdges" in svg.read_text()
    assert fx.STATE["started"] == 0


def struct_unpack_size(data: bytes) -> tuple[int, int]:
    import struct
    return struct.unpack(">II", data[16:24])


def test_mascot_command_prints_plain_owl(capsys):
    code, out, err = run_cli(["mascot"], capsys)
    assert code == 0 and "\x1b[" not in out and "####" in out
    code, out, err = run_cli(["mascot", "--banner", "--no-color"], capsys)
    assert code == 0 and "keep their word" in out
    code, out, err = run_cli(["--json", "mascot"], capsys)
    data = json.loads(out)
    assert data["name"] == "Glaux" and len(data["sprite"]) == data["height"] == 20
    code, out, err = run_cli(["mascot", "--scale", "0"], capsys)
    assert code == 2


def test_lex_without_service_exits_2(capsys):
    code, out, err = run_cli(["lex", "list"], capsys)
    assert code == 2 and "lex service is not loaded" in err
    assert fx.STATE["stopped"] == 1
