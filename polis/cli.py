"""The ``polis`` command line.

    polis run "fix the failing test"            # one agent, streamed
    polis --json run "summarise README.md"      # the AgentResult as JSON
    polis chat [--resume SESSION_ID]            # a REPL on one agent
    polis sessions list | show ID [--events]
    polis plugins                               # loaded rows and services
    polis swarm "reconcile March" --workers 32  # planner -> board -> workers
    polis web [--port 8765]
    polis demo [--naive ...]                    # the process-level crash demo
    polis version [--short] | polis --version   # version, python, profile (+ plugins with --json)
    polis mascot [--png PATH] [--svg PATH]      # Glaux, the Polis owl (polis.mascot)

Lex, the shared business definitions (docs/LEX.md; needs the ``lex`` service)::

    polis lex list [--domain D] [--kind K] [--tier T] [--all]
    polis lex search QUERY [-k N]
    polis lex show KEY [--version V] [--history]
    polis lex eval KEY --input JSON|@FILE [--version V]
    polis lex propose FILE.json [--rationale TEXT]       # author human:<os user>
    polis lex queue
    polis lex approve KEY VERSION [--note TEXT]          # steward human:<os user>; prints the impact
    polis lex reject KEY VERSION --reason TEXT
    polis lex impact KEY OLD NEW [--reopen]
    polis lex lineage KEY
    polis lex export [--domain D] [-o FILE]
    polis lex import FILE
    polis lex seed PACK                                  # polis.lex.packs.<PACK>.seed

``polis`` with no command prints the banner and the help (exit 2).

Global options may come before or after the command::

    --profile NAME        bundle profile (default "headless"; see polis.bundles)
    --patch ID=MODULE     replace or add a plugin row (MODULE[:attr]); ID=off disables it
    --set KEY=VALUE       dotted settings, VALUE parsed as JSON when it parses
    --model NAME          shorthand for --set llm.model=NAME
    --workspace DIR       directory tools work in
    --yes                 full-auto approvals (settings approval.default_preset)
    --json                machine-readable output
    -v                    more output (repeat for debug logging)

``main(argv, harness_factory)`` returns the exit code: 0 on success, 1 when
the run did not complete or an error occurred, 2 for bad arguments, 130 when
interrupted. ``harness_factory(args) -> Harness`` lets tests inject a
harness; the default is :func:`default_harness_factory`. The harness is
always stopped, also on Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import getpass
import importlib
import inspect
import json
import logging
import os
import platform
import signal
import sys
import threading
import time
from typing import Any, Awaitable, Callable, Optional, TextIO

from .kernel import Harness
from .kernel.types import (EV_ASSISTANT, EV_TOOL_RESULT, AgentResult, AgentSpec, ApprovalRequest,
                           Decision, SessionEvent)

HarnessFactory = Callable[[argparse.Namespace], Harness]
ReadLine = Callable[[str], Awaitable[Optional[str]]]

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130

# (dest, kind): kind "list" options are concatenated when given both before
# and after the command; "scalar" options given after the command win.
_GLOBALS: list[tuple[str, str]] = [
    ("profile", "scalar"), ("patch", "list"), ("set", "list"), ("model", "scalar"),
    ("workspace", "scalar"), ("yes", "flag"), ("json", "flag"), ("verbose", "count"),
]
_SUB = "_sub_"


# -- argument parsing ---------------------------------------------------------

def parse_patch(text: str) -> dict:
    """``ID=MODULE[:attr]`` -> a patch row; ``ID=off`` -> a disable row."""
    pid, sep, use = text.partition("=")
    pid, use = pid.strip(), use.strip()
    if not sep or not pid or not use:
        raise argparse.ArgumentTypeError(f"expected ID=MODULE[:attr] or ID=off, got {text!r}")
    if use.lower() in ("off", "disable", "disabled", "none"):
        return {"id": pid, "disable": True}
    mod, _, attr = use.partition(":")
    if not mod or any(not part.isidentifier() for part in mod.split(".")) or (attr and not attr.isidentifier()):
        raise argparse.ArgumentTypeError(f"not a module path: {use!r}")
    return {"id": pid, "use": use}


def parse_set(text: str) -> tuple[str, Any]:
    """``a.b.c=VALUE`` -> ``("a.b.c", value)``; VALUE is JSON when it parses."""
    key, sep, raw = text.partition("=")
    key = key.strip()
    if not sep or not key or any(not p for p in key.split(".")):
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE with a dotted key, got {text!r}")
    try:
        value: Any = json.loads(raw)
    except ValueError:
        value = raw
    return key, value


def set_dotted(table: dict, key: str, value: Any) -> dict:
    parts = key.split(".")
    node = table
    for p in parts[:-1]:
        nxt = node.get(p)
        if not isinstance(nxt, dict):
            nxt = node[p] = {}
        node = nxt
    node[parts[-1]] = value
    return table


def build_settings(args: argparse.Namespace) -> dict:
    """The settings table from ``--set``, ``--model``, ``--yes`` and command options."""
    settings: dict = {}
    for key, value in getattr(args, "set", None) or []:
        set_dotted(settings, key, value)
    if getattr(args, "model", None):
        set_dotted(settings, "llm.model", args.model)
    if getattr(args, "yes", False):
        set_dotted(settings, "approval.default_preset", "full-auto")
    if getattr(args, "command", None) == "web" and getattr(args, "port", None) is not None:
        set_dotted(settings, "web.port", args.port)
    return settings


def default_harness_factory(args: argparse.Namespace) -> Harness:
    patches = [list(args.patch)] if args.patch else []
    h = Harness.from_profile(args.profile, patches=patches, settings=build_settings(args),
                             workspace=args.workspace)
    if args.command in ("run", "chat") and not args.json and _isatty(sys.stdout):
        # stream tokens to the terminal (the stock agent loop streams only on request)
        for row in h.rows:
            if row.get("use") == "polis.plugins.agent_loop":
                cfg = dict(row.get("config") or {})
                cfg.setdefault("stream", True)
                row["config"] = cfg
    return h


def _isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _add_globals(p: argparse.ArgumentParser, sub: bool) -> None:
    def kw(dest: str, default: Any) -> dict:
        return {"dest": (_SUB + dest) if sub else dest,
                "default": argparse.SUPPRESS if sub else default}
    g = p.add_argument_group("global options")
    g.add_argument("--profile", metavar="NAME", help="bundle profile (default: headless)",
                   **kw("profile", "headless"))
    g.add_argument("--patch", metavar="ID=MODULE", action="append", type=parse_patch,
                   help="replace/add a plugin row (MODULE[:attr]), or ID=off", **kw("patch", []))
    g.add_argument("--set", metavar="KEY=VALUE", action="append", type=parse_set,
                   help="dotted setting, JSON value", **kw("set", []))
    g.add_argument("--model", metavar="NAME", help="model name (llm.model)", **kw("model", None))
    g.add_argument("--workspace", metavar="DIR", help="directory tools work in", **kw("workspace", None))
    g.add_argument("--yes", "-y", action="store_true", help="full-auto approvals", **kw("yes", False))
    g.add_argument("--json", action="store_true", help="machine-readable output", **kw("json", False))
    g.add_argument("-v", "--verbose", action="count", help="more output", **kw("verbose", 0))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="polis", description="Polis: a plugin-first agent harness")
    _add_globals(ap, sub=False)
    ap.add_argument("--version", dest="show_version", action="store_true",
                    help="print the version and exit (same as `polis version`)")
    ap.add_argument("--short", dest="short", action="store_true", default=False, help=argparse.SUPPRESS)
    sp = ap.add_subparsers(dest="command", metavar="COMMAND")
    sp.required = False  # no command: banner + help, exit 2 (see main)

    def cmd(name: str, help: str, **kw: Any) -> argparse.ArgumentParser:
        p = sp.add_parser(name, help=help, description=help, **kw)
        if kw.get("add_help", True):
            _add_globals(p, sub=True)
        return p

    p = cmd("run", "run one agent on a prompt")
    p.add_argument("prompt", nargs="+", help="the task (words are joined)")
    p.add_argument("--agent", default="general", metavar="PRESET", help="agent preset (default: general)")
    p.add_argument("--max-steps", type=int, default=None, metavar="N")

    p = cmd("chat", "interactive chat with one agent")
    p.add_argument("--agent", default="general", metavar="PRESET")
    p.add_argument("--resume", default=None, metavar="SESSION_ID", help="continue a session")
    p.add_argument("--max-steps", type=int, default=None, metavar="N")

    p = cmd("sessions", "list or show sessions")
    ssp = p.add_subparsers(dest="sessions_command", metavar="ACTION")
    ssp.required = True
    lp = ssp.add_parser("list", help="list sessions")
    lp.add_argument("--parent", default=None, metavar="SESSION_ID", help="only children of this session")
    sh = ssp.add_parser("show", help="show one session")
    sh.add_argument("id", metavar="ID")
    sh.add_argument("--events", action="store_true", help="the raw event log, not the messages")

    cmd("plugins", "list loaded plugins and provided services")

    p = cmd("swarm", "plan a goal on the board and run N workers")
    p.add_argument("goal", nargs="+")
    p.add_argument("--workers", type=int, default=8, metavar="N")
    p.add_argument("--task-file", default=None, metavar="TASKS.json",
                   help="pre-planned tasks: a JSON list (or {\"tasks\": [...]})")
    p.add_argument("--planner", default="planner", metavar="PRESET")
    p.add_argument("--worker", default="worker", metavar="PRESET")

    p = cmd("web", "serve the web UI")
    p.add_argument("--port", type=int, default=None, metavar="N")

    cmd("demo", "the process-level crash and freeze demo (polis.demo)", add_help=False)

    p = cmd("version", "print the version, python and profile")
    p.add_argument("--short", action="store_true", default=argparse.SUPPRESS,
                   help="only the version string")

    p = cmd("mascot", "show Glaux, the Polis owl; write it as PNG or SVG")
    p.add_argument("--png", default=None, metavar="PATH", help="write a PNG (transparent background)")
    p.add_argument("--svg", default=None, metavar="PATH", help="write an SVG (one rect per pixel)")
    p.add_argument("--scale", type=int, default=16, metavar="N", help="PNG/SVG pixels per sprite pixel")
    p.add_argument("--banner", action="store_true", help="the owl with the wordmark and tagline")
    p.add_argument("--no-color", dest="no_color", action="store_true", help="plain ASCII")

    _add_lex_parser(cmd)

    p = cmd("studio", "Polis Studio: the backend of the no-code web app (docs/STUDIO_API.md)")
    ssp = p.add_subparsers(dest="studio_command", metavar="ACTION")
    from .studio.server import add_arguments as _studio_args
    _studio_args(ssp.add_parser("serve", help="serve the Studio HTTP API (default 127.0.0.1:8080)"))
    return ap


def _add_lex_parser(cmd: Callable[..., argparse.ArgumentParser]) -> None:
    p = cmd("lex", "shared business definitions: list, search, eval, propose, review (docs/LEX.md)")
    lsp = p.add_subparsers(dest="lex_command", metavar="ACTION")
    lsp.required = True

    q = lsp.add_parser("list", help="definitions, latest version per key")
    q.add_argument("--domain", default=None, metavar="D")
    q.add_argument("--kind", default=None, metavar="K")
    q.add_argument("--tier", default=None, metavar="T", help="learned | verified | governed (or bronze/silver/gold)")
    q.add_argument("--all", action="store_true", help="every status, not only active")

    q = lsp.add_parser("search", help="search definitions (BM25, tier and outcome boosted)")
    q.add_argument("query", nargs="+")
    q.add_argument("-k", type=int, default=10, metavar="N", help="how many (default 10)")

    q = lsp.add_parser("show", help="one definition")
    q.add_argument("key")
    q.add_argument("--version", dest="def_version", type=int, default=None, metavar="V")
    q.add_argument("--history", action="store_true", help="every version of the key")

    q = lsp.add_parser("eval", help="evaluate a definition on an input")
    q.add_argument("key")
    q.add_argument("--input", required=True, metavar="JSON", help="the environment as JSON, or @FILE")
    q.add_argument("--version", dest="def_version", type=int, default=None, metavar="V")

    q = lsp.add_parser("propose", help="propose a definition from a JSON file (runs the checks)")
    q.add_argument("file", metavar="FILE.json")
    q.add_argument("--rationale", default="", metavar="TEXT")

    lsp.add_parser("queue", help="proposals waiting for a steward")

    q = lsp.add_parser("approve", help="approve a proposal as a steward; prints the impact")
    q.add_argument("key")
    q.add_argument("version", type=int)
    q.add_argument("--note", default="", metavar="TEXT")
    q.add_argument("--force", action="store_true", help="approve even when the checks fail")

    q = lsp.add_parser("reject", help="reject a proposal as a steward")
    q.add_argument("key")
    q.add_argument("version", type=int)
    q.add_argument("--reason", required=True, metavar="TEXT")

    q = lsp.add_parser("impact", help="what changes between two versions")
    q.add_argument("key")
    q.add_argument("old", type=int)
    q.add_argument("new", type=int)
    q.add_argument("--reopen", action="store_true", help="send tasks that used OLD back for re-verification")

    q = lsp.add_parser("lineage", help="sources, dependencies and dependants of a definition")
    q.add_argument("key")

    q = lsp.add_parser("export", help="definitions as JSON")
    q.add_argument("--domain", default=None, metavar="D")
    q.add_argument("-o", "--output", default=None, metavar="FILE")

    q = lsp.add_parser("import", help="import definitions exported as JSON")
    q.add_argument("file")
    q.add_argument("--status", default=None, help="status for imported versions (store default)")
    q.add_argument("--tier", default=None, help="tier for imported versions (store default)")

    q = lsp.add_parser("seed", help="seed a definition pack (polis.lex.packs.<PACK>)")
    q.add_argument("pack")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse argv; raises SystemExit(2) on bad arguments (argparse)."""
    ap = build_parser()
    args, extra = ap.parse_known_args(argv)
    for dest, kind in _GLOBALS:
        sdest = _SUB + dest
        if not hasattr(args, sdest):
            continue
        sval = getattr(args, sdest)
        delattr(args, sdest)
        if kind == "list":
            setattr(args, dest, list(getattr(args, dest) or []) + list(sval or []))
        elif kind == "flag":
            setattr(args, dest, bool(getattr(args, dest)) or bool(sval))
        elif kind == "count":
            setattr(args, dest, int(getattr(args, dest) or 0) + int(sval or 0))
        else:
            setattr(args, dest, sval)
    if args.command == "demo":
        args.demo_args = extra
    elif extra:
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    return args


# -- output -------------------------------------------------------------------

def human_size(n: int) -> str:
    if n < 1024:
        return f"{n}B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f}KB"
    return f"{n / (1024 * 1024):.1f}MB"


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def format_args(args: dict, limit: int = 80) -> str:
    parts = []
    for k, v in (args or {}).items():
        try:
            vs = json.dumps(v, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            vs = repr(v)
        parts.append(f"{k}={vs}")
    return _short(", ".join(parts), limit)


def to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "to_dict"):
        try:
            return to_jsonable(obj.to_dict())
        except Exception:  # pragma: no cover - defensive
            pass
    return str(obj)


def dump_json(obj: Any, out: Optional[TextIO] = None) -> None:
    out = out or sys.stdout
    out.write(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False) + "\n")
    out.flush()


class Renderer:
    """Turns ``llm/stream`` chunks and ``session/event``s into terminal lines.

    Text deltas go to ``out`` only when ``live`` (stdout is a terminal);
    tool lines go to ``err``. ``sessions`` limits output to those session
    ids (None = all; other sessions are shown with a prefix when verbose)."""

    def __init__(self, out: TextIO, err: TextIO, live: bool, verbose: int = 0,
                 quiet: bool = False) -> None:
        self.out, self.err = out, err
        self.live, self.verbose, self.quiet = live, verbose, quiet
        self.sessions: set[str] = set()
        self.turn_text = ""      # text streamed since the last tool line
        self._mid_line = False

    def watch(self, session_id: str) -> None:
        self.sessions.add(session_id)

    def _mine(self, session_id: Optional[str]) -> Optional[bool]:
        if not session_id or not self.sessions:
            return True
        if session_id in self.sessions:
            return True
        return False if self.verbose else None

    def _end_line(self) -> None:
        if self._mid_line:
            self.out.write("\n")
            self.out.flush()
            self._mid_line = False

    def on_stream(self, chunk: Any, meta: Any = None, *_: Any) -> None:
        if self.quiet:
            return
        sid = (meta or {}).get("session_id") if isinstance(meta, dict) else None
        if self._mine(sid) is not True:
            return
        text = getattr(chunk, "text", "") or ""
        if text:
            self.turn_text += text
            if self.live:
                self.out.write(text)
                self.out.flush()
                self._mid_line = not text.endswith("\n")

    def on_event(self, ev: Any, *_: Any) -> None:
        if self.quiet or not isinstance(ev, SessionEvent):
            return
        mine = self._mine(ev.session_id)
        if mine is None:
            return
        prefix = "" if mine else f"[{ev.session_id[-6:]}] "
        if ev.type == EV_ASSISTANT:
            for c in ev.data.get("tool_calls") or []:
                self.tool_line(f"{prefix}→ {c.get('name')}({format_args(c.get('arguments') or {})})")
        elif ev.type == EV_TOOL_RESULT:
            content = ev.data.get("content") or ""
            if ev.data.get("is_error"):
                first = content.strip().splitlines()[0] if content.strip() else ""
                self.tool_line(f"{prefix}← error {_short(first, 100)}")
            else:
                self.tool_line(f"{prefix}← ok {human_size(len(content.encode('utf-8')))}")

    def tool_line(self, line: str) -> None:
        self._end_line()
        self.turn_text = ""
        self.err.write(line + "\n")
        self.err.flush()

    def final(self, output: str) -> None:
        """Print the final output unless it was already streamed live."""
        if self.live and self.turn_text.strip() and self.turn_text.strip() == (output or "").strip():
            self._end_line()
        else:
            self._end_line()
            if output:
                self.out.write(output if output.endswith("\n") else output + "\n")
                self.out.flush()
        self.turn_text = ""

    def attach(self, h: Harness) -> list[Callable[[], Any]]:
        return [h.ctx.on("llm/stream", self.on_stream), h.ctx.on("session/event", self.on_event)]


# -- input and approvals ------------------------------------------------------

async def read_line(prompt: str = "", out: Optional[TextIO] = None) -> Optional[str]:
    """Read one line from stdin in a daemon thread (so an abandoned read never
    blocks exit). Returns None at end of input."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()
    stream = out or sys.stdout

    def reader() -> None:
        try:
            if prompt:
                stream.write(prompt)
                stream.flush()
            line = sys.stdin.readline()
            res: Optional[str] = line.rstrip("\r\n") if line else None
        except (EOFError, OSError, ValueError):
            res = None
        if not loop.is_closed():
            loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(res))

    threading.Thread(target=reader, name="polis-input", daemon=True).start()
    return await fut


def make_asker(read: ReadLine, write: Callable[[str], None]) -> Callable[[ApprovalRequest], Awaitable[Decision]]:
    """An approval asker for ``approval.set_asker``: shows the tool, its
    permission and arguments and asks [y]es / [n]o / [a]lways."""

    async def ask(req: ApprovalRequest) -> Decision:
        tool = getattr(req, "tool", "?")
        perm = getattr(req, "permission", "?")
        write(f"\n? allow {tool} ({perm})"
              + (f" — {req.reason}" if getattr(req, "reason", "") else "") + "\n")
        write(f"  {format_args(getattr(req, 'arguments', {}) or {}, 300)}\n")
        while True:
            ans = await read("  [y]es / [n]o / [a]lways: ")
            a = (ans or "").strip().lower()
            if ans is None or a in ("n", "no", ""):
                return Decision("deny", "denied at the prompt", "cli")
            if a in ("y", "yes"):
                return Decision("allow", "allowed at the prompt", "cli")
            if a in ("a", "always"):
                return Decision("allow", "always allowed at the prompt", "always")
            write("  please answer y, n or a\n")

    return ask


def install_asker(h: Harness, args: argparse.Namespace) -> None:
    approval = h.ctx.get("approval")
    if approval is None or not hasattr(approval, "set_asker") or args.yes:
        return
    if args.command == "web":
        return  # the web UI answers approvals itself
    if not _isatty(sys.stdin):
        return  # unattended: the approval plugin denies "ask"

    def write(s: str) -> None:
        sys.stderr.write(s)
        sys.stderr.flush()

    undo = approval.set_asker(make_asker(lambda p: read_line(p, sys.stderr), write))
    if callable(undo):
        h.ctx.effect(undo)


# -- helpers ------------------------------------------------------------------

class UsageError(Exception):
    """Bad input found after parsing (unknown preset, bad task file): exit 2."""


def resolve_spec(h: Harness, preset: str, max_steps: Optional[int] = None) -> AgentSpec:
    agents = h.ctx.require("agents")
    presets = {}
    try:
        presets = dict(agents.presets() or {})
    except Exception:  # an agents service without presets
        presets = {}
    if preset in presets:
        spec = dataclasses.replace(presets[preset])
    elif not presets:
        spec = AgentSpec(name=preset)
    else:
        raise UsageError(f"unknown agent preset {preset!r}; have {', '.join(sorted(presets))}")
    if max_steps is not None:
        spec.max_steps = max_steps
    return spec


async def run_agent(agent: Any, prompt: str, err: TextIO) -> tuple[Optional[AgentResult], bool]:
    """Run ``agent`` on ``prompt``; on cancellation (Ctrl-C) ask the agent to
    stop and give it a moment to finish cleanly. Returns (result, interrupted)."""
    task = asyncio.ensure_future(agent.run(prompt))
    try:
        return await asyncio.shield(task), False
    except asyncio.CancelledError:
        cur = asyncio.current_task()
        if cur is not None and hasattr(cur, "uncancel"):
            cur.uncancel()
        err.write("\n^C cancelling…\n")
        err.flush()
        try:
            agent.cancel()
        except Exception:
            pass
        try:
            return await asyncio.wait_for(task, timeout=5.0), True
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
            return None, True
        except Exception as e:  # the run failed while stopping
            err.write(f"polis: agent stopped with {type(e).__name__}: {e}\n")
            return None, True


def _usage_line(u: Any) -> str:
    if u is None:
        return "usage: n/a"
    return (f"tokens in {getattr(u, 'input_tokens', 0)} · out {getattr(u, 'output_tokens', 0)}"
            f" · cached {getattr(u, 'cached_tokens', 0)} · ${getattr(u, 'cost', 0.0):.4f}")


def _session_rows(h: Harness, parent: Optional[str] = None) -> list[dict]:
    return list(h.ctx.require("sessions").list(parent) if parent else h.ctx.require("sessions").list())


def _print_session_table(rows: list[dict], out: TextIO) -> None:
    if not rows:
        out.write("no sessions\n")
        return
    for r in rows:
        label = r.get("title") or r.get("agent") or ""
        parent = f"  ↳ {r['parent_session']}" if r.get("parent_session") else ""
        out.write(f"{r.get('id', '?')}  {_short(str(label), 50)}{parent}\n")


# -- commands -----------------------------------------------------------------

async def cmd_run(h: Harness, args: argparse.Namespace) -> int:
    out, err = sys.stdout, sys.stderr
    spec = resolve_spec(h, args.agent, args.max_steps)
    agent = h.ctx.agents.create(spec, workspace=h.workspace)
    r = Renderer(out, err, live=(not args.json) and _isatty(out), verbose=args.verbose,
                 quiet=args.json and not args.verbose)
    r.watch(agent.session.id)
    for undo in r.attach(h):
        h.ctx.effect(undo)
    result, interrupted = await run_agent(agent, " ".join(args.prompt), err)
    if result is None:
        return EXIT_INTERRUPTED if interrupted else EXIT_FAIL
    if args.json:
        dump_json(result, out)
    else:
        r.final(result.output)
        if result.status != "completed":
            err.write(f"polis: run ended with status {result.status}"
                      + (f": {result.error}" if result.error else "") + "\n")
        if args.verbose:
            err.write(f"session {result.session_id} · {result.steps} steps · {_usage_line(result.usage)}\n")
    if interrupted:
        return EXIT_INTERRUPTED
    return EXIT_OK if result.status == "completed" else EXIT_FAIL


async def cmd_chat(h: Harness, args: argparse.Namespace) -> int:
    out, err = sys.stdout, sys.stderr
    spec = resolve_spec(h, args.agent, args.max_steps)
    session = None
    if args.resume:
        try:
            session = h.ctx.require("sessions").open(args.resume)
        except Exception as e:
            err.write(f"polis: cannot open session {args.resume}: {e}\n")
            return EXIT_FAIL
    agents = h.ctx.agents
    agent = agents.create(spec, session=session, workspace=h.workspace)
    r = Renderer(out, err, live=_isatty(out), verbose=args.verbose)
    r.watch(agent.session.id)
    for undo in r.attach(h):
        h.ctx.effect(undo)
    out.write(f"polis chat · agent {spec.name} · session {agent.session.id}\n"
              "type /help for commands, /exit to leave\n")
    out.flush()

    loop = asyncio.get_running_loop()
    turn: dict[str, Any] = {"task": None, "agent": agent}
    waiting: dict[str, Any] = {"fut": None}
    sigint_installed = False

    def on_sigint() -> None:
        t = turn["task"]
        if t is not None and not t.done():
            err.write("\n^C cancelling…\n")
            try:
                turn["agent"].cancel()
            except Exception:
                t.cancel()
        else:
            f = waiting["fut"]
            if f is not None and not f.done():
                f.cancel()

    if threading.current_thread() is threading.main_thread():
        try:
            loop.add_signal_handler(signal.SIGINT, on_sigint)
            sigint_installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        while True:
            waiting["fut"] = asyncio.ensure_future(read_line("you> ", out))
            try:
                line = await waiting["fut"]
            except asyncio.CancelledError:
                if asyncio.current_task() is not None and asyncio.current_task().cancelling():
                    raise
                out.write("\n")
                break
            if line is None:
                out.write("\n")
                break
            text = line.strip()
            if not text:
                continue
            if text.startswith("/"):
                c = text.split()[0].lower()
                if c in ("/exit", "/quit", "/q"):
                    break
                if c == "/help":
                    out.write("/cost  usage so far\n/sessions  list sessions\n/new  start a new session\n"
                              "/exit  leave\n")
                elif c == "/cost":
                    cost = h.ctx.get("cost")
                    a = turn["agent"]
                    u = None
                    if cost is not None and hasattr(cost, "total"):
                        try:
                            u = cost.total(a.id)
                        except Exception:
                            u = None
                    out.write(_usage_line(u if u is not None else getattr(a, "usage", None)) + "\n")
                    if cost is not None and hasattr(cost, "total"):
                        try:
                            out.write("harness " + _usage_line(cost.total()) + "\n")
                        except Exception:
                            pass
                elif c == "/sessions":
                    _print_session_table(_session_rows(h), out)
                elif c == "/new":
                    turn["agent"] = agents.create(dataclasses.replace(spec), workspace=h.workspace)
                    r.watch(turn["agent"].session.id)
                    out.write(f"new session {turn['agent'].session.id}\n")
                else:
                    out.write(f"unknown command {c}; try /help\n")
                out.flush()
                continue
            turn["task"] = asyncio.ensure_future(turn["agent"].run(text))
            try:
                result = await turn["task"]
            except asyncio.CancelledError:
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling():
                    try:
                        turn["agent"].cancel()
                    except Exception:
                        pass
                    raise
                out.write("(turn cancelled)\n")
                continue
            except Exception as e:
                err.write(f"polis: turn failed: {type(e).__name__}: {e}\n")
                continue
            finally:
                turn["task"] = None
            r.final(result.output)
            if result.status != "completed":
                err.write(f"({result.status}" + (f": {result.error}" if result.error else "") + ")\n")
            if result.status == "cancelled":
                # a cancelled agent may stay cancelled: continue the same
                # session with a fresh agent
                turn["agent"] = agents.create(dataclasses.replace(spec), session=turn["agent"].session,
                                              workspace=h.workspace)
    finally:
        if sigint_installed:
            loop.remove_signal_handler(signal.SIGINT)
    out.flush()
    return EXIT_OK


async def cmd_sessions(h: Harness, args: argparse.Namespace) -> int:
    out, err = sys.stdout, sys.stderr
    sessions = h.ctx.require("sessions")
    if args.sessions_command == "list":
        rows = _session_rows(h, args.parent)
        if args.json:
            dump_json(rows, out)
        else:
            _print_session_table(rows, out)
        return EXIT_OK
    try:
        s = sessions.open(args.id)
    except Exception as e:
        err.write(f"polis: no session {args.id}: {e}\n")
        return EXIT_FAIL
    if args.events:
        evs = s.events()
        if args.json:
            dump_json({"id": s.id, "meta": dict(s.meta), "events": [e.to_dict() for e in evs]}, out)
        else:
            out.write(f"session {s.id}\n")
            for e in evs:
                out.write(f"{e.seq:>5}  {e.type:<22} {_short(json.dumps(to_jsonable(e.data), ensure_ascii=False), 100)}\n")
        return EXIT_OK
    msgs = s.messages()
    if args.json:
        dump_json({"id": s.id, "meta": dict(s.meta), "messages": [m.to_dict() for m in msgs]}, out)
        return EXIT_OK
    out.write(f"session {s.id}\n")
    for k, v in dict(s.meta).items():
        out.write(f"  {k}: {_short(str(v), 100)}\n")
    for m in msgs:
        body = m.content
        if m.tool_calls:
            body = (body + " " if body else "") + " ".join(
                f"→ {c.name}({format_args(c.arguments, 60)})" for c in m.tool_calls)
        label = m.role if m.role != "tool" else f"tool {m.name or ''}".strip()
        out.write(f"[{label}] {_short(body, 300)}\n")
    return EXIT_OK


def plugin_rows(h: Harness) -> list[dict]:
    from .kernel.loader import resolve
    loaded = h.ctx.loaded()
    rows = []
    for row in h.rows:
        provides: list[str] = []
        try:
            plugin = resolve(row["use"]) if row.get("use") else None
            provides = list(getattr(plugin, "provides", ()) or ())
        except Exception:
            pass
        rows.append({"id": row["id"], "module": row.get("use", ""), "loaded": row["id"] in loaded,
                     "provides": provides})
    return rows


async def cmd_plugins(h: Harness, args: argparse.Namespace) -> int:
    out = sys.stdout
    rows = plugin_rows(h)
    services = sorted(h.ctx.services)
    if args.json:
        dump_json({"profile": args.profile, "plugins": rows, "services": services}, out)
        return EXIT_OK
    w = max([len(r["id"]) for r in rows] + [2])
    m = max([len(r["module"]) for r in rows] + [6])
    out.write(f"{'id':<{w}}  {'module':<{m}}  provides\n")
    for r in rows:
        mark = "" if r["loaded"] else "  (not loaded)"
        out.write(f"{r['id']:<{w}}  {r['module']:<{m}}  {', '.join(r['provides'])}{mark}\n")
    out.write(f"\nservices: {', '.join(services)}\n")
    return EXIT_OK


def load_tasks(path: str) -> list[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise UsageError(f"cannot read task file {path}: {e}") from None
    if isinstance(data, dict):
        data = data.get("tasks")
    if not isinstance(data, list) or not all(isinstance(t, dict) for t in data):
        raise UsageError(f"task file {path} must hold a JSON list of task objects (or {{\"tasks\": [...]}})")
    return data


def report_ok(report: Any) -> bool:
    if not isinstance(report, dict):
        return True
    if report.get("ok") is False or report.get("error"):
        return False
    status = report.get("status")
    return status in (None, "ok", "completed", "done", "success")


def print_report(report: Any, out: TextIO, indent: int = 0) -> None:
    pad = "  " * indent
    if isinstance(report, dict):
        for k, v in report.items():
            if isinstance(v, (dict, list)) and v:
                out.write(f"{pad}{k}:\n")
                print_report(v, out, indent + 1)
            else:
                out.write(f"{pad}{k}: {_short(str(v), 200)}\n")
    elif isinstance(report, list):
        for i, v in enumerate(report[:50]):
            if isinstance(v, dict):
                out.write(f"{pad}- " + _short(", ".join(f"{k}={v[k]}" for k in v), 200) + "\n")
            else:
                out.write(f"{pad}- {_short(str(v), 200)}\n")
        if len(report) > 50:
            out.write(f"{pad}… {len(report) - 50} more\n")
    else:
        out.write(f"{pad}{report}\n")


async def cmd_swarm(h: Harness, args: argparse.Namespace) -> int:
    out, err = sys.stdout, sys.stderr
    orch = h.ctx.get("orchestrator")
    if orch is None:
        err.write("polis: no orchestrator service in this profile (load polis.plugins.orchestrator)\n")
        return EXIT_FAIL
    tasks = load_tasks(args.task_file) if args.task_file else None
    if args.workers < 1:
        raise UsageError("--workers must be at least 1")
    r = Renderer(out, err, live=False, verbose=args.verbose, quiet=not args.verbose)
    for undo in r.attach(h):
        h.ctx.effect(undo)
    goal = " ".join(args.goal)
    run_task = asyncio.ensure_future(orch.run(goal, workers=args.workers, planner=args.planner,
                                              worker=args.worker, tasks=tasks))
    try:
        report = await asyncio.shield(run_task)
    except asyncio.CancelledError:
        cur = asyncio.current_task()
        if cur is not None and hasattr(cur, "uncancel"):
            cur.uncancel()
        err.write("\n^C stopping the swarm…\n")
        run_task.cancel()
        try:
            await asyncio.wait_for(run_task, timeout=5.0)
        except BaseException:
            pass
        return EXIT_INTERRUPTED
    if args.json:
        dump_json(report, out)
    else:
        print_report(report, out)
    return EXIT_OK if report_ok(report) else EXIT_FAIL


async def cmd_web(h: Harness, args: argparse.Namespace) -> int:
    out, err = sys.stdout, sys.stderr
    web = h.ctx.get("web")
    if web is None:
        err.write("polis: no web service in this profile (try --profile web)\n")
        return EXIT_FAIL
    kw = {"port": args.port} if args.port is not None else {}
    try:
        if hasattr(web, "serve_forever"):
            url = getattr(web, "url", None)
            if url:
                out.write(f"polis web on {url}  (Ctrl-C to stop)\n")
                out.flush()
            r = web.serve_forever(**kw)
            if asyncio.iscoroutine(r) or isinstance(r, asyncio.Future):
                await r
            return EXIT_OK
        url = None
        if hasattr(web, "start") and not getattr(web, "running", False):
            try:
                params = inspect.signature(web.start).parameters
            except (TypeError, ValueError):
                params = {}
            url = web.start(**(kw if "port" in params else {}))  # else port went via settings web.port
            if asyncio.iscoroutine(url):
                url = await url
        elif hasattr(web, "wait_started"):
            try:
                url = await web.wait_started()
            except Exception:
                url = None
        url = url if isinstance(url, str) and url else getattr(web, "url", None)
        out.write(f"polis web on {url or '(see web plugin settings)'}  (Ctrl-C to stop)\n")
        out.flush()
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        cur = asyncio.current_task()
        if cur is not None and hasattr(cur, "uncancel"):
            cur.uncancel()
        out.write("\nstopped\n")
    return EXIT_OK


# -- version and mascot (no harness start) --------------------------------------------

def _version() -> str:
    from . import __version__
    return __version__


def version_info(args: argparse.Namespace, factory: Optional[HarnessFactory] = None) -> dict:
    """``{"version", "python", "profile", "plugins"}``: the plugin rows of the
    profile, read from the harness the factory builds (it is not started, so
    no plugin runs and no model is called)."""
    info: dict[str, Any] = {"version": _version(), "python": platform.python_version(),
                            "profile": args.profile, "plugins": []}
    if factory is not None:
        try:
            h = factory(args)
            info["plugins"] = [{"id": r["id"], "module": r.get("use", "")}
                               for r in h.rows if not r.get("disable")]
        except Exception as e:
            info["error"] = f"{type(e).__name__}: {e}"
    return info


def cmd_version(args: argparse.Namespace, factory: Optional[HarnessFactory] = None) -> int:
    out = sys.stdout
    if args.json:
        dump_json(version_info(args, factory or default_harness_factory), out)
        return EXIT_OK
    if getattr(args, "short", False):
        out.write(_version() + "\n")
        return EXIT_OK
    if _isatty(out):
        from . import mascot
        out.write(mascot.banner(_version(), stream=out) + "\n")
    out.write(f"polis {_version()}\npython {platform.python_version()} ({platform.python_implementation()})\n"
              f"profile {args.profile}\n")
    out.flush()
    return EXIT_OK


def cmd_mascot(args: argparse.Namespace) -> int:
    from . import mascot
    out, err = sys.stdout, sys.stderr
    if args.scale < 1:
        err.write("polis: error: --scale must be at least 1\n")
        return EXIT_USAGE
    written = []
    try:
        if args.png:
            written.append(mascot.write_png(args.png, args.scale))
        if args.svg:
            written.append(mascot.write_svg(args.svg, args.scale))
    except OSError as e:
        err.write(f"polis: cannot write the mascot: {e}\n")
        return EXIT_FAIL
    if args.json:
        dump_json({"name": mascot.NAME, "width": mascot.WIDTH, "height": mascot.HEIGHT,
                   "sprite": mascot.SPRITE, "written": written}, out)
        return EXIT_OK
    if args.banner:
        out.write(mascot.banner(_version(), color=False if args.no_color else None, stream=out))
    elif not written:
        out.write(mascot.render_ansi(color=not args.no_color, stream=out))
    for path in written:
        out.write(f"wrote {path}\n")
    out.flush()
    return EXIT_OK


def print_banner_and_help(out: Optional[TextIO] = None) -> None:
    from . import mascot
    out = out or sys.stdout
    out.write(mascot.banner(_version(), stream=out) + "\n")
    out.write(build_parser().format_help())
    out.flush()


# -- lex ---------------------------------------------------------------------------------

TIER_ALIASES = {"bronze": "learned", "silver": "verified", "gold": "governed"}
TIER_BADGES = {"governed": ("gold", (232, 185, 35)), "verified": ("silver", (190, 198, 208)),
               "learned": ("bronze", (205, 127, 50))}
LEX_HINT = ("the lex service is not loaded in this profile; add it with "
            "--patch lex=polis.plugins.lex (or use a profile that has it)")


def _who() -> str:
    try:
        name = getpass.getuser()
    except Exception:
        name = os.environ.get("USER") or os.environ.get("USERNAME") or "unknown"
    return f"human:{name}"


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _vlen(s: str) -> int:
    n, i = 0, 0
    while i < len(s):
        if s[i] == "\x1b":
            j = s.find("m", i)
            i = len(s) if j < 0 else j + 1
            continue
        n += 1
        i += 1
    return n


class LexView:
    """Formatting for ``polis lex``: aligned tables, tier badges (coloured on
    a terminal unless NO_COLOR is set)."""

    def __init__(self, out: TextIO, color: bool) -> None:
        self.out, self.color = out, color

    def w(self, line: str = "") -> None:
        self.out.write(line + "\n")

    def style(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def badge(self, tier: Any) -> str:
        tier = str(tier or "")
        name, rgb = TIER_BADGES.get(tier, (tier or "?", (160, 160, 160)))
        if not self.color:
            return f"[{name}]"
        return f"\x1b[1;38;2;{rgb[0]};{rgb[1]};{rgb[2]}m● {name}\x1b[0m"

    def status(self, status: Any) -> str:
        status = str(status or "")
        code = {"active": "32", "proposed": "33", "rejected": "31", "deprecated": "2", "draft": "2"}.get(status)
        return self.style(status, code) if code else status

    def table(self, headers: list[str], rows: list[list[str]]) -> None:
        widths = [max([_vlen(h)] + [_vlen(r[i]) for r in rows]) for i, h in enumerate(headers)]

        def line(cells: list[str]) -> str:
            parts = [c + " " * (widths[i] - _vlen(c)) if i < len(cells) - 1 else c
                     for i, c in enumerate(cells)]
            return "  ".join(parts).rstrip()
        self.w(self.style(line(headers), "1") if self.color else line(headers))
        for r in rows:
            self.w(line(r))

    def defs(self, defs: list[Any], scores: Optional[list[float]] = None) -> None:
        headers = (["SCORE"] if scores is not None else []) + ["KEY", "KIND", "TIER", "V", "STATUS", "TITLE"]
        rows = []
        for i, d in enumerate(defs):
            row = [str(_field(d, "key", "")), str(_field(d, "kind", "")), self.badge(_field(d, "tier")),
                   str(_field(d, "version", "")), self.status(_field(d, "status")),
                   _short(str(_field(d, "title", "")), 60)]
            rows.append(([f"{scores[i]:.2f}"] if scores is not None else []) + row)
        self.table(headers, rows)

    def definition(self, d: Any, scores: Any = None) -> None:
        key, ver = _field(d, "key", ""), _field(d, "version", "")
        self.w(f"{self.style(f'{key}@{ver}', '1')}  {_field(d, 'title', '')}")
        self.w(f"  kind      {_field(d, 'kind', '')}")
        self.w(f"  tier      {self.badge(_field(d, 'tier'))} {_field(d, 'tier', '')}")
        self.w(f"  status    {self.status(_field(d, 'status'))}")
        self.w(f"  author    {_field(d, 'author', '') or '-'}")
        reviewed = _field(d, "reviewed_by") or []
        if reviewed:
            self.w(f"  reviewed  {', '.join(map(str, reviewed))}")
        created = _field(d, "created_at")
        if isinstance(created, (int, float)) and created:
            self.w(f"  created   {_when(created)}")
        for label, name in (("synonyms", "synonyms"), ("depends", "depends_on")):
            vals = _field(d, name) or []
            if vals:
                self.w(f"  {label:<9} {', '.join(map(str, vals))}")
        if isinstance(scores, dict) and scores:
            self.w("  scores    " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in scores.items()))
        spec = _field(d, "spec") or {}
        if spec:
            self.w("  spec")
            for k, v in spec.items():
                vs = v if isinstance(v, str) else json.dumps(to_jsonable(v), ensure_ascii=False)
                self.w(f"    {k}: {vs}")
        body = (_field(d, "body") or "").strip()
        if body:
            self.w("")
            for ln in body.splitlines():
                self.w("  " + ln)
        examples = _field(d, "examples") or []
        if examples:
            self.w("")
            self.w(f"  examples ({len(examples)})")
            for ex in examples:
                self.w(f"    {_field(ex, 'name', '')}: {_short(json.dumps(to_jsonable(_field(ex, 'input', {})), ensure_ascii=False), 70)}"
                       f" -> {json.dumps(to_jsonable(_field(ex, 'expect')), ensure_ascii=False)}")
        sources = _field(d, "sources") or []
        if sources:
            self.w("  sources")
            for src in sources:
                note = _field(src, "note", "")
                self.w(f"    {_field(src, 'kind', '')}: {_field(src, 'ref', '')}" + (f"  ({note})" if note else ""))

    def history(self, versions: list[Any]) -> None:
        rows = [[str(_field(d, "version", "")), self.status(_field(d, "status")), self.badge(_field(d, "tier")),
                 str(_field(d, "author", "") or "-"), _when(_field(d, "created_at")),
                 ", ".join(map(str, _field(d, "reviewed_by") or [])) or "-"] for d in versions]
        self.table(["V", "STATUS", "TIER", "AUTHOR", "CREATED", "REVIEWED BY"], rows)

    def check(self, r: Any) -> None:
        ok = bool(_field(r, "ok"))
        ref = f"{_field(r, 'key', '')}@{_field(r, 'version', '')}"
        mark = self.style("✓ checks passed", "32") if ok else self.style("✗ checks failed", "31")
        self.w(f"{mark}  {ref}")
        for e in _field(r, "errors") or []:
            self.w(f"  {self.style('error', '31')}: {e}")
        for wn in _field(r, "warnings") or []:
            self.w(f"  {self.style('warning', '33')}: {wn}")
        exs = _field(r, "examples") or []
        if exs:
            passed = sum(1 for e in exs if _field(e, "ok"))
            self.w(f"  examples: {passed}/{len(exs)} passed")
            for e in exs:
                if not _field(e, "ok"):
                    detail = _field(e, "error") or (f"expected {json.dumps(to_jsonable(_field(e, 'expected')))}, "
                                                    f"got {json.dumps(to_jsonable(_field(e, 'got')))}")
                    self.w(f"    ✗ {_field(e, 'name', '')}: {detail}")
        for c in _field(r, "conflicts") or []:
            self.disagreement(c, "  conflict with ")

    def disagreement(self, c: Any, prefix: str) -> None:
        total, differ = int(_field(c, "total", 0) or 0), int(_field(c, "differ", 0) or 0)
        rate = differ / total if total else 0.0
        self.w(f"{prefix}{_field(c, 'other', '')}: {differ} of {total} samples differ ({rate:.0%})")
        for ex in (_field(c, "examples") or [])[:5]:
            inp = _field(ex, "input")
            inp = inp if isinstance(inp, str) else json.dumps(to_jsonable(inp), ensure_ascii=False)
            self.w(f"      {_short(inp, 60)}: "
                   f"{json.dumps(to_jsonable(_field(ex, 'ours')))} vs {json.dumps(to_jsonable(_field(ex, 'theirs')))}")

    def impact(self, r: Any) -> None:
        key = _field(r, "key", "")
        self.w(f"impact of {self.style(str(key), '1')} v{_field(r, 'old_version', '?')} -> v{_field(r, 'new_version', '?')}")
        deps = _field(r, "dependants") or []
        tasks = _field(r, "tasks") or []
        self.w(f"  dependants        {', '.join(map(str, deps)) if deps else 'none'}")
        self.w(f"  tasks on old      {_short(', '.join(map(str, tasks)), 200) if tasks else 'none'}"
               + (f"  ({len(tasks)})" if len(tasks) > 1 else ""))
        changed = _field(r, "changed_samples")
        if changed:
            self.disagreement(changed, "  sample answers    vs ")
        else:
            self.w("  sample answers    no sample data compared")
        reopened = _field(r, "reopened") or []
        if reopened:
            self.w(f"  reopened          {', '.join(map(str, reopened))}")


def _when(ts: Any) -> str:
    if not isinstance(ts, (int, float)) or not ts:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _read_json(path: str) -> Any:
    try:
        if path == "-":
            return json.load(sys.stdin)
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise UsageError(f"cannot read JSON from {path}: {e}") from None


def _parse_input(text: str) -> dict:
    if text.startswith("@"):
        data = _read_json(text[1:])
    else:
        try:
            data = json.loads(text)
        except ValueError as e:
            raise UsageError(f"--input is not JSON: {e}") from None
    if not isinstance(data, dict):
        raise UsageError("--input must be a JSON object (the environment, e.g. {\"rows\": [...]})")
    return data


def _lex_evaluate(defn: Any, env: dict, resolver: Any = None) -> Any:
    """``polis.lex.runtime.evaluate_definition`` (imported late; tests patch this)."""
    from .lex.runtime import evaluate_definition
    return evaluate_definition(defn, env, resolver=resolver)


def _load_pack(name: str) -> Any:
    """The module ``polis.lex.packs.<name>`` (tests patch this)."""
    if not name.isidentifier():
        raise UsageError(f"not a pack name: {name!r}")
    try:
        return importlib.import_module(f"polis.lex.packs.{name}")
    except ModuleNotFoundError as e:
        if e.name and (e.name == f"polis.lex.packs.{name}" or f"polis.lex.packs.{name}".startswith(e.name)):
            raise UsageError(f"no lex pack {name!r} (polis.lex.packs.{name})") from None
        raise


def _seed_call(fn: Callable[..., Any], svc: Any, who: str) -> Any:
    """Call a pack's ``seed`` with what its parameters name: the service
    (``lex``/``service``), its ``store`` (``store``/``lex_store``), its
    ``gov`` and an ``actor`` (``pack:<name>``, as the lex plugin seeds)."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return fn(svc)
    by_name = {"lex": svc, "service": svc, "svc": svc, "store": getattr(svc, "store", None),
               "lex_store": getattr(svc, "store", None), "gov": getattr(svc, "gov", None),
               "governance": getattr(svc, "gov", None), "actor": who, "author": who, "steward": who}
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for i, prm in enumerate(params):
        if prm.kind in (prm.VAR_POSITIONAL, prm.VAR_KEYWORD):
            continue
        if prm.name in by_name:
            if prm.kind == prm.POSITIONAL_ONLY:
                args.append(by_name[prm.name])
            else:
                kwargs[prm.name] = by_name[prm.name]
        elif i == 0 and prm.default is prm.empty:
            args.append(getattr(svc, "store", svc) if "store" in prm.name else svc)
    return fn(*args, **kwargs)


async def _get_def(store: Any, key: str, version: Optional[int]) -> Any:
    """The active version of ``key``, or version ``version`` in any status."""
    if version is None:
        d = await _maybe(store.get(key))
        if d is None:
            raise LookupError(f"{key} has no active version (see: polis lex show {key} --history)")
        return d
    d = None
    try:
        d = await _maybe(store.get(key, version=version, status=None))
    except TypeError:
        d = None
    if d is None:
        for h in await _maybe(store.history(key)) or []:
            if _field(h, "version") == version:
                return h
        raise LookupError(f"no version {version} of {key}")
    return d


async def cmd_lex(h: Harness, args: argparse.Namespace) -> int:
    out, err = sys.stdout, sys.stderr
    svc = h.ctx.get("lex")
    if svc is None:
        err.write(f"polis: {LEX_HINT}\n")
        return EXIT_USAGE
    store, gov = getattr(svc, "store", None), getattr(svc, "gov", None)
    view = LexView(out, color=(not args.json) and _isatty(out) and not os.environ.get("NO_COLOR"))
    action = args.lex_command
    try:
        return await _lex_action(action, store, gov, svc, args, view)
    except UsageError:
        raise
    except Exception as e:
        err.write(f"polis: lex {action}: {type(e).__name__}: {e}\n")
        return EXIT_FAIL


async def _lex_action(action: str, store: Any, gov: Any, svc: Any, args: argparse.Namespace,
                      view: LexView) -> int:
    out, js = view.out, args.json
    if action == "list":
        tier = TIER_ALIASES.get(args.tier, args.tier) if args.tier else None
        defs = list(await _maybe(store.list(domain=args.domain, kind=args.kind, tier=tier,
                                            status=None if args.all else "active")) or [])
        if js:
            dump_json(defs, out)
        elif not defs:
            view.w("no definitions" + ("" if args.all else " (active; --all for every status)"))
        else:
            view.defs(defs)
            view.w(f"\n{len(defs)} definition{'s' if len(defs) != 1 else ''}")
        return EXIT_OK

    if action == "search":
        hits = list(await _maybe(store.search(" ".join(args.query), k=args.k)) or [])
        if js:
            dump_json([{"score": sc, "definition": d} for d, sc in hits], out)
        elif not hits:
            view.w("no matches")
        else:
            view.defs([d for d, _ in hits], scores=[float(sc) for _, sc in hits])
        return EXIT_OK

    if action == "show":
        if args.history:
            versions = list(await _maybe(store.history(args.key)) or [])
            if not versions:
                raise LookupError(f"no definition {args.key}")
            if js:
                dump_json(versions, out)
            else:
                view.w(view.style(args.key, "1"))
                view.history(versions)
            return EXIT_OK
        if args.def_version is None:
            d = await _maybe(store.get(args.key))
            if d is None and hasattr(store, "latest"):
                d = await _maybe(store.latest(args.key))  # no active version: the newest, any status
            if d is None:
                raise LookupError(f"no definition {args.key}")
        else:
            d = await _get_def(store, args.key, args.def_version)
        scores = None
        if hasattr(store, "scores"):
            try:
                scores = await _maybe(store.scores(args.key, _field(d, "version")))
            except Exception:
                scores = None
        if js:
            dump_json({"definition": d, "scores": scores}, out)
        else:
            view.definition(d, scores)
        return EXIT_OK

    if action == "eval":
        env = _parse_input(args.input)
        d = await _get_def(store, args.key, args.def_version)
        resolver = store.resolver() if hasattr(store, "resolver") else None
        value = _lex_evaluate(d, env, resolver)
        ref = f"{_field(d, 'key', args.key)}@{_field(d, 'version', '?')}"
        if js:
            dump_json({"key": _field(d, "key", args.key), "version": _field(d, "version"), "ref": ref,
                       "input": env, "result": value}, out)
        else:
            view.w(json.dumps(to_jsonable(value), ensure_ascii=False))
            sys.stderr.write(f"({ref})\n")
        return EXIT_OK

    if action == "propose":
        from .lex.model import Definition
        data = _read_json(args.file)
        items = data if isinstance(data, list) else [data]
        if not items or not all(isinstance(x, dict) for x in items):
            raise UsageError(f"{args.file} must hold a definition object (or a list of them)")
        who, reports = _who(), []
        for item in items:
            try:
                defn = Definition.from_dict(item)
            except TypeError as e:
                raise UsageError(f"not a definition: {e}") from None
            reports.append(await _maybe(gov.propose(defn, author=who, rationale=args.rationale)))
        if js:
            dump_json(reports if isinstance(data, list) else reports[0], out)
        else:
            for r in reports:
                view.check(r)
            view.w(f"proposed by {who}; a steward reviews with `polis lex queue`")
        return EXIT_OK if all(_field(r, "ok") for r in reports) else EXIT_FAIL

    if action == "queue":
        items = list(await _maybe(gov.queue()) or [])
        if js:
            dump_json(items, out)
        elif not items:
            view.w("no proposals waiting")
        else:
            rows = []
            for item in items:  # {"definition", "report"} (or a bare definition)
                d = _field(item, "definition") or item
                rep = _field(item, "report") if isinstance(item, dict) else None
                check = "-" if rep is None else (view.style("✓ ok", "32") if _field(rep, "ok")
                                                 else view.style("✗ failing", "31"))
                rows.append([str(_field(d, "key", "")), str(_field(d, "version", "")), str(_field(d, "kind", "")),
                             view.badge(_field(d, "tier")), check, str(_field(d, "author", "") or "-"),
                             _when(_field(d, "created_at")), _short(str(_field(d, "title", "")), 50)])
            view.table(["KEY", "V", "KIND", "TIER", "CHECKS", "AUTHOR", "PROPOSED", "TITLE"], rows)
            view.w(f"\n{len(items)} waiting · polis lex approve KEY V | polis lex reject KEY V --reason ...")
        return EXIT_OK

    if action == "approve":
        who = _who()
        kw: dict[str, Any] = {"note": args.note}
        if args.force:
            kw["force"] = True
        report = await _maybe(gov.approve(args.key, args.version, who, **kw))
        if js:
            dump_json({"approved": f"{args.key}@{args.version}", "steward": who, "impact": report}, out)
        else:
            view.w(f"{view.style('✓ approved', '32')} {args.key}@{args.version} as {view.badge('governed')} by {who}")
            if report is not None:
                view.impact(report)
        return EXIT_OK

    if action == "reject":
        who = _who()
        res = await _maybe(gov.reject(args.key, args.version, who, args.reason))
        if js:
            dump_json({"rejected": f"{args.key}@{args.version}", "steward": who, "reason": args.reason,
                       "result": res}, out)
        else:
            view.w(f"{view.style('✗ rejected', '31')} {args.key}@{args.version} by {who}: {args.reason}")
        return EXIT_OK

    if action == "impact":
        report = await _maybe(gov.impact(args.key, args.old, args.new, reopen=args.reopen))
        if js:
            dump_json(report, out)
        else:
            view.impact(report)
        return EXIT_OK

    if action == "lineage":
        data = await _maybe(store.lineage(args.key))
        if data is None:
            raise LookupError(f"no definition {args.key}")
        if js:
            dump_json(data, out)
        else:
            view.w(view.style(f"lineage of {args.key}", "1"))
            print_report(to_jsonable(data), out, 1)
        return EXIT_OK

    if action == "export":
        data = await _maybe(store.export(domain=args.domain))
        n = _export_count(data)
        if args.output:
            try:
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(to_jsonable(data), f, indent=2, ensure_ascii=False)
                    f.write("\n")
            except OSError as e:
                raise UsageError(f"cannot write {args.output}: {e}") from None
            if js:
                dump_json({"written": args.output, "definitions": n}, out)
            else:
                view.w(f"wrote {n} definition{'s' if n != 1 else ''} to {args.output}")
        else:
            dump_json(data, out)
        return EXIT_OK

    if action == "import":
        data = _read_json(args.file)
        kw = {k: v for k, v in (("status", args.status),
                                ("tier", TIER_ALIASES.get(args.tier, args.tier) if args.tier else None))
              if v is not None}
        n = await _maybe(store.import_(data, actor=_who(), **kw))
        if js:
            dump_json({"imported": n, "file": args.file}, out)
        else:
            view.w(f"imported {n} definition{'s' if n != 1 else ''} from {args.file}")
        return EXIT_OK

    if action == "seed":
        mod = _load_pack(args.pack)
        fn = getattr(mod, "seed", None)
        if not callable(fn):
            raise UsageError(f"polis.lex.packs.{args.pack} has no seed()")
        res = await _maybe(_seed_call(fn, svc, f"pack:{args.pack}"))
        if js:
            dump_json({"pack": args.pack, "result": res}, out)
        else:
            n = res if isinstance(res, int) else (len(res) if isinstance(res, (list, tuple, dict)) else None)
            view.w(f"seeded pack {args.pack}" + (f": {n} definition{'s' if n != 1 else ''}" if n is not None else ""))
        return EXIT_OK

    raise UsageError(f"unknown lex action {action!r}")  # pragma: no cover - argparse checks


def _export_count(data: Any) -> int:
    if isinstance(data, dict):
        for k in ("definitions", "items", "versions"):
            if isinstance(data.get(k), list):
                return len(data[k])
        return len(data)
    return len(data) if isinstance(data, list) else 0


COMMANDS: dict[str, Callable[[Harness, argparse.Namespace], Awaitable[int]]] = {
    "run": cmd_run, "chat": cmd_chat, "sessions": cmd_sessions, "plugins": cmd_plugins,
    "swarm": cmd_swarm, "web": cmd_web, "lex": cmd_lex,
}


async def _amain(args: argparse.Namespace, factory: HarnessFactory) -> int:
    try:
        h = factory(args)
    except Exception as e:
        sys.stderr.write(f"polis: cannot build the harness: {type(e).__name__}: {e}\n")
        return EXIT_FAIL
    try:
        try:
            await h.start()
        except Exception as e:
            sys.stderr.write(f"polis: cannot start the harness: {type(e).__name__}: {e}\n")
            if args.command == "plugins":  # still show what was configured
                await cmd_plugins(h, args)
            return EXIT_FAIL
        install_asker(h, args)
        return await COMMANDS[args.command](h, args)
    except UsageError as e:
        sys.stderr.write(f"polis: error: {e}\n")
        return EXIT_USAGE
    finally:
        try:
            await h.stop()
        except Exception as e:  # pragma: no cover - a broken plugin teardown
            sys.stderr.write(f"polis: error while stopping: {type(e).__name__}: {e}\n")


def run_demo(argv: list[str]) -> int:
    from . import demo
    try:
        r = demo.main(argv)
    except SystemExit as e:
        code = e.code
        return code if isinstance(code, int) else (0 if code is None else EXIT_FAIL)
    return r if isinstance(r, int) else EXIT_OK


def cmd_studio(args: argparse.Namespace) -> int:
    """``polis studio serve``: run the Studio backend (polis.studio.server)."""
    if getattr(args, "studio_command", None) != "serve":
        sys.stderr.write("usage: polis studio serve [--host H] [--port N] [--data-dir DIR] [--demo]\n")
        return EXIT_USAGE
    from .studio import server
    return server.serve(args)


def main(argv: Optional[list[str]] = None, harness_factory: Optional[HarnessFactory] = None) -> int:
    """Entry point of the ``polis`` command. Returns the exit code."""
    try:
        args = parse_args(argv)
    except SystemExit as e:
        code = e.code
        return code if isinstance(code, int) else (0 if code is None else EXIT_USAGE)
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG if args.verbose > 1 else logging.INFO,
                            stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    if args.show_version or args.command == "version":
        return cmd_version(args, harness_factory)
    if args.command is None:
        print_banner_and_help()
        return EXIT_USAGE
    if args.command == "demo":
        return run_demo(list(args.demo_args))
    if args.command == "mascot":
        return cmd_mascot(args)
    if args.command == "studio":
        return cmd_studio(args)
    try:
        return asyncio.run(_amain(args, harness_factory or default_harness_factory))
    except KeyboardInterrupt:
        sys.stderr.write("\ninterrupted\n")
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
