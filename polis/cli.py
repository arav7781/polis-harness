"""The ``polis`` command line.

    polis run "fix the failing test"            # one agent, streamed
    polis --json run "summarise README.md"      # the AgentResult as JSON
    polis chat [--resume SESSION_ID]            # a REPL on one agent
    polis sessions list | show ID [--events]
    polis plugins                               # loaded rows and services
    polis swarm "reconcile March" --workers 32  # planner -> board -> workers
    polis web [--port 8765]
    polis demo [--naive ...]                    # the process-level crash demo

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
import inspect
import json
import logging
import signal
import sys
import threading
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
    sp = ap.add_subparsers(dest="command", metavar="COMMAND")
    sp.required = True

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
    return ap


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


COMMANDS: dict[str, Callable[[Harness, argparse.Namespace], Awaitable[int]]] = {
    "run": cmd_run, "chat": cmd_chat, "sessions": cmd_sessions, "plugins": cmd_plugins,
    "swarm": cmd_swarm, "web": cmd_web,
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
    if args.command == "demo":
        return run_demo(list(args.demo_args))
    try:
        return asyncio.run(_amain(args, harness_factory or default_harness_factory))
    except KeyboardInterrupt:
        sys.stderr.write("\ninterrupted\n")
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
