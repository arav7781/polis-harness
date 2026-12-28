"""Skills: folders of instructions an agent loads on demand (service ``skills``, tool ``skill``).

A skill is a directory holding a ``SKILL.md`` file::

    my-skill/
        SKILL.md          # --- frontmatter --- then markdown instructions
        reference.md      # optional extra files the instructions point to
        scripts/check.py

``SKILL.md`` starts with a small frontmatter block::

    ---
    name: my-skill
    description: One line saying when to use this skill.
    ---
    # Instructions ...

Design
------
* **Progressive disclosure.** The system prompt only carries an index
  (``name: description``, at most ``Config.max_listed`` entries, section
  ``skills`` at order 55). The body is loaded when the model calls the
  ``skill`` tool, so a hundred skills cost a hundred lines, not a hundred
  documents. Extra files are listed in a footer and read with
  ``skill(name, file=...)``, confined to the skill's own folder.
* **Layered discovery, later wins.** Roots are scanned in this order and a
  skill found later replaces one of the same name found earlier (the clash is
  recorded in ``skills.clashes()`` and logged):

  1. built-in ``polis/skills/``                          (source ``builtin``)
  2. folders added by plugins with ``skills.add(path)``  (source ``plugin``)
  3. ``Config.user_dir`` (default ``~/.polis/skills``)  (source ``user``)
  4. ``<workspace>/skills`` then ``<workspace>/.polis/skills`` (source ``workspace``)
  5. ``Config.extra_dirs`` and settings ``skills.extra_dirs`` (source ``extra``)

  Plugin skills sit just above the built-ins so a user or project can always
  override what a plugin ships. A root may be a folder of skill folders or a
  single skill folder.
* **Cheap freshness.** The index is rebuilt by ``skills.refresh()`` or lazily
  when the stat signature of the roots (root, child folder and ``SKILL.md``
  mtimes) changes. Bodies are read from disk on every ``load``.
* **No dependencies.** ``parse_frontmatter`` handles ``key: value`` lines,
  single/double quoted strings, inline ``[a, b]`` and block ``- item`` lists,
  ``|``/``>`` block scalars, indented continuation lines, comments, BOM and
  CRLF. It is not YAML and does not try to be.

Using it from another plugin::

    skills = ctx.get("skills")
    if skills is not None:
        ctx.effect(skills.add(Path(__file__).parent / "my_skills"))
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import ToolResult

log = logging.getLogger("polis.skills")

BUILTIN_DIR = Path(__file__).resolve().parent.parent / "skills"
SKILL_FILE = "SKILL.md"
_MAX_FOOTER_FILES = 50
_MAX_FILE_BYTES = 200_000
_SKIP = {"__pycache__", ".git", ".DS_Store"}


# --------------------------------------------------------------------------
# frontmatter
# --------------------------------------------------------------------------

def _unquote(v: str) -> tuple[str, bool]:
    """Return (value, was_quoted) for a scalar, stripping trailing comments."""
    v = v.strip()
    if len(v) >= 2 and v[0] == '"':
        out, i = [], 1
        while i < len(v):
            c = v[i]
            if c == "\\" and i + 1 < len(v):
                n = v[i + 1]
                out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(n, "\\" + n))
                i += 2
                continue
            if c == '"':
                return "".join(out), True
            out.append(c)
            i += 1
        return v, False  # unterminated: keep literally
    if len(v) >= 2 and v[0] == "'":
        end = 1
        out = []
        while end < len(v):
            if v[end] == "'":
                if end + 1 < len(v) and v[end + 1] == "'":
                    out.append("'")
                    end += 2
                    continue
                return "".join(out), True
            out.append(v[end])
            end += 1
        return v, False
    # unquoted: " #" starts a comment
    idx = v.find(" #")
    if idx >= 0:
        v = v[:idx].rstrip()
    return v, False


def _scalar(v: str) -> Any:
    s, quoted = _unquote(v)
    if quoted:
        return s
    low = s.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "~", ""):
        return None if low else ""
    try:
        return int(s)
    except ValueError:
        return s


def _split_inline_list(inner: str) -> list[str]:
    parts, cur, quote = [], [], ""
    for c in inner:
        if quote:
            cur.append(c)
            if c == quote:
                quote = ""
        elif c in "\"'":
            quote = c
            cur.append(c)
        elif c == ",":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return [p for p in parts if p.strip()]


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split ``text`` into ``(meta, body)``.

    No frontmatter (or an unterminated block) gives ``({}, text)``."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((i for i in range(1, len(lines)) if lines[i].strip() in ("---", "...")), None)
    if end is None:
        return {}, text
    meta: dict[str, Any] = {}
    block = lines[1:end]
    i = 0
    while i < len(block):
        line = block[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line[:1] in (" ", "\t") or ":" not in line:
            i += 1  # stray indented / malformed line outside a key
            continue
        key, _, rest = line.partition(":")
        key = key.strip()
        rest = rest.strip()
        i += 1
        # gather the indented lines that belong to this key
        sub: list[str] = []
        while i < len(block) and (block[i][:1] in (" ", "\t") or not block[i].strip()):
            sub.append(block[i])
            i += 1
        while sub and not sub[-1].strip():
            sub.pop()
        if rest in ("|", ">", "|-", ">-", "|+", ">+"):
            texts = [s.strip() for s in sub]
            if rest.startswith("|"):
                value: Any = "\n".join(texts)
            else:  # folded: blank lines are paragraph breaks
                paras, cur = [], []
                for t in texts:
                    if t:
                        cur.append(t)
                    else:
                        paras.append(" ".join(cur))
                        cur = []
                paras.append(" ".join(cur))
                value = "\n".join(p for p in paras)
            meta[key] = value
        elif rest.startswith("[") and rest.rstrip().endswith("]"):
            inner = rest.strip()[1:-1]
            meta[key] = [_scalar(p) for p in _split_inline_list(inner)]
        elif not rest and sub and all(s.strip().startswith("-") for s in sub if s.strip()):
            meta[key] = [_scalar(s.strip()[1:]) for s in sub if s.strip()]
        elif not rest and not sub:
            meta[key] = ""
        else:
            value = _scalar(rest)
            cont = [s.strip() for s in sub if s.strip()]
            if cont:  # plain multi-line scalar: fold into one line
                value = " ".join([str(value)] + cont) if value not in (None, "") else " ".join(cont)
            meta[key] = value
    body = "\n".join(lines[end + 1:])
    return meta, body.lstrip("\n")


# --------------------------------------------------------------------------
# the service
# --------------------------------------------------------------------------

@dataclass
class SkillInfo:
    name: str
    description: str
    path: str        # the skill's folder
    file: str        # its SKILL.md
    source: str      # builtin | plugin | user | workspace | extra
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "path": self.path,
                "file": self.file, "source": self.source}


def _is_skill_dir(p: Path) -> bool:
    return (p / SKILL_FILE).is_file()


def _skill_dirs(root: Path) -> list[Path]:
    """A root is either one skill folder or a folder of skill folders."""
    if _is_skill_dir(root):
        return [root]
    try:
        kids = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    return [k for k in kids if k.is_dir() and not k.name.startswith(".") and _is_skill_dir(k)]


def read_skill(folder: Path, source: str) -> SkillInfo:
    file = folder / SKILL_FILE
    meta, _ = parse_frontmatter(file.read_text(encoding="utf-8", errors="replace"))
    name = str(meta.get("name") or folder.name).strip()
    desc = meta.get("description")
    desc = " ".join(str(desc).split()) if desc not in (None, "") else ""
    return SkillInfo(name, desc, str(folder), str(file), source, meta)


class SkillSet:
    """The ``skills`` service. ``roots`` is called on each scan and returns
    ``[(path, source), ...]`` in precedence order (later wins)."""

    def __init__(self, roots: Callable[[], list[tuple[Path, str]]],
                 disabled: Iterable[str] = ()):
        self._roots_fn = roots
        self._plugin_roots: list[Path] = []
        self._disabled = set(disabled)
        self._skills: dict[str, SkillInfo] = {}
        self._clashes: list[dict] = []
        self._errors: list[dict] = []
        self._sig: Optional[tuple] = None

    # -- roots -----------------------------------------------------------
    def roots(self) -> list[tuple[Path, str]]:
        base = list(self._roots_fn())
        # plugin roots go right after the built-ins
        pos = sum(1 for _, s in base if s == "builtin")
        plugin = [(p, "plugin") for p in self._plugin_roots]
        return base[:pos] + plugin + base[pos:]

    def add(self, path: str | os.PathLike) -> Callable[[], None]:
        """Add a skill folder (or folder of skills). Returns a remover; a
        plugin should pass it to ``ctx.effect`` so it unwinds on dispose."""
        p = Path(path).expanduser().resolve()
        self._plugin_roots.append(p)
        self._sig = None

        def remove() -> None:
            if p in self._plugin_roots:
                self._plugin_roots.remove(p)
                self._sig = None
        return remove

    # -- scanning --------------------------------------------------------
    def _signature(self, roots: list[tuple[Path, str]]) -> tuple:
        sig: list[Any] = []
        for root, src in roots:
            entry: list[Any] = [str(root), src]
            try:
                entry.append(root.stat().st_mtime_ns)
                if (root / SKILL_FILE).is_file():
                    entry.append((root / SKILL_FILE).stat().st_mtime_ns)
                else:
                    for k in sorted(root.iterdir(), key=lambda p: p.name):
                        if k.is_dir():
                            f = k / SKILL_FILE
                            try:
                                entry.append((k.name, k.stat().st_mtime_ns, f.stat().st_mtime_ns))
                            except OSError:
                                entry.append((k.name, None))
            except OSError:
                entry.append(None)
            sig.append(tuple(entry))
        return tuple(sig)

    def refresh(self) -> list[dict]:
        """Rescan every root now."""
        roots = self.roots()
        found: dict[str, SkillInfo] = {}
        clashes: list[dict] = []
        errors: list[dict] = []
        seen_roots: set[str] = set()
        for root, source in roots:
            key = str(root)
            if key in seen_roots or not root.is_dir():
                continue
            seen_roots.add(key)
            for folder in _skill_dirs(root):
                try:
                    info = read_skill(folder, source)
                except Exception as e:  # unreadable file: report, keep going
                    errors.append({"path": str(folder), "error": f"{type(e).__name__}: {e}"})
                    continue
                if not info.name:
                    continue
                old = found.get(info.name)
                if old is not None and old.path != info.path:
                    clashes.append({"name": info.name, "kept": info.path, "kept_source": info.source,
                                    "shadowed": old.path, "shadowed_source": old.source})
                    log.info("skill %r from %s overrides %s", info.name, info.path, old.path)
                found[info.name] = info
        self._skills = {n: s for n, s in found.items() if n not in self._disabled}
        self._clashes = clashes
        self._errors = errors
        self._sig = self._signature(roots)
        return self.list(fresh=False)

    def _ensure(self) -> None:
        roots = self.roots()
        if self._sig is None or self._signature(roots) != self._sig:
            self.refresh()

    # -- protocol --------------------------------------------------------
    def list(self, fresh: bool = True) -> list[dict]:
        if fresh:
            self._ensure()
        return [s.to_dict() for s in sorted(self._skills.values(), key=lambda s: s.name)]

    def get(self, name: str) -> Optional[SkillInfo]:
        self._ensure()
        return self._skills.get(name)

    def names(self) -> list[str]:
        return [s["name"] for s in self.list()]

    def clashes(self) -> list[dict]:
        self._ensure()
        return list(self._clashes)

    def errors(self) -> list[dict]:
        self._ensure()
        return list(self._errors)

    def files(self, name: str) -> list[str]:
        """Extra files in a skill's folder (relative, POSIX style)."""
        info = self._need(name)
        root = Path(info.path)
        out: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP and not d.startswith("."))
            for f in sorted(filenames):
                if f.startswith(".") or f in _SKIP:
                    continue
                rel = (Path(dirpath) / f).relative_to(root).as_posix()
                if rel != SKILL_FILE:
                    out.append(rel)
        return out

    def load(self, name: str) -> str:
        """The skill body (frontmatter removed) plus a footer of extra files."""
        info = self._need(name)
        _, body = parse_frontmatter(Path(info.file).read_text(encoding="utf-8", errors="replace"))
        body = body.rstrip()
        extra = self.files(name)
        if extra:
            shown = extra[:_MAX_FOOTER_FILES]
            lines = [f"- {f}" for f in shown]
            if len(extra) > len(shown):
                lines.append(f"- ... and {len(extra) - len(shown)} more")
            body += ("\n\n---\nFiles in this skill (folder " + info.path + "); read one with "
                     f"skill(name=\"{info.name}\", file=\"<path>\"):\n" + "\n".join(lines))
        return body + "\n"

    def read_file(self, name: str, rel: str) -> str:
        """Read an extra file of a skill, confined to the skill's folder."""
        info = self._need(name)
        root = os.path.realpath(info.path)
        target = os.path.realpath(os.path.join(root, rel))
        if os.path.commonpath([root, target]) != root:
            raise PermissionError(f"{rel!r} is outside the skill folder")
        if not os.path.isfile(target):
            raise FileNotFoundError(f"skill {name!r} has no file {rel!r}")
        with open(target, "rb") as f:
            data = f.read(_MAX_FILE_BYTES + 1)
        text = data[:_MAX_FILE_BYTES].decode("utf-8", errors="replace")
        if len(data) > _MAX_FILE_BYTES:
            text += f"\n[... truncated at {_MAX_FILE_BYTES} bytes]"
        return text

    def _need(self, name: str) -> SkillInfo:
        info = self.get(name)
        if info is None:
            raise KeyError(name)
        return info

    # -- prompt ----------------------------------------------------------
    def index_text(self, max_listed: int = 50) -> str:
        skills = self.list()
        if not skills:
            return ""
        shown = skills[:max_listed]
        lines = ["# Skills",
                 "Skills are instructions for specific kinds of work. Before you start work that "
                 "matches a skill below, call the `skill` tool with its name and follow what it "
                 "says. Do not guess a skill's contents from its description.", ""]
        for s in shown:
            lines.append(f"- {s['name']}: {s['description']}" if s["description"] else f"- {s['name']}")
        if len(skills) > len(shown):
            lines.append(f"- ... {len(skills) - len(shown)} more; call `skill` with any name to list them all.")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# the plugin
# --------------------------------------------------------------------------

def _tool_allowed(agent: Any, tool: str = "skill") -> bool:
    spec = getattr(agent, "spec", None)
    allowed = getattr(spec, "tools", None)
    if allowed is None:
        return True
    return any(a == tool or (a.endswith("*") and tool.startswith(a[:-1])) for a in allowed)


@dataclass
class Config:
    builtin: bool = True                  # include polis/skills/
    user_dir: Optional[str] = "~/.polis/skills"
    workspace_dirs: list = field(default_factory=lambda: ["skills", ".polis/skills"])
    extra_dirs: list = field(default_factory=list)
    max_listed: int = 50                  # entries in the system prompt index
    prompt_section: bool = True           # add the "skills" system prompt section
    disabled: list = field(default_factory=list)  # skill names to hide


class Plugin(_BasePlugin):
    name = "skills"
    provides = ("skills",)

    Config = Config

    def setup(self) -> None:
        ctx = self.ctx
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        self.cfg = cfg
        settings = ctx.get("settings")
        disabled = list(cfg.disabled)
        if settings is not None:
            try:
                disabled += list(settings.get("skills.disabled", []) or [])
            except Exception:
                pass
        self.skills = SkillSet(self._roots, disabled)
        ctx.provide("skills", self.skills)
        self._tool_off: Optional[Callable] = None
        self._prompt_off: Optional[Callable] = None
        self._hook()
        ctx.on("plugin/loaded", lambda _name: self._hook())

    # roots in precedence order (plugin roots are spliced in by SkillSet)
    def _roots(self) -> list[tuple[Path, str]]:
        cfg = self.cfg
        out: list[tuple[Path, str]] = []
        if cfg.builtin:
            out.append((BUILTIN_DIR, "builtin"))
        if cfg.user_dir:
            out.append((Path(cfg.user_dir).expanduser(), "user"))
        ws = getattr(self.ctx.root(), "workspace", None) or os.getcwd()
        for d in cfg.workspace_dirs:
            out.append((Path(ws) / d, "workspace"))
        extra = list(cfg.extra_dirs)
        settings = self.ctx.get("settings")
        if settings is not None:
            try:
                extra += list(settings.get("skills.extra_dirs", []) or [])
            except Exception:
                pass
        for d in extra:
            p = Path(d).expanduser()
            out.append((p if p.is_absolute() else Path(ws) / p, "extra"))
        return out

    def _hook(self) -> None:
        """Register the tool and the prompt section once their services exist
        (they may be loaded after this plugin)."""
        ctx = self.ctx
        if ctx.disposed:
            return
        tools = ctx.get("tools")
        if self._tool_off is None and tools is not None:
            self._tool_off = ctx.effect(tools.register(self._make_tool()))
        sp = ctx.get("system_prompt")
        if self._prompt_off is None and sp is not None and self.cfg.prompt_section:
            self._prompt_off = ctx.effect(sp.add("skills", self._section, order=55))

    def _section(self, agent: Any = None) -> str:
        if agent is not None and not _tool_allowed(agent):
            return ""
        try:
            return self.skills.index_text(self.cfg.max_listed)
        except Exception:  # a bad skills folder must not break prompting
            log.exception("could not build the skills index")
            return ""

    def _make_tool(self) -> Tool:
        skills = self.skills

        def handler(args: dict, inv: Optional[ToolInvocation] = None) -> ToolResult:
            name = str(args.get("name") or "").strip()
            file = args.get("file")
            info = skills.get(name) if name else None
            if info is None:
                listing = skills.list()
                avail = "\n".join(f"- {s['name']}: {s['description']}" for s in listing) or "(none)"
                head = f"Unknown skill {name!r}." if name else "No skill name given."
                return ToolResult(f"{head} Available skills:\n{avail}", is_error=bool(name),
                                  data={"available": [s["name"] for s in listing]})
            if file:
                try:
                    text = skills.read_file(name, str(file))
                except (PermissionError, FileNotFoundError) as e:
                    return ToolResult(str(e), is_error=True)
                return ToolResult(text, data={"skill": name, "file": str(file)})
            return ToolResult(skills.load(name), data=info.to_dict())

        return Tool(
            "skill",
            "Load a skill: instructions for a specific kind of work. Call it with the skill's "
            "name before doing work that matches one listed in the system prompt. Pass `file` "
            "to read one of the extra files the skill lists. An unknown name lists all skills.",
            {"type": "object",
             "properties": {
                 "name": {"type": "string", "description": "The skill's name, e.g. polis-board"},
                 "file": {"type": "string", "description": "Optional: a file inside the skill folder"}},
             "required": ["name"]},
            handler, permission="read", timeout=10.0)
