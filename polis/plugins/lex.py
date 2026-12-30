"""Plugin ``lex``: shared, versioned business definitions as a service and tools.

Service ``lex`` (``LexService``) holds

* ``store``: a ``polis.lex.store.LexStore``. By default it lives in the same
  SQLite file as the Polis core (``ctx.get("polis").store``) so definitions,
  board tasks and journals share one durable log; without ``polis_core`` it
  opens ``<workspace>/.polis/lex.db``; ``Config.db`` names another file.
* ``gov``: a ``polis.lex.governance.Governance`` whose sample data comes from
  providers registered with ``add_samples(domain_or_key, fn)``.
* async wrappers (``search``, ``get``, ``evaluate``, ``propose``,
  ``approve``, ``reject``, ``impact``, ``lineage`` ...) that run the
  synchronous store in a worker thread.

Tools for agents (``LexTools``): ``lex_search``, ``lex_get``, ``lex_eval``,
``lex_propose`` (agents may propose, never approve), ``lex_feedback`` and
``lex_lineage``.

Pinning. While an agent works a board task (``agent.meta["polis.lease"]``
holds a lease with ``task_id``), every ``lex_get`` / ``lex_eval`` records the
version it used (``store.record_use``) once per task, adds a journal note
``{"lex_pin": "key@version"}`` to the task's journal when the Polis core is
loaded, and remembers the pin in ``agent.meta["lex.pins"]`` (``{key:
version}``, reset when the task changes). Later reads of the same key in the
same task get the pinned version unless the agent passes an explicit
``version``, so one task never mixes two versions of a rule. ``lex_eval``
pins the definitions it depends on (``depends_on``, transitively) too, and
evaluates ``use(...)`` at those pins.

Outcomes. ``board/event`` verdicts (``{"op": "verdict", "task_id", "passed"}``
from ``polis_core``) are fed to ``gov.on_verdict`` so definitions gain or
lose score with the tasks that pinned them.

System prompt. When ``system_prompt`` is loaded, section ``lex`` (order 62)
lists the ``prompt_k`` active definitions most relevant to the agent's task
(the first user message), governed ones first, and two rules: use them
instead of inventing your own, propose a fix when one is missing or wrong.
The section is rendered once per agent and task text, so it stays stable
(and cacheable) through a run.

Packs. ``Config.packs`` (or settings ``lex.packs``) names packs in
``polis.lex.packs``; each is seeded once per database (a marker in the
store's ``meta`` table) by calling ``seed(lex_store, actor="pack:<name>")``.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import dataclasses
import importlib
import inspect
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from polis.kernel import Plugin as _Plugin
from polis.kernel.services import Tool, ToolInvocation
from polis.kernel.types import ToolResult
from polis.lex.model import TIER_RANK, Definition, Source

log = logging.getLogger("polis.plugins.lex")

SamplesFn = Callable[[Definition], Iterable[dict]]

PROMPT_ORDER = 62
PROMPT_HEADER = "Lex: shared business definitions (versioned; the same rules the verifier applies):"
PROMPT_RULES = (
    "Rules:\n"
    "- Use these definitions (lex_get to read, lex_eval to compute) instead of inventing your own "
    "meaning, formula or threshold; lex_search finds others.\n"
    "- If a definition is missing or wrong, propose one with lex_propose (with examples and sources); "
    "do not silently work around it."
)
# fields an agent may not set when proposing: the store and the stewards own them
_SERVER_FIELDS = ("version", "status", "tier", "author", "reviewed_by", "created_at")


@dataclass
class Config:
    db: Optional[str] = None              # default: the polis store, else <workspace>/.polis/lex.db
    packs: list = field(default_factory=list)   # pack names in polis.lex.packs to seed
    prompt_k: int = 8                     # definitions listed in the system prompt
    prompt: bool = True                   # add the "lex" system prompt section
    stewards: list = field(default_factory=list)  # informational (settings lex.stewards)
    preview_chars: int = 140              # one-line meaning length in lists


# ---------------------------------------------------------------------------
# helpers


def jsonable(obj: Any) -> Any:
    """Dataclasses, tuples and sets to plain JSON-able values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in obj]
    return obj


def _jdump(obj: Any) -> str:
    return json.dumps(jsonable(obj), default=str, ensure_ascii=False)


def _ok(data: Any, text: Optional[str] = None) -> ToolResult:
    data = jsonable(data)
    return ToolResult(text if text is not None else _jdump(data), data=data)


def _err(msg: str, **meta: Any) -> ToolResult:
    return ToolResult(msg, is_error=True, meta=meta)


def _int(v: Any, name: str) -> Optional[int]:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v.strip())
    if not isinstance(v, int) or v < 1:
        raise ValueError(f"{name} must be a positive integer")
    return v


def one_line(defn: Definition, n: int = 140) -> str:
    """A one-line meaning: the term's meaning, else the body's first line,
    else the rule's message or the expression."""
    spec = defn.spec or {}
    text = ""
    if isinstance(spec.get("meaning"), str):
        text = spec["meaning"]
    if not text:
        text = next((ln.strip().lstrip("#").strip() for ln in (defn.body or "").splitlines() if ln.strip()), "")
    if not text:
        for k in ("message", "expr", "value"):
            if spec.get(k) not in (None, ""):
                text = spec[k] if isinstance(spec[k], str) else _jdump(spec[k])
                break
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: max(0, n - 1)] + "…"


def _caller_id(agent: Any) -> str:
    ident = getattr(agent, "identity", None) if agent is not None else None
    aid = getattr(ident, "agent_id", None) if ident is not None else None
    return str(aid or getattr(agent, "id", None) or "anonymous")


def _meta(agent: Any) -> Optional[dict]:
    m = getattr(agent, "meta", None) if agent is not None else None
    return m if isinstance(m, dict) else None


def _lease(agent: Any) -> Any:
    m = _meta(agent)
    return m.get("polis.lease") if m is not None else None


def task_of(agent: Any) -> Optional[str]:
    """The board task the agent works: its lease's task, or ``meta["lex.task"]``
    (outside callers such as MCP clients may name one)."""
    lease = _lease(agent)
    tid = getattr(lease, "task_id", None) if lease is not None else None
    if tid is None:
        m = _meta(agent)
        tid = m.get("lex.task") if m is not None else None
    return str(tid) if tid else None


def task_pins(agent: Any, task_id: Optional[str]) -> dict:
    """``agent.meta["lex.pins"]`` for this task (reset when the task changes)."""
    m = _meta(agent)
    if m is None:
        return {}
    if m.get("lex.pins_task") != task_id or not isinstance(m.get("lex.pins"), dict):
        m["lex.pins"] = {}
        m["lex.used"] = []
        m["lex.pins_task"] = task_id
    return m["lex.pins"]


def first_user_text(agent: Any) -> str:
    session = getattr(agent, "session", None)
    if session is None:
        return ""
    try:
        msgs = session.messages()
    except Exception:
        return ""
    for m in msgs:
        if getattr(m, "role", None) == "user" and not (getattr(m, "meta", None) or {}).get("compaction"):
            return str(getattr(m, "content", "") or "")
    return ""


def _lex_modules() -> tuple[Any, Any, Any]:
    from polis.lex import governance, runtime, store  # noqa: WPS433 - written in parallel
    return store, governance, runtime


# ---------------------------------------------------------------------------
# pack seeding


def _meta_get(db: Any, key: str) -> Optional[str]:
    with db.tx() as c:
        row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if row is None else row[0]


def _meta_set(db: Any, key: str, value: str) -> None:
    with db.tx() as c:
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))


def seed_packs(lex_store: Any, db: Any, names: Iterable[str]) -> list[str]:
    """Seed each pack once per database; returns the packs seeded now.
    A pack that cannot be imported is logged and skipped; one whose
    definitions are already there (a ``Conflict``) counts as seeded."""
    from polis.memory import Conflict
    done: list[str] = []
    for name in names or []:
        name = str(name).strip()
        if not name:
            continue
        marker = f"lex.pack.{name}"
        try:
            if _meta_get(db, marker):
                continue
        except Exception:  # no meta table (a foreign store): rely on the pack's idempotence
            log.debug("lex: no meta table for pack markers", exc_info=True)
        try:
            mod = importlib.import_module(f"polis.lex.packs.{name}")
        except ImportError as e:
            log.warning("lex: pack %r not available: %s", name, e)
            continue
        seeded_fn = getattr(mod, "seeded", None)
        try:
            if not (callable(seeded_fn) and seeded_fn(lex_store)):
                mod.seed(lex_store, actor=f"pack:{name}")
        except Conflict:
            log.info("lex: pack %r was already seeded", name)
        try:
            _meta_set(db, marker, json.dumps({"at": time.time()}))
        except Exception:
            log.debug("lex: could not write pack marker", exc_info=True)
        done.append(name)
    return done


# ---------------------------------------------------------------------------
# the service


class LexService:
    """The ``lex`` service: the store, governance, and async wrappers."""

    def __init__(self, db: Any, lex_store: Any = None, polis: Any = None,
                 stewards: Iterable[str] = (), emit: Optional[Callable[..., None]] = None,
                 policy: Any = None):
        store_mod, gov_mod, runtime_mod = _lex_modules()
        self.db = db                                   # polis.store.Store
        self.store = lex_store if lex_store is not None else store_mod.LexStore(db)
        self.runtime = runtime_mod
        self.polis = polis
        self.stewards = list(stewards or [])
        self._emit = emit or (lambda *a: None)
        self._samples: dict[str, list[SamplesFn]] = {}
        self.gov = gov_mod.Governance(self.store, samples=self.samples_for,
                                      board=getattr(polis, "board", None),
                                      cv=getattr(polis, "cv", None), policy=policy)
        self._pending: set[asyncio.Future] = set()

    # -- sample data --------------------------------------------------------
    def add_samples(self, domain_or_key: str, fn: SamplesFn) -> Callable[[], None]:
        """Register a sample provider for a domain ("gst") or a key
        ("gst/itc_eligible"). Returns a remover."""
        lst = self._samples.setdefault(domain_or_key, [])
        lst.append(fn)

        def remove() -> None:
            if fn in lst:
                lst.remove(fn)
        return remove

    def samples_for(self, defn: Definition) -> list[dict]:
        out: list[dict] = []
        for name in (defn.key, defn.domain):
            for fn in list(self._samples.get(name, ())):
                try:
                    out.extend(dict(s) for s in (fn(defn) or ()))
                except Exception:
                    log.exception("lex sample provider for %s failed", name)
        return out

    # -- sync helpers ---------------------------------------------------------
    def load(self, key: str, version: Optional[int] = None) -> Optional[Definition]:
        """The active version, or a given version in any status."""
        if version is None:
            return self.store.get(key)
        return self.store.get(key, version=version, status=None)

    def closure(self, defn: Definition, pins: dict, limit: int = 64) -> dict[str, int]:
        """Versions of every definition ``defn`` depends on, transitively:
        the pinned one where a pin exists, else the active one."""
        found: dict[str, int] = {}
        todo = list(defn.depends_on or [])
        while todo and len(found) < limit:
            k = todo.pop(0)
            if k in found or k == defn.key:
                continue
            d = self.load(k, pins.get(k))
            if d is None:
                continue
            found[k] = d.version
            todo.extend(d.depends_on or [])
        return found

    def evaluate_sync(self, key: str, env: dict, version: Optional[int] = None,
                      pins: Optional[dict] = None) -> tuple[Definition, Any, dict]:
        """(definition, value, dependency versions). Raises LookupError when
        the key has no such version, ``ExprError`` when it cannot be run."""
        defn = self.load(key, version)
        if defn is None:
            raise LookupError(_missing(key, version))
        pins = dict(pins or {})
        deps = self.closure(defn, pins)
        allp = {**deps, **pins, defn.key: defn.version}
        resolver = self.store.resolver(allp)
        value = self.runtime.evaluate_definition(defn, dict(env or {}), resolver)
        used = getattr(resolver, "used", None)
        if isinstance(used, dict):  # use() of keys not declared in depends_on
            deps.update({k: int(v) for k, v in used.items() if k != defn.key and k not in deps})
        return defn, value, deps

    # -- async wrappers -------------------------------------------------------
    async def search(self, query: str, k: int = 10, **kw: Any) -> list:
        return await asyncio.to_thread(self.store.search, query, k, **kw)

    async def get(self, key: str, version: Optional[int] = None, **kw: Any) -> Optional[Definition]:
        if kw:
            return await asyncio.to_thread(self.store.get, key, version, **kw)
        return await asyncio.to_thread(self.load, key, version)

    async def evaluate(self, key: str, env: dict, version: Optional[int] = None,
                       pins: Optional[dict] = None) -> Any:
        return (await asyncio.to_thread(self.evaluate_sync, key, env, version, pins))[1]

    async def propose(self, defn: Definition, author: str, expected_version: Optional[int] = None,
                      rationale: str = "") -> Any:
        return await asyncio.to_thread(self.gov.propose, defn, author, expected_version, rationale)

    async def approve(self, key: str, version: int, steward: str, note: str = "",
                      force: bool = False) -> Any:
        return await asyncio.to_thread(self.gov.approve, key, version, steward, note, force)

    async def reject(self, key: str, version: int, steward: str, reason: str) -> Any:
        return await asyncio.to_thread(self.gov.reject, key, version, steward, reason)

    async def impact(self, key: str, old_version: int, new_version: int, reopen: bool = False) -> Any:
        return await asyncio.to_thread(self.gov.impact, key, old_version, new_version, reopen)

    async def lineage(self, key: str, version: Optional[int] = None) -> Any:
        return await asyncio.to_thread(self.store.lineage, key, version)

    async def feedback(self, key: str, version: int, agent_id: str, useful: bool, note: str = "") -> Any:
        return await asyncio.to_thread(self.store.record_feedback, key, version, agent_id, useful, note)

    async def record_use(self, task_id: str, agent_id: str, key: str, version: int,
                         purpose: str = "") -> Any:
        return await asyncio.to_thread(self.store.record_use, task_id, agent_id, key, version, purpose)

    async def scores(self, key: str, version: Optional[int] = None) -> dict:
        return await asyncio.to_thread(self.store.scores, key, version)

    async def on_verdict(self, task_id: str, passed: bool) -> Any:
        return await asyncio.to_thread(self.gov.on_verdict, task_id, passed)

    # -- board events -------------------------------------------------------
    def on_board_event(self, ev: Any) -> None:
        """``board/event`` listener: verdicts become outcome scores."""
        if not isinstance(ev, dict) or ev.get("op") != "verdict" or not ev.get("task_id"):
            return
        tid, passed = str(ev["task_id"]), bool(ev.get("passed"))
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            self._verdict_sync(tid, passed)
            return
        fut = loop.create_task(asyncio.to_thread(self._verdict_sync, tid, passed))
        self._pending.add(fut)
        fut.add_done_callback(self._pending.discard)

    def _verdict_sync(self, task_id: str, passed: bool) -> None:
        try:
            self.gov.on_verdict(task_id, passed)
        except Exception:
            log.exception("lex: recording the outcome of %s failed", task_id)

    async def drain(self) -> None:
        """Wait for outcome recordings still running (tests, shutdown)."""
        while self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)

    def close(self) -> None:
        for f in list(self._pending):
            f.cancel()


def _missing(key: str, version: Optional[int]) -> str:
    return f"not found: {key}" + (f"@{version}" if version is not None else " (no active version)")


# ---------------------------------------------------------------------------
# the tools


class LexTools:
    """Tool handlers. ``get_lex`` returns the ``LexService``; ``get_polis``
    the ``PolisCore`` or None."""

    def __init__(self, get_lex: Callable[[], Optional[LexService]],
                 get_polis: Callable[[], Any] = lambda: None, config: Optional[Config] = None):
        self.get_lex = get_lex
        self.get_polis = get_polis
        self.config = config or Config()

    # -- pinning ------------------------------------------------------------
    def _pinned(self, agent: Any, key: str, explicit: Optional[int]) -> tuple[Optional[int], bool]:
        """The version to read: explicit, else this task's pin, else None (active)."""
        if explicit is not None:
            return explicit, False
        tid = task_of(agent)
        if tid is not None:
            v = task_pins(agent, tid).get(key)
            if v is not None:
                return int(v), True
        return None, False

    async def _pin(self, lex: LexService, agent: Any, key: str, version: int, purpose: str) -> bool:
        """Record that the agent's task used key@version (once per task).
        Returns True if this is a new pin."""
        tid = task_of(agent)
        if tid is None:
            return False
        pins = task_pins(agent, tid)
        m = _meta(agent)
        used: list = m.setdefault("lex.used", []) if m is not None else []
        ref = f"{key}@{version}"
        new_pin = key not in pins
        if new_pin:
            pins[key] = version
        if ref in used:
            return new_pin
        used.append(ref)
        try:
            await lex.record_use(tid, _caller_id(agent), key, version, purpose)
        except Exception:
            log.exception("lex: record_use %s for %s failed", ref, tid)
        await self._journal(agent, ref)
        return new_pin

    async def _journal(self, agent: Any, ref: str) -> None:
        polis = self.get_polis()
        ident = getattr(agent, "identity", None)
        lease = _lease(agent)
        if polis is None or ident is None or lease is None:
            return
        try:
            j = getattr(polis, "journal", None)
            if j is None:
                return
            r = j(ident, lease, "note", {"lex_pin": ref})
            if inspect.isawaitable(r):
                await r
        except Exception:  # a refused journal write must not fail the read
            log.debug("lex: journal note for %s failed", ref, exc_info=True)

    # -- lex_search ---------------------------------------------------------
    async def lex_search(self, args: dict, inv: ToolInvocation) -> ToolResult:
        lex = self.get_lex()
        if lex is None:
            return _err("Lex is not loaded")
        query = str(args.get("query") or "").strip()
        if not query:
            return _err("query is required")
        try:
            k = max(1, min(int(args.get("k") or 8), 50))
        except (TypeError, ValueError):
            return _err("k must be an integer")
        kw: dict[str, Any] = {}
        if args.get("domain"):
            kw["domain"] = str(args["domain"])
        if args.get("kind"):
            kw["kinds"] = [str(args["kind"])]
        hits = await lex.search(query, k, **kw)
        if not hits:
            return ToolResult(f"no definitions match {query!r}; if one is needed, propose it with "
                              "lex_propose", data=[])
        lines, data = [], []
        for defn, score in hits:
            lines.append(f"{defn.ref} [{defn.tier}] {defn.title} — {one_line(defn, self.config.preview_chars)}")
            data.append({"key": defn.key, "version": defn.version, "kind": defn.kind, "tier": defn.tier,
                         "status": defn.status, "title": defn.title, "score": round(float(score), 4)})
        return ToolResult("\n".join(lines), data=data)

    # -- lex_get ------------------------------------------------------------
    async def lex_get(self, args: dict, inv: ToolInvocation) -> ToolResult:
        lex = self.get_lex()
        if lex is None:
            return _err("Lex is not loaded")
        key = str(args.get("key") or "").strip()
        if not key:
            return _err("key is required")
        try:
            explicit = _int(args.get("version"), "version")
        except ValueError as e:
            return _err(str(e))
        agent = inv.agent if inv is not None else None
        version, from_pin = self._pinned(agent, key, explicit)
        defn = await lex.get(key, version)
        if defn is None:
            return await self._not_found(lex, key, version)
        await self._pin(lex, agent, defn.key, defn.version, "get")
        try:
            scores = await lex.scores(defn.key, defn.version)
        except Exception:
            scores = None
        out = defn.to_dict()
        out.update(ref=defn.ref, scores=scores, pinned=task_of(agent) is not None,
                   from_pin=from_pin)
        return _ok(out)

    async def _not_found(self, lex: LexService, key: str, version: Optional[int]) -> ToolResult:
        try:
            latest = await asyncio.to_thread(lex.store.latest, key)
        except Exception:
            latest = None
        msg = _missing(key, version)
        if latest is not None and version is None:
            msg += f"; the latest version is {latest.ref} ({latest.status}, {latest.tier})"
        elif latest is None:
            msg += "; use lex_search, or propose it with lex_propose"
        return ToolResult(msg, is_error=True, data=None)

    # -- lex_eval -----------------------------------------------------------
    async def lex_eval(self, args: dict, inv: ToolInvocation) -> ToolResult:
        lex = self.get_lex()
        if lex is None:
            return _err("Lex is not loaded")
        key = str(args.get("key") or "").strip()
        if not key:
            return _err("key is required")
        env = args.get("input")
        if env is None:
            env = {}
        if not isinstance(env, dict):
            return _err("input must be an object: {\"rows\": [...]} for a metric, {\"row\": {...}} for a "
                        "rule, the params for a function")
        try:
            explicit = _int(args.get("version"), "version")
        except ValueError as e:
            return _err(str(e))
        agent = inv.agent if inv is not None else None
        version, from_pin = self._pinned(agent, key, explicit)
        tid = task_of(agent)
        pins = dict(task_pins(agent, tid)) if tid is not None else {}
        pins.pop(key, None)
        try:
            defn, value, deps = await asyncio.to_thread(lex.evaluate_sync, key, env, version, pins)
        except LookupError:
            return await self._not_found(lex, key, version)
        except Exception as e:  # ExprError and friends: the model can fix its input
            return _err(f"cannot evaluate {key}{'@' + str(version) if version else ''}: "
                        f"{type(e).__name__}: {e}", error=type(e).__name__)
        await self._pin(lex, agent, defn.key, defn.version, "eval")
        for dk, dv in deps.items():
            await self._pin(lex, agent, dk, dv, f"dependency of {defn.ref}")
        out = {"key": defn.key, "version": defn.version, "ref": defn.ref, "kind": defn.kind,
               "tier": defn.tier, "value": value, "dependencies": deps,
               "pinned": tid is not None, "from_pin": from_pin}
        return _ok(out)

    # -- lex_propose --------------------------------------------------------
    async def lex_propose(self, args: dict, inv: ToolInvocation) -> ToolResult:
        lex = self.get_lex()
        if lex is None:
            return _err("Lex is not loaded")
        raw = args.get("definition")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                return _err("definition must be an object (or its JSON text)")
        if not isinstance(raw, dict):
            return _err("definition must be an object with key, kind, title, spec ...")
        rationale = str(args.get("rationale") or "").strip()
        if not rationale:
            return _err("rationale is required: say why this definition is needed or what was wrong")
        missing = [f for f in ("key", "kind", "title") if not raw.get(f)]
        if missing:
            return _err(f"definition needs {', '.join(missing)}")
        ev = args.get("expected_version")
        try:
            expected = 0 if (ev is not False and ev in (0, "0")) else _int(ev, "expected_version")
        except ValueError:
            return _err("expected_version must be an integer (0 for a new key)")
        agent = inv.agent if inv is not None else None
        author = _caller_id(agent)
        data = {k: v for k, v in raw.items() if k not in _SERVER_FIELDS}
        try:
            defn = Definition.from_dict(data)
        except (TypeError, ValueError) as e:
            return _err(f"bad definition: {e}")
        defn.author = author
        tid = task_of(agent)
        if tid and not any(getattr(s, "kind", None) == "task" and getattr(s, "ref", None) == tid
                           for s in defn.sources):
            defn.sources.append(Source("task", tid, "proposed while working this task"))
        try:
            report = await lex.propose(defn, author, expected, rationale)
        except Exception as e:  # noqa: BLE001 - every failure becomes a result the model reads
            cur = getattr(e, "current", None)
            if type(e).__name__ == "Conflict":
                cv = getattr(cur, "version", cur if isinstance(cur, int) else None)
                return _err(f"conflict on {defn.key}: someone wrote version {cv} first; read it with "
                            f"lex_get and propose again with expected_version {cv}",
                            conflict=True, current_version=cv)
            if isinstance(e, (ValueError, PermissionError, LookupError)):
                return _err(f"proposal refused: {e}")
            raise
        latest = None
        try:
            latest = await asyncio.to_thread(lex.load, defn.key, report.version)
        except Exception:
            latest = None
        return _ok(summarise_report(report, latest))

    # -- lex_feedback -------------------------------------------------------
    async def lex_feedback(self, args: dict, inv: ToolInvocation) -> ToolResult:
        lex = self.get_lex()
        if lex is None:
            return _err("Lex is not loaded")
        key = str(args.get("key") or "").strip()
        if not key:
            return _err("key is required")
        useful = args.get("useful")
        if not isinstance(useful, bool):
            return _err("useful must be true or false")
        try:
            version = _int(args.get("version"), "version")
        except ValueError as e:
            return _err(str(e))
        agent = inv.agent if inv is not None else None
        if version is None:
            version, _ = self._pinned(agent, key, None)
        if version is None:
            defn = await lex.get(key)
            if defn is None:
                return await self._not_found(lex, key, None)
            version = defn.version
        note = str(args.get("note") or "")
        await lex.feedback(key, version, _caller_id(agent), useful, note)
        return _ok({"key": key, "version": version, "useful": useful, "recorded": True})

    # -- lex_lineage --------------------------------------------------------
    async def lex_lineage(self, args: dict, inv: ToolInvocation) -> ToolResult:
        lex = self.get_lex()
        if lex is None:
            return _err("Lex is not loaded")
        key = str(args.get("key") or "").strip()
        if not key:
            return _err("key is required")
        try:
            version = _int(args.get("version"), "version")
        except ValueError as e:
            return _err(str(e))
        out = await lex.lineage(key, version)
        if out is None:
            return await self._not_found(lex, key, version)
        return _ok(out)

    # -- specs --------------------------------------------------------------
    def tools(self) -> list[Tool]:
        ver = {"type": "integer", "minimum": 1,
               "description": "a specific version; omit for the version pinned in this task, else the active one"}
        return [
            Tool("lex_search",
                 "Search the shared business definitions (terms, rules, metrics, functions, facts). "
                 "Returns one line per match: key@version [tier] title — meaning. Governed definitions "
                 "were approved by a steward; prefer them.",
                 {"type": "object",
                  "properties": {"query": {"type": "string", "description": "words, e.g. 'eligible input tax credit'"},
                                 "kind": {"type": "string", "enum": ["term", "concept", "relation", "function",
                                                                     "metric", "rule", "fact"]},
                                 "domain": {"type": "string", "description": "e.g. gst"},
                                 "k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8}},
                  "required": ["query"]},
                 self.lex_search, permission="read", meta={"lex": True}),
            Tool("lex_get",
                 "Read one definition in full: spec (the executable rule), examples, body, sources, tier and "
                 "outcome scores. The version you read is pinned to your current task: later reads in the "
                 "same task return the same version.",
                 {"type": "object",
                  "properties": {"key": {"type": "string", "description": "domain/name, e.g. gst/itc_eligible"},
                                 "version": ver},
                  "required": ["key"]},
                 self.lex_get, permission="read", meta={"lex": True}),
            Tool("lex_eval",
                 "Evaluate a definition on your input and return its value, so you apply the shared rule "
                 "exactly as the verifier does. input is the environment: {\"rows\": [...]} for a metric, "
                 "{\"row\": {...}} for a rule, the params for a function. Pins the version (and the versions "
                 "of the definitions it uses) to your task.",
                 {"type": "object",
                  "properties": {"key": {"type": "string"},
                                 "input": {"type": "object"},
                                 "version": ver},
                  "required": ["key", "input"]},
                 self.lex_eval, permission="read", meta={"lex": True}),
            Tool("lex_propose",
                 "Propose a new definition, or a new version of one that is missing or wrong. It is checked "
                 "automatically (spec shape, examples, conflicts with existing definitions on sample data) and "
                 "then waits for a human steward; you cannot approve it. Give key, kind, title, spec, body, "
                 "examples [{name, input, expect}], sources [{kind, ref, note}], depends_on.",
                 {"type": "object",
                  "properties": {"definition": {"type": "object",
                                                "description": "{key, kind, title, spec, body, synonyms, "
                                                               "examples, sources, depends_on}"},
                                 "rationale": {"type": "string", "description": "why it is needed or what was wrong"},
                                 "expected_version": {"type": "integer", "minimum": 0,
                                                      "description": "the key's latest version you read "
                                                                     "(0 for a new key); omit to use the latest"}},
                  "required": ["definition", "rationale"]},
                 self.lex_propose, permission="memory", meta={"lex": True}),
            Tool("lex_feedback",
                 "Say whether a definition was useful for your task (and why, in note). Feeds its score.",
                 {"type": "object",
                  "properties": {"key": {"type": "string"},
                                 "version": {"type": "integer", "minimum": 1},
                                 "useful": {"type": "boolean"},
                                 "note": {"type": "string"}},
                  "required": ["key", "useful"]},
                 self.lex_feedback, permission="read", meta={"lex": True}),
            Tool("lex_lineage",
                 "Where a definition comes from and what rests on it: sources, versions, reviews, the "
                 "definitions it uses and those that use it, and the tasks that used it.",
                 {"type": "object",
                  "properties": {"key": {"type": "string"}, "version": {"type": "integer", "minimum": 1}},
                  "required": ["key"]},
                 self.lex_lineage, permission="read", meta={"lex": True}),
        ]


def summarise_report(report: Any, defn: Optional[Definition] = None) -> dict:
    """A compact CheckReport for a model."""
    examples = list(getattr(report, "examples", None) or [])
    failed = [{"name": e.name, "got": e.got, "expected": e.expected, "error": e.error}
              for e in examples if not e.ok]
    conflicts = [{"other": c.other, "total": c.total, "differ": c.differ, "rate": round(c.rate, 4),
                  "examples": list(c.examples or [])[:2]}
                 for c in (getattr(report, "conflicts", None) or [])]
    out: dict[str, Any] = {
        "key": report.key, "version": report.version, "ref": f"{report.key}@{report.version}",
        "ok": bool(report.ok), "errors": list(report.errors or []), "warnings": list(report.warnings or []),
        "examples": {"total": len(examples), "passed": len(examples) - len(failed), "failed": failed},
        "conflicts": conflicts,
    }
    if defn is not None:
        out["status"], out["tier"] = defn.status, defn.tier
    if defn is not None and defn.status == "active":
        out["next"] = "the policy activated it; it is in use now"
    elif report.ok:
        out["next"] = "checks passed; it waits for a steward to approve it (agents cannot approve)"
    else:
        out["next"] = "checks failed; fix the errors and propose again"
    return out


# ---------------------------------------------------------------------------
# the system prompt section


class PromptCache:
    """The prompt section's searches, shared by every agent of the process.

    The section is built on each agent's first turn from a search of its
    task text. :meth:`LexStore.search` depends only on the query's tokens
    that some definition is indexed under (others match nothing) and on the
    store's contents, so its hits are kept per (those tokens, store
    generation): agents whose tasks differ only in ids, numbers and other
    words Lex does not know share one search (agents starting together wait
    for the same one), and a task with no Lex word at all costs neither a
    search nor a hop to a worker thread. The store's generation
    (:meth:`LexStore.generation`, one indexed read on the loop's connection)
    moves in the same transaction as any write that can change a search
    result, in this process or another, and starts a new cache."""

    def __init__(self, max_entries: int = 4096):
        self.max_entries = max_entries
        self.gen: Any = None
        self.vocab: Optional["asyncio.Future"] = None
        self.hits: "OrderedDict[frozenset, asyncio.Future]" = OrderedDict()
        self.searches = 0
        self.reused = 0

    def _check(self, gen: Any) -> None:
        if gen != self.gen:
            self.gen, self.vocab = gen, None
            self.hits.clear()

    async def vocabulary(self, gen: Any, load: Callable[[], frozenset]) -> frozenset:
        self._check(gen)
        fut = self.vocab
        if fut is None:
            fut = self.vocab = asyncio.ensure_future(asyncio.to_thread(load))
        try:
            return await asyncio.shield(fut)
        except Exception:
            if self.vocab is fut:
                self.vocab = None
            raise

    async def search(self, gen: Any, toks: frozenset, run: Callable[[], list]) -> list:
        self._check(gen)
        fut = self.hits.get(toks)
        if fut is None:
            self.searches += 1
            fut = asyncio.ensure_future(asyncio.to_thread(run))
            self.hits[toks] = fut
            while len(self.hits) > self.max_entries:
                self.hits.popitem(last=False)
        else:
            self.reused += 1
            self.hits.move_to_end(toks)
        try:
            return await asyncio.shield(fut)
        except Exception:
            if self.hits.get(toks) is fut:
                self.hits.pop(toks, None)
            raise


def make_prompt_section(get_lex: Callable[[], Optional[LexService]], config: Config,
                        cache: Optional[PromptCache] = None) -> Callable[[Any], Any]:
    cache = cache if cache is not None else PromptCache()

    async def section(agent: Any) -> str:
        lex = get_lex()
        if lex is None:
            return ""
        query = " ".join(first_user_text(agent).split())[:2000]
        if not query:
            return ""
        m = _meta(agent)
        cached = m.get("lex.prompt") if m is not None else None
        if isinstance(cached, dict) and cached.get("query") == query:
            return cached.get("text", "")
        store = lex.store
        gen = None
        if callable(getattr(store, "generation", None)) and callable(getattr(store, "vocabulary", None)):
            try:
                gen = (id(store), store.generation())
            except Exception:  # noqa: BLE001 - an unreadable store: search as before
                gen = None
        if gen is None:
            text = await asyncio.to_thread(render_prompt, lex, query, config, agent)
        else:
            vocab = await cache.vocabulary(gen, store.vocabulary)
            toks = frozenset(t for t in _lex_search_tokens(query) if t in vocab)
            if not toks:
                text = ""
            else:
                q = " ".join(sorted(toks))
                hits = await cache.search(gen, toks, lambda: prompt_hits(lex, q, config))
                text = render_hits(hits, config, agent)
        if m is not None:
            m["lex.prompt"] = {"query": query, "text": text}
        return text
    section.cache = cache  # type: ignore[attr-defined]
    return section


def _lex_search_tokens(text: str) -> list[str]:
    from polis.lex.search import tokenize
    return tokenize(text)


def prompt_hits(lex: LexService, query: str, config: Config) -> list:
    """The definitions the prompt lists for ``query`` (active ones, governed
    first, relevance order kept within a tier, at most ``prompt_k``)."""
    k = max(1, int(config.prompt_k))
    try:
        hits = lex.store.search(query, k=k * 3)
    except Exception:
        log.exception("lex: prompt search failed")
        return []
    hits = [h for h in hits if h[0].status == "active"]
    return sorted(hits, key=lambda h: -TIER_RANK.get(h[0].tier, 0))[:k]


def render_hits(hits: list, config: Config, agent: Any = None) -> str:
    """The prompt section for ``hits`` (with the agent's task pins)."""
    if not hits:
        return ""
    tid = task_of(agent)
    pins = dict(task_pins(agent, tid)) if (tid is not None and _meta(agent) is not None) else {}
    lines = [PROMPT_HEADER]
    for defn, _ in hits:
        v = pins.get(defn.key, defn.version)
        pin = " pinned" if defn.key in pins else ""
        lines.append(f"- {defn.key}@{v} ({defn.tier}{pin}): {defn.title} — "
                     f"{one_line(defn, config.preview_chars)}; use lex_get for the full rule")
    return "\n".join(lines) + "\n" + PROMPT_RULES


def render_prompt(lex: LexService, query: str, config: Config, agent: Any = None) -> str:
    return render_hits(prompt_hits(lex, query, config), config, agent)


# ---------------------------------------------------------------------------
# the plugin


def _setting(ctx: Any, key: str, default: Any) -> Any:
    settings = ctx.get("settings")
    if settings is None:
        return default
    try:
        v = settings.get(key, None)
    except Exception:
        return default
    return default if v is None else v


def open_db(path: str) -> Any:
    from polis.store import Store
    if path == ":memory:":  # connections are per thread: use a private temp file
        path = os.path.join(tempfile.mkdtemp(prefix="polis-lex-"), "lex.db")
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return Store(path)


class Plugin(_Plugin):
    """Provides service ``lex``, the six Lex tools, the ``lex`` prompt section
    and verdict -> outcome recording."""

    name = "lex"
    requires = ("tools",)
    provides = ("lex",)
    Config = Config

    def setup(self) -> None:
        ctx = self.ctx
        cfg = self.config if isinstance(self.config, Config) else Config(**(self.config or {}))
        defaults = Config()
        if cfg.db is None:
            cfg.db = _setting(ctx, "lex.db", None)
        if not cfg.packs:
            cfg.packs = list(_setting(ctx, "lex.packs", []) or [])
        if cfg.prompt_k == defaults.prompt_k:
            try:
                cfg.prompt_k = int(_setting(ctx, "lex.prompt_k", cfg.prompt_k))
            except (TypeError, ValueError):
                pass
        if not cfg.stewards:
            cfg.stewards = list(_setting(ctx, "lex.stewards", []) or [])
        self.config = cfg

        polis = ctx.get("polis")
        if cfg.db:
            db = open_db(cfg.db)
            ctx.effect(db.close)
        elif polis is not None and getattr(polis, "store", None) is not None:
            db = polis.store
        else:
            ws = getattr(ctx.root(), "workspace", None) or os.getcwd()
            db = open_db(os.path.join(ws, ".polis", "lex.db"))
            ctx.effect(db.close)

        self.service = LexService(db, polis=polis, stewards=cfg.stewards, emit=ctx.emit)
        ctx.effect(self.service.close)
        self.seeded = seed_packs(self.service.store, db, cfg.packs)
        ctx.provide("lex", self.service)

        self.handlers = LexTools(lambda: ctx.get("lex"), lambda: ctx.get("polis"), cfg)
        for tool in self.handlers.tools():
            ctx.effect(ctx.tools.register(tool))

        ctx.on("board/event", self.service.on_board_event)

        sp = ctx.get("system_prompt")
        if sp is not None and cfg.prompt:
            ctx.effect(sp.add("lex", make_prompt_section(lambda: ctx.get("lex"), cfg), PROMPT_ORDER))


__all__ = ["Plugin", "Config", "LexService", "LexTools", "seed_packs", "summarise_report",
           "render_prompt", "one_line", "task_of", "task_pins", "jsonable"]
