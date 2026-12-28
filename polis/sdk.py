"""The Python SDK: drive a Polis harness from code.

::

    from polis.sdk import Polis

    async with Polis(profile="headless", model="deepseek-chat") as p:
        @p.tool
        def lookup(gstin: str) -> str:
            "Look up a taxpayer by GSTIN."
            return "..."

        result = await p.run("Reconcile the March invoices", agent="general")
        async for ev in p.stream("Summarise the board"):
            print(ev["type"], ev)
        report = await p.swarm("Audit 200 invoices", workers=16)

``Polis`` builds a :class:`~polis.kernel.Harness` (from a profile, or from
explicit plugin rows), starts it on ``async with`` and stops it on exit.
Everything goes through the harness services (``agents``, ``sessions``,
``tools``, ``subagents``, ``orchestrator``), so the SDK works with any
plugin that satisfies those seams.

``stream()`` yields plain dicts::

    {"type": "text", "text": "...", "session_id", "agent", "subagent": bool}
    {"type": "assistant", "content", "tool_calls", "session_id", "subagent"}
    {"type": "tool_call", "id", "name", "arguments", "session_id", "subagent"}
    {"type": "tool_result", "tool_call_id", "name", "content", "is_error", "session_id", "subagent"}
    {"type": "subagent", "event": "spawned" | "finished", "child_session", ...}
    {"type": "error", "error", "session_id"}
    {"type": "result", "output", "status", "session_id", "usage", "steps", "error", "result"}

Events are filtered to the run's own session and the sessions of its
subagents (any session whose ``parent_session`` chain leads to it).

``run_sync(prompt, **kw)`` is the one-liner for scripts.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import typing
from typing import Any, AsyncIterator, Callable, Iterable, Optional, Union

from polis.kernel import Context, Harness, Tool, ToolInvocation, apply_patch, deep_merge
from polis.kernel.types import (AgentResult, AgentSpec, LLMRequest, LLMResponse, Message, StreamChunk,
                                Usage, EV_ASSISTANT, EV_ERROR, EV_META, EV_SUBAGENT, EV_SUBAGENT_DONE,
                                EV_TOOL_RESULT, EV_USER)

__all__ = ["Polis", "run_sync", "function_tool"]

_SPEC_FIELDS = {f.name for f in dataclasses.fields(AgentSpec)}
_POLIS_KWARGS = ("profile", "patches", "settings", "workspace", "rows", "model", "yes")


# -- tools from Python functions ---------------------------------------------------

_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean",
                               list: "array", tuple: "array", dict: "object"}


def _schema_for(tp: Any) -> dict:
    origin = typing.get_origin(tp)
    if origin is Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _schema_for(args[0]) if len(args) == 1 else {}
    if origin is typing.Literal:
        vals = list(typing.get_args(tp))
        return {"enum": vals}
    if origin in (list, tuple, set):
        args = typing.get_args(tp)
        out: dict = {"type": "array"}
        if args and args[0] is not Ellipsis:
            out["items"] = _schema_for(args[0])
        return out
    if origin is dict:
        return {"type": "object"}
    t = _JSON_TYPES.get(tp)
    return {"type": t} if t else {}


def _resolve(ann: Any, fn: Callable[..., Any]) -> Any:
    if not isinstance(ann, str):
        return ann
    ns = {**vars(typing), **getattr(fn, "__globals__", {})}
    try:
        return eval(ann, ns)  # annotations of the caller's own function
    except Exception:
        return inspect.Parameter.empty


def _parse_doc(doc: Optional[str]) -> tuple[str, dict[str, str]]:
    if not doc:
        return "", {}
    desc_lines: list[str] = []
    params: dict[str, str] = {}
    in_args = False
    for raw in doc.splitlines():
        line = raw.strip()
        if line.lower().rstrip(":") in ("args", "arguments", "parameters", "params"):
            in_args = True
            continue
        if in_args:
            if ":" in line:
                name, _, text = line.partition(":")
                params[name.strip().split(" ")[0].lstrip("*")] = text.strip()
            elif not line:
                in_args = False
            continue
        if line or desc_lines:
            desc_lines.append(line)
    return " ".join(l for l in desc_lines if l).strip(), params


def function_tool(fn: Callable[..., Any], name: Optional[str] = None, permission: str = "none",
                  timeout: Optional[float] = None, description: Optional[str] = None) -> Tool:
    """Build a :class:`Tool` from a Python function.

    Uses ``polis.plugins.tools.tool_from_function`` when that plugin is
    importable; otherwise builds the JSON Schema from type hints and the
    docstring here. A parameter named ``inv`` receives the invocation."""
    try:
        from polis.plugins.tools import tool_from_function  # type: ignore[attr-defined]
    except Exception:
        tool_from_function = None
    if tool_from_function is not None:
        try:
            accepted = inspect.signature(tool_from_function).parameters
            kw = {k: v for k, v in {"name": name, "permission": permission, "timeout": timeout,
                                    "description": description}.items() if k in accepted}
            t = tool_from_function(fn, **kw)
            if hasattr(t, "name") and hasattr(t, "handler") and hasattr(t, "parameters"):
                return t
        except Exception:
            pass
    return _build_tool(fn, name, permission, timeout, description)


def _build_tool(fn: Callable[..., Any], name: Optional[str], permission: str,
                timeout: Optional[float], description: Optional[str]) -> Tool:
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # e.g. a name only defined locally: resolve one by one
        hints = {n: _resolve(p.annotation, fn) for n, p in sig.parameters.items()}
    doc_desc, doc_params = _parse_doc(inspect.getdoc(fn))
    props: dict[str, dict] = {}
    required: list[str] = []
    wants_inv = False
    for pname, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        hint = hints.get(pname, p.annotation)
        if pname in ("inv", "_inv") or hint is ToolInvocation:
            wants_inv = True
            continue
        schema = _schema_for(hint) if hint is not inspect.Parameter.empty else {}
        if pname in doc_params:
            schema["description"] = doc_params[pname]
        if p.default is inspect.Parameter.empty:
            required.append(pname)
        elif p.default is None or isinstance(p.default, (str, int, float, bool)):
            schema["default"] = p.default
        props[pname] = schema
    params: dict = {"type": "object", "properties": props}
    if required:
        params["required"] = required
    inv_name = next((n for n in sig.parameters if n in ("inv", "_inv")
                     or hints.get(n) is ToolInvocation), None)

    async def handler(args: dict, inv: ToolInvocation) -> Any:
        kwargs = {k: v for k, v in (args or {}).items() if k in props}
        if wants_inv and inv_name:
            kwargs[inv_name] = inv
        out = fn(**kwargs)
        if inspect.isawaitable(out):
            out = await out
        return out

    return Tool(name or fn.__name__, description or doc_desc or fn.__name__, params, handler,
                permission=permission, timeout=timeout)


# -- the SDK -----------------------------------------------------------------------

class Polis:
    """A harness you can run agents on. Use as ``async with Polis(...) as p``."""

    def __init__(self, profile: str = "headless", patches: Iterable[Iterable[dict]] = (),
                 settings: Optional[dict] = None, workspace: Optional[str] = None,
                 rows: Optional[list[dict]] = None, model: Optional[str] = None, yes: bool = False):
        self.profile = profile
        self.model = model
        self.yes = yes
        extra: dict = {}
        if model:
            extra["llm"] = {"model": model}
        if yes:  # unattended: approve everything (the approval plugin reads these)
            extra["approval"] = {"preset": "full-auto", "ask": "allow"}
        merged = deep_merge(settings or {}, extra)
        patches = [list(layer) for layer in patches]
        if rows is not None:
            r = list(rows)
            for layer in patches:
                r = apply_patch(r, layer)
            self._harness = Harness(r, merged, workspace)
        else:
            self._harness = Harness.from_profile(profile, patches=patches, settings=merged,
                                                 workspace=workspace)
        self._pending_tools: list[Tool] = []
        self._unregister: list[Callable[[], Any]] = []
        self._root_agent: Any = None

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> "Polis":
        if not self._harness.started:
            try:
                await self._harness.start()
            except BaseException:
                await self._harness.ctx.dispose()  # undo the plugins that did load
                raise
        for t in self._pending_tools:
            self._register_now(t)
        self._pending_tools.clear()
        return self

    async def close(self) -> None:
        while self._unregister:
            try:
                self._unregister.pop()()
            except Exception:
                pass
        if self._harness.started:
            await self._harness.stop()

    async def __aenter__(self) -> "Polis":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    @property
    def harness(self) -> Harness:
        return self._harness

    @property
    def ctx(self) -> Context:
        return self._harness.ctx

    @property
    def workspace(self) -> str:
        return self._harness.workspace

    # -- agents ----------------------------------------------------------------
    def agent_spec(self, agent: Union[str, AgentSpec] = "general", **overrides: Any) -> AgentSpec:
        """The spec ``run`` would use: a preset (or ``AgentSpec``) plus overrides."""
        if isinstance(agent, AgentSpec):
            spec = dataclasses.replace(agent)
        else:
            agents = self.ctx.get("agents")
            presets = {}
            if agents is not None:
                try:
                    presets = agents.presets() or {}
                except Exception:
                    presets = {}
            base = presets.get(agent)
            spec = dataclasses.replace(base) if base is not None else AgentSpec(name=agent)
        unknown = set(overrides) - _SPEC_FIELDS
        if unknown:
            raise TypeError(f"unknown AgentSpec fields: {sorted(unknown)}")
        if overrides:
            spec = dataclasses.replace(spec, **overrides)
        if self.model and spec.model is None:
            spec.model = self.model
        if self.yes and "permission_preset" not in overrides:
            spec.permission_preset = "full-auto"
        return spec

    def _new_agent(self, prompt: str, agent: Union[str, AgentSpec], session: Optional[str],
                   overrides: dict) -> Any:
        spec = self.agent_spec(agent, **overrides)
        sessions = self.ctx.require("sessions")
        if session is not None:
            ses = sessions.open(session)
        else:
            ses = sessions.create(meta={"title": prompt[:80], "agent": spec.name,
                                        "cwd": self.workspace, "source": "sdk"})
        return self.ctx.require("agents").create(spec, session=ses, workspace=self.workspace)

    async def run(self, prompt: str, agent: Union[str, AgentSpec] = "general",
                  session: Optional[str] = None, **spec_overrides: Any) -> AgentResult:
        """Run one agent on ``prompt`` (in a new session, or ``session`` to continue)."""
        await self._ensure_started()
        a = self._new_agent(prompt, agent, session, spec_overrides)
        return await a.run(prompt)

    async def stream(self, prompt: str, agent: Union[str, AgentSpec] = "general",
                     session: Optional[str] = None, use_llm_stream: bool = True,
                     **spec_overrides: Any) -> AsyncIterator[dict]:
        """Run one agent and yield its events (and its subagents') as dicts.

        With ``use_llm_stream`` (default) model calls of the run go through
        ``llm.stream`` so text arrives as deltas; providers that already emit
        ``llm/stream`` are not reported twice."""
        await self._ensure_started()
        a = self._new_agent(prompt, agent, session, spec_overrides)
        root_sid = a.session.id
        tracker = _SessionTracker(root_sid, self.ctx.get("sessions"))
        q: asyncio.Queue = asyncio.Queue()
        seen_chunks: dict[int, Any] = {}  # id(chunk) -> chunk (kept alive so ids stay unique)
        sub = Context(self.ctx, "sdk-stream")

        def tag(sid: str) -> dict:
            return {"session_id": sid, "subagent": sid != root_sid}

        def push_text(chunk: Any, meta: dict) -> None:
            if id(chunk) in seen_chunks:
                return
            seen_chunks[id(chunk)] = chunk
            text = getattr(chunk, "text", "") or ""
            if text:
                sid = str(meta.get("session_id") or "")
                q.put_nowait({"type": "text", "text": text, "agent": meta.get("agent"), **tag(sid)})

        def on_llm_stream(chunk: Any, meta: Any = None, *_: Any) -> None:
            meta = meta if isinstance(meta, dict) else {}
            sid = str(meta.get("session_id") or "")
            if sid and tracker.belongs(sid):
                push_text(chunk, meta)

        def on_session_event(ev: Any, *_: Any) -> None:
            sid = getattr(ev, "session_id", "") or ""
            data = getattr(ev, "data", {}) or {}
            etype = getattr(ev, "type", "")
            if etype == EV_META and isinstance(data, dict) and data.get("parent_session"):
                tracker.link(sid, str(data["parent_session"]))
            if not sid or not tracker.belongs(sid):
                return
            for item in _event_items(etype, data, tracker):
                q.put_nowait({**item, **tag(sid)})

        async def via_stream(req: LLMRequest, next_: Callable) -> Any:
            meta = req.meta or {}
            sid = str(meta.get("session_id") or "")
            llm = self.ctx.get("llm")
            if not use_llm_stream or not sid or not tracker.belongs(sid) \
                    or llm is None or not callable(getattr(llm, "stream", None)):
                return await next_(req)
            return await _complete_by_stream(llm, req, lambda c: push_text(c, meta), next_)

        sub.on("llm/stream", on_llm_stream)
        sub.on("session/event", on_session_event)
        sub.on("agent/request", via_stream, priority=-10_000)  # last: other interceptors run first
        task = asyncio.ensure_future(a.run(prompt))
        try:
            while True:
                getter = asyncio.ensure_future(q.get())
                done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    yield getter.result()
                    continue
                getter.cancel()
                break
            while not q.empty():
                yield q.get_nowait()
            result: AgentResult = task.result()
            yield {"type": "result", "output": result.output, "status": result.status,
                   "session_id": result.session_id, "usage": result.usage.to_dict(),
                   "steps": result.steps, "error": result.error, "result": result}
        finally:
            if not task.done():
                try:
                    a.cancel()
                except Exception:
                    pass
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
            await sub.dispose()

    async def swarm(self, goal: str, workers: int = 8, tasks: Optional[list[dict]] = None,
                    **kw: Any) -> dict:
        """Run the orchestrator: planner -> board -> ``workers`` -> verifier."""
        await self._ensure_started()
        return await self.ctx.require("orchestrator").run(goal, workers=workers, tasks=tasks, **kw)

    async def spawn(self, spec: Union[str, AgentSpec], task: str, parent: Any = None) -> AgentResult:
        """Spawn one subagent (``subagents.spawn``) under ``parent`` or an SDK root agent."""
        await self._ensure_started()
        return await self.ctx.require("subagents").spawn(parent or self._root(), spec, task)

    async def fan_out(self, jobs: list[tuple[Union[str, AgentSpec], str]],
                      concurrency: Optional[int] = None, parent: Any = None) -> list[AgentResult]:
        """Run many subagents in parallel (``subagents.fan_out``)."""
        await self._ensure_started()
        return await self.ctx.require("subagents").fan_out(parent or self._root(), jobs, concurrency)

    def _root(self) -> Any:
        if self._root_agent is None:
            spec = self.agent_spec("general")
            ses = self.ctx.require("sessions").create(meta={"title": "sdk root", "agent": spec.name,
                                                            "cwd": self.workspace, "source": "sdk"})
            self._root_agent = self.ctx.require("agents").create(spec, session=ses,
                                                                 workspace=self.workspace)
        return self._root_agent

    # -- tools -----------------------------------------------------------------
    def tool(self, fn: Optional[Callable] = None, *, name: Optional[str] = None,
             permission: str = "none", timeout: Optional[float] = None,
             description: Optional[str] = None) -> Any:
        """Decorator (``@p.tool`` or ``@p.tool(permission="read")``) that
        registers a Python function as a tool. Before ``start`` the tool is
        queued and registered when the harness starts. Returns ``fn`` with
        ``fn.tool`` set."""
        def wrap(f: Callable) -> Callable:
            t = function_tool(f, name=name, permission=permission, timeout=timeout,
                              description=description)
            if self._harness.started:
                self._register_now(t)
            else:
                self._pending_tools.append(t)
            try:
                f.tool = t  # type: ignore[attr-defined]
            except (AttributeError, TypeError):
                pass
            return f
        if fn is not None and callable(fn):
            return wrap(fn)
        return wrap

    def _register_now(self, t: Tool) -> None:
        unreg = self.ctx.require("tools").register(t)
        if callable(unreg):
            self._unregister.append(unreg)

    # -- sessions --------------------------------------------------------------
    def sessions(self, parent: Optional[str] = None) -> list[dict]:
        """Sessions known to the ``sessions`` service (children of ``parent``)."""
        return list(self.ctx.require("sessions").list(parent))

    async def _ensure_started(self) -> None:
        if not self._harness.started:
            await self.start()


class _SessionTracker:
    """Which sessions belong to a streamed run: the root and its descendants."""

    def __init__(self, root: str, sessions: Any, max_depth: int = 64):
        self.ours: set[str] = {root}
        self.foreign: set[str] = set()
        self.sessions = sessions
        self.max_depth = max_depth

    def link(self, child: str, parent: str) -> None:
        if parent in self.ours:
            self.ours.add(child)
            self.foreign.discard(child)

    def belongs(self, sid: str) -> bool:
        if sid in self.ours:
            return True
        if sid in self.foreign or self.sessions is None:
            return False
        chain: list[str] = []
        cur: Optional[str] = sid
        for _ in range(self.max_depth):
            if cur is None or cur in self.foreign:
                break
            if cur in self.ours:
                self.ours.update(chain)
                return True
            chain.append(cur)
            try:
                meta = self.sessions.open(cur).meta or {}
            except Exception:
                return False  # not resolvable yet; do not cache
            parent = meta.get("parent_session")
            cur = str(parent) if parent else None
        self.foreign.update(chain)
        return False


def _event_items(etype: str, data: Any, tracker: _SessionTracker) -> list[dict]:
    if not isinstance(data, dict):
        return []
    if etype == EV_ASSISTANT:
        calls = data.get("tool_calls") or []
        out = [{"type": "assistant", "content": data.get("content") or "",
                "tool_calls": calls, "usage": data.get("usage")}]
        for c in calls:
            out.append({"type": "tool_call", "id": c.get("id"), "name": c.get("name"),
                        "arguments": c.get("arguments") or {}})
        return out
    if etype == EV_TOOL_RESULT:
        return [{"type": "tool_result", "tool_call_id": data.get("tool_call_id"),
                 "name": data.get("name"), "content": data.get("content") or "",
                 "is_error": bool(data.get("is_error"))}]
    if etype == EV_SUBAGENT:
        child = data.get("child_session")
        if child:
            tracker.ours.add(str(child))
            tracker.foreign.discard(str(child))
        return [{"type": "subagent", "event": "spawned", **data}]
    if etype == EV_SUBAGENT_DONE:
        return [{"type": "subagent", "event": "finished", **data}]
    if etype == EV_ERROR:
        return [{"type": "error", "error": data.get("error")}]
    if etype == EV_USER:
        return [{"type": "user", "content": data.get("content") or ""}]
    return []


async def _complete_by_stream(llm: Any, req: LLMRequest, on_text: Callable[[Any], None],
                              fallback: Callable) -> LLMResponse:
    """Run ``req`` through ``llm.stream``; fall back to ``next`` if streaming
    is unavailable before the first chunk."""
    try:
        it = llm.stream(req)
        if inspect.isawaitable(it) and not hasattr(it, "__anext__"):
            it = await it
        aiter_ = it.__aiter__()
    except (NotImplementedError, AttributeError, TypeError):
        return await fallback(req)
    texts: list[str] = []
    calls: list = []
    final: Optional[LLMResponse] = None
    first = True
    while True:
        try:
            chunk: StreamChunk = await aiter_.__anext__()
        except StopAsyncIteration:
            break
        except NotImplementedError:
            if first:
                return await fallback(req)
            raise
        first = False
        if getattr(chunk, "text", ""):
            texts.append(chunk.text)
            on_text(chunk)
        if getattr(chunk, "tool_call", None) is not None:
            calls.append(chunk.tool_call)
        if getattr(chunk, "done", False):
            final = chunk.response
    if final is not None:
        return final
    return LLMResponse(Message("assistant", "".join(texts), calls), Usage(),
                       "tool_use" if calls else "end_turn", req.model or "")


def run_sync(prompt: str, **kw: Any) -> AgentResult:
    """``asyncio.run`` around ``Polis(...).run(prompt, ...)``.

    Keyword arguments named like ``Polis`` constructor parameters
    (``profile, patches, settings, workspace, rows, model, yes``) build the
    harness; the rest go to :meth:`Polis.run` (``agent``, spec overrides)."""
    ctor = {k: kw.pop(k) for k in list(kw) if k in _POLIS_KWARGS}

    async def main() -> AgentResult:
        async with Polis(**ctor) as p:
            return await p.run(prompt, **kw)
    return asyncio.run(main())
