"""The plugin kernel: contexts, services, events and effects.

Everything in the Polis harness is a plugin, in the spirit of DeepSeek
Harness (dsh) and its Cordis base. A plugin receives a child ``Context``,
provides services on it (``ctx.provide("llm", impl)``), listens to events
(``ctx.on("tools/pre-execute", fn)``) and registers effects. When the plugin
is unloaded, every effect it made is undone in reverse order: its services
disappear, its listeners are removed, its background tasks are cancelled.
That is what makes any part (the agent loop, the model adapter, the board)
swappable at run time.

Event dispatch has four modes:

* ``emit``      fire and forget, synchronous listeners (logging, metrics)
* ``serial``    awaited one after another in order; ``bail`` stops at the
                first listener that returns something other than None
* ``parallel``  awaited concurrently (durability work such as flushing)
* ``waterfall`` each listener gets ``(value, next)`` and may change the
                value, call ``await next(value)``, or short-circuit by not
                calling ``next`` (interception: approvals, caching, mocks)
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

log = logging.getLogger("polis.kernel")

Dispose = Callable[[], Any]
_seq = itertools.count()


class KernelError(Exception):
    pass


class MissingService(KernelError, AttributeError):
    pass


@dataclass(order=True)
class _Listener:
    priority: int
    order: int
    fn: Callable = field(compare=False)
    owner: "Context" = field(compare=False, repr=False)


class EventBus:
    """One bus per harness, shared by every context."""

    def __init__(self) -> None:
        self._listeners: dict[str, list[_Listener]] = {}

    def add(self, name: str, fn: Callable, owner: "Context", priority: int = 0) -> Dispose:
        lst = self._listeners.setdefault(name, [])
        entry = _Listener(-priority, next(_seq), fn, owner)
        lst.append(entry)
        lst.sort()

        def dispose() -> None:
            if entry in lst:
                lst.remove(entry)
        return dispose

    def listeners(self, name: str) -> list[Callable]:
        return [l.fn for l in self._listeners.get(name, [])]


async def _maybe_await(v: Any) -> Any:
    if inspect.isawaitable(v):
        return await v
    return v


class Context:
    """A node in the plugin tree. The root context is the harness itself."""

    def __init__(self, parent: Optional["Context"] = None, name: str = "root", config: Any = None):
        self.parent = parent
        self.name = name
        self.config = config
        self.bus: EventBus = parent.bus if parent else EventBus()
        self._services: dict[str, Any] = {} if parent is None else parent._services
        self._effects: list[Dispose] = []
        self._children: list["Context"] = []
        self._plugins: dict[str, "Context"] = parent._plugins if parent else {}
        self.disposed = False
        if parent is not None:
            parent._children.append(self)

    # -- services -----------------------------------------------------------
    def provide(self, name: str, impl: Any, replace: bool = False) -> Dispose:
        """Register a service. It is removed when this context is disposed."""
        if name in self._services and not replace:
            raise KernelError(f"service {name!r} is already provided")
        previous = self._services.get(name)
        self._services[name] = impl

        def dispose() -> None:
            if self._services.get(name) is impl:
                if previous is not None:
                    self._services[name] = previous
                else:
                    del self._services[name]
        return self.effect(dispose)

    def get(self, name: str, default: Any = None) -> Any:
        return self._services.get(name, default)

    def has(self, name: str) -> bool:
        return name in self._services

    def require(self, name: str) -> Any:
        try:
            return self._services[name]
        except KeyError:
            raise MissingService(f"service {name!r} is not provided (is its plugin loaded?)") from None

    def __getattr__(self, name: str) -> Any:
        # ctx.llm, ctx.tools ... ; only called when normal lookup fails
        if name.startswith("_"):
            raise AttributeError(name)
        services = self.__dict__.get("_services")
        if services is not None and name in services:
            return services[name]
        raise MissingService(f"service {name!r} is not provided (is its plugin loaded?)")

    @property
    def services(self) -> dict[str, Any]:
        return dict(self._services)

    # -- events ---------------------------------------------------------------
    def on(self, event: str, fn: Callable, priority: int = 0) -> Dispose:
        """Listen to an event. Higher priority runs first."""
        return self.effect(self.bus.add(event, fn, self, priority))

    def emit(self, event: str, *args: Any) -> None:
        for fn in self.bus.listeners(event):
            try:
                r = fn(*args)
                if inspect.isawaitable(r):  # tolerate async listeners
                    asyncio.ensure_future(r)
            except Exception:  # a broken logger must not break the agent
                log.exception("listener for %s failed", event)

    async def serial(self, event: str, *args: Any) -> list[Any]:
        return [await _maybe_await(fn(*args)) for fn in self.bus.listeners(event)]

    async def bail(self, event: str, *args: Any) -> Any:
        for fn in self.bus.listeners(event):
            r = await _maybe_await(fn(*args))
            if r is not None:
                return r
        return None

    async def parallel(self, event: str, *args: Any) -> list[Any]:
        fns = self.bus.listeners(event)
        return list(await asyncio.gather(*(_maybe_await(fn(*args)) for fn in fns)))

    async def waterfall(self, event: str, value: Any,
                        final: Optional[Callable[[Any], Awaitable[Any]]] = None) -> Any:
        """Run ``(value, next)`` listeners as a chain ending in ``final``."""
        fns = self.bus.listeners(event)

        async def call(i: int, v: Any) -> Any:
            if i < len(fns):
                return await _maybe_await(fns[i](v, lambda nv=None: call(i + 1, v if nv is None else nv)))
            if final is not None:
                return await _maybe_await(final(v))
            return v
        return await call(0, value)

    # -- effects ------------------------------------------------------------
    def effect(self, dispose: Dispose) -> Dispose:
        """Record something to undo when this context is disposed."""
        self._effects.append(dispose)

        def undo() -> Any:
            if dispose in self._effects:
                self._effects.remove(dispose)
                return dispose()
        return undo

    def task(self, coro: Awaitable[Any], name: Optional[str] = None) -> "asyncio.Task":
        """Start a background task that is cancelled with this context."""
        t = asyncio.ensure_future(coro)
        if name:
            try:
                t.set_name(name)
            except AttributeError:  # pragma: no cover
                pass
        self.effect(t.cancel)
        return t

    async def dispose(self) -> None:
        if self.disposed:
            return
        self.disposed = True
        for child in reversed(list(self._children)):
            await child.dispose()
        while self._effects:
            fn = self._effects.pop()
            try:
                await _maybe_await(fn())
            except Exception:
                log.exception("effect of %s failed to dispose", self.name)
        if self.parent is not None and self in self.parent._children:
            self.parent._children.remove(self)
        if self._plugins.get(self.name) is self:
            del self._plugins[self.name]

    # -- plugins ------------------------------------------------------------
    async def plugin(self, plugin: Any, config: Any = None, name: Optional[str] = None) -> "Context":
        """Load a plugin into a child context and return that context.

        ``plugin`` is a ``Plugin`` subclass, or any callable
        ``apply(ctx, config)`` (sync or async)."""
        pname = name or getattr(plugin, "name", None) or getattr(plugin, "__name__", "plugin")
        for req in getattr(plugin, "requires", ()):
            if not self.has(req):
                raise MissingService(f"plugin {pname!r} requires service {req!r}")
        child = Context(self, pname, config)
        try:
            if inspect.isclass(plugin) and issubclass(plugin, Plugin):
                inst = plugin(child, config)
                child.instance = inst  # type: ignore[attr-defined]
                await _maybe_await(inst.setup())
                child.effect(lambda: inst.teardown())
            else:
                r = await _maybe_await(plugin(child, config))
                if callable(r):  # an apply() may return its own disposer
                    child.effect(r)
        except BaseException:
            await child.dispose()
            raise
        self._plugins[pname] = child
        child.emit("plugin/loaded", pname)
        return child

    def loaded(self) -> list[str]:
        return list(self._plugins)

    def root(self) -> "Context":
        c = self
        while c.parent is not None:
            c = c.parent
        return c


class Plugin:
    """Base class for plugins.

    ``requires`` names services that must exist before this plugin loads.
    ``provides`` names services this plugin registers (documentation, and the
    loader uses it to order plugins). ``Config`` may be a dataclass; the
    loader builds it from the plugin's config table.
    """

    name: str = "plugin"
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    Config: Any = None

    def __init__(self, ctx: Context, config: Any = None):
        self.ctx = ctx
        self.config = config

    def setup(self) -> Any:  # may be async
        return None

    def teardown(self) -> Any:  # may be async; effects are undone anyway
        return None
