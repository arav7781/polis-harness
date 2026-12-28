"""The cost meter: prices model usage and keeps hierarchical totals.

Design
------
Every model call is priced and recorded against a *scope*. Scopes are
paths separated by ``/``, e.g. ``"run1/agentA/child3"``, so a swarm of
thousands of agents can be accounted for as a tree: a run, the agents in it,
their subagents. ``record`` adds the usage to the scope *and every
ancestor* (O(depth) per call), so ``total(scope)`` for a whole subtree is an
O(1) lookup however many agents are below it, and ``total()`` is the grand
total. ``own(scope)`` gives what was recorded on exactly that scope. Budget
checks use ``remaining(scope, cap)``. All mutation happens under one lock,
so the meter is safe from threads (a model adapter's worker thread) and from
asyncio tasks (all methods are synchronous and never yield).

Prices are USD per one million tokens, as a triple
``(input cache miss, input cache hit, output)``. ``usage.cached_tokens`` is
the cache-hit part of ``usage.input_tokens``; the rest of the input is billed
at the cache-miss rate. Lookup of a model name: exact, then
case-insensitive, then without a provider prefix (``deepseek/deepseek-chat``,
``openai/gpt-4o-mini``), then the longest known name the model starts with
(``claude-sonnet-4-5-20250929`` -> ``claude-sonnet``). Fake, scripted and
replay models cost 0. Any other unknown model costs 0 and logs one warning
per model name.

Price sources, later winning: ``DEFAULT_PRICES`` < settings ``cost.prices``
< plugin config ``prices`` < ``set_price()`` at run time. A price entry is a
list ``[miss, hit, output]`` or a table
``{input = .., cached_input = .., output = ..}`` (``input_cache_miss`` /
``input_cache_hit`` are accepted as names too; a missing cache-hit price
defaults to the miss price). Settings are re-read when they change, so
``settings.set("cost.prices", ...)`` takes effect on the next call.

Each record emits ``cost/recorded`` (``emit(scope, model, usage)``, usage
with ``cost`` set) after the lock is released, so a listener may call back
into the meter.

The DeepSeek prices below are the configured defaults of this project; the
prices for other providers are indicative only. **Check every price against
the provider's current price page before relying on it.**
"""

from __future__ import annotations

import dataclasses
import logging
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

from polis.kernel import Plugin as _BasePlugin
from polis.kernel.types import Usage

log = logging.getLogger("polis.cost")

Price = tuple[float, float, float]  # USD per 1M tokens: input miss, input hit, output

DEFAULT_PRICES: dict[str, Price] = {
    # DeepSeek
    "deepseek-v4-flash": (0.15, 0.003, 0.60),
    "deepseek-flash": (0.15, 0.003, 0.60),
    "deepseek-v4-pro": (0.66, 0.022, 1.98),
    "deepseek-chat": (0.27, 0.07, 1.10),
    "deepseek-reasoner": (0.55, 0.14, 2.19),
    # Others: indicative only, CHECK the provider's price page before use.
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "claude-sonnet": (3.00, 0.30, 15.00),
    "claude-haiku": (1.00, 0.10, 5.00),
}

# Models that never cost anything (tests, demos, replays).
FREE_PREFIXES: tuple[str, ...] = ("fake", "scripted", "replay", "echo", "mock", "test")


def parse_price(value: Any) -> Price:
    """Turn a settings entry into a price triple."""
    if isinstance(value, Mapping):
        miss = value.get("input", value.get("input_cache_miss", value.get("miss")))
        hit = value.get("cached_input", value.get("input_cache_hit", value.get("hit", miss)))
        out = value.get("output", value.get("out"))
        if miss is None or out is None:
            raise ValueError(f"price needs input and output: {value!r}")
        return (float(miss), float(hit if hit is not None else miss), float(out))
    if isinstance(value, (list, tuple)):
        if len(value) == 2:
            return (float(value[0]), float(value[0]), float(value[1]))
        if len(value) == 3:
            return (float(value[0]), float(value[1]), float(value[2]))
    raise ValueError(f"cannot read a price from {value!r}")


def parse_prices(table: Any) -> dict[str, Price]:
    out: dict[str, Price] = {}
    if not isinstance(table, Mapping):
        return out
    for model, v in table.items():
        try:
            out[str(model)] = parse_price(v)
        except (ValueError, TypeError) as e:
            log.warning("ignoring price for %s: %s", model, e)
    return out


def norm_scope(scope: Optional[str]) -> str:
    """``"/run1//agentA/"`` -> ``"run1/agentA"``; None -> ``""`` (global)."""
    if not scope:
        return ""
    return "/".join(p for p in str(scope).split("/") if p)


def _ancestors(scope: str) -> list[str]:
    parts = scope.split("/") if scope else []
    return ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]


class CostMeter:
    """Prices usage and accumulates hierarchical totals (thread safe)."""

    def __init__(self, prices: Optional[Mapping[str, Any]] = None,
                 settings: Any = None,
                 emit: Optional[Callable[..., Any]] = None,
                 free_prefixes: tuple[str, ...] = FREE_PREFIXES):
        self._lock = threading.RLock()
        self._settings = settings
        self._emit = emit
        self._free = tuple(p.lower() for p in free_prefixes)
        self._config_prices = parse_prices(prices or {})
        self._runtime_prices: dict[str, Price] = {}
        self._settings_raw: Any = None
        self._table: dict[str, Price] = {}
        self._resolved: dict[str, Optional[Price]] = {}
        self._warned: set[str] = set()
        self._subtree: dict[str, Usage] = {}   # scope -> usage of scope and descendants
        self._own: dict[str, Usage] = {}       # scope -> usage recorded on exactly it
        self._by_model: dict[str, Usage] = {}
        self._grand = Usage()
        self._rebuild(self._read_settings())

    # -- prices -------------------------------------------------------------
    def _read_settings(self) -> Any:
        s = self._settings
        if s is None:
            return None
        try:
            return s.get("cost.prices", None)
        except Exception:  # a broken settings provider must not stop pricing
            log.exception("reading cost.prices failed")
            return None

    def _rebuild(self, raw: Any) -> None:
        table = dict(DEFAULT_PRICES)
        table.update(parse_prices(raw))
        table.update(self._config_prices)
        table.update(self._runtime_prices)
        self._settings_raw = raw
        self._table = table
        self._resolved = {}

    def _refresh(self) -> None:
        raw = self._read_settings()
        if raw != self._settings_raw:
            self._rebuild(raw)

    def set_price(self, model: str, input_miss: float, input_hit: Optional[float] = None,
                  output: float = 0.0) -> None:
        """Set a price (USD per 1M tokens) for the rest of this run."""
        with self._lock:
            self._runtime_prices[model] = (float(input_miss),
                                           float(input_miss if input_hit is None else input_hit),
                                           float(output))
            self._rebuild(self._settings_raw)

    def prices(self) -> dict[str, Price]:
        with self._lock:
            self._refresh()
            return dict(self._table)

    def is_free(self, model: str) -> bool:
        full = (model or "").lower()
        names = (full, full.rsplit("/", 1)[-1])
        return any(n.startswith(p) for n in names for p in self._free)

    def lookup(self, model: str) -> Optional[Price]:
        """The price triple used for ``model``, or None when unknown/free."""
        with self._lock:
            self._refresh()
            key = model or ""
            if key in self._resolved:
                return self._resolved[key]
            p = self._find(key)
            self._resolved[key] = p
            return p

    def _find(self, model: str) -> Optional[Price]:
        table = self._table
        if model in table:
            return table[model]
        if self.is_free(model):
            return None
        lower = {k.lower(): v for k, v in table.items()}
        cands = [model.lower()]
        if "/" in model:
            cands.append(model.lower().rsplit("/", 1)[-1])
        for c in cands:
            if c in lower:
                return lower[c]
        for c in cands:
            best = max((k for k in lower if c.startswith(k)), key=len, default=None)
            if best is not None:
                return lower[best]
        return None

    def price(self, model: str, usage: Usage) -> float:
        """USD for one call. Unknown and fake models cost 0."""
        p = self.lookup(model)
        if p is None:
            if not self.is_free(model):
                with self._lock:
                    first = model not in self._warned
                    self._warned.add(model)
                if first:
                    log.warning("no price known for model %r; counting it as $0 "
                                "(set [cost.prices] to price it)", model)
            return 0.0
        miss_rate, hit_rate, out_rate = p
        inp = max(int(usage.input_tokens or 0), 0)
        cached = min(max(int(usage.cached_tokens or 0), 0), inp)
        out = max(int(usage.output_tokens or 0), 0)
        return ((inp - cached) * miss_rate + cached * hit_rate + out * out_rate) / 1_000_000

    # -- recording ----------------------------------------------------------
    def record(self, scope: Optional[str], model: str, usage: Usage) -> Usage:
        """Price ``usage``, add it to ``scope`` and its ancestors, return a
        copy with ``cost`` set."""
        priced = dataclasses.replace(usage, cost=self.price(model, usage))
        s = norm_scope(scope)
        with self._lock:
            for a in _ancestors(s):
                self._subtree[a] = self._subtree.get(a, Usage()) + priced
            if s:
                self._own[s] = self._own.get(s, Usage()) + priced
            key = model or ""
            self._by_model[key] = self._by_model.get(key, Usage()) + priced
            self._grand = self._grand + priced
        if self._emit is not None:
            try:
                self._emit("cost/recorded", s, model, priced)
            except Exception:
                log.exception("cost/recorded listener failed")
        return priced

    def total(self, scope: Optional[str] = None) -> Usage:
        """Usage of ``scope`` including all descendants; None = everything."""
        s = norm_scope(scope)
        with self._lock:
            u = self._grand if not s else self._subtree.get(s, Usage())
            return dataclasses.replace(u)

    def own(self, scope: str) -> Usage:
        """Usage recorded on exactly ``scope`` (no descendants)."""
        with self._lock:
            return dataclasses.replace(self._own.get(norm_scope(scope), Usage()))

    def remaining(self, scope: Optional[str], cap: Optional[float]) -> float:
        """USD left under ``cap`` for ``scope`` (never negative); inf if no cap."""
        if cap is None:
            return math.inf
        return max(0.0, float(cap) - self.total(scope).cost)

    def exceeded(self, scope: Optional[str], cap: Optional[float]) -> bool:
        return cap is not None and self.total(scope).cost >= float(cap)

    def children(self, scope: Optional[str] = None) -> dict[str, Usage]:
        """Subtree totals of the direct children of ``scope``."""
        s = norm_scope(scope)
        depth = 0 if not s else s.count("/") + 1
        prefix = s + "/" if s else ""
        with self._lock:
            return {k: dataclasses.replace(v) for k, v in self._subtree.items()
                    if k.startswith(prefix) and k.count("/") == depth}

    def by_model(self) -> dict[str, Usage]:
        with self._lock:
            return {k: dataclasses.replace(v) for k, v in self._by_model.items()}

    def scopes(self) -> list[str]:
        with self._lock:
            return sorted(self._subtree)

    def summary(self) -> dict:
        """A JSON-ready summary (telemetry, CLI)."""
        with self._lock:
            return {"total": self._grand.to_dict(),
                    "by_model": {k: v.to_dict() for k, v in self._by_model.items()},
                    "scopes": {k: v.to_dict() for k, v in sorted(self._subtree.items())}}

    def reset(self, scope: Optional[str] = None) -> None:
        """Forget totals: all of them, or one scope's subtree."""
        s = norm_scope(scope)
        with self._lock:
            if not s:
                self._subtree.clear()
                self._own.clear()
                self._by_model.clear()
                self._grand = Usage()
                return
            gone = self._subtree.get(s)
            if gone is None:
                return
            for a in _ancestors(s)[:-1]:
                self._subtree[a] = _minus(self._subtree[a], gone)
            self._grand = _minus(self._grand, gone)
            prefix = s + "/"
            for d in (self._subtree, self._own):
                for k in [k for k in d if k == s or k.startswith(prefix)]:
                    del d[k]


def _minus(a: Usage, b: Usage) -> Usage:
    return Usage(a.input_tokens - b.input_tokens, a.output_tokens - b.output_tokens,
                 a.cached_tokens - b.cached_tokens, a.cost - b.cost)


class Plugin(_BasePlugin):
    """Provides ``cost`` (a ``CostMeter``)."""

    name = "cost"
    provides = ("cost",)

    @dataclass
    class Config:
        prices: dict = field(default_factory=dict)  # model -> [miss, hit, out] or table

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Plugin.Config) else Plugin.Config(
            **(self.config or {}))
        ctx = self.ctx

        def emit(event: str, *args: Any) -> None:
            if not ctx.disposed:
                ctx.emit(event, *args)

        self.meter = CostMeter(prices=cfg.prices, settings=_LazySettings(ctx), emit=emit)
        ctx.provide("cost", self.meter)


class _LazySettings:
    """Reads ``settings`` at call time, so load order and absence are fine."""

    def __init__(self, ctx: Any):
        self._ctx = ctx

    def get(self, key: str, default: Any = None) -> Any:
        s = self._ctx.get("settings")
        return default if s is None else s.get(key, default)


__all__ = ["CostMeter", "DEFAULT_PRICES", "FREE_PREFIXES", "Plugin", "Price", "norm_scope",
           "parse_price", "parse_prices"]
