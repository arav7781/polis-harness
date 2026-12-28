"""Composing a harness from ordered plugin rows: bundles, profiles, patches.

A *row* names one plugin to load::

    {"id": "llm", "use": "polis.plugins.llm_openai", "config": {...}}

``use`` is a module exposing ``Plugin`` (a ``Plugin`` subclass) or
``apply(ctx, config)``, optionally followed by ``:attr``. ``id`` defaults to
the module's last part and is what patches refer to.

A *bundle* is a named list of rows. A *profile* is a list of bundles plus
patch rows. Layers apply in order, later ones winning:

    bundles -> profile patch -> home patch (~/.polis/config.toml)
            -> project patch (./polis.toml) -> CLI --patch

A patch row with an ``id`` that exists replaces that row (merging
``config``); ``{"id": x, "disable": true}`` removes it; a new ``id`` is
inserted after ``"after"`` (or appended).
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import os
from pathlib import Path
from typing import Any, Iterable, Optional

from .context import Context, KernelError, Plugin

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


def row_id(row: dict) -> str:
    return row.get("id") or row["use"].split(":")[0].rsplit(".", 1)[-1]


def apply_patch(rows: list[dict], patch: Iterable[dict]) -> list[dict]:
    out = [dict(r, id=row_id(r)) for r in copy.deepcopy(rows)]
    for p in copy.deepcopy(list(patch)):
        pid = p.get("id") or (row_id(p) if "use" in p else None)
        if pid is None:
            raise KernelError(f"patch row needs an id: {p}")
        idx = next((i for i, r in enumerate(out) if r["id"] == pid), None)
        if p.get("disable"):
            if idx is not None:
                out.pop(idx)
            continue
        if idx is not None:
            merged = dict(out[idx])
            cfg = dict(merged.get("config") or {})
            cfg.update(p.get("config") or {})
            merged.update({k: v for k, v in p.items() if k not in ("config", "after")})
            merged["config"] = cfg
            out[idx] = merged
        else:
            new = dict(p, id=pid)
            after = new.pop("after", None)
            if "use" not in new:
                raise KernelError(f"new row {pid!r} needs 'use'")
            pos = next((i + 1 for i, r in enumerate(out) if r["id"] == after), len(out))
            out.insert(pos, new)
    return out


def load_toml(path: str | Path) -> dict:
    if tomllib is None:  # pragma: no cover
        raise KernelError("reading TOML needs Python 3.11+")
    with open(path, "rb") as f:
        return tomllib.load(f)


def resolve(use: str) -> Any:
    mod_name, _, attr = use.partition(":")
    mod = importlib.import_module(mod_name)
    if attr:
        return getattr(mod, attr)
    if hasattr(mod, "Plugin"):
        return mod.Plugin
    if hasattr(mod, "apply"):
        return mod.apply
    raise KernelError(f"{use} exposes neither Plugin nor apply")


def build_config(plugin: Any, cfg: Optional[dict]) -> Any:
    cfg = dict(cfg or {})
    cls = getattr(plugin, "Config", None)
    if cls is not None and dataclasses.is_dataclass(cls):
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(cfg) - names
        if unknown:
            raise KernelError(f"{getattr(plugin, 'name', plugin)}: unknown config keys {sorted(unknown)}")
        return cls(**cfg)
    return cfg


class Harness:
    """A running composition of plugins.

    ``settings`` is the merged settings table (``[llm]``, ``[tools]`` ...),
    readable by every plugin via the ``settings`` service. ``workspace`` is
    the directory tools work in."""

    def __init__(self, rows: list[dict], settings: Optional[dict] = None,
                 workspace: Optional[str] = None):
        self.rows = [dict(r, id=row_id(r)) for r in rows]
        self.settings = settings or {}
        self.workspace = os.path.abspath(workspace or os.getcwd())
        self.ctx = Context(name="root", config=self.settings)
        self.ctx.workspace = self.workspace  # type: ignore[attr-defined]
        self.ctx.harness = self  # type: ignore[attr-defined]
        self.started = False

    @classmethod
    def from_profile(cls, profile: str = "headless", patches: Iterable[Iterable[dict]] = (),
                     settings: Optional[dict] = None, workspace: Optional[str] = None,
                     read_files: bool = True) -> "Harness":
        from polis import bundles  # the default bundles and profiles
        rows, prof_settings = bundles.profile_rows(profile)
        merged = deep_merge({}, prof_settings)
        layers: list[Iterable[dict]] = []
        if read_files:
            for path in (Path.home() / ".polis" / "config.toml",
                         Path(workspace or os.getcwd()) / "polis.toml"):
                if path.exists():
                    data = load_toml(path)
                    layers.append(data.get("plugins", []))
                    merged = deep_merge(merged, {k: v for k, v in data.items() if k != "plugins"})
        layers.extend(patches)
        for layer in layers:
            rows = apply_patch(rows, layer)
        merged = deep_merge(merged, settings or {})
        return cls(rows, merged, workspace)

    async def start(self) -> "Harness":
        for row in self.rows:
            if row.get("disable"):
                continue
            plugin = resolve(row["use"])
            await self.ctx.plugin(plugin, build_config(plugin, row.get("config")), name=row["id"])
        self.started = True
        await self.ctx.serial("harness/ready", self)
        return self

    async def stop(self) -> None:
        await self.ctx.serial("harness/stopping", self)
        await self.ctx.dispose()
        self.started = False

    async def __aenter__(self) -> "Harness":
        return await self.start()

    async def __aexit__(self, *exc: Any) -> None:
        await self.stop()


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
