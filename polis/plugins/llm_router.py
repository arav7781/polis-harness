"""Routing ``llm`` service over Polis Studio connections.

A profile row::

    {"id": "llm", "use": "polis.plugins.llm_router",
     "config": {"state_dir": "~/.polis/studio", "default_model": "conn_1a2b3c4d/gpt-4.1-mini"}}

provides ``llm`` as a :class:`polis.studio.router.RouterLLM`: every agent's
``model`` is a ref ``"<connection_id>/<model_id>"`` naming one of the
connections a person made in Studio, so agents of one run can use different
providers. Connections are read from ``<state_dir>/connections/`` and keys
from the vault at ``<state_dir>/vault.json`` (key from ``POLIS_VAULT_KEY``
or the key file next to it), the same files the Studio API writes.

Config (plugin row; unset keys fall back to settings ``[llm]``):

``state_dir`` (``POLIS_STUDIO_STATE`` or ``~/.polis/studio``),
``default_model`` (a ref; used when an agent names no model, and its
connection for bare model ids), ``vault_path`` (``<state_dir>/vault.json``),
``max_retries`` (3), ``timeout`` (300 s per request), ``test_timeout``
(15 s for connection tests).

Nothing is read or contacted at load: the first model call does that, so a
harness loads offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from polis.kernel import Plugin as _BasePlugin


@dataclass
class Config:
    state_dir: Optional[str] = None
    default_model: Optional[str] = None
    vault_path: Optional[str] = None
    max_retries: Optional[int] = None
    timeout: Optional[float] = None
    test_timeout: Optional[float] = None


def default_state_dir() -> str:
    return os.environ.get("POLIS_STUDIO_STATE") or str(Path.home() / ".polis" / "studio")


def build_router(cfg: Config, emit: Any = None, transport: Any = None) -> Any:
    """A RouterLLM over the Studio state directory in ``cfg``."""
    from polis.studio.connections import Connections
    from polis.studio.router import RouterLLM
    from polis.studio.vault import LocalVault

    state = Path(os.path.expanduser(cfg.state_dir or default_state_dir()))
    vault = LocalVault(Path(os.path.expanduser(cfg.vault_path)) if cfg.vault_path else state / "vault.json")
    conns = Connections(state, vault, transport, timeout=float(cfg.test_timeout or 15.0))
    return RouterLLM(conns, vault, default_model=cfg.default_model or "",
                     max_retries=3 if cfg.max_retries is None else int(cfg.max_retries),
                     timeout=float(cfg.timeout or 300.0), emit=emit)


class Plugin(_BasePlugin):
    name = "llm_router"
    provides = ("llm",)
    Config = Config

    def _resolved(self) -> Config:
        cfg = self.config if isinstance(self.config, Config) else Config(**dict(self.config or {}))
        settings = self.ctx.get("settings")
        section: dict = {}
        if settings is not None:
            try:
                section = dict(settings.section("llm") or {})
            except Exception:
                section = {}
        values = {}
        for name in Config.__dataclass_fields__:
            v = getattr(cfg, name)
            if v is None:
                key = "model" if name == "default_model" else name
                v = section.get(name, section.get(key) if name == "default_model" else None)
            values[name] = v
        return Config(**values)

    def setup(self) -> None:
        self.llm = build_router(self._resolved(), emit=self.ctx.emit)
        self.ctx.provide("llm", self.llm, replace=True)


__all__ = ["Plugin", "Config", "build_router", "default_state_dir"]
