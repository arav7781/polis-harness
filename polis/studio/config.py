"""Polis Studio backend settings, read from the environment.

``StudioConfig.from_env(**overrides)`` reads the variables documented in
deploy/README.md; keyword overrides win over the environment (the server's
``--data-dir`` and ``--demo`` flags and tests use them):

==========================  ==============================================
``POLIS_STUDIO_TOKEN``      bearer token for every API route but health.
                            Unset: one is generated, saved to
                            ``$POLIS_DATA_DIR/token`` (mode 0600) and
                            reused on the next start; the server prints it
                            once when it starts.
``POLIS_STUDIO_ORIGINS``    comma list of web origins allowed by CORS
                            (default ``http://localhost:3000``).
``POLIS_DATA_DIR``          state, vault and local memory. Default ``/data``
                            in a container (``/.dockerenv`` exists or
                            ``POLIS_IN_CONTAINER`` is set), else
                            ``~/.polis/studio``.
``POLIS_ENGRAM_URL``        memory storage: a path, ``mem://`` or
                            ``s3://...``; default ``$POLIS_DATA_DIR/engram``.
``POLIS_ENGRAM_SHARDS``     memory shards (16).
``POLIS_DEPLOY_MODE``       informational: cloud | onprem | local.
``POLIS_DEPLOY_TARGET``     informational: aws | gcp | azure | ... .
``POLIS_STUDIO_DEMO``       ``1`` adds the free scripted demo model.
``POLIS_STUDIO_MAX_AGENTS`` agents one run may start (10000).
==========================  ==============================================
"""

from __future__ import annotations

import base64
import os
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Optional

__all__ = ["StudioConfig", "DEFAULT_ORIGINS", "TOKEN_FILE"]

DEFAULT_ORIGINS = ("http://localhost:3000",)
TOKEN_FILE = "token"
_TRUE = {"1", "true", "yes", "on"}


def _in_container() -> bool:
    return bool(os.environ.get("POLIS_IN_CONTAINER")) or os.path.exists("/.dockerenv")


def default_data_dir() -> str:
    return "/data" if _in_container() else str(Path.home() / ".polis" / "studio")


def _origins(value: Any) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_ORIGINS
    if isinstance(value, str):
        items = value.split(",")
    else:
        items = list(value)
    return tuple(o.strip().rstrip("/") for o in items if o and o.strip())


def _int(value: Any, default: int, name: str) -> int:
    if value in (None, ""):
        return default
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number, not {value!r}") from None
    if n <= 0:
        raise ValueError(f"{name} must be positive, not {n}")
    return n


def _new_token() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")


@dataclass
class StudioConfig:
    """Everything the Studio backend needs to start. ``token_generated`` is
    True when the token was made (or read back from the token file) rather
    than given, so the server knows to print it."""

    token: str = ""
    origins: tuple = DEFAULT_ORIGINS
    data_dir: str = ""
    engram_url: str = ""
    engram_shards: int = 16
    deploy_mode: str = "local"
    deploy_target: str = "local"
    demo: bool = False
    max_agents: int = 10000
    token_generated: bool = False
    token_file: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, **overrides: Any) -> "StudioConfig":
        """Settings from ``env`` (default ``os.environ``), then ``overrides``.

        An override of ``None`` is ignored, so CLI flags that were not given
        can be passed straight through."""
        env = os.environ if env is None else env
        ov = {k: v for k, v in overrides.items() if v is not None}
        data_dir = os.path.abspath(os.path.expanduser(str(ov.pop("data_dir", None) or env.get("POLIS_DATA_DIR")
                                                          or default_data_dir())))
        engram_url = ov.pop("engram_url", None) or env.get("POLIS_ENGRAM_URL") or os.path.join(data_dir, "engram")
        if "://" not in engram_url:
            engram_url = os.path.abspath(os.path.expanduser(engram_url))
        shards = _int(ov.pop("engram_shards", None) or env.get("POLIS_ENGRAM_SHARDS"), 16, "POLIS_ENGRAM_SHARDS")
        max_agents = _int(ov.pop("max_agents", None) or env.get("POLIS_STUDIO_MAX_AGENTS"), 10000,
                          "POLIS_STUDIO_MAX_AGENTS")
        demo = ov.pop("demo", None)
        if demo is None:
            demo = str(env.get("POLIS_STUDIO_DEMO", "")).strip().lower() in _TRUE
        origins = _origins(ov.pop("origins", None) or env.get("POLIS_STUDIO_ORIGINS"))
        cfg = cls(
            origins=origins, data_dir=data_dir, engram_url=engram_url, engram_shards=shards,
            deploy_mode=str(ov.pop("deploy_mode", None) or env.get("POLIS_DEPLOY_MODE") or "local"),
            deploy_target=str(ov.pop("deploy_target", None) or env.get("POLIS_DEPLOY_TARGET") or "local"),
            demo=bool(demo), max_agents=max_agents,
        )
        token = ov.pop("token", None) or env.get("POLIS_STUDIO_TOKEN") or ""
        if ov:
            unknown = sorted(k for k in ov if k not in {f for f in cls.__dataclass_fields__})
            if unknown:
                raise TypeError(f"unknown StudioConfig settings: {unknown}")
            cfg = replace(cfg, **ov)
        if token:
            cfg.token = str(token).strip()
        else:
            cfg.token, cfg.token_file = cls._stored_token(data_dir)
            cfg.token_generated = True
        return cfg

    @staticmethod
    def _stored_token(data_dir: str) -> tuple[str, str]:
        """The token kept in ``<data_dir>/token``, made (0600) if missing."""
        path = os.path.join(data_dir, TOKEN_FILE)
        try:
            with open(path, encoding="utf-8") as f:
                tok = f.read().strip()
            if tok:
                return tok, path
        except FileNotFoundError:
            pass
        os.makedirs(data_dir, exist_ok=True)
        tok = _new_token()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, (tok + "\n").encode())
        finally:
            os.close(fd)
        os.chmod(path, 0o600)
        return tok, path

    @property
    def storage(self) -> str:
        """``memory``, ``s3`` or ``local``: where Engram keeps its log."""
        u = self.engram_url
        if u.startswith("mem://"):
            return "memory"
        if u.startswith("s3://"):
            return "s3"
        return "local"

    @property
    def state_dir(self) -> str:
        """Where connections, the vault, flows and runs are kept."""
        return self.data_dir

    def public(self) -> dict:
        """The settings that may be shown (no token)."""
        return {"origins": list(self.origins), "data_dir": self.data_dir, "storage": self.storage,
                "engram_shards": self.engram_shards, "deploy_mode": self.deploy_mode,
                "deploy_target": self.deploy_target, "demo": self.demo, "max_agents": self.max_agents}

    def __repr__(self) -> str:  # never show the token
        return (f"StudioConfig(data_dir={self.data_dir!r}, storage={self.storage!r}, demo={self.demo}, "
                f"origins={list(self.origins)!r})")
