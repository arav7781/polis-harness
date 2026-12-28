"""Settings and credentials: the two configuration seams of the harness.

Design
------
*Settings* (service ``settings``) is a read view over the merged settings
table that the loader puts on the root context (``ctx.root().config``: the
profile settings, ``~/.polis/config.toml``, ``./polis.toml`` and the SDK's
``settings=`` deep-merged in that order). On top of it sits a small
*override layer* written by ``set(key, value)`` at run time (a CLI flag, a
web UI toggle, a test). Reads walk the override layer first and then the base
table, so changes to the base table made by others stay visible, and a dict
read (``get("llm")``) returns the deep merge of both layers. Keys are dotted:
``get("llm.model")`` reads ``[llm] model``. ``section(name)`` always returns
a *copy*, so callers cannot corrupt the shared table by mutating it.
``set`` emits ``settings/changed`` (``emit(key, value)``) so plugins that
cache a setting can refresh.

*Credentials* (service ``credentials``) resolve secrets by name. The process
environment wins (``DEEPSEEK_API_KEY=... polis run``); otherwise the value
comes from a TOML file, by default ``~/.polis/credentials.toml``, holding a
flat table ``NAME = "value"`` (a ``[credentials]`` table is accepted too).
The file is read lazily on first use. If its permission bits are broader
than ``0600`` a warning is logged, naming the file and its mode, never a
value. No value is ever logged. ``redact(text)`` replaces every secret value
that has been loaded (from the file, or from the environment through
``get``) with ``***``, so telemetry, error messages and session logs can be
scrubbed before they are written. Values shorter than
``MIN_REDACT_LEN`` characters are not redacted, since replacing them would
mangle ordinary text (and they are not credible secrets).

Config (plugin row ``config``):

* ``credentials_file``: path of the credentials file (tests point it at a
  temporary file). Default: ``$POLIS_CREDENTIALS_FILE`` or
  ``~/.polis/credentials.toml``.
* ``use_env``: look in the process environment first (default True).
"""

from __future__ import annotations

import copy
import logging
import os
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from polis.kernel import Context, Plugin as _BasePlugin

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

log = logging.getLogger("polis.settings")

MIN_REDACT_LEN = 4
REDACTED = "***"
_MISSING = object()


def _split(key: str) -> list[str]:
    return [p for p in str(key).split(".") if p != ""]


def _deep_merge(a: Mapping, b: Mapping) -> dict:
    out = copy.deepcopy(dict(a))
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _walk(table: Any, parts: list[str]) -> Any:
    """Return the value at ``parts``, ``_MISSING`` if absent. A non-dict on
    the way also gives ``_MISSING``."""
    cur = table
    for p in parts:
        if not isinstance(cur, Mapping) or p not in cur:
            return _MISSING
        cur = cur[p]
    return cur


class Settings:
    """Dotted-key view over a base settings dict plus run-time overrides.

    ``base`` is either a dict or a zero-argument callable returning the
    current base dict (so the view stays live over ``ctx.root().config``)."""

    def __init__(self, base: Any = None, overrides: Optional[dict] = None):
        self._base_src = base
        self._overrides: dict = copy.deepcopy(overrides or {})
        self._lock = threading.RLock()

    def _base(self) -> Mapping:
        b = self._base_src() if callable(self._base_src) else self._base_src
        return b if isinstance(b, Mapping) else {}

    def _lookup(self, parts: list[str]) -> Any:
        with self._lock:
            base = self._base()
            if not parts:
                return _deep_merge(base, self._overrides)
            # An override shadows the base when it sets this key, or when it
            # replaced an ancestor of this key with a non-dict value.
            cur: Any = self._overrides
            over: Any = _MISSING
            for i, p in enumerate(parts):
                if not isinstance(cur, Mapping):
                    if i > 0:  # an ancestor was overridden with a scalar
                        return _MISSING
                    break
                if p not in cur:
                    break
                cur = cur[p]
                if i == len(parts) - 1:
                    over = cur
            base_v = _walk(base, parts)
            if over is _MISSING:
                return base_v
            if isinstance(over, Mapping) and isinstance(base_v, Mapping):
                return _deep_merge(base_v, over)
            return over

    def get(self, key: str, default: Any = None) -> Any:
        """``get("llm.model", "deepseek-chat")``. Dicts come back merged."""
        v = self._lookup(_split(key))
        return default if v is _MISSING else v

    def section(self, name: str) -> dict:
        """A copy of one table (``{}`` if absent or not a table)."""
        v = self._lookup(_split(name))
        return copy.deepcopy(dict(v)) if isinstance(v, Mapping) else {}

    def set(self, key: str, value: Any) -> None:
        """Override ``key`` for the rest of this run (not written to disk)."""
        parts = _split(key)
        if not parts:
            raise ValueError("settings key must not be empty")
        with self._lock:
            cur = self._overrides
            for p in parts[:-1]:
                nxt = cur.get(p)
                if not isinstance(nxt, dict):
                    nxt = {}
                    cur[p] = nxt
                cur = nxt
            cur[parts[-1]] = copy.deepcopy(value)

    def unset(self, key: str) -> bool:
        """Drop a run-time override; returns True if one was removed."""
        parts = _split(key)
        with self._lock:
            cur: Any = self._overrides
            for p in parts[:-1]:
                if not isinstance(cur, dict) or p not in cur:
                    return False
                cur = cur[p]
            if isinstance(cur, dict) and parts and parts[-1] in cur:
                del cur[parts[-1]]
                return True
            return False

    def overrides(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._overrides)

    def as_dict(self) -> dict:
        """The whole merged table, as a copy."""
        return self._lookup([])

    def __contains__(self, key: str) -> bool:
        return self._lookup(_split(key)) is not _MISSING


def default_credentials_file() -> Path:
    env = os.environ.get("POLIS_CREDENTIALS_FILE")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".polis" / "credentials.toml"


class Credentials:
    """Secrets by name: environment first, then the credentials file."""

    def __init__(self, path: Optional[str | os.PathLike] = None, use_env: bool = True,
                 environ: Optional[Mapping[str, str]] = None):
        self.path = Path(path).expanduser() if path else default_credentials_file()
        self.use_env = use_env
        self._environ = environ  # None = os.environ, read at call time
        self._file: Optional[dict[str, str]] = None
        self._seen: set[str] = set()  # every secret value handed out or loaded
        self._lock = threading.RLock()

    # -- loading --------------------------------------------------------------
    def _env(self) -> Mapping[str, str]:
        return self._environ if self._environ is not None else os.environ

    def _load_file(self) -> dict[str, str]:
        with self._lock:
            if self._file is not None:
                return self._file
            values: dict[str, str] = {}
            try:
                st = self.path.stat()
            except FileNotFoundError:
                self._file = values
                return values
            except OSError as e:
                log.warning("cannot read credentials file %s: %s", self.path, type(e).__name__)
                self._file = values
                return values
            if os.name == "posix" and stat.S_IMODE(st.st_mode) & 0o077:
                log.warning("credentials file %s has mode %o; it should be 0600 (chmod 600 %s)",
                            self.path, stat.S_IMODE(st.st_mode), self.path)
            if tomllib is None:  # pragma: no cover
                log.warning("cannot parse %s: TOML needs Python 3.11+", self.path)
                self._file = values
                return values
            try:
                with open(self.path, "rb") as f:
                    data = tomllib.load(f)
            except (OSError, ValueError) as e:
                # tomllib's message may quote the offending line: do not log it
                log.warning("credentials file %s could not be parsed (%s)", self.path, type(e).__name__)
                self._file = values
                return values
            tables = [data]
            if isinstance(data.get("credentials"), dict):
                tables.append(data["credentials"])
            for table in tables:
                for k, v in table.items():
                    if isinstance(v, str):
                        values[k] = v
                    elif isinstance(v, (int, float)) and not isinstance(v, bool):
                        values[k] = str(v)
            self._file = values
            self._seen.update(v for v in values.values() if v)
            return values

    def reload(self) -> None:
        """Forget the cached file (e.g. after the user edited it)."""
        with self._lock:
            self._file = None

    # -- the Credentials protocol ---------------------------------------------
    def get(self, name: str) -> Optional[str]:
        if self.use_env:
            v = self._env().get(name)
            if v:
                with self._lock:
                    self._seen.add(v)
                return v
        v = self._load_file().get(name)
        return v or None

    def has(self, name: str) -> bool:
        return self.get(name) is not None

    def names(self) -> list[str]:
        """Names defined in the credentials file (never values)."""
        return sorted(self._load_file())

    def redact(self, text: str) -> str:
        """Replace every loaded secret value in ``text`` with ``***``."""
        if not text:
            return text
        self._load_file()
        with self._lock:
            secrets = sorted((s for s in self._seen if len(s) >= MIN_REDACT_LEN), key=len, reverse=True)
        for s in secrets:
            if s in text:
                text = text.replace(s, REDACTED)
        return text

    def __repr__(self) -> str:  # never show values
        return f"Credentials(path={str(self.path)!r}, use_env={self.use_env})"


class Plugin(_BasePlugin):
    """Provides ``settings`` and ``credentials``."""

    name = "settings"
    provides = ("settings", "credentials")

    @dataclass
    class Config:
        credentials_file: Optional[str] = None
        use_env: bool = True

    def setup(self) -> None:
        cfg = self.config if isinstance(self.config, Plugin.Config) else Plugin.Config(
            **(self.config or {}))
        root: Context = self.ctx.root()
        self.settings = _EmittingSettings(self.ctx, base=lambda: root.config)
        self.credentials = Credentials(cfg.credentials_file, use_env=cfg.use_env)
        self.ctx.provide("settings", self.settings)
        self.ctx.provide("credentials", self.credentials)


class _EmittingSettings(Settings):
    """Settings that announce run-time changes on ``settings/changed``."""

    def __init__(self, ctx: Context, base: Any = None):
        super().__init__(base)
        self._ctx = ctx

    def set(self, key: str, value: Any) -> None:
        super().set(key, value)
        if not self._ctx.disposed:
            self._ctx.emit("settings/changed", key, copy.deepcopy(value))

    def unset(self, key: str) -> bool:
        removed = super().unset(key)
        if removed and not self._ctx.disposed:
            self._ctx.emit("settings/changed", key, self.get(key))
        return removed


__all__ = ["Settings", "Credentials", "Plugin", "default_credentials_file", "REDACTED"]
