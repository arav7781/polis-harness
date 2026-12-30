"""The key vault: where Studio keeps the API keys people paste in.

Design
------
A connection document (``polis.studio.connections``) holds only a masked
hint of its key (``"sk-...a1b2"``). The key itself lives here, behind the
small :class:`Vault` protocol: ``put(name, secrets)``, ``get(name)``,
``delete(name)``, where ``name`` is a connection id and ``secrets`` a flat
``{field: value}`` dict (``{"api_key": "..."}``, or Bedrock's access key id
and secret).

:class:`LocalVault` is a single JSON file. Each entry is encrypted on its own
with AES-256-GCM: a fresh 96-bit nonce per write and the entry name as
associated data, so an entry cannot be moved to another name or edited
without the decryption failing. The file only shows entry names (connection
ids), never a key. Writes are atomic (temp file in the same directory,
fsync, ``os.replace``) and the file is ``0600``.

The 32-byte key comes from, in order: the ``key`` argument, the
``POLIS_VAULT_KEY`` environment variable (urlsafe base64), or a key file
next to the vault (``<vault>.key``), generated on first use with ``0600``
permissions. On a hosted deployment, set ``POLIS_VAULT_KEY`` from the
platform's secret manager so the key never sits on the same disk as the
ciphertext.

:class:`EnvVault` is a read-only fallback that reads a provider's key from
its environment variable (``OPENAI_API_KEY`` ...), for people who already
have keys in their shell.

Secrets never appear in reprs, logs or exceptions: :meth:`Vault.get`
returns a :class:`Secrets` dict whose ``repr`` masks every value, errors name
entries but not values, and :func:`mask` makes the hints the UI shows.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_ENV = "POLIS_VAULT_KEY"
_FORMAT = "polis-vault/1"


class VaultError(Exception):
    """The vault cannot be read or written (bad key, corrupt file)."""


def mask(secret: Optional[str]) -> str:
    """A hint that identifies a key without revealing it.

    Shows at most the first 3 and the last 4 characters, and only when at
    least 9 characters stay hidden; shorter secrets show nothing::

        mask("sk-proj-abcdefghijklmnop1234") == "sk-...1234"
        mask("short") == "****"
    """
    if not secret:
        return ""
    s = str(secret)
    if len(s) < 16:
        return "****"
    return f"{s[:3]}...{s[-4:]}"


class Secrets(dict):
    """A plain dict of secret values whose ``repr``/``str`` mask the values,
    so an accidental log line or traceback shows ``api_key='sk-...a1b2'``."""

    def __repr__(self) -> str:
        inner = ", ".join(f"{k}={mask(v)!r}" for k, v in self.items())
        return f"Secrets({inner})"

    __str__ = __repr__


@runtime_checkable
class Vault(Protocol):
    def put(self, name: str, secrets: Mapping[str, str]) -> None: ...
    def get(self, name: str) -> dict: ...          # KeyError if there is no entry
    def delete(self, name: str) -> None: ...       # no error if there is no entry
    def has(self, name: str) -> bool: ...


def _decode_key(value: Any, where: str) -> bytes:
    """A 32-byte key from raw bytes or urlsafe base64 text."""
    if isinstance(value, (bytes, bytearray)) and len(value) == 32:
        return bytes(value)
    text = value.decode("ascii", "replace") if isinstance(value, (bytes, bytearray)) else str(value)
    text = text.strip()
    try:
        raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raw = b""
    if len(raw) != 32:
        raise VaultError(f"the vault key from {where} must be 32 bytes in urlsafe base64 "
                         f"(make one with: python -c \"import os,base64;"
                         f"print(base64.urlsafe_b64encode(os.urandom(32)).decode())\")")
    return raw


def generate_key() -> str:
    """A new vault key as urlsafe base64 text (for ``POLIS_VAULT_KEY``)."""
    return base64.urlsafe_b64encode(os.urandom(32)).decode("ascii")


def _atomic_write(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Write ``data`` to ``path`` atomically with permissions ``mode``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class LocalVault:
    """An AES-GCM encrypted vault in one file. See the module docstring."""

    def __init__(self, path: str | os.PathLike, key: Optional[bytes | str] = None):
        self.path = Path(path)
        self.key_path = self.path.with_name(self.path.name + ".key")
        self._lock = threading.RLock()
        self._cached: Optional[tuple] = None
        self._aead = AESGCM(self._load_key(key))

    def __repr__(self) -> str:
        return f"LocalVault({str(self.path)!r})"

    # -- key ------------------------------------------------------------------
    def _load_key(self, key: Optional[bytes | str]) -> bytes:
        if key is not None:
            return _decode_key(key, "the key argument")
        env = os.environ.get(KEY_ENV)
        if env:
            return _decode_key(env, KEY_ENV)
        if self.key_path.exists():
            return _decode_key(self.key_path.read_bytes(), str(self.key_path))
        # first use: make a key file only the owner can read; O_EXCL so two
        # processes starting at once cannot both write different keys
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        text = generate_key().encode("ascii")
        try:
            fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return _decode_key(self.key_path.read_bytes(), str(self.key_path))
        with os.fdopen(fd, "wb") as f:
            f.write(text + b"\n")
            f.flush()
            os.fsync(f.fileno())
        return _decode_key(text, str(self.key_path))

    # -- file -----------------------------------------------------------------
    def _read(self) -> dict:
        """The entries (name -> sealed blob), cached until the file changes:
        a busy router reads the vault on every model call."""
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return {}
        stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        if self._cached is not None and self._cached[0] == stamp:
            return dict(self._cached[1])
        try:
            doc = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError) as e:
            raise VaultError(f"cannot read the vault file {self.path}: {type(e).__name__}") from None
        if not isinstance(doc, dict) or doc.get("format") != _FORMAT:
            raise VaultError(f"{self.path} is not a Polis vault file")
        entries = doc.get("entries")
        entries = dict(entries) if isinstance(entries, dict) else {}
        self._cached = (stamp, entries)
        return dict(entries)

    def _write(self, entries: dict) -> None:
        doc = {"format": _FORMAT, "cipher": "AES-256-GCM", "entries": entries}
        _atomic_write(self.path, json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"))

    # -- crypto ---------------------------------------------------------------
    def _seal(self, name: str, secrets: Mapping[str, str]) -> str:
        nonce = os.urandom(12)
        plain = json.dumps(dict(secrets), separators=(",", ":")).encode("utf-8")
        ct = self._aead.encrypt(nonce, plain, name.encode("utf-8"))
        return base64.b64encode(nonce + ct).decode("ascii")

    def _open(self, name: str, blob: str) -> Secrets:
        try:
            raw = base64.b64decode(blob)
            plain = self._aead.decrypt(raw[:12], raw[12:], name.encode("utf-8"))
            data = json.loads(plain)
        except (InvalidTag, ValueError, binascii.Error, TypeError):
            raise VaultError(f"vault entry {name!r} cannot be decrypted: wrong vault key "
                             f"({KEY_ENV} or {self.key_path.name}) or a damaged file") from None
        return Secrets({str(k): str(v) for k, v in data.items()})

    # -- Vault protocol -------------------------------------------------------
    def put(self, name: str, secrets: Mapping[str, str]) -> None:
        """Store (replace) the secrets for ``name``."""
        if not name:
            raise ValueError("a vault entry needs a name")
        clean = {str(k): str(v) for k, v in dict(secrets).items() if v is not None}
        with self._lock:
            entries = self._read()
            entries[name] = self._seal(name, clean)
            self._write(entries)

    def get(self, name: str) -> Secrets:
        """The secrets for ``name``; ``KeyError(name)`` if there are none."""
        with self._lock:
            blob = self._read().get(name)
        if blob is None:
            raise KeyError(name)
        return self._open(name, blob)

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._read()

    def delete(self, name: str) -> None:
        with self._lock:
            entries = self._read()
            if entries.pop(name, None) is not None:
                self._write(entries)

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._read())

    def rotate(self, new_key: bytes | str) -> None:
        """Re-encrypt every entry under ``new_key``. The caller then makes
        the new key the one this vault loads (env or key file)."""
        with self._lock:
            entries = self._read()
            plain = {n: self._open(n, b) for n, b in entries.items()}
            self._aead = AESGCM(_decode_key(new_key, "the new key"))
            self._write({n: self._seal(n, s) for n, s in plain.items()})


# AWS uses two variables for one credential; everything else uses key_env.
_ENV_EXTRA = {
    "bedrock": {"access_key_id": "AWS_ACCESS_KEY_ID", "secret_access_key": "AWS_SECRET_ACCESS_KEY",
                "session_token": "AWS_SESSION_TOKEN"},
}


class EnvVault:
    """Read-only: a provider's secrets from the process environment.

    ``get(provider_id)`` returns ``{"api_key": os.environ[provider.key_env]}``
    (Bedrock: the ``AWS_*`` variables). ``KeyError`` when the variable is
    unset. ``put``/``delete`` raise ``PermissionError``."""

    def __init__(self, environ: Optional[Mapping[str, str]] = None):
        self.environ = environ if environ is not None else os.environ

    def __repr__(self) -> str:
        return "EnvVault()"

    def variables(self, provider_id: str) -> dict[str, str]:
        """``{field: ENV_NAME}`` this vault reads for a provider."""
        if provider_id in _ENV_EXTRA:
            return dict(_ENV_EXTRA[provider_id])
        from .providers import get_provider
        try:
            env = get_provider(provider_id).key_env
        except KeyError:
            return {}
        return {"api_key": env} if env else {}

    def get(self, name: str) -> Secrets:
        out = Secrets()
        for fieldname, env in self.variables(name).items():
            value = self.environ.get(env)
            if value:
                out[fieldname] = value
        if not out:
            raise KeyError(name)
        return out

    def has(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except KeyError:
            return False

    def put(self, name: str, secrets: Mapping[str, str]) -> None:
        raise PermissionError("EnvVault is read-only")

    def delete(self, name: str) -> None:
        raise PermissionError("EnvVault is read-only")


__all__ = ["Vault", "LocalVault", "EnvVault", "Secrets", "VaultError", "mask", "generate_key", "KEY_ENV"]
