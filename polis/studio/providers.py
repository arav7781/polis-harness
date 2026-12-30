"""The provider catalog: which model providers Studio can connect to.

The catalog is package data (``polis/studio/catalog.json``, mirrored for the
web app in ``studio/src/lib/catalog.json``). Each entry is a
:class:`~polis.studio.types.Provider`: its wire ``style`` (how requests are
shaped: ``openai``, ``anthropic``, ``gemini``, ``azure`` or ``bedrock``), the
form ``fields`` a person fills in to connect it, and a few curated models
with context sizes and prices so the UI has something sensible to show
before a connection has been tested.

The file is read once and cached; :func:`load_catalog` returns fresh copies
so a caller may change what it gets without touching the cache.
"""

from __future__ import annotations

import copy
import json
import threading
from importlib import resources
from typing import Optional

from .types import PROVIDER_STYLES, ModelInfo, Provider, ProviderField

_lock = threading.Lock()
_cache: Optional[list[dict]] = None


def _raw() -> list[dict]:
    """The parsed catalog.json, read once."""
    global _cache
    with _lock:
        if _cache is None:
            text = resources.files("polis.studio").joinpath("catalog.json").read_text("utf-8")
            data = json.loads(text)
            if isinstance(data, dict):           # tolerate {"providers": [...]}
                data = data.get("providers") or []
            if not isinstance(data, list):
                raise ValueError("catalog.json must be a list of providers")
            for p in data:
                if p.get("style") not in PROVIDER_STYLES:
                    raise ValueError(f"catalog.json: provider {p.get('id')!r} has unknown style "
                                     f"{p.get('style')!r}")
            _cache = data
        return _cache


def load_catalog() -> list[Provider]:
    """Every provider in the catalog, in catalog order (a fresh copy)."""
    return [Provider.from_dict(copy.deepcopy(p)) for p in _raw()]


def get_provider(provider_id: str) -> Provider:
    """One provider by id. Raises ``KeyError`` for an unknown id."""
    for p in _raw():
        if p.get("id") == provider_id:
            return Provider.from_dict(copy.deepcopy(p))
    raise KeyError(provider_id)


def provider_fields(provider: Provider) -> list[ProviderField]:
    """The provider's form fields as :class:`ProviderField` objects."""
    return [f if isinstance(f, ProviderField) else ProviderField.from_dict(f) for f in provider.fields]


def curated_models(provider: Provider) -> list[ModelInfo]:
    """The provider's curated models as :class:`ModelInfo` objects."""
    return [m if isinstance(m, ModelInfo) else ModelInfo.from_dict(m) for m in provider.models]


__all__ = ["load_catalog", "get_provider", "provider_fields", "curated_models"]
