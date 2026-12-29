"""Definition packs: ready-made sets of governed Lex definitions for a domain.

A pack exposes ``definitions() -> list[Definition]`` and
``seed(lex_store, actor=...) -> int``. Seeding is idempotent: a key whose
active version already has the same content is left alone.
"""

from __future__ import annotations

from . import gst

PACKS = {"gst": gst}


def get(name: str):
    """The pack module called ``name`` (KeyError if unknown)."""
    return PACKS[name]
