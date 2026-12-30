"""Engram: shared, durable, context-rich memory for thousands of agents.

See docs/ENGRAM.md. The contracts live in :mod:`polis.engram.model`; the
engine in :mod:`polis.engram.engine`; storage in :mod:`polis.engram.storage`;
search and recall in :mod:`polis.engram.index` and :mod:`polis.engram.recall`;
the context pyramid, capsules and interests in :mod:`polis.engram.consolidate`,
:mod:`polis.engram.capsule` and :mod:`polis.engram.interests`.
"""

from .model import (Actor, Conflict, Denied, EngramError, Fenced, HLC, Hit, Link, Packed, Query, Record,
                    ScopeChain)
from .access import AccessPolicy, OpenPolicy
from .engine import Engram
from .embed import CallableEmbedder, HashingEmbedder
from .index import MemoryIndex
from .recall import pack, recall

__all__ = ["Actor", "AccessPolicy", "CallableEmbedder", "Conflict", "Denied", "Engram", "EngramError", "Fenced",
           "HLC", "HashingEmbedder", "Hit", "Link", "MemoryIndex", "OpenPolicy", "Packed", "Query", "Record",
           "ScopeChain", "pack", "recall"]
