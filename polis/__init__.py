"""Polis: a harness where many agents coordinate without losing or corrupting
work, and remember across crashes, restarts and months of data.

The founding rule: no agent's context window is ever the source of truth.
Everything that matters lives in the task board, the task journals, the
shared memory and the CV log, all in one durable store.
"""

from .store import Store
from .identity import Registry, Session, IdentityError
from .board import Board, Lease, BoardError, Rejected

__all__ = [
    "Store",
    "Registry",
    "Session",
    "IdentityError",
    "Board",
    "Lease",
    "BoardError",
    "Rejected",
]

__version__ = "0.3.0"
