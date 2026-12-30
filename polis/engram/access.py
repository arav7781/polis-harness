"""Who may read and write which Engram scope.

Scopes follow the shape of the work (``agent:<id>``, ``task:<id>``,
``run:<id>``, ``team:<name>``, ``org``), and so do the default rights. An
actor may always:

* read and write its own scratch scope ``agent:<its id>``;
* read and write the scope of the task it is working on (``task:<actor.task>``)
  and of its run (``run:<actor.run>``);
* read its team (``team:<actor.team>``) and ``org``.

Anything else needs a capability, in :mod:`polis.identity` cap syntax
(exact names, or prefixes ending in ``*``):

* ``mem:read:<scope>``   e.g. ``mem:read:task:*`` reads every task scope;
* ``mem:write:<scope>``  e.g. ``mem:write:team:recon``, ``mem:write:org``;
  a write capability also lets the actor read that scope;
* ``mem:*`` covers everything (the default ``Actor`` caps, for tests and
  single-user setups).

Writes to team and org scopes are promotions of knowledge to many readers,
which is why they need an explicit capability.
"""

from __future__ import annotations

from ..identity import has_cap
from .model import Actor, Denied, scope_kind, validate_scope


def _own_scopes(actor: Actor) -> set[str]:
    """Scopes an actor reads and writes without any capability."""
    own = {f"agent:{actor.agent_id}"}
    if actor.task:
        own.add(f"task:{actor.task}")
    if actor.run:
        own.add(f"run:{actor.run}")
    return own


class AccessPolicy:
    """The default policy described in the module docstring."""

    def can_read(self, actor: Actor, scope: str) -> bool:
        validate_scope(scope)
        if scope in _own_scopes(actor):
            return True
        if scope == "org":
            return True
        if actor.team and scope == f"team:{actor.team}":
            return True
        return has_cap(actor.caps, f"mem:read:{scope}") or has_cap(actor.caps, f"mem:write:{scope}")

    def can_write(self, actor: Actor, scope: str) -> bool:
        validate_scope(scope)
        if scope in _own_scopes(actor):
            return True
        return has_cap(actor.caps, f"mem:write:{scope}")

    # -- raising forms, used by the engine ---------------------------------------
    def check_read(self, actor: Actor, scope: str) -> None:
        if not self.can_read(actor, scope):
            raise Denied(f"{actor.agent_id} may not read {scope} (needs mem:read:{scope})")

    def check_write(self, actor: Actor, scope: str) -> None:
        if not self.can_write(actor, scope):
            need = "mem:write:org" if scope_kind(scope) == "org" else f"mem:write:{scope}"
            raise Denied(f"{actor.agent_id} may not write {scope} (needs {need})")

    @property
    def open(self) -> bool:
        """True if this policy never refuses (lets the engine skip filtering)."""
        return False


class OpenPolicy(AccessPolicy):
    """Allows every read and write. For tests and single-user installs."""

    def can_read(self, actor: Actor, scope: str) -> bool:
        validate_scope(scope)
        return True

    def can_write(self, actor: Actor, scope: str) -> bool:
        validate_scope(scope)
        return True

    @property
    def open(self) -> bool:
        return True
