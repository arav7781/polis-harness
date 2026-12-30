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

from typing import Iterable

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


#: cap on memoised (caps, scope) read decisions per policy (cleared when reached)
_MEMO_MAX = 200_000


class AccessPolicy:
    """The default policy described in the module docstring."""

    def readable(self, actor: Actor, scopes: "Iterable[str]") -> list[str]:
        """The scopes of ``scopes`` that ``actor`` may read, in order: the same
        as keeping those for which :meth:`can_read` is true, but a reader that
        filters thousands of scopes per search (every task scope it has a
        capability for) pays a dictionary lookup per scope, not a capability
        match: a scope outside the actor's own (its agent, task and run
        scopes, its team, ``org``) is readable or not by the actor's
        capabilities alone, so that decision is memoised per capability set.
        A subclass that overrides :meth:`can_read` is asked scope by scope."""
        if type(self).can_read is not AccessPolicy.can_read:
            return [s for s in scopes if self.can_read(actor, s)]
        memo_all = self.__dict__.setdefault("_read_memo", {})
        if sum(len(m) for m in memo_all.values()) > _MEMO_MAX:
            memo_all.clear()
        try:
            memo = memo_all.setdefault(actor.caps, {})
        except TypeError:                     # unhashable caps (not a frozenset): no memo
            return [s for s in scopes if self.can_read(actor, s)]
        own = _own_scopes(actor)
        own.add("org")
        if actor.team:
            own.add(f"team:{actor.team}")
        caps = actor.caps
        out = []
        for s in scopes:
            v = memo.get(s)
            if v is None:
                validate_scope(s)
                v = memo[s] = has_cap(caps, f"mem:read:{s}") or has_cap(caps, f"mem:write:{s}")
            if v or s in own:
                if not v:
                    validate_scope(s)
                out.append(s)
        return out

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
