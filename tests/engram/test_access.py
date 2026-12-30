"""Tests of the Engram access policy (polis.engram.access)."""

import pytest

from polis.engram.access import AccessPolicy, OpenPolicy
from polis.engram.model import Actor, Denied


def agent(caps=(), **kw):
    return Actor(agent_id="a1", caps=frozenset(caps), team="recon", run="r1", task="t1", **kw)


def test_defaults():
    p = AccessPolicy()
    a = agent()
    for s in ("agent:a1", "task:t1", "run:r1"):
        assert p.can_read(a, s) and p.can_write(a, s)
    assert p.can_read(a, "team:recon") and not p.can_write(a, "team:recon")
    assert p.can_read(a, "org") and not p.can_write(a, "org")
    for s in ("agent:a2", "task:t2", "run:r2", "team:other"):
        assert not p.can_read(a, s) and not p.can_write(a, s)


def test_caps_widen_rights():
    p = AccessPolicy()
    a = agent(caps={"mem:read:task:*", "mem:write:team:recon", "mem:write:org"})
    assert p.can_read(a, "task:t99") and not p.can_write(a, "task:t99")
    assert p.can_write(a, "team:recon") and not p.can_write(a, "team:other")
    assert p.can_write(a, "org")
    b = agent(caps={"mem:write:team:other"})
    assert p.can_read(b, "team:other")          # write implies read
    root = agent(caps={"mem:*"})
    assert p.can_write(root, "agent:someone-else") and p.can_read(root, "task:x")


def test_denied_and_bad_scope():
    p = AccessPolicy()
    a = agent()
    with pytest.raises(Denied, match="mem:write:org"):
        p.check_write(a, "org")
    with pytest.raises(Denied):
        p.check_read(a, "task:t2")
    p.check_read(a, "org")
    with pytest.raises(ValueError):
        p.can_read(a, "nonsense:x")


def test_actor_without_task_or_team():
    p = AccessPolicy()
    a = Actor(agent_id="solo", caps=frozenset())
    assert p.can_write(a, "agent:solo")
    assert not p.can_read(a, "team:recon")
    assert not p.can_write(a, "task:None")


def test_open_policy():
    p = OpenPolicy()
    a = agent()
    assert p.can_write(a, "org") and p.can_read(a, "task:zzz") and p.open
    p.check_write(a, "team:any")


def test_readable_matches_can_read_and_memoises_by_capabilities():
    from polis.engram.access import AccessPolicy, OpenPolicy
    from polis.engram.model import Actor
    pol = AccessPolicy()
    scopes = ["org", "team:a", "team:b", "run:r1", "run:r2", "task:t1", "task:t2", "agent:w1", "agent:w2"]
    for caps in (frozenset(), frozenset({"mem:read:task:*"}), frozenset({"mem:read:run:*", "mem:write:team:b"})):
        for actor in (Actor("w1", caps=caps, task="t1", run="r1", team="a"), Actor("w2", caps=caps, team="b")):
            want = [s for s in scopes if pol.can_read(actor, s)]
            assert pol.readable(actor, scopes) == want
            assert pol.readable(actor, scopes) == want            # from the memo
    with pytest.raises(ValueError):
        pol.readable(Actor("w1"), ["bogus scope"])

    class Picky(AccessPolicy):                                  # an override is asked scope by scope
        def can_read(self, actor, scope):
            return scope == "org"
    assert Picky().readable(Actor("w1", team="a"), scopes) == ["org"]
    assert OpenPolicy().readable(Actor("w1"), scopes) == scopes
