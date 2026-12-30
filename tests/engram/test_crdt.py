"""Unit tests of the pure merge functions in polis.engram.crdt."""

import itertools
import random

from polis.engram import crdt
from polis.engram.model import HLC, Record


def rec(content, hlc, key="k", merge="lww", writer="a"):
    return Record.build(scope="org", kind="semantic", content=content, writer=writer, hlc=hlc,
                        key=key, merge=merge)


def test_lww_head_is_order_independent():
    rs = [rec(i, HLC.fmt(1000 + (i % 3), i % 2, f"n{i % 4}")) for i in range(12)]
    expected = max(rs, key=lambda r: (r.hlc, r.id))
    rnd = random.Random(7)
    for _ in range(50):
        order = rs[:]
        rnd.shuffle(order)
        assert crdt.lww_head(order).id == expected.id
        folded = None
        for r in order:                       # incremental delivery, one record at a time
            folded = crdt.lww_merge(folded, r)
        assert folded.id == expected.id


def test_lww_tie_breaks_by_node():
    a = rec("from a", HLC.fmt(5, 0, "na"))
    b = rec("from b", HLC.fmt(5, 0, "nb"))
    assert crdt.lww_head([a, b]).content == "from b"
    assert crdt.lww_head([b, a]).content == "from b"
    assert crdt.lww_head([]) is None


def test_counter_sums_deltas_in_any_order():
    rs = [rec(d, HLC.fmt(i, 0, "n"), merge="counter") for i, d in enumerate([1, 2, -1, 5, 0.5])]
    for perm in itertools.permutations(rs):
        assert crdt.counter_value(perm) == 7.5
    assert crdt.counter_value([rec("x", HLC.fmt(1, 0, "n"), merge="counter")]) == 0


def sop(add=(), remove=(), observed=(), t=0, node="n"):
    return rec({"add": list(add), "remove": list(remove), "observed": list(observed)},
               HLC.fmt(t, 0, node), merge="set")


def test_orset_add_and_observed_remove():
    a1 = sop(add=["x", "y"], t=1)
    r1 = sop(remove=["x"], observed=crdt.orset_observed([a1], ["x"]), t=2)
    assert crdt.orset_observed([a1], ["x"]) == [a1.id]
    assert crdt.orset_value([a1]) == ["x", "y"]
    assert crdt.orset_value([a1, r1]) == ["y"]


def test_orset_concurrent_add_survives_remove():
    a1 = sop(add=["x"], t=1, node="n1")
    # n2 removes x having seen only a1; concurrently n3 adds x again (a2)
    r = sop(remove=["x"], observed=[a1.id], t=2, node="n2")
    a2 = sop(add=["x"], t=2, node="n3")
    for perm in itertools.permutations([a1, r, a2]):
        assert crdt.orset_value(perm) == ["x"]          # add wins
    # a later remove that observed both adds does remove it
    r2 = sop(remove=["x"], observed=[a1.id, a2.id], t=3)
    for perm in itertools.permutations([a1, r, a2, r2]):
        assert crdt.orset_value(perm) == []


def test_orset_remove_without_observation_is_noop_and_mixed_types_sort():
    a = sop(add=[3, "b", {"k": 1}], t=1)
    blind = sop(remove=[3], observed=[], t=2)
    assert len(crdt.orset_value([a, blind])) == 3
    assert crdt.orset_value([sop(add=[10, 9, 2], t=1)]) == [2, 9, 10]
