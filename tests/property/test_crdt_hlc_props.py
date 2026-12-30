"""CRDT laws (polis.engram.crdt) and hybrid logical clock properties
(polis.engram.model.HLC), plus convergence of whole Engram replicas.

A replica's state for a CRDT key is the *set* of records it holds, merged by
union (by record id). The value functions must not care how that set was
assembled: merge is commutative, associative and idempotent, and any
delivery order (with duplicates) gives the same value.
"""

from __future__ import annotations

import itertools

import hypothesis.strategies as st
import pytest
from hypothesis import assume, given

from polis.engram import crdt
from polis.engram.engine import Engram
from polis.engram.model import HLC, Actor, Record
from polis.engram.storage import MemoryBackend, ShardedLogStore

NODES = ("n0", "n1", "n2", "n10")
ELEMS = ("a", "b", "c", 1, 2, None, "x y")

hlc_st = st.builds(HLC.fmt, st.integers(0, 2_000_000_000_000), st.integers(0, 999_999), st.sampled_from(NODES))


def _rec(i: int, hlc: str, content, merge: str) -> Record:
    return Record.build(scope="team:a", kind="semantic", content=content, writer=f"w{i % 3}", hlc=hlc,
                        key="k", merge=merge)


def _dedup(recs: list[Record]) -> list[Record]:
    """A replica holds a *set* of records: identical writes have one id."""
    return list({r.id: r for r in recs}.values())


lww_recs = st.lists(st.tuples(hlc_st, st.integers(0, 5)), max_size=8).map(
    lambda xs: _dedup([_rec(i, h, c, "lww") for i, (h, c) in enumerate(xs)]))
counter_recs = st.lists(st.tuples(hlc_st, st.one_of(st.integers(-10**6, 10**6),
                                                   st.floats(-1e6, 1e6, allow_nan=False))), max_size=8).map(
    lambda xs: _dedup([_rec(i, h, c, "counter") for i, (h, c) in enumerate(xs)]))


@st.composite
def orset_recs(draw):
    """A causally plausible OR-set history: each remove observes only adds
    that precede it in this list (the writer can only have seen those)."""
    out: list[Record] = []
    for i in range(draw(st.integers(0, 8))):
        adds = draw(st.lists(st.sampled_from(ELEMS), max_size=2))
        removes = draw(st.lists(st.sampled_from(ELEMS), max_size=2))
        seen = draw(st.lists(st.sampled_from(out), max_size=len(out))) if out and removes else []
        obs = sorted({r.id for r in seen if any(e in crdt.set_ops(r.content)[0] for e in removes)})
        out.append(_rec(i, HLC.fmt(1000 + i, 0, "n0"), {"add": adds, "remove": removes, "observed": obs}, "set"))
    return _dedup(out)


def union(*sets: list[Record]) -> list[Record]:
    seen: dict[str, Record] = {}
    for s in sets:
        for r in s:
            seen.setdefault(r.id, r)
    return list(seen.values())


VALUE = {
    "lww": lambda rs: (lambda h: h.id if h else None)(crdt.lww_head(rs)),
    "counter": crdt.counter_value,
    "set": crdt.orset_value,
}
RECS = {"lww": lww_recs, "counter": counter_recs, "set": orset_recs()}


@pytest.mark.parametrize("mode", list(VALUE))
@given(data=st.data())
def test_merge_is_commutative_associative_idempotent(mode, data):
    f = VALUE[mode]
    a, b, c = (data.draw(RECS[mode]) for _ in range(3))
    assert f(union(a, b)) == f(union(b, a))
    assert f(union(union(a, b), c)) == f(union(a, union(b, c)))
    assert f(union(a, a)) == f(a)


@pytest.mark.parametrize("mode", list(VALUE))
@given(data=st.data())
def test_any_delivery_order_converges(mode, data):
    recs = data.draw(RECS[mode])
    f = VALUE[mode]
    want = f(recs)
    for _ in range(3):
        order = data.draw(st.permutations(recs))
        assert f(order) == want


@given(recs=counter_recs)
def test_counter_sum_is_order_independent_for_floats(recs):
    """Regression (found by test_any_delivery_order_converges): float deltas
    were summed left to right, so replicas that received the same deltas in a
    different order could disagree in the last bits."""
    vals = {crdt.counter_value(p) for p in itertools.islice(itertools.permutations(recs), 24)}
    assert len(vals) <= 1


@given(a=st.lists(lww_recs, max_size=1), recs=lww_recs)
def test_lww_merge_binary_matches_head(a, recs):
    acc = None
    for r in recs:
        acc = crdt.lww_merge(acc, r)
    assert (acc.id if acc else None) == VALUE["lww"](recs)
    for x, y in itertools.product(recs[:3], repeat=2):
        assert crdt.lww_merge(x, y).id == crdt.lww_merge(y, x).id
        assert crdt.lww_merge(x, x).id == x.id


@given(recs=orset_recs())
def test_orset_add_wins_over_a_concurrent_remove(recs):
    """An add the remover never observed survives the remove."""
    fresh = _rec(99, HLC.fmt(9999, 0, "n1"), {"add": ["a"], "remove": [], "observed": []}, "set")
    assert "a" in crdt.orset_value(recs + [fresh])


# -- HLC ---------------------------------------------------------------------------------

@given(steps=st.lists(st.one_of(
    st.tuples(st.just("tick"), st.floats(-5.0, 5.0)),
    st.tuples(st.just("observe"), hlc_st),
    # remote clocks a few ms around ours, with counters near the top of their range
    st.tuples(st.just("observe"), st.builds(HLC.fmt, st.integers(1_700_000_000_000 - 3, 1_700_000_000_000 + 3),
                                            st.integers(999_990, 999_999), st.sampled_from(NODES)))),
    min_size=1, max_size=60))
def test_hlc_is_monotonic_and_after_everything_it_observed(steps):
    t = [1_700_000_000.0]
    clock = HLC("n0", now=lambda: t[0])
    last = None
    for op, arg in steps:
        if op == "tick":
            t[0] = max(0.0, t[0] + arg)       # wall clocks can jump back
            ts = clock.tick()
        else:
            ts = clock.observe(arg)
            assert ts > arg, "observe() must return a timestamp after the remote one"
            assert HLC.parse(ts)[:2] > HLC.parse(arg)[:2]
        if last is not None:
            assert ts > last, f"{ts} is not after {last}"
            assert HLC.parse(ts)[:2] > HLC.parse(last)[:2]
        last = ts
        assert HLC.parse(HLC.fmt(*HLC.parse(ts))) == HLC.parse(ts)


def test_hlc_counter_overflow_keeps_string_order():
    """Regression (found by test_hlc_is_monotonic_and_after_everything_it_observed):
    the counter is formatted with 6 digits, so a counter past 999999 made a
    later timestamp sort *before* an earlier one."""
    t = [1_700_000_000.0]
    clock = HLC("n0", now=lambda: t[0])
    remote = HLC.fmt(int(t[0] * 1000), 999_999, "n1")
    a = clock.observe(remote)
    b = clock.tick()
    assert remote < a < b


@given(a=hlc_st, b=hlc_st)
def test_hlc_string_order_is_tuple_order(a, b):
    pa, pb = HLC.parse(a), HLC.parse(b)
    if pa[:2] != pb[:2]:
        assert (a < b) == (pa[:2] < pb[:2])


# -- whole replicas ----------------------------------------------------------------------

ops_st = st.lists(st.one_of(
    st.tuples(st.just("lww"), st.integers(0, 4)),
    st.tuples(st.just("counter"), st.integers(-3, 3)),
    st.tuples(st.just("set"), st.lists(st.sampled_from("abc"), max_size=2), st.lists(st.sampled_from("abc"), max_size=2)),
), min_size=1, max_size=20)


def _engine(node: str) -> Engram:
    return Engram(ShardedLogStore(MemoryBackend(), shards=2, durability="none"), node=node)


@given(ops=ops_st, data=st.data())
def test_replicas_converge_whatever_the_delivery_order(ops, data):
    """Records written on two nodes, ingested into two more replicas in
    different orders and with duplicates, give every replica the same values."""
    writers = [_engine("n1"), _engine("n2")]
    made: list[Record] = []
    for i, op in enumerate(ops):
        w = writers[data.draw(st.integers(0, 1))]
        a = Actor(f"agent{i % 2}")
        if op[0] == "lww":
            made.append(w.remember(a, "team:a", "semantic", op[1], key="L", merge="lww"))
        elif op[0] == "counter":
            made.append(w.remember(a, "team:a", "semantic", op[1], key="C", merge="counter"))
        else:
            made.append(w.remember(a, "team:a", "semantic", {"add": op[1], "remove": op[2]}, key="S", merge="set"))
    assume(made)
    replicas = [_engine("r1"), _engine("r2")]
    for rep in replicas:
        order = data.draw(st.permutations(made))
        dups = data.draw(st.lists(st.sampled_from(made), max_size=3))
        for r in list(order) + dups:
            rep.ingest(r)
    for key in ("L", "C", "S"):
        vals = [rep.value("team:a", key) for rep in replicas]
        assert vals[0] == vals[1], (key, vals)
        if key == "L" and vals[0] is not None:
            assert replicas[0].head("team:a", "L").id == replicas[1].head("team:a", "L").id
    for e in writers + replicas:
        e.close()
