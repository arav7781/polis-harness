"""Pure merge functions for Engram's conflict-free keys.

A keyed record chain can be declared with ``merge="lww"``, ``"counter"`` or
``"set"``. Writers to such keys never get a ``Conflict``; instead every
replica computes the key's value from the *set* of records it holds, with a
function whose result does not depend on the order the records arrived in.
That is what lets thousands of agents (and, later, several nodes) write the
same key without coordination and still agree.

Everything here is a pure function of ``Record`` values, so it can be unit
tested alone and reused by replication code. The caller (the engine) is
responsible for passing only *visible* records: no tombstones, nothing
forgotten, nothing expired.

* **LWW register** (``lww_head``): the record with the greatest hybrid
  logical clock wins. HLC strings sort correctly and end with the node name,
  so ties between nodes break by node; a final tie (same hlc, same node,
  which a correct clock never produces) breaks by record id.
* **Counter** (``counter_value``): every record's content is a numeric delta;
  the value is the sum (exact for floats, via ``math.fsum``), so order is
  irrelevant.
* **Observed-remove set** (``orset_value``): a record's content is
  ``{"add": [...], "remove": [...], "observed": [ids]}``. Each add creates a
  tag ``(record id, element)``. A remove of ``e`` deletes only the tags of
  ``e`` whose record ids are listed in its ``observed`` (the adds its writer
  had seen). A concurrent add the remover never saw survives: *add wins*.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

from .model import Record, canonical


# -- last-writer-wins register ---------------------------------------------------

def lww_key(rec: Record) -> tuple[str, str]:
    """Total order used by LWW: (hlc, id). HLC strings already end in the node."""
    return (rec.hlc, rec.id)


def lww_head(records: Iterable[Record]) -> Optional[Record]:
    """The winning record of an LWW register, or None for no records."""
    best: Optional[Record] = None
    for r in records:
        if best is None or lww_key(r) > lww_key(best):
            best = r
    return best


def lww_merge(a: Optional[Record], b: Optional[Record]) -> Optional[Record]:
    """Binary form of :func:`lww_head` (commutative, associative, idempotent)."""
    if a is None:
        return b
    if b is None:
        return a
    return a if lww_key(a) >= lww_key(b) else b


# -- counter -----------------------------------------------------------------------

def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def counter_value(records: Iterable[Record]) -> float | int:
    """Sum of the numeric deltas. Non-numeric content is ignored (the engine
    refuses it at write time, so this only guards against foreign data)."""
    total = 0
    floats: list[float] = []
    for r in records:
        if is_number(r.content):
            if isinstance(r.content, int):
                total += r.content
            else:
                floats.append(r.content)
    if not floats:
        return total
    # float addition is not associative: fsum is exact, so every replica gets
    # the same value whatever order the deltas arrived in
    return math.fsum([*floats, float(total)])


# -- observed-remove set -------------------------------------------------------------

def set_ops(content: Any) -> tuple[list, list, list]:
    """``(adds, removes, observed_ids)`` of a set record's content."""
    if not isinstance(content, dict):
        return [], [], []
    return (list(content.get("add") or ()), list(content.get("remove") or ()),
            list(content.get("observed") or ()))


def _ekey(e: Any) -> bytes:
    """Identity of a set element: its canonical JSON (works for any JSON value)."""
    return canonical(e)


def orset_tags(records: Iterable[Record]) -> dict[bytes, tuple[Any, set[str]]]:
    """Live tags per element: ``ekey -> (element, {add record ids})``."""
    recs = list(records)
    adds: dict[bytes, tuple[Any, set[str]]] = {}
    removed: set[tuple[str, bytes]] = set()          # (add record id, ekey) pairs removed
    for r in recs:
        a, rm, obs = set_ops(r.content)
        for e in a:
            k = _ekey(e)
            adds.setdefault(k, (e, set()))[1].add(r.id)
        for e in rm:
            k = _ekey(e)
            for rid in obs:
                removed.add((rid, k))
    out: dict[bytes, tuple[Any, set[str]]] = {}
    for k, (e, ids) in adds.items():
        live = {rid for rid in ids if (rid, k) not in removed}
        if live:
            out[k] = (e, live)
    return out


def _sorted(elems: list) -> list:
    try:
        return sorted(elems)
    except TypeError:                 # mixed types: order by canonical JSON
        return sorted(elems, key=_ekey)


def orset_value(records: Iterable[Record]) -> list:
    """The set's current members, sorted."""
    return _sorted([e for e, _ in orset_tags(records).values()])


def orset_observed(records: Iterable[Record], elements: Iterable[Any]) -> list[str]:
    """The add record ids a writer observes for ``elements``: what a remove of
    those elements must list in ``observed`` to delete them."""
    tags = orset_tags(records)
    out: set[str] = set()
    for e in elements:
        hit = tags.get(_ekey(e))
        if hit:
            out |= hit[1]
    return sorted(out)
