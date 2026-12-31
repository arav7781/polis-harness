"""The compiled index (polis.engram.core) gives exactly the Python index's answers."""

import random

import pytest

from polis.engram import core
from polis.engram.core import AVAILABLE, CoreIndex, default_index
from polis.engram.embed import CallableEmbedder
from polis.engram.index import MemoryIndex, _TopN
from polis.engram.model import HLC, Link, Query, Record

needs_core = pytest.mark.skipif(not AVAILABLE, reason="polis_core is not installed")

T0 = 1_800_000_000_000
WORDS = ("supplier invoice return delayed cancelled cancellation filing notice vendor audit credit ledger "
         "monthly payment late delivery budget plan team report server deploy the a of and status").split()
SCOPES = ["org", "team:tax", "run:r1", "run:r2", "task:t1", "agent:a1"]
KINDS = ["episodic", "semantic", "procedural"]


def record(rng: random.Random, i: int) -> Record:
    # few distinct words and lengths on purpose: plenty of tied scores
    text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 9))) + rng.choice(["", " café", f" id{i % 40}"])
    key = f"{rng.choice(['fact', 'plan'])}:{rng.randint(0, 60)}" if rng.random() < 0.4 else None
    return Record.build(scope=rng.choice(SCOPES), kind=rng.choice(KINDS), content=text, writer=f"a{i % 7}", key=key,
                        hlc=HLC.fmt(T0 + i * 1000, 0, "n0"), importance=rng.random(), confidence=rng.random(),
                        entities=[f"supplier:s{rng.randint(0, 25)}"] if rng.random() < 0.5 else [],
                        links=[Link("about", "entity:acme corp")] if rng.random() < 0.1 else [])


def query(rng: random.Random, n: int) -> Query:
    kw = {}
    if rng.random() < 0.5:
        kw["scopes"] = rng.sample(SCOPES, rng.randint(1, 4)) + rng.choice([[], ["run:none"]])
    if rng.random() < 0.25:
        kw["kinds"] = rng.sample(KINDS, rng.randint(1, 2))
    if rng.random() < 0.15:
        kw["entities"] = [f"supplier:s{rng.randint(0, 30)}"]
    if rng.random() < 0.15:
        kw["key_prefix"] = rng.choice(["fact:", "plan:1", "none:"])
    if rng.random() < 0.15:
        kw["as_of_hlc"] = HLC.fmt(T0 + rng.randint(0, n) * 1000, 0, "n0")
    if rng.random() < 0.1:
        kw["since_hlc"] = HLC.fmt(T0 + rng.randint(0, n) * 1000, 0, "n0")
    if rng.random() < 0.15:
        kw["include_superseded"] = True
    text = " ".join(rng.choice(WORDS + ["s3", "canceling", "zzz", "id7", "acme"]) for _ in range(rng.randint(0, 7)))
    return Query(text=text, k=rng.choice([1, 5, 20]), **kw)


def answers(idx, q):
    return [(h.record.id, h.score, h.why) for h in idx.search(q)]


def same(a: MemoryIndex, b: MemoryIndex, q: Query):
    """Equal to the last bit: ids, order, scores and their parts."""
    assert answers(a, q) == answers(b, q), q
    assert [(r.id, s) for r, s in a.lexical_search(q, 30)] == [(r.id, s) for r, s in b.lexical_search(q, 30)], q
    for exact in (False, True):
        assert [(r.id, s) for r, s in a.vector_search(q, 30, exact=exact)] == \
            [(r.id, s) for r, s in b.vector_search(q, 30, exact=exact)], (q, exact)


def pair(rng, n, **kw):
    """Both indexes after the same random history of adds, removals, revivals and supersessions."""
    a, b = MemoryIndex(**kw), CoreIndex(**kw)
    recs = [record(rng, i) for i in range(n)]
    at = 0
    while at < n:
        step = rng.choice([1, 7, 100])
        for idx in (a, b):
            idx.add_many(recs[at:at + step])
        at += step
        if rng.random() < 0.3:
            r = recs[rng.randrange(min(at, n))]
            back = rng.random() < 0.5
            for idx in (a, b):
                idx.remove(r.id)
                if back:
                    idx.add(r)
        if rng.random() < 0.2:
            old, new = recs[rng.randrange(min(at, n))], recs[rng.randrange(min(at, n))]
            for idx in (a, b):
                idx.supersede(old.id, new)
    return a, b, recs


@needs_core
@pytest.mark.parametrize("seed", range(4))
def test_same_answers_on_random_histories(seed):
    rng = random.Random(seed)
    a, b, _ = pair(rng, 600)
    assert a.canonical_state() == b.canonical_state()
    for _ in range(120):
        same(a, b, query(rng, 600))


@needs_core
def test_same_answers_with_ivf_and_wide_filters():
    rng = random.Random(9)
    a, b, _ = pair(rng, 9000, ann_threshold=1000)
    sa, sb = a.stats(), b.stats()
    assert (sa.pop("backend"), sb.pop("backend")) == ("python", "rust")
    assert sa == sb and sa["ann"]
    assert [bytes(c.tobytes()) for c in a._ivf.centroids] == [bytes(c.tobytes()) for c in b._ivf.centroids]
    assert [g.docnos for g in a._ivf.lists] == [g.docnos for g in b._ivf.lists]
    for _ in range(60):
        same(a, b, query(rng, 9000))


@needs_core
def test_same_answers_with_a_dense_embedder():
    def embed(texts):
        out = []
        for t in texts:
            r = random.Random(t)
            out.append([r.uniform(-1, 1) for _ in range(48)])
        return out

    rng = random.Random(3)
    a, b, _ = pair(rng, 400, embedder=CallableEmbedder(embed, 48))
    for _ in range(60):
        same(a, b, query(rng, 400))


@needs_core
@pytest.mark.parametrize("ann", [50, 20000])
def test_snapshots_load_in_either_index(ann):
    rng = random.Random(5)
    a, b, recs = pair(rng, 300, ann_threshold=ann)
    by_id = {r.id: r for r in recs}
    missing = dict(list(by_id.items())[20:])            # some records compacted away since
    for src in (a, b):
        data = src.snapshot(meta={"seq": 3})
        for known in (by_id, missing):
            loaded = [cls(ann_threshold=ann) for cls in (MemoryIndex, CoreIndex)]
            assert [i.load_snapshot(data, known) for i in loaded] == [{"seq": 3}] * 2
            assert loaded[0].canonical_state() == loaded[1].canonical_state()
            for _ in range(25):
                same(*loaded, query(rng, 300))
            more = record(rng, 1000)
            for i in loaded:
                i.add(more)
            same(*loaded, query(rng, 300))


def test_a_full_list_of_weak_hits_does_not_hide_better_ones():
    """The rest of a chunk still counts when its best lanes were filtered out
    and an earlier chunk had already filled the list with weak hits."""
    from array import array
    top = _TopN(2, lambda dn: dn not in range(11, 90))
    top.offer(1, 0)
    top.offer_lanes(array("I", [1000 - i for i in range(300)]), list(range(10, 310)), 0)
    assert top.result() == [(10, 1000), (90, 920)]


def test_default_index_switch(monkeypatch):
    monkeypatch.setenv("POLIS_CORE", "python")
    assert type(default_index()) is MemoryIndex
    monkeypatch.setenv("POLIS_CORE", "auto")
    assert default_index().backend == ("rust" if AVAILABLE else "python")
    monkeypatch.setattr(core, "AVAILABLE", False)
    assert default_index().backend == "python"          # no core installed: still works
    monkeypatch.setenv("POLIS_CORE", "rust")
    with pytest.raises(RuntimeError, match="not installed"):
        default_index()
    monkeypatch.setenv("POLIS_CORE", "fast")
    with pytest.raises(ValueError, match="POLIS_CORE"):
        default_index()


@needs_core
def test_compiled_embedder_makes_the_same_rows():
    from polis.engram.embed import HashingEmbedder
    rng = random.Random(2)
    texts = ["", "a", "İstanbul ÇAĞ straße ß 12.5% naïve", "the the the the", "x_y  z--w"]
    texts += [" ".join("".join(rng.choice("abcdeé0") for _ in range(rng.randint(1, 8)))
                       for _ in range(rng.randint(1, 60))) for _ in range(400)]
    for kw in ({}, {"dim": 64, "trigram_buckets": 2}, {"cache_size": 5}):
        a, b = MemoryIndex(HashingEmbedder(**kw)), CoreIndex(HashingEmbedder(**kw))
        assert [r.tobytes() for r in a._embed_rows(texts)[0]] == [bytes(r) for r in b._embed_rows(texts)[0]]
        assert b._hash is not None

    class Mine(HashingEmbedder):
        pass

    assert CoreIndex(Mine())._hash is None               # someone's own embedder runs as they wrote it
