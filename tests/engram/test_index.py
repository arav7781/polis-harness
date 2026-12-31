"""MemoryIndex: hybrid search, filters, heads, graph, ANN (polis.engram.index)."""

import random
import string
import threading
import time

import pytest

from polis.engram.embed import CallableEmbedder, HashingEmbedder
from polis.engram.core import AVAILABLE, CoreIndex
from polis.engram.index import MemoryIndex as PythonIndex
from polis.engram.model import HLC, Index, Link, Query, Record

MemoryIndex = PythonIndex


@pytest.fixture(autouse=True, params=["python", pytest.param("rust", marks=pytest.mark.skipif(
    not AVAILABLE, reason="polis_core is not installed"))])
def backend(request, monkeypatch):
    """Every test here runs on both indexes: they are one contract."""
    monkeypatch.setitem(globals(), "MemoryIndex", CoreIndex if request.param == "rust" else PythonIndex)
    return request.param


T0 = 1_800_000_000_000          # HLC milliseconds of record 0
DAY = 86_400_000


def hlc(i: int, step_ms: int = 1000) -> str:
    return HLC.fmt(T0 + i * step_ms, 0, "n0")


def mk(content, i=0, scope="run:r1", kind="episodic", step_ms=1000, **kw) -> Record:
    return Record.build(scope=scope, kind=kind, content=content, writer=kw.pop("writer", "a1"),
                        hlc=hlc(i, step_ms), **kw)


def ids(hits):
    return [h.record.id for h in hits]


WORDS = ("team weekly meeting notes budget review project timeline client call office travel hiring "
         "plan design sprint deploy server backup report summary quarterly compliance audit policy "
         "training vendor contract renewal schedule").split()


# -- protocol and basics -------------------------------------------------------------

def test_implements_index_protocol():
    idx = MemoryIndex()
    assert isinstance(idx, Index)
    assert len(idx) == 0 and idx.search(Query(text="x")) == []
    r = mk("supplier acme filed the return", 1)
    idx.add(r)
    idx.add(r)                                   # idempotent
    assert len(idx) == 1
    assert ids(idx.search(Query(text="acme return"))) == [r.id]
    assert idx.get(r.id) == r


# A stand-in for a learned embedding model: words map to concepts, so
# synonyms meet ("delayed" ~ "overdue", "invoices" ~ "bills"), and anything
# it has no concept for (ids, codes) is invisible to it, as with real models.
CONCEPTS = {"delayed": "late", "late": "late", "overdue": "late", "behind": "late",
            "invoice": "bill", "invoices": "bill", "bill": "bill", "bills": "bill",
            "registration": "reg", "enrolment": "reg", "status": "state", "state": "state",
            "vendor": "vendor", "supplier": "vendor", "team": "team", "audit": "audit"}


def concept_embed(texts):
    out = []
    names = sorted(set(CONCEPTS.values()))
    for t in texts:
        v = [0.0] * (len(names) + 1)
        for w in t.lower().replace(",", " ").split():
            c = CONCEPTS.get(w)
            v[names.index(c) if c else len(names)] += 1.0 if c else 0.05
        out.append(v)
    return out


def test_fusion_finds_paraphrases_and_exact_terms():
    """Lexical alone misses a paraphrase (no shared word or stem); the vector
    alone misses a rare exact id among records that look alike to the model;
    the hybrid finds both."""
    rng = random.Random(3)
    recs = [mk(" ".join(rng.sample(WORDS, 7)), i) for i in range(150)]
    for i in range(40):     # semantically close to the id query, but share no word or stem with it
        recs.append(mk(f"vendor enrolment and state updated by the {rng.choice(WORDS)} "
                       f"{rng.choice(WORDS)}", 200 + i))
    para = mk("bills are overdue again", 500)
    exact = mk("gstin check failed for 27aabcu9603r1zx yesterday after the portal timed out", 501)
    recs += [para, exact]
    rng.shuffle(recs)
    n_concepts = len(set(CONCEPTS.values())) + 1
    idx = MemoryIndex(embedder=CallableEmbedder(concept_embed, dim=n_concepts))
    idx.add_many(recs)

    q1 = Query(text="delayed invoices", k=10)
    assert para.id not in [r.id for r, _ in idx.lexical_search(q1, 10)]
    assert [r.id for r, _ in idx.vector_search(q1, 10)][0] == para.id
    assert ids(idx.search(q1))[0] == para.id

    q2 = Query(text="registration status of 27AABCU9603R1ZX", k=10)
    assert [r.id for r, _ in idx.lexical_search(q2, 10)][0] == exact.id
    assert exact.id not in [r.id for r, _ in idx.vector_search(q2, 10)]
    assert exact.id in ids(idx.search(q2))[:3]


def test_hashing_vectors_bridge_word_forms_bm25_misses():
    """With the default embedder, character 3-grams find a word form that
    neither exact BM25 terms nor the light stemmer connect."""
    rng = random.Random(4)
    idx = MemoryIndex()
    target = mk("invoicing backlog", 999)
    idx.add_many([mk(" ".join(rng.sample(WORDS, 7)), i) for i in range(200)] + [target])
    q = Query(text="invoice", k=5)
    assert idx.lexical_search(q) == []
    assert ids(idx.search(q))[0] == target.id


def test_why_contributions_sum_to_score():
    idx = MemoryIndex()
    idx.add_many([mk("supplier 27AAB status cancelled", 1, entities=("supplier:27AAB",), key="supplier/27AAB"),
                  mk("supplier 29XYZ status active", 2, entities=("supplier:29XYZ",))])
    hits = idx.search(Query(text="27aab status", key_prefix="supplier/", scopes=["task:t1", "run:r1"], k=5))
    assert hits
    h = hits[0]
    assert {"lexical", "vector", "entity", "key", "recency", "importance", "trust", "scope"} <= set(h.why)
    assert sum(h.why.values()) == pytest.approx(h.score)
    assert all(v >= 0 for v in h.why.values())


# -- filters ---------------------------------------------------------------------------

def test_scope_kind_entity_and_key_filters():
    idx = MemoryIndex()
    a = mk("invoice INV-9 overdue", 1, scope="task:t1", kind="episodic", entities=("invoice:INV-9",))
    b = mk("invoice INV-9 overdue", 2, scope="task:t2", kind="semantic", key="invoice/INV-9/status")
    c = mk("invoice INV-7 overdue", 3, scope="org", kind="semantic", key="invoice/INV-7/status",
           entities=("invoice:INV-7",))
    idx.add_many([a, b, c])
    assert set(ids(idx.search(Query(text="invoice overdue", scopes=["task:t1"])))) == {a.id}
    assert set(ids(idx.search(Query(text="invoice overdue", kinds=["semantic"])))) == {b.id, c.id}
    assert set(ids(idx.search(Query(text="invoice overdue", entities=["INVOICE:inv-7"])))) == {c.id}
    assert set(ids(idx.search(Query(text="invoice overdue", key_prefix="invoice/INV-9")))) == {b.id}
    # key_prefix alone (no text) is a lookup
    assert set(ids(idx.search(Query(key_prefix="invoice/")))) == {b.id, c.id}
    # entities alone too
    assert ids(idx.search(Query(entities=["invoice:inv-9"]))) == [a.id]


def test_since_and_as_of():
    idx = MemoryIndex()
    recs = [mk(f"daily standup note {i}", i) for i in range(10)]
    idx.add_many(recs)
    got = ids(idx.search(Query(text="standup note", since_hlc=hlc(6), k=20)))
    assert set(got) == {r.id for r in recs[7:]}                       # since is exclusive
    got = ids(idx.search(Query(text="standup note", as_of_hlc=hlc(2), k=20)))
    assert set(got) == {r.id for r in recs[:3]}                       # as_of is inclusive


def test_keyed_heads_superseded_and_as_of():
    idx = MemoryIndex()
    v1 = mk("supplier 27AAB status active", 1, kind="semantic", key="supplier/27AAB/status", version=1)
    v2 = mk("supplier 27AAB status suspended", 5, kind="semantic", key="supplier/27AAB/status", version=2)
    v3 = mk("supplier 27AAB status cancelled", 9, kind="semantic", key="supplier/27AAB/status", version=3)
    idx.add(v1)
    idx.add(v2)
    idx.supersede(v2.id, v3)                     # the engine's call when v3 commits
    q = Query(text="supplier 27AAB status", k=10)
    assert ids(idx.search(q)) == [v3.id]
    assert set(ids(idx.search(Query(text=q.text, include_superseded=True)))) == {v1.id, v2.id, v3.id}
    # as of a time between v1 and v2 only v1 was the head
    assert ids(idx.search(Query(text=q.text, as_of_hlc=hlc(3)))) == [v1.id]
    assert ids(idx.search(Query(text=q.text, as_of_hlc=hlc(6)))) == [v2.id]
    assert idx.is_head(v3.id) and not idx.is_head(v2.id)
    # tombstone of the head: engine removes it and re-adds the previous version
    idx.remove(v3.id)
    idx.add(v2)
    assert ids(idx.search(q)) == [v2.id]
    assert len(idx) == 2


def test_late_lww_write_loses_straight_away():
    idx = MemoryIndex()
    head = mk("price 100", 9, kind="semantic", key="sku/1/price", version=1)
    late = mk("price 90", 3, kind="semantic", key="sku/1/price", version=2)
    idx.add(head)
    idx.add(late)                    # the engine adds it, then says the old head still wins
    idx.supersede(late.id, head)
    assert ids(idx.search(Query(text="price"))) == [head.id]


def test_remove_hides_everywhere():
    idx = MemoryIndex()
    a = mk("payroll run failed for march", 1, entities=("run:payroll-03",))
    b = mk("payroll run succeeded for april", 2)
    idx.add_many([a, b])
    idx.remove(a.id)
    idx.remove(a.id)
    assert len(idx) == 1
    assert a.id not in ids(idx.search(Query(text="payroll march failed", k=10)))
    assert idx.search(Query(entities=["run:payroll-03"])) == []
    assert a.id not in idx.neighbours(b.id, depth=2)


# -- ranking signals -------------------------------------------------------------------

def test_scope_proximity_prefers_inner_scopes():
    idx = MemoryIndex()
    text = "the GSTN portal rejects uploads over 5 MB"
    org = mk(text, 1, scope="org")
    task = mk(text, 1, scope="task:t9")
    run = mk(text, 1, scope="run:r1")
    idx.add_many([org, task, run])
    chain = ["agent:a1", "task:t9", "run:r1", "team:recon", "org"]
    assert ids(idx.search(Query(text="portal upload limit", scopes=chain))) == [task.id, run.id, org.id]
    assert ids(idx.search(Query(text="portal upload limit", scopes=chain[::-1]))) == [org.id, run.id, task.id]


def test_trust_recency_and_importance_rerank():
    idx = MemoryIndex()
    old = mk("vendor portal password policy changed", 0, step_ms=DAY)
    new = mk("vendor portal password policy changed", 30, step_ms=DAY)
    idx.add_many([old, new])
    assert ids(idx.search(Query(text="password policy"))) == [new.id, old.id]
    # trust outweighs a month of age here
    assert ids(idx.search(Query(text="password policy"), trust={new.id: 0.0, old.id: 1.0}))[0] == old.id

    idx2 = MemoryIndex()
    lo = mk("refund window is 30 days", 1, importance=0.1)
    hi = mk("refund window is 30 days", 1, importance=0.9, writer="a2")
    idx2.add_many([lo, hi])
    assert ids(idx2.search(Query(text="refund window"))) == [hi.id, lo.id]


def test_priors_do_not_lift_irrelevant_records():
    idx = MemoryIndex()
    rel = mk("bank reconciliation for march is done", 1, importance=0.1, confidence=0.3)
    junk = [mk(f"lunch menu {w}", 100, importance=1.0, scope="task:t1") for w in WORDS[:20]]
    idx.add_many([rel] + junk)
    hits = idx.search(Query(text="bank reconciliation march", scopes=["task:t1", "run:r1"], k=5))
    assert hits[0].record.id == rel.id


def test_entity_named_in_query_text_is_a_candidate():
    idx = MemoryIndex()
    rng = random.Random(5)
    idx.add_many([mk(" ".join(rng.sample(WORDS, 6)), i) for i in range(100)])
    target = mk("status unknown, follow up", 200, entities=("supplier:27AABCU9603R1ZX",))
    idx.add(target)
    hits = idx.search(Query(text="what do we know about 27aabcu9603r1zx", k=5))
    assert hits[0].record.id == target.id
    assert hits[0].why.get("entity", 0) > 0


def test_browse_without_text_returns_newest_in_scope():
    idx = MemoryIndex()
    recs = [mk(f"note {i}", i, scope="task:t1") for i in range(30)] + [mk("other", 50, scope="task:t2")]
    idx.add_many(recs)
    got = ids(idx.search(Query(scopes=["task:t1"], k=5)))
    assert got == [r.id for r in recs[29:24:-1]]


# -- graph -------------------------------------------------------------------------------

def test_neighbours_links_parents_and_entities():
    idx = MemoryIndex()
    a = mk("observation A", 1)
    b = mk("derived B", 2, parents=(a.id,))
    c = mk("C supports B", 3, links=(Link("supports", b.id),))
    d = mk("D about supplier", 4, links=(Link("about", "entity:supplier:x1"),))
    e = mk("E also about supplier", 5, entities=("supplier:X1",))
    f = mk("F unrelated", 6)
    idx.add_many([a, b, c, d, e, f])
    assert set(idx.neighbours(b.id)) == {a.id, c.id}
    assert set(idx.neighbours(a.id, depth=1)) == {b.id}
    assert set(idx.neighbours(a.id, depth=2)) == {b.id, c.id}
    assert set(idx.neighbours(d.id)) == {e.id}
    assert idx.neighbours(f.id, depth=3) == []
    assert idx.neighbours("m_missing") == []


# -- plumbing ----------------------------------------------------------------------------

def test_dense_embedder_through_callable():
    inner = HashingEmbedder(dim=64)
    idx = MemoryIndex(embedder=CallableEmbedder(inner.embed, dim=64))
    a = mk("the invoice was delaying payment runs", 1)
    idx.add_many([a, mk("team lunch on friday", 2)])
    assert ids(idx.search(Query(text="delayed invoices")))[0] == a.id


def test_concurrent_writers_and_readers():
    idx = MemoryIndex(ann_threshold=400)
    errors = []

    def writer(w):
        try:
            for i in range(150):
                idx.add(mk(f"agent {w} step {i} saw {WORDS[(w * 7 + i) % len(WORDS)]}", w * 1000 + i,
                           writer=f"a{w}"))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def reader():
        try:
            for i in range(60):
                idx.search(Query(text=f"step {i} saw budget", k=5))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=writer, args=(w,)) for w in range(4)] + \
         [threading.Thread(target=reader) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    assert len(idx) == 600
    assert idx.stats()["ann"] is True                 # crossed the threshold while busy
    probe = mk("agent 2 step 77 saw " + WORDS[(2 * 7 + 77) % len(WORDS)], 2077, writer="a2")
    assert ids(idx.search(Query(text="agent 2 step 77", k=3)))[0] == probe.id


def test_ann_kicks_in_past_threshold_and_keeps_finding():
    idx = MemoryIndex(ann_threshold=300)
    rng = random.Random(11)
    recs = [mk(" ".join(rng.sample(WORDS, 6)) + f" ticket{i}", i) for i in range(700)]
    for r in recs[:300]:
        idx.add(r)
    assert idx.stats()["ann"] is False
    for r in recs[300:]:
        idx.add(r)
    st = idx.stats()
    assert st["ann"] is True and st["lists"] >= 4
    for i in (5, 350, 699):
        assert ids(idx.search(Query(text=f"ticket{i}", k=3)))[0] == recs[i].id


# -- ANN quality and speed ------------------------------------------------------------------

def _synthetic(n, topics, seed=7):
    """Topic-structured records: each topic has 12 core words; a record uses 6-8
    of them plus 2-5 random words (like many agents logging about one subject)."""
    rng = random.Random(seed)
    vocab = sorted({"".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(4, 9)))
                    for _ in range(20000)})
    core = [rng.sample(vocab, 12) for _ in range(topics)]

    def text(t):
        return " ".join(rng.sample(core[t], rng.randint(6, 8)) + [rng.choice(vocab) for _ in range(rng.randint(2, 5))])

    docs = [text(rng.randrange(topics)) for _ in range(n)]
    queries = [text(rng.randrange(topics)) for _ in range(30)]
    return docs, queries


@pytest.fixture(scope="module")
def big():
    n = 30_000
    docs, queries = _synthetic(n, topics=400)
    recs = [Record.build(scope=f"task:t{i % 300}" if i % 4 else "run:r1", kind="episodic", content=d,
                         writer=f"a{i % 1000}", hlc=hlc(i)) for i, d in enumerate(docs)]
    idx = MemoryIndex(ann_threshold=10 ** 9)          # exact first, for the ground truth
    t = time.perf_counter()
    idx.add_many(recs)
    add_s = time.perf_counter() - t
    t = time.perf_counter()
    truth = [[r.id for r, _ in idx.vector_search(Query(text=qt), 10)] for qt in queries]
    exact_ms = (time.perf_counter() - t) / len(queries) * 1e3
    t = time.perf_counter()
    idx.build_ann()
    build_s = time.perf_counter() - t
    return {"idx": idx, "queries": queries, "truth": truth, "add_s": add_s, "build_s": build_s,
            "exact_ms": exact_ms, "n": n}


def test_ann_recall_at_10_vs_exact(big):
    idx = big["idx"]
    assert idx.stats()["ann"] is True
    recall = 0.0
    t = time.perf_counter()
    for qt, truth in zip(big["queries"], big["truth"]):
        got = {r.id for r, _ in idx.vector_search(Query(text=qt), 10)}
        recall += len(got & set(truth)) / 10
    ann_ms = (time.perf_counter() - t) / len(big["queries"]) * 1e3
    recall /= len(big["queries"])
    print(f"\nANN recall@10 = {recall:.3f} over {big['n']} records "
          f"(ann {ann_ms:.1f} ms/query, exact {big['exact_ms']:.1f} ms/query)")
    assert recall >= 0.9
    # exact=True still gives the ground truth with the IVF active
    assert [r.id for r, _ in idx.vector_search(Query(text=big["queries"][0]), 10, exact=True)] == big["truth"][0]


def test_benchmark_index_and_search(big):
    idx = big["idx"]
    qs = big["queries"]
    chain = ["agent:a1", "task:t7", "run:r1", "org"]
    t = time.perf_counter()
    for qt in qs:
        idx.search(Query(text=qt, k=10))
    hybrid_ms = (time.perf_counter() - t) / len(qs) * 1e3
    t = time.perf_counter()
    for qt in qs:
        idx.search(Query(text=qt, k=40, scopes=chain))
    chain_ms = (time.perf_counter() - t) / len(qs) * 1e3
    per_rec_us = big["add_s"] / big["n"] * 1e6
    print(f"\nindexed {big['n']} records in {big['add_s']:.2f} s ({per_rec_us:.0f} us/record), "
          f"IVF build {big['build_s']:.2f} s; hybrid search {hybrid_ms:.1f} ms, "
          f"scoped chain search {chain_ms:.1f} ms")
    # loose bounds: catch accidental quadratic behaviour, not machine speed
    assert per_rec_us < 2000
    assert hybrid_ms < 250
    assert chain_ms < 250


def test_a_query_naming_several_entities_ranks_each_entitys_own_records_high():
    """A query that names eight ids is eight lookups. A record *about* one of
    them (its entity) must not be buried under records that merely mention
    many of the ids (e.g. earlier answers listing them)."""
    idx = MemoryIndex()
    facts = []
    for i in range(8):
        r = mk(f"inv{i:05d} due date: DUE-{i:06x}", i, scope=f"run:r{i % 3}", kind="semantic",
               key=f"invoice/inv{i:05d}/due_date", entities=(f"invoice:inv{i:05d}",))
        facts.append(r)
    noise = [mk("answered: " + " ".join(f"invoice/inv{j:05d}/due_date null" for j in range(8) if (j + n) % 3),
                100 + n, scope=f"task:q{n}") for n in range(30)]
    filler = [mk(f"inv{90000 + n} due date: DUE-{n:06x}", 200 + n, kind="semantic", key=f"invoice/inv{90000 + n}/due_date",
                 entities=(f"invoice:inv{90000 + n}",)) for n in range(200)]
    idx.add_many(facts + noise + filler)
    q = "the due date of " + "; the due date of ".join(f"invoice inv{i:05d}" for i in range(8))
    top = ids(idx.search(Query(text=q, k=24)))
    assert all(f.id in top[:16] for f in facts)
