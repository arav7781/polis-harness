"""Budgeted recall: pack() and recall() (polis.engram.recall)."""

import random
import re

import pytest

from polis.engram.index import MemoryIndex
from polis.engram.model import HLC, Actor, Hit, Query, Record, ScopeChain
from polis.engram.recall import DIGEST_HEADING, HITS_HEADING, _tokens_of, item_cost, pack, recall, render_line

T0 = 1_800_000_000_000


def mk(content, i=0, scope="run:r1", kind="episodic", **kw) -> Record:
    return Record.build(scope=scope, kind=kind, content=content, writer=kw.pop("writer", "a1"),
                        hlc=HLC.fmt(T0 + i * 1000, 0, "n0"), **kw)


def hit(rec, score):
    return Hit(record=rec, score=score, why={"lexical": score})


# -- pack ---------------------------------------------------------------------------------

def test_line_format_and_citation():
    r = mk({"status": "cancelled", "since": "2026-03-02"}, 1, scope="task:t9", kind="semantic",
           key="supplier/27AAB/status", version=3, confidence=0.92)
    line, _ = render_line(r)
    assert re.match(r"^\[[0-9a-f]{6} task:t9 supplier/27AAB/status v3 trust 0\.92\] "
                    r"status: cancelled; since: 2026-03-02$", line)
    p2 = mk("how to file a refund", 2, scope="team:t", kind="procedural")
    assert render_line(p2)[0].startswith(f"[{p2.id[2:8]} team:t procedural trust 1.00] ")
    p = pack([hit(r, 1.0)], 200, trust={r.id: 0.5})
    assert p.context.splitlines() == [HITS_HEADING, render_line(r, {r.id: 0.5})[0]]
    assert "trust 0.50" in p.context


def test_budget_is_never_exceeded_and_dropped_is_exact():
    rng = random.Random(1)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi".split()
    hits = [hit(mk(" ".join(rng.choice(words) + str(rng.randrange(999)) for _ in range(rng.randint(3, 60))), i),
                1.0 - i / 100) for i in range(60)]
    digests = [mk("org digest: " + " ".join(words * 3), 0, scope="org", kind="digest"),
               mk("run digest: " + " ".join(words), 0, scope="run:r1", kind="digest")]
    for budget in list(range(0, 400, 13)) + [500, 1000, 1500, 4000, 20000]:
        for ds in ((), digests):
            p = pack(hits, budget, digests=ds)
            assert p.tokens <= budget
            assert p.budget == budget
            assert len(p.context) <= 4 * p.tokens
            assert p.dropped == len(hits) - len(p.hits)
            n_lines = sum(1 for ln in p.context.splitlines() if ln.startswith("["))
            assert n_lines == len(p.hits) + len(p.digests)
    big = pack(hits, 100_000)
    assert len(big.hits) == 60 and big.dropped == 0


def test_tokens_add_up():
    hits = [hit(mk(f"fact number {i} about the vendor ledger", i), 1.0) for i in range(5)]
    d = mk("everyone: ledger closes on the 5th", 0, scope="org", kind="digest")
    p = pack(hits, 10_000, digests=[d])
    expect = _tokens_of(DIGEST_HEADING) + _tokens_of("\n" + HITS_HEADING)
    expect += item_cost(d, *render_line(d, max_chars=1200))
    expect += sum(item_cost(h.record, *render_line(h.record)) for h in hits)
    assert p.tokens == expect
    # costs never undercount Record.tokens()
    assert all(item_cost(h.record, *render_line(h.record)) >= h.record.tokens() for h in hits)


def test_near_duplicates_are_dropped():
    a = mk("the vendor portal has been down since 9am today", 1)
    a2 = mk("The vendor portal has been down since 9am today!", 2, writer="a2")
    b = mk("payroll export finished for march", 3)
    p = pack([hit(a, 1.0), hit(a2, 0.99), hit(b, 0.5)], 1000)
    assert [h.record.id for h in p.hits] == [a.id, b.id]
    assert p.dropped == 1
    # the same record twice counts once
    p = pack([hit(a, 1.0), hit(a, 1.0)], 1000)
    assert len(p.hits) == 1 and p.dropped == 0


def test_mmr_prefers_diversity_under_a_tight_budget():
    a = mk("supplier 27AAB filed GSTR-1 late for march and april", 1)
    a_like = mk("supplier 27AAB filed GSTR-1 late for march and may", 2)       # similar, not a duplicate
    b = mk("bank feed for HDFC current account is broken", 3)
    hits = [hit(a, 1.0), hit(a_like, 0.95), hit(b, 0.8)]
    room = item_cost(a, *render_line(a)) + max(item_cost(x, *render_line(x)) for x in (a_like, b)) + 6
    p = pack(hits, room)
    assert [h.record.id for h in p.hits] == [a.id, b.id]
    # with lambda = 1 it is plain greedy by score
    p = pack(hits, room, mmr_lambda=1.0)
    assert [h.record.id for h in p.hits][0] == a.id and a_like.id in [h.record.id for h in p.hits]


def test_digests_first_outermost_first():
    org = mk("org: suppliers must have an active GSTIN", 0, scope="org", kind="digest")
    team = mk("team recon: 3 suppliers flagged this month", 0, scope="team:recon", kind="digest")
    task = mk("task t9: checking supplier 27AAB", 0, scope="task:t9", kind="digest")
    h = mk("27AAB status: cancelled", 5)
    p = pack([hit(h, 1.0), hit(org, 0.9)], 1000, digests=[org, team, task])
    lines = p.context.splitlines()
    assert lines[0] == DIGEST_HEADING
    assert [ln.split("] ", 1)[1] for ln in lines[1:4]] == [org.content, team.content, task.content]
    assert lines[4] == "" and lines[5] == HITS_HEADING
    assert [x.record.id for x in p.hits] == [h.id]          # a digest that is also a hit appears once
    assert p.digests == [org, team, task]


def test_long_digest_is_trimmed_to_its_share_and_headers_optional():
    long = mk("summary " + "lots of detail " * 400, 0, scope="org", kind="digest")
    h = mk("one fresh record", 1)
    p = pack([hit(h, 1.0)], 300, digests=[long], digest_share=0.5)
    assert p.digests == [long]
    assert p.tokens <= 300
    assert "…" in p.context and h.id in {x.record.id for x in p.hits}
    p = pack([hit(h, 1.0)], 300, header=False)
    assert "##" not in p.context and p.context.startswith("[")


# -- recall ---------------------------------------------------------------------------------

CHAIN = ScopeChain.of(agent="a1", task="t9", run="r1", team="recon")


def test_recall_over_an_index_with_the_pyramid():
    idx = MemoryIndex()
    digests = {"org": mk("org digest: GSTIN must be active before payment", 0, scope="org", kind="digest"),
               "run:r1": mk("run digest: 2 suppliers blocked", 0, scope="run:r1", kind="digest")}
    task_fact = mk("supplier 27AAB GSTIN cancelled", 3, scope="task:t9")
    org_fact = mk("supplier 27AAB GSTIN cancelled", 3, scope="org")
    hidden = mk("supplier 27AAB GSTIN cancelled", 3, scope="task:other")
    idx.add_many([task_fact, org_fact, hidden, *digests.values()])
    p = recall(idx, CHAIN, "is supplier 27AAB GSTIN active?", budget_tokens=400, digest_lookup=digests.get)
    got = [h.record.id for h in p.hits]
    assert hidden.id not in got
    assert p.digests == [digests["org"], digests["run:r1"]]        # outermost first
    assert not any(h.record.kind == "digest" for h in p.hits)
    # inner scope first; the org copy is a near-duplicate of it and is dropped
    assert got == [task_fact.id]
    assert p.context.index("org digest") < p.context.index("run digest") < p.context.index("27AAB GSTIN cancelled")


def test_recall_with_a_search_function():
    seen = []
    r = mk("the answer", 1)

    def search_fn(q: Query):
        seen.append(q)
        return [hit(r, 1.0)]

    p = recall(search_fn, CHAIN, "question?", budget_tokens=100, k=7, kinds=["semantic"])
    assert [h.record.id for h in p.hits] == [r.id]
    q = seen[0]
    assert list(q.scopes) == ["agent:a1", "task:t9", "run:r1", "team:recon", "org"]
    assert q.k == 7 and list(q.kinds) == ["semantic"] and q.text == "question?"


def test_recall_with_an_engine():
    r = mk("engine fact", 1, scope="task:t9")

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def search(self, actor, q):
            self.calls.append((actor, q))
            return [hit(r, 1.0)]

        def trust(self, record_id):
            return 0.25

    eng = FakeEngine()
    p = recall(eng, CHAIN, "fact", budget_tokens=100)
    actor, q = eng.calls[0]
    assert isinstance(actor, Actor) and actor.agent_id == "a1" and actor.task == "t9" and actor.run == "r1"
    assert actor.chain() == CHAIN
    assert "trust 0.25" in p.context
    given = Actor(agent_id="boss")
    recall(eng, CHAIN, "fact", actor=given)
    assert eng.calls[1][0] is given


def test_needle_clues_from_a_thousand_agents():
    """5,000 records from 1,000 agents; 50 of them are clues to one question.
    A final agent recalls with 1,500 tokens and must get most of the clues."""
    rng = random.Random(42)
    recs, clues = [], set()
    suppliers = [f"S{n:03d}" for n in range(1000)]
    cancelled = rng.sample(suppliers, 50)
    visible = ["run:r1", "team:recon", "org"]
    phrasings = ["GST registration of supplier {s} was cancelled on 2026-{m:02d}-{d:02d}",
                 "supplier {s}: GSTIN registration cancelled by the tax office ({d} days ago)",
                 "registration cancelled for supplier {s}, stop payments",
                 "{s} GST registration cancellation confirmed on the portal"]
    noise = ["supplier {s} GST registration active, returns filed on time",
             "invoice INV-{n} from supplier {s} paid in full",
             "supplier {s} changed its bank account, verification pending",
             "purchase order PO-{n} for supplier {s} cancelled by the buyer",
             "supplier {s} registration renewed for another year",
             "reconciled {n} invoices for supplier {s} with no mismatch",
             "agent finished task {n}: matched GSTR-2B lines",
             "supplier {s} filed GSTR-1 for 2026-{m:02d}"]
    i = 0
    for s in cancelled:
        rec = mk(rng.choice(phrasings).format(s=s, m=rng.randint(1, 12), d=rng.randint(1, 28)), i,
                 scope=rng.choice(visible), writer=f"a{rng.randrange(1000)}")
        recs.append(rec)
        clues.add(rec.id)
        i += 1
    while len(recs) < 5000:
        agent = rng.randrange(1000)
        scope = rng.choice(visible + [f"task:t{agent}", f"agent:a{agent}"])
        text = rng.choice(noise).format(s=rng.choice(suppliers), n=rng.randrange(10000),
                                        m=rng.randint(1, 12))
        recs.append(mk(text, i, scope=scope, writer=f"a{agent}"))
        i += 1
    rng.shuffle(recs)
    idx = MemoryIndex()
    idx.add_many(recs)

    final = ScopeChain.of(agent="final", task="t-final", run="r1", team="recon")
    p = recall(idx, final, "which suppliers had their GST registration cancelled?", budget_tokens=1500, k=120)
    found = clues & {h.record.id for h in p.hits}
    print(f"\nneedle: {len(found)}/50 clues in {p.tokens} tokens ({len(p.hits)} items, {p.dropped} dropped)")
    assert p.tokens <= 1500
    assert len(found) / 50 >= 0.8


def test_recall_through_the_engine_end_to_end():
    engine_mod = pytest.importorskip("polis.engram.engine")
    eng = engine_mod.Engram.open("mem://", shards=2, durability="none")
    try:
        writer = Actor(agent_id="a7", task="t3", run="r1", team="recon")
        eng.remember(writer, "run:r1", "semantic", "supplier 27AAB status active", key="supplier/27AAB/status")
        head = eng.head("run:r1", "supplier/27AAB/status")
        eng.remember(writer, "run:r1", "semantic", "supplier 27AAB status cancelled", key="supplier/27AAB/status",
                     expected=head.version, entities=["supplier:27AAB"])
        eng.remember(writer, "task:t3", "episodic", "private scratch about 27AAB")
        reader = Actor(agent_id="a9", task="t4", run="r1", team="recon")
        p = recall(eng, reader.chain(), "what is the status of supplier 27AAB?", budget_tokens=300, actor=reader)
        assert [h.record.content for h in p.hits] == ["supplier 27AAB status cancelled"]
        assert "supplier/27AAB/status v2" in p.context
    finally:
        eng.close()
