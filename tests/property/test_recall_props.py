"""Properties of recall packing (polis.engram.recall.pack): whatever the
candidates, digests and budget,

* the tokens used never exceed the budget, and the context is at most
  ``4 * tokens`` characters (the module's token accounting);
* digests come first, outermost first, under their heading;
* no record id appears twice, and a digest is never repeated as a hit;
* every hit in the context was a candidate, and ``dropped`` counts the rest.
"""

from __future__ import annotations

import hypothesis.strategies as st
from hypothesis import given

from polis.engram.model import Hit, Record
from polis.engram.recall import short_id, DIGEST_HEADING, HITS_HEADING, pack

words = st.sampled_from("supplier invoice gst filing late cancelled 27AAB return credit note amount match".split())
text_st = st.lists(words, min_size=0, max_size=60).map(" ".join) | st.text(max_size=300)


@st.composite
def records(draw, kind="semantic", n_max=12):
    out = []
    for i in range(draw(st.integers(0, n_max))):
        content = draw(st.one_of(text_st, st.dictionaries(st.sampled_from(["a", "b", "note"]), text_st, max_size=3)))
        scope = draw(st.sampled_from(["org", "team:recon", "run:r1", "task:t9"]))
        key = draw(st.one_of(st.none(), st.sampled_from(["k1", "supplier/27AAB/status"])))
        out.append(Record.build(scope=scope, kind=kind, content=content, writer=f"w{i}",
                                hlc=f"{1000 + i:015d}.000000.n0", key=key))
    return out


@given(recs=records(), digests=records(kind="digest", n_max=4), budget=st.integers(0, 3000),
       scores=st.lists(st.floats(0, 10, allow_nan=False), min_size=12, max_size=12),
       dup_hits=st.integers(0, 3), dup_digest=st.booleans(), lam=st.floats(0, 1),
       header=st.booleans(), max_item=st.integers(20, 600), share=st.floats(0, 1))
def test_pack_invariants(recs, digests, budget, scores, dup_hits, dup_digest, lam, header, max_item, share):
    hits = [Hit(r, scores[i]) for i, r in enumerate(recs)]
    hits += hits[:dup_hits]                       # the same record found twice
    if dup_digest and digests:
        digests = digests + digests[:1]           # the same digest listed twice
        hits += [Hit(digests[0], 5.0)]            # and a digest also found as a hit
    p = pack(hits, budget, digests, mmr_lambda=lam, header=header, max_item_chars=max_item, digest_share=share)

    assert 0 <= p.tokens <= budget
    assert len(p.context) <= 4 * p.tokens
    ids = [d.id for d in p.digests] + [h.record.id for h in p.hits]
    assert len(ids) == len(set(ids)), "a record appears twice in the context"
    cand_ids = {h.record.id for h in hits}
    assert {h.record.id for h in p.hits} <= cand_ids
    unique_cands = {h.record.id for h in hits} - {d.id for d in p.digests}
    assert p.dropped == len(unique_cands) - len(p.hits)

    lines = p.context.split("\n") if p.context else []
    if p.digests:
        assert lines[0] == DIGEST_HEADING if header else True
        # digests come before every hit, in the order given (outermost first)
        order = [d.id for d in digests if d in p.digests]
        assert [d.id for d in p.digests] == list(dict.fromkeys(order))
        first_hit_line = next((i for i, ln in enumerate(lines) if ln == HITS_HEADING), len(lines))
        for d in p.digests:
            assert any("[" + short_id(d.id) + " " in ln for ln in lines[:first_hit_line])
    if p.hits and header:
        assert HITS_HEADING in lines


def test_a_digest_listed_twice_goes_in_once():
    """Regression (found by test_pack_invariants): pack() put a digest that
    appeared twice in ``digests`` into the context twice."""
    d = Record.build(scope="org", kind="digest", content="the team knows this", writer="engram", hlc="1")
    p = pack([], 500, [d, d])
    assert [x.id for x in p.digests] == [d.id]
    assert p.context.count("the team knows this") == 1
