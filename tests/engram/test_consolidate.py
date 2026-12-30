"""Tests of the context pyramid (polis.engram.consolidate) against FakeEngram."""

from __future__ import annotations

import json

import pytest

from polis.engram.consolidate import (CLOSED, CONTRADICTION, OPEN, Consolidator, DecayPolicy,
                                      ExtractiveSummarizer, ModelSummarizer, NotCorroborated, PromotionConflict,
                                      estimate_tokens)
from polis.engram.model import Actor, EngramLike, Link

from .fakes import FakeClock, FakeEngram

STEWARD = Actor("steward")


def agent(i, task=None, run=None, team=None):
    return Actor(f"a{i}", task=task, run=run, team=team)


def test_fake_is_engramlike():
    assert isinstance(FakeEngram(), EngramLike)


# -- the pyramid --------------------------------------------------------------------

N_AGENTS, N_TASKS, N_RUNS = 1000, 50, 5
TEAM_OF_RUN = {0: "A", 1: "A", 2: "A", 3: "B", 4: "B"}


def tree():
    parent = {}
    for j in range(N_TASKS):
        parent[f"task:t{j:02d}"] = f"run:r{j // 10}"
    for r in range(N_RUNS):
        parent[f"run:r{r}"] = f"team:{TEAM_OF_RUN[r]}"
    parent["team:A"] = parent["team:B"] = "org"
    return parent


def key_fact(j, f):
    return f"task{j:02d}/fact{f}"


def populate(eng):
    """1,000 agents in 50 tasks (20 each) across 5 runs and 2 teams. In each
    task 12 agents corroborate two key facts, 8 write low-value notes that
    overwrite each other, and everyone logs a near-duplicate low-value step."""
    for i in range(N_AGENTS):
        j = i // (N_AGENTS // N_TASKS)
        slot = i % (N_AGENTS // N_TASKS)
        r = j // 10
        a = agent(i, task=f"t{j:02d}", run=f"r{r}", team=TEAM_OF_RUN[r])
        scope = f"task:t{j:02d}"
        if slot < 12:
            f = slot % 2
            eng.remember(a, scope, "semantic", {"value": f"supplier S{j}{f} has GSTIN 27ABC{j:03d}{f}Z"},
                         key=key_fact(j, f), importance=0.8, entities=(f"supplier:S{j}{f}",))
        else:
            eng.remember(a, scope, "semantic", {"value": f"page {i} looked fine"}, key=f"task{j:02d}/note{slot % 4}",
                         importance=0.2)
        eng.remember(a, scope, "episodic", f"agent a{i} checked invoice batch {i % 7} page {i}",
                     importance=0.1)
        if slot == 0:
            eng.remember(a, scope, "episodic", f"Supplier S{j}0 filed GSTR-1 late for October", importance=0.7)


def test_pyramid_thousand_agents_context_under_budget():
    eng = FakeEngram()
    populate(eng)
    budgets = {"task": 200, "run": 600, "team": 250, "org": 250}
    con = Consolidator(eng, digest_tokens=budgets, parent_of=tree())
    out = con.consolidate_tree(["org"], STEWARD)
    assert len(out["written"]) == N_TASKS + N_RUNS + 2 + 1
    assert out["remaining"] == []

    for d in out["written"]:
        assert d.kind == "digest" and d.key == "digest" and d.version == 1
        assert estimate_tokens(d.content["text"]) <= budgets[d.scope.split(":")[0]]
        assert set(d.content["cites"]) <= set(d.parents)

    # a newcomer in task t23 (run r2, team A)
    chain = ["task:t23", "run:r2", "team:A", "org"]
    ctx = con.context(["task:t23", "run:r2", "org"])
    assert estimate_tokens(ctx) < 1500
    needed = [key_fact(j, f) for j in range(20, 30) for f in (0, 1)]
    coverage = sum(k in ctx for k in needed) / len(needed)
    assert coverage >= 0.8, (coverage, ctx)
    # values come along with keys, with corroboration counts and citations
    assert "27ABC0230Z" in ctx and "6 agree" in ctx
    # every key fact of the run made it into the run digest, ahead of the low-value notes
    run_text = con.digest("run:r2").content["text"]
    assert all(k in run_text for k in needed)
    lines = run_text.splitlines()
    first_note = min(i for i, l in enumerate(lines) if "/note" in l) if "/note" in run_text else len(lines)
    assert max(i for i, l in enumerate(lines) if "/fact" in l) < first_note
    # org reaches across both teams
    org = con.digest("org")
    assert set(org.content["children"]) == {"team:A", "team:B"}
    org_scopes = {f["scope"] for f in org.content["facts"]}
    runs_seen = {int(s[6:]) // 10 for s in org_scopes if s.startswith("task:")}
    assert runs_seen & {0, 1, 2} and runs_seen & {3, 4}     # both teams are represented
    # whole chain also fits
    assert estimate_tokens(con.context(chain)) < 1500


def test_tree_is_incremental():
    eng = FakeEngram()
    populate(eng)
    con = Consolidator(eng, digest_tokens={"task": 200, "run": 600, "team": 250, "org": 250}, parent_of=tree())
    con.consolidate_tree(["org"], STEWARD)
    again = con.consolidate_tree(["org"], STEWARD)
    assert again["written"] == [] and again["unchanged"] == 58

    eng.remember(agent(5000), "task:t05", "semantic", {"value": "S05 is now blacklisted"},
                 key="task05/fact9", importance=0.95)
    out = con.consolidate_tree(["org"], STEWARD)
    assert sorted(d.scope for d in out["written"]) == ["org", "run:r0", "task:t05", "team:A"]
    assert con.digest("task:t05").version == 2
    assert "blacklisted" in con.digest("run:r0").content["text"]
    assert con.digest("org").version == 2          # the change propagated to the top
    # earlier facts survive the incremental pass
    assert key_fact(5, 0) in con.digest("task:t05").content["text"]


def test_tree_bounded_writes_per_call():
    eng = FakeEngram()
    populate(eng)
    con = Consolidator(eng, digest_tokens=300, parent_of=tree())
    first = con.consolidate_tree(["org"], STEWARD, max_writes=20)
    assert len(first["written"]) == 20 and len(first["remaining"]) == 38
    total = 20
    while True:
        nxt = con.consolidate_tree(["org"], STEWARD, max_writes=20)
        total += len(nxt["written"])
        if not nxt["remaining"]:
            break
    assert total == 58
    assert con.digest("org") is not None


def test_bounded_records_per_consolidation():
    eng = FakeEngram()
    a = agent(1)
    for i in range(30):
        eng.remember(a, "task:x", "episodic", f"event about {WORDS[i]} and {WORDS[i + 1]}", importance=0.9)
    con = Consolidator(eng, digest_tokens=2000, max_records=10)
    d1 = con.consolidate("task:x", STEWARD)
    assert d1.content["n_records"] == 10
    d2 = con.consolidate("task:x", STEWARD)
    d3 = con.consolidate("task:x", STEWARD)
    assert d3.content["n_records"] == 30
    assert con.consolidate("task:x", STEWARD).id == d3.id     # nothing new: no write
    assert all(f"about {WORDS[i]} " in d3.content["text"] for i in range(30))


WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu amber birch cedar dahlia elm").split()


# -- summarizer details ----------------------------------------------------------------

def test_extractive_dedupes_and_cites():
    eng = FakeEngram()
    for i in range(40):
        eng.remember(agent(i), "task:d", "episodic", f"retrying the portal login attempt {i}", importance=0.3)
    eng.remember(agent(99), "task:d", "procedural", "log in with the DSC token, then refresh twice",
                 key="howto/portal-login", importance=0.7)
    con = Consolidator(eng, digest_tokens=300)
    d = con.consolidate("task:d", STEWARD)
    text = d.content["text"]
    assert text.count("retrying the portal login") == 1 and "x40" in text
    assert "How-to:" in text and "DSC token" in text
    for rid in d.content["cites"]:
        assert f"[{rid[2:8]}]" in text
        assert eng.get(rid) is not None


def test_open_items_carry_up_and_close():
    eng = FakeEngram()
    a = agent(1, task="t1", run="r1")
    q = eng.remember(a, "task:t1", "episodic", "Who approves the credit note for INV-9?", entities=(OPEN,),
                     importance=0.6)
    con = Consolidator(eng, digest_tokens=300, parent_of={"task:t1": "run:r1"})
    con.consolidate_tree(["run:r1"], STEWARD)
    assert "credit note" in con.digest("task:t1").content["text"]
    assert "credit note" in con.digest("run:r1").content["text"]
    assert con.digest("run:r1").content["open"][0]["id"] == q.id

    eng.remember(a, "task:t1", "episodic", "Finance lead approves credit notes", entities=(CLOSED,),
                 links=(Link("closes", q.id),))
    con.consolidate_tree(["run:r1"], STEWARD)
    assert "credit note for INV-9" not in con.digest("task:t1").content["text"]
    assert con.digest("run:r1").content["open"] == []


def test_cas_race_retries_on_conflict():
    eng = FakeEngram()
    eng.remember(agent(1), "task:c", "semantic", {"value": "x"}, key="k", importance=0.9)

    class Racy(ExtractiveSummarizer):
        raced = False

        def summarize(self, records, scope, max_tokens):
            if not self.raced:            # another consolidator wins the CAS meanwhile
                self.raced = True
                eng.remember(STEWARD, scope, "digest", {"text": "other", "covers_until_hlc": None}, key="digest",
                             expected=0, source={"parent": None})
            return super().summarize(records, scope, max_tokens)

    con = Consolidator(eng, summarizer=Racy(trust=eng.trust))
    d = con.consolidate("task:c", STEWARD)
    assert d.version == 2 and d.replaces is not None
    assert [r.version for r in eng.history("task:c", "digest")] == [1, 2]


def test_model_summarizer_uses_fake_model_and_falls_back():
    eng = FakeEngram()
    eng.remember(agent(1), "task:m", "semantic", {"value": "rate is 18%"}, key="gst/rate", importance=0.9)
    eng.remember(agent(2), "task:m", "semantic", {"value": "due on the 20th"}, key="gst/due", importance=0.9)
    prompts = []

    def fake_model(prompt):
        prompts.append(prompt)
        tag = prompt.split("gst/rate", 1)[1].split("[", 1)[1][:6]
        return json.dumps({"text": f"GST is 18% [{tag}]", "open": ["confirm due date"]})

    con = Consolidator(eng, summarizer=ModelSummarizer(fake_model))
    d = con.consolidate("task:m", STEWARD)
    assert d.content["text"].startswith("GST is 18%")
    assert len(d.content["cites"]) == 1 and eng.get(d.content["cites"][0]).key == "gst/rate"
    assert [f["subject"] for f in d.content["facts"]] == ["gst/rate"]
    assert "gst/due" in prompts[0]

    async def async_model(prompt):
        return json.dumps({"text": "async digest"})

    out = ModelSummarizer(async_model).summarize(list(eng.scan("task:m")), "task:m", 100)
    assert out["text"] == "async digest"

    def broken(prompt):
        raise RuntimeError("model down")

    out = ModelSummarizer(broken).summarize(list(eng.scan("task:m")), "task:m", 100)
    assert "gst/rate" in out["text"]          # extractive fallback


# -- decay -------------------------------------------------------------------------------

def test_decay_forgets_only_low_value_covered_old_episodes():
    clock = FakeClock()
    eng = FakeEngram(clock)
    a = agent(1)
    noise = [eng.remember(a, "task:z", "episodic", f"heartbeat {i} ok", importance=0.05, confidence=0.5)
             for i in range(50)]
    keep_imp = eng.remember(a, "task:z", "episodic", "Supplier refused the e-invoice", importance=0.9)
    fact = eng.remember(a, "task:z", "semantic", {"value": "blocked"}, key="supplier/status", importance=0.1)
    trusted = eng.remember(a, "task:z", "episodic", "used the cached GSTIN list", importance=0.1, confidence=0.5)
    for _ in range(6):
        eng.record_outcome([trusted.id], True)
    con = Consolidator(eng, digest_tokens=200, clock=clock)
    d = con.consolidate("task:z", STEWARD)
    cited = set(d.content["cites"])
    clock.advance(8 * 86400)
    late = eng.remember(a, "task:z", "episodic", "heartbeat late ok", importance=0.05, confidence=0.5)

    counts = con.decay("task:z", STEWARD, DecayPolicy(older_than_s=7 * 86400, max_importance=0.3, max_trust=0.8))
    left = {r.id for r in eng.scan("task:z")}
    assert fact.id in left and keep_imp.id in left and late.id in left and trusted.id in left
    assert cited <= left
    forgotten = [r for r in noise if r.id not in left]
    assert counts["forgotten"] == len(forgotten) >= 40
    assert counts["kept_important"] >= 1 and counts["kept_trusted"] == 1 and counts["kept_young"] == 1
    assert counts["kept_cited"] >= 1
    # a second pass finds nothing more to forget
    assert con.decay("task:z", STEWARD)["forgotten"] == 0


def test_decay_needs_a_digest():
    clock = FakeClock()
    eng = FakeEngram(clock)
    eng.remember(agent(1), "task:y", "episodic", "old noise", importance=0.0)
    clock.advance(30 * 86400)
    counts = Consolidator(eng, clock=clock).decay("task:y", STEWARD)
    assert counts["forgotten"] == 0 and counts["kept_uncovered"] == 1


# -- contradictions --------------------------------------------------------------------------

def test_contradictions_surface_and_flag_once():
    eng = FakeEngram()
    r1 = eng.remember(agent(1), "task:t1", "semantic", {"value": "active"}, key="supplier/27AAB/status")
    r2 = eng.remember(agent(2), "task:t2", "semantic", {"value": "Cancelled"}, key="supplier/27AAB/status")
    eng.remember(agent(3), "task:t3", "semantic", {"value": "active"}, key="supplier/27AAB/status")
    eng.remember(agent(4), "task:t4", "semantic", {"value": "18%"}, key="gst/rate")
    e1 = eng.remember(agent(5), "task:t5", "semantic", {"attribute": "state", "value": "MH"},
                      entities=("supplier:S1",))
    e2 = eng.remember(agent(6), "task:t6", "semantic", {"attribute": "state", "value": "KA"},
                      entities=("supplier:S1",))
    con = Consolidator(eng)
    items = {c["subject"]: c for c in con.contradictions("task:")}
    assert set(items) == {"supplier/27AAB/status", "supplier:S1#state"}
    st = items["supplier/27AAB/status"]
    assert set(st["values"]) == {"active", "Cancelled"} and st["writers"] == ["a1", "a2", "a3"]
    assert r1.id in st["records"] and r2.id in st["records"]
    assert items["supplier:S1#state"]["entity"] == "supplier:S1"
    assert set(items["supplier:S1#state"]["records"]) == {e1.id, e2.id}

    flags = con.flag_contradictions("task:", STEWARD)
    assert len(flags) == 2
    f = next(x for x in flags if x.content["subject"] == "supplier/27AAB/status")
    assert f.scope == "org" and f.kind == "episodic" and CONTRADICTION in f.entities and OPEN in f.entities
    assert {l.target for l in f.links if l.rel == "contradicts"} == set(st["records"])
    assert con.flag_contradictions("task:", STEWARD) == []      # idempotent


def test_digest_keeps_disputes_visible():
    eng = FakeEngram()
    eng.remember(agent(1), "task:t1", "semantic", {"value": "active"}, key="supplier/27AAB/status", importance=0.9)
    eng.remember(agent(2), "task:t2", "semantic", {"value": "cancelled"}, key="supplier/27AAB/status",
                 importance=0.9)
    con = Consolidator(eng, parent_of={"task:t1": "run:r", "task:t2": "run:r"})
    con.consolidate_tree(["run:r"], STEWARD)
    run = con.digest("run:r")
    text = run.content["text"]
    assert "DISPUTED" in text and "active" in text and "cancelled" in text
    assert len(run.content["facts"]) == 1 and run.content["facts"][0]["disputed"]
    # an update inside the same scope is not a dispute
    eng.remember(agent(3), "task:t1", "semantic", {"value": "cancelled"}, key="supplier/27AAB/status",
                 importance=0.9)
    con.consolidate_tree(["run:r"], STEWARD)
    assert "DISPUTED" not in con.digest("run:r").content["text"]


# -- promotion ---------------------------------------------------------------------------------

def test_promote_requires_corroboration_or_trust():
    eng = FakeEngram()
    a = eng.remember(agent(1), "task:t1", "semantic", {"value": "18%"}, key="gst/rate/hsn9983")
    con = Consolidator(eng, parent_of={"task:t1": "run:r1"})
    with pytest.raises(NotCorroborated):
        con.promote(a.id, "run:r1", STEWARD, reason="test")
    eng.remember(agent(2), "task:t2", "semantic", {"value": "18 %".replace(" ", "")}, key="gst/rate/hsn9983")
    p = con.promote(a.id, "run:r1", STEWARD, reason="two agents agree")
    assert p.scope == "run:r1" and p.parents == (a.id,) and p.source["promoted_from"] == a.id
    assert p.source["writers"] == ["a1", "a2"] and p.key == "gst/rate/hsn9983"
    assert con.promote(a.id, "run:r1", STEWARD, reason="again").id == p.id    # same value: no new write
    # trust alone also suffices
    b = eng.remember(agent(3), "task:t3", "semantic", {"value": "monthly"}, key="gst/filing", confidence=0.5)
    with pytest.raises(NotCorroborated):
        con.promote(b.id, "run:r1", STEWARD, reason="unverified", min_trust=0.8)
    for _ in range(10):
        eng.record_outcome([b.id], True)
    assert con.promote(b.id, "run:r1", STEWARD, reason="verified", min_trust=0.8).source["promoted_from"] == b.id
    # an outer head with a different value is a conflict, not an overwrite
    c = eng.remember(agent(4), "task:t4", "semantic", {"value": "quarterly"}, key="gst/filing")
    with pytest.raises(PromotionConflict):
        con.promote(c.id, "run:r1", STEWARD, reason="x", force=True)
    with pytest.raises(ValueError):
        con.promote(a.id, "task:t9", STEWARD, reason="sideways")


def test_promotion_copies_do_not_corroborate_themselves():
    eng = FakeEngram()
    a = eng.remember(agent(1), "task:t1", "semantic", {"value": "x"}, key="k")
    con = Consolidator(eng)
    con.promote(a.id, "run:r1", STEWARD, reason="forced", force=True)
    assert con.corroboration(a) == {"a1"}


def test_auto_promote_and_flag_conflicts():
    eng = FakeEngram()
    for w in (1, 2, 3):
        eng.remember(agent(w), f"task:t{w}", "semantic", {"value": "late filer"}, key="supplier/S9/flag")
    eng.remember(agent(9), "task:t1", "semantic", {"value": "lonely claim"}, key="supplier/S8/flag")
    eng.remember(agent(7), "run:r1", "semantic", {"value": "Kolkata"}, key="supplier/S7/city")
    eng.remember(agent(8), "task:t1", "semantic", {"value": "Pune"}, key="supplier/S7/city")
    eng.remember(agent(6), "task:t2", "semantic", {"value": "Pune"}, key="supplier/S7/city")
    con = Consolidator(eng, parent_of={"task:t1": "run:r1"})
    out = con.auto_promote("task:t1", STEWARD)
    assert [p.key for p in out["promoted"]] == ["supplier/S9/flag"]
    assert out["skipped"] == 1 and len(out["conflicts"]) == 1
    flags = [r for r in eng.scan("run:r1", kinds=["episodic"]) if CONTRADICTION in r.entities]
    assert len(flags) == 1 and flags[0].content["subject"] == "supplier/S7/city"


def test_access_policy_is_respected():
    from polis.engram.access import AccessPolicy
    from polis.engram.model import Denied
    eng = FakeEngram(policy=AccessPolicy())
    w = Actor("a1", task="t1", caps=frozenset())
    eng.remember(w, "task:t1", "semantic", {"value": "v"}, key="k", expected=0, importance=0.9)
    with pytest.raises(ValueError):                 # blind CAS writes need mem:blind
        eng.remember(w, "task:t1", "semantic", {"value": "w"}, key="k")
    with pytest.raises(Denied):
        Consolidator(eng).consolidate("org", Actor("nobody", caps=frozenset()), force=True)
    d = Consolidator(eng).consolidate("task:t1", Actor("steward", caps=frozenset({"mem:write:task:*"})))
    assert d.scope == "task:t1"


def test_system_records_stay_out_of_digests():
    eng = FakeEngram()
    r = eng.remember(agent(1), "org", "semantic", {"value": "company PAN on file"}, key="org/pan", expected=0)
    for _ in range(3):
        eng.record_outcome([r.id], True, task_id="t1")
    assert any("engram:outcome" in x.entities for x in eng.scan("org"))
    d = Consolidator(eng).consolidate("org", STEWARD)
    assert "outcome" not in d.content["text"] and "org/pan" in d.content["text"]
    assert all(eng.get(c).entities == () for c in d.content["cites"])


def test_digest_drops_refuted_claims_and_leads_with_the_most_trusted():
    eng = FakeEngram()
    good = eng.remember(agent(1), "task:t1", "semantic", {"value": "active"}, key="supplier/27AAB/status",
                        importance=0.9, confidence=0.8)
    bad = eng.remember(agent(2), "task:t2", "semantic", {"value": "cancelled"}, key="supplier/27AAB/status",
                       importance=0.9, confidence=0.8)
    eng.record_outcome([good.id], True, "t1")
    eng.record_outcome([bad.id], False, "t2")
    refuted = {bad.id}
    con = Consolidator(eng, parent_of={"task:t1": "run:r", "task:t2": "run:r"})
    con.summarizer.refuted = refuted.__contains__
    con.consolidate_tree(["run:r"], STEWARD)
    run = con.digest("run:r")
    text = run.content["text"]
    assert "active" in text and "cancelled" not in text and "DISPUTED" not in text
    assert run.content["facts"][0]["id"] == good.id
    # a restatement of a keyed fact is covered by the fact; it is not an event of its own
    eng.remember(agent(1), "task:t1", "episodic", "finished: filed active", links=(Link("restates", good.id),))
    con.consolidate_tree(["run:r"], STEWARD, )
    assert "finished: filed" not in con.digest("run:r").content["text"]
