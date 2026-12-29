"""Tests for polis.lex.governance.

Part 1 uses small in-test fakes for the store and the expression runtime, so
the governance logic is tested on its own. Part 2 runs the same flows on the
real LexStore, runtime, Board, Registry and CV (skipped if those modules are
not importable yet).
"""

from __future__ import annotations

import ast
import copy
import time

import pytest

from polis import Board, Registry, Store
from polis.cv import CV
from polis.lex import governance as gov_mod
from polis.lex.governance import Governance, GovernanceError, GovernancePolicy
from polis.lex.model import Definition, Disagreement, Example, ExampleResult

# =============================================================================
# Fakes
# =============================================================================


class FakeConflict(Exception):
    pass


class FakeLex:
    """In-memory stand-in for LexStore with the contract's semantics."""

    def __init__(self):
        self.versions: dict[str, list[Definition]] = {}
        self.log: list[dict] = []
        self._uses: list[dict] = []
        self.outcomes: list[tuple] = []

    def put(self, defn, expected_version, actor):
        hist = self.versions.setdefault(defn.key, [])
        cur = hist[-1].version if hist else 0
        if cur != expected_version:
            raise FakeConflict(defn.key)
        d = copy.deepcopy(defn)
        d.version = cur + 1
        d.created_at = time.time()
        hist.append(d)
        return copy.deepcopy(d)

    def history(self, key):
        return [copy.deepcopy(d) for d in self.versions.get(key, [])]

    def latest(self, key):
        h = self.versions.get(key)
        return copy.deepcopy(h[-1]) if h else None

    def get(self, key, version=None, as_of=None, status="active"):
        for d in reversed(self.versions.get(key, [])):
            if (version is None or d.version == version) and (status is None or d.status == status):
                return copy.deepcopy(d)
        return None

    def set_state(self, key, version, status=None, tier=None, actor="", note=""):
        target = next(d for d in self.versions[key] if d.version == version)
        if status == "active":
            for d in self.versions[key]:
                if d.status == "active" and d.version != version:
                    d.status = "deprecated"
        if status:
            target.status = status
        if tier:
            target.tier = tier
        self.log.append(dict(key=key, version=version, status=target.status, tier=target.tier,
                             actor=actor, note=note))
        return copy.deepcopy(target)

    def reviews(self, key):
        return [r for r in self.log if r["key"] == key]

    def list(self, domain=None, kind=None, tier=None, status=None):
        out = []
        for key, hist in self.versions.items():
            cands = [d for d in hist if status is None or d.status == status]
            if not cands:
                continue
            d = cands[-1]
            if domain and d.domain != domain or kind and d.kind != kind or tier and d.tier != tier:
                continue
            out.append(copy.deepcopy(d))
        return out

    def record_use(self, task_id, agent_id, key, version, purpose=""):
        self._uses.append(dict(task_id=task_id, agent_id=agent_id, key=key, version=version))

    def uses(self, key=None, version=None, task_id=None):
        return [u for u in self._uses if (key is None or u["key"] == key)
                and (version is None or u["version"] == version)
                and (task_id is None or u["task_id"] == task_id)]

    def record_outcome(self, task_id, passed):
        self.outcomes.append((task_id, passed))
        return len(self.uses(task_id=task_id))

    def resolver(self, pins=None):
        def use(key, *args):
            d = self.get(key)
            if d is None:
                raise KeyError(key)
            return _fake_eval(d, dict(zip(d.spec.get("params", []), args)), use)
        return use


SAFE = {"sum": sum, "len": len, "min": min, "max": max, "abs": abs, "round": round,
        "lower": str.lower, "upper": str.upper, "strip": str.strip, "str": str, "int": int,
        "float": float}


class FakeExpr:
    def __init__(self, src):
        self.src = src
        tree = ast.parse(src, mode="eval")
        self.uses = sorted({n.args[0].value for n in ast.walk(tree)
                            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "use"
                            and n.args and isinstance(n.args[0], ast.Constant)})


def _fake_parse(src):
    try:
        return FakeExpr(src)
    except SyntaxError as e:
        raise ValueError(f"syntax: {e}") from None


def _fake_eval(d, env, resolver=None):
    if d.kind == "fact":
        return d.spec["value"]
    g = {"__builtins__": {}, **SAFE, "use": resolver or (lambda *a: None)}
    return eval(d.spec["expr"], g, dict(env))  # test-only toy evaluator


def _close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-6
        except (TypeError, ValueError):
            return False
    return a == b


def _fake_run_examples(defn, resolver=None):
    out = []
    for ex in defn.examples:
        try:
            got = _fake_eval(defn, ex.input, resolver)
            out.append(ExampleResult(ex.name, _close(got, ex.expect), got, ex.expect))
        except Exception as e:
            out.append(ExampleResult(ex.name, False, None, ex.expect, f"{type(e).__name__}: {e}"))
    return out


def _fake_compare(a, b, samples, resolver=None):
    total = differ = 0
    exs = []
    for s in samples:
        try:
            x, y = _fake_eval(a, s, resolver), _fake_eval(b, s, resolver)
        except Exception:
            continue
        total += 1
        if not _close(x, y):
            differ += 1
            if len(exs) < 5:
                exs.append({"input": s, "ours": x, "theirs": y})
    return Disagreement(other=b.ref, total=total, differ=differ, examples=exs)


def _fake_derive(defn):
    e = defn.spec.get("expr") if isinstance(defn.spec, dict) else None
    return _fake_parse(e).uses if isinstance(e, str) else []


@pytest.fixture
def fake_runtime(monkeypatch):
    monkeypatch.setattr(gov_mod, "_parse", _fake_parse)
    monkeypatch.setattr(gov_mod, "_run_examples", _fake_run_examples)
    monkeypatch.setattr(gov_mod, "_compare", _fake_compare)
    monkeypatch.setattr(gov_mod, "_derive_depends_on", _fake_derive)


# -- definitions used by both parts ---------------------------------------------

def norm_inv(expr="upper(strip(s))", examples=None, title="Normalise invoice number", key="gst/norm_inv",
             synonyms=None):
    return Definition(
        key=key, kind="function", title=title, synonyms=list(synonyms or ["invoice number normalisation"]),
        spec={"params": ["s"], "expr": expr},
        examples=examples if examples is not None else [
            Example("trims", {"s": " inv-01 "}, "INV-01"),
            Example("upper", {"s": "abc"}, "ABC"),
        ])


def itc_total(expr="sum(r['itc'] for r in rows)", examples=None):
    return Definition(
        key="gst/itc_total", kind="metric", title="ITC total",
        spec={"over": "gst/invoice", "expr": expr, "unit": "INR"},
        examples=examples if examples is not None else [
            Example("two", {"rows": [{"itc": 10.0}, {"itc": 5.0}]}, 15.0)])


def fact(value, key="gst/acme_late_rate"):
    return Definition(key=key, kind="fact", title="Acme late filing rate",
                      spec={"value": value, "subject": "supplier:acme"})


ROW_SAMPLES = [{"s": x} for x in (" a ", "b-1", "C 2", "  d", "e.e")]


@pytest.fixture
def lex():
    return FakeLex()


@pytest.fixture
def g(lex, fake_runtime):
    return Governance(lex, samples=lambda d: ROW_SAMPLES if d.kind == "function" else [])


def activate(g, defn, steward="human:asha"):
    rep = g.propose(defn, "agent-a")
    assert rep.ok, rep.errors
    g.approve(defn.key, rep.version, steward)
    return rep.version


# =============================================================================
# Part 1: governance logic on fakes
# =============================================================================


def test_good_proposal_is_verified_and_queued(g, lex):
    rep = g.propose(norm_inv(), "agent-a", rationale="needed for matching")
    assert rep.ok and rep.errors == []
    assert [r.ok for r in rep.examples] == [True, True]
    d = lex.latest("gst/norm_inv")
    assert (d.status, d.tier, d.author) == ("proposed", "verified", "agent-a")
    assert d.meta["rationale"] == "needed for matching"
    q = g.queue()
    assert [x["definition"].key for x in q] == ["gst/norm_inv"]
    assert q[0]["report"].ok
    assert g.queue(domain="other") == []
    assert any("check" in r["note"] for r in lex.reviews("gst/norm_inv"))


def test_failing_example_is_an_error(g, lex):
    bad = norm_inv(examples=[Example("wrong", {"s": "x"}, "y")])
    rep = g.propose(bad, "agent-a")
    assert not rep.ok
    assert any("example 'wrong' failed" in e for e in rep.errors)
    assert lex.latest("gst/norm_inv").tier == "learned"


def test_zero_examples_is_an_error(g):
    rep = g.propose(norm_inv(examples=[]), "agent-a")
    assert not rep.ok
    assert any("add at least one example" in e for e in rep.errors)


def test_missing_spec_field_and_bad_kind(g, lex):
    d = itc_total()
    del d.spec["unit"]
    rep = g.propose(d, "agent-a")
    assert not rep.ok and any("'unit'" in e for e in rep.errors)
    odd = Definition(key="x/odd", kind="widget", title="Odd")
    rep = g.propose(odd, "agent-a")
    assert not rep.ok and any("unknown kind" in e for e in rep.errors)
    assert lex.latest("x/odd") is None
    rule = Definition(key="x/r", kind="rule", title="R",
                      spec={"applies_to": "x/c", "expr": "row['a'] > 0", "severity": "fatal", "message": "m"},
                      examples=[Example("e", {"row": {"a": 1}}, True)])
    rep = g.propose(rule, "agent-a")
    assert any("severity" in e for e in rep.errors)


def test_expression_must_parse(g):
    rep = g.propose(norm_inv(expr="upper(s"), "agent-a")
    assert not rep.ok and any("does not parse" in e for e in rep.errors)


def test_unknown_dependency(g, lex):
    d = norm_inv(expr="use('gst/strip_prefix', s)", key="gst/norm2")
    rep = g.propose(d, "agent-a")
    assert not rep.ok
    assert lex.latest("gst/norm2").depends_on == ["gst/strip_prefix"]
    assert any("gst/strip_prefix" in e and "no active version" in e for e in rep.errors)


def test_dependency_on_active_definition_passes(g, lex):
    activate(g, norm_inv())
    d = Definition(key="gst/inv_eq", kind="function", title="Invoice numbers equal",
                   spec={"params": ["a", "b"], "expr": "use('gst/norm_inv', a) == use('gst/norm_inv', b)"},
                   examples=[Example("eq", {"a": " x1", "b": "X1 "}, True)])
    rep = g.propose(d, "agent-a")
    assert rep.ok, rep.errors
    assert lex.latest("gst/inv_eq").depends_on == ["gst/norm_inv"]


def test_dependency_cycle(g, lex):
    # a uses b (active), b is re-proposed to use a: cycle through active defs
    b = Definition(key="x/b", kind="function", title="B", spec={"params": ["s"], "expr": "s"},
                   examples=[Example("e", {"s": 1}, 1)])
    activate(g, b)
    a = Definition(key="x/a", kind="function", title="A", spec={"params": ["s"], "expr": "use('x/b', s)"},
                   examples=[Example("e", {"s": 1}, 1)])
    activate(g, a)
    b2 = Definition(key="x/b", kind="function", title="B", spec={"params": ["s"], "expr": "use('x/a', s)"},
                    examples=[Example("e", {"s": 1}, 1)])
    rep = g.propose(b2, "agent-a")
    assert not rep.ok and any("cycle" in e for e in rep.errors)


def test_conflict_with_active_version_has_evidence(g, lex):
    activate(g, norm_inv())
    changed = norm_inv(expr="upper(s)", examples=[Example("upper", {"s": "abc"}, "ABC")])
    rep = g.propose(changed, "agent-b")
    assert rep.ok  # checks pass; the conflict needs a steward decision
    assert len(rep.conflicts) == 1
    c = rep.conflicts[0]
    assert c.other == "gst/norm_inv@1"
    # samples " a ", "C 2"(no), "  d" differ; plus example inputs " inv-01 " differs, "abc" same
    assert c.total == 7 and c.differ == 3
    assert c.examples and {"input", "ours", "theirs"} <= set(c.examples[0])
    assert any("needs a steward decision" in w for w in rep.warnings)
    assert g.conflicts(lex.latest("gst/norm_inv"))[0].differ == 3


def test_equivalent_rewrite_reported_as_agreement(g, lex):
    activate(g, norm_inv())
    same = norm_inv(expr="strip(upper(s))")
    rep = g.propose(same, "agent-b")
    assert rep.ok and rep.conflicts == []
    assert any(w.startswith("equivalent to gst/norm_inv@1 on") for w in rep.warnings)


def test_conflict_with_synonym_overlap(g, lex):
    activate(g, norm_inv())
    other = norm_inv(key="gst/clean_inv", title="Clean invoice", expr="lower(s)",
                     synonyms=["Invoice Number Normalisation"],
                     examples=[Example("lower", {"s": "ABC"}, "abc")])
    rep = g.propose(other, "agent-b")
    assert [c.other for c in rep.conflicts] == ["gst/norm_inv@1"]


def test_auto_activation_of_learned_facts(g, lex):
    rep = g.propose(fact(0.25), "discovery")
    assert rep.ok
    d = lex.get("gst/acme_late_rate")
    assert d is not None and d.status == "active" and d.tier == "verified"
    # a different value conflicts with the active fact: not auto-activated
    rep2 = g.propose(fact(0.5), "discovery")
    assert rep2.conflicts and lex.get("gst/acme_late_rate").version == 1
    assert lex.latest("gst/acme_late_rate").status == "proposed"
    # metrics are not auto-activated
    g.propose(itc_total(), "agent-a")
    assert lex.get("gst/itc_total") is None


def test_policy_can_disable_auto_activation(lex, fake_runtime):
    g = Governance(lex, policy=GovernancePolicy(auto_activate=()))
    g.propose(fact(1), "discovery")
    assert lex.get("gst/acme_late_rate") is None


def test_approve_requires_steward(g, lex, store, reg):
    rep = g.propose(norm_inv(), "agent-a")
    for bad in ("agent-a", "human:", "asha"):
        with pytest.raises(PermissionError):
            g.approve("gst/norm_inv", rep.version, bad)
    aid = reg.create_root("worker", ["task:*", "spawn"], 10.0, agent_id="w1")
    with pytest.raises(PermissionError):
        g.approve("gst/norm_inv", rep.version, reg.wake(aid))
    assert lex.latest("gst/norm_inv").status == "proposed"
    sid = reg.create_root("steward", ["lex:steward"], 1.0, agent_id="stew")
    g.approve("gst/norm_inv", rep.version, reg.wake(sid), note="looks right")
    d = lex.get("gst/norm_inv")
    assert (d.status, d.tier) == ("active", "governed")
    assert g.reviewed_by("gst/norm_inv", rep.version) == ["stew"]


def test_human_steward_and_deprecation(g, lex):
    v1 = activate(g, norm_inv())
    rep = g.propose(norm_inv(expr="strip(upper(s))"), "agent-b")
    imp = g.approve("gst/norm_inv", rep.version, "human:asha")
    assert (imp.old_version, imp.new_version) == (v1, rep.version)
    assert imp.changed_samples is not None and imp.changed_samples.differ == 0
    hist = {d.version: d.status for d in lex.history("gst/norm_inv")}
    assert hist == {1: "deprecated", 2: "active"}
    assert g.reviewed_by("gst/norm_inv", rep.version) == ["human:asha"]


def test_approve_requires_ok_unless_forced(g, lex):
    rep = g.propose(norm_inv(examples=[Example("w", {"s": "a"}, "b")]), "agent-a")
    with pytest.raises(GovernanceError):
        g.approve("gst/norm_inv", rep.version, "human:asha")
    g.approve("gst/norm_inv", rep.version, "human:asha", force=True)
    assert lex.get("gst/norm_inv").tier == "governed"
    with pytest.raises(GovernanceError):  # not a proposal any more
        g.approve("gst/norm_inv", rep.version, "human:asha")


def test_reject(g, lex):
    rep = g.propose(norm_inv(), "agent-a")
    with pytest.raises(PermissionError):
        g.reject("gst/norm_inv", rep.version, "agent-a", "no")
    d = g.reject("gst/norm_inv", rep.version, "human:asha", "duplicate of gst/x")
    assert d.status == "rejected" and g.queue() == []


def test_impact_dependants_tasks_and_compare(g, lex):
    activate(g, norm_inv())
    dep = Definition(key="gst/inv_eq", kind="function", title="Equal",
                     spec={"params": ["a", "b"], "expr": "use('gst/norm_inv', a) == use('gst/norm_inv', b)"},
                     examples=[Example("eq", {"a": "x", "b": "X"}, True)])
    activate(g, dep)
    lex.record_use("t1", "w", "gst/norm_inv", 1)
    lex.record_use("t1", "w", "gst/norm_inv", 1)
    lex.record_use("t2", "w", "gst/norm_inv", 1)
    lex.record_use("t3", "w", "gst/norm_inv", 2)
    rep = g.propose(norm_inv(expr="upper(s)", examples=[Example("u", {"s": "a"}, "A")]), "agent-b")
    imp = g.impact("gst/norm_inv", 1, rep.version)
    assert imp.dependants == ["gst/inv_eq@1"]
    assert imp.tasks == ["t1", "t2"]
    assert imp.changed_samples.differ > 0
    assert imp.reopened == []


def test_on_verdict_feeds_outcomes(g, lex):
    lex.record_use("t9", "w", "gst/norm_inv", 1)
    assert g.on_verdict("t9", True) == 1
    assert lex.outcomes == [("t9", True)]


def test_auto_check_unknown_version(g):
    with pytest.raises(KeyError):
        g.auto_check("nope/x", 1)


def test_cas_conflict_propagates(g, lex):
    g.propose(norm_inv(), "agent-a")
    with pytest.raises(FakeConflict):
        g.propose(norm_inv(), "agent-b", expected_version=0)


# -- real Board / CV with the fake lex -----------------------------------------

def _done_task(board, reg, task_id):
    from polis.cv import CV  # noqa: F401
    board.post("gst.reconcile", {"x": 1}, task_id=task_id)
    w = reg.wake(reg.create_root("worker", ["task:*"], 10.0, agent_id=f"w-{task_id}"))
    lease = board.claim(w)
    assert lease.task_id == task_id
    board.submit(w, lease, {"ok": True})
    with board.store.tx() as c:
        board.settle(c, task_id, lease.fence, True)
    assert board.task(task_id)["state"] == "done"


def test_impact_reopens_done_tasks_on_real_board(lex, fake_runtime, store, reg, board):
    g = Governance(lex, board=board)
    activate(g, norm_inv())
    _done_task(board, reg, "t-done")
    board.post("gst.reconcile", {"x": 2}, task_id="t-open")
    lex.record_use("t-done", "w", "gst/norm_inv", 1)
    lex.record_use("t-open", "w", "gst/norm_inv", 1)
    rep = g.propose(norm_inv(expr="upper(s)", examples=[Example("u", {"s": "a"}, "A")]), "agent-b")
    g.approve("gst/norm_inv", rep.version, "human:asha")
    imp = g.impact("gst/norm_inv", 1, rep.version, reopen=True)
    assert imp.tasks == ["t-done", "t-open"]
    assert imp.reopened == ["t-done"]
    assert board.task("t-done")["state"] == "open"
    ev = store.events("lex_reopened")
    assert [e["task_id"] for e in ev] == ["t-done"]


def test_cv_entries_for_proposal_outcomes(lex, fake_runtime, store, reg):
    cv = CV(store, reg)
    vid = reg.create_root("verifier", ["verify"], 1.0, agent_id="verifier")
    g = Governance(lex, cv=cv, verifier_session=reg.wake(vid))
    reg.create_root("worker", ["task:*"], 10.0, agent_id="agent-a")
    r1 = g.propose(norm_inv(), "agent-a")
    g.approve("gst/norm_inv", r1.version, "human:asha")
    r2 = g.propose(itc_total(), "agent-a")
    g.reject("gst/itc_total", r2.version, "human:asha", "unit is wrong")
    r3 = g.propose(fact(1, key="gst/f"), "human:ravi")  # a person: no CV
    assert r3.ok
    entries = cv.entries("agent-a")
    assert [(e["task_type"], e["outcome"]) for e in entries] == [("lex.proposal", "pass"), ("lex.proposal", "fail")]
    assert cv.verify_entries()
    # without a verifier session, nothing is written
    g2 = Governance(lex, cv=cv)
    r4 = g2.propose(itc_total(expr="sum(r['itc'] for r in rows) + 0"), "agent-a")
    g2.approve("gst/itc_total", r4.version, "human:asha")
    assert len(cv.entries("agent-a")) == 2


def test_stale_steward_session_refused(lex, fake_runtime, store, reg):
    cv = CV(store, reg)
    g = Governance(lex, cv=cv)
    sid = reg.create_root("steward", ["lex:steward"], 1.0, agent_id="stew")
    old = reg.wake(sid)
    reg.wake(sid)  # a newer copy woke: the old one is dead
    rep = g.propose(norm_inv(), "agent-a")
    with pytest.raises(PermissionError):
        g.approve("gst/norm_inv", rep.version, old)


# =============================================================================
# Part 2: the real LexStore and runtime
# =============================================================================


@pytest.fixture
def real(store):
    st = pytest.importorskip("polis.lex.store")
    pytest.importorskip("polis.lex.runtime")
    pytest.importorskip("polis.lex.expr")
    return st.LexStore(store)


def _real_gov(real, **kw):
    return Governance(real, samples=lambda d: ROW_SAMPLES if d.kind == "function" else [], **kw)


def test_real_propose_check_and_queue(real):
    g = _real_gov(real)
    rep = g.propose(norm_inv(), "agent-a", rationale="r")
    assert rep.ok, rep.errors
    d = real.latest("gst/norm_inv")
    assert (d.status, d.tier) == ("proposed", "verified")
    assert [x["definition"].key for x in g.queue()] == ["gst/norm_inv"]
    bad = g.propose(itc_total(examples=[Example("w", {"rows": [{"itc": 1}]}, 2)]), "agent-a")
    assert not bad.ok and any("failed" in e for e in bad.errors)
    missing = g.propose(norm_inv(key="gst/n2", expr="use('gst/nothing', s)"), "agent-a")
    assert any("gst/nothing" in e for e in missing.errors)


def test_real_conflict_agreement_and_deprecation(real):
    g = _real_gov(real)
    r1 = g.propose(norm_inv(), "agent-a")
    g.approve("gst/norm_inv", r1.version, "human:asha")
    same = g.propose(norm_inv(expr="strip(upper(s))"), "agent-b")
    assert same.ok and same.conflicts == []
    assert any(w.startswith("equivalent to") for w in same.warnings)
    g.reject("gst/norm_inv", same.version, "human:asha", "no change needed")
    diff = g.propose(norm_inv(expr="upper(s)", examples=[Example("u", {"s": "a"}, "A")]), "agent-b")
    assert diff.ok and diff.conflicts and diff.conflicts[0].differ > 0
    imp = g.approve("gst/norm_inv", diff.version, "human:asha")
    assert imp.old_version == r1.version
    assert real.get("gst/norm_inv").version == diff.version
    statuses = {d.version: d.status for d in real.history("gst/norm_inv")}
    assert statuses[r1.version] == "deprecated" and statuses[same.version] == "rejected"
    assert g.reviewed_by("gst/norm_inv", diff.version) == ["human:asha"]
    assert real.get("gst/norm_inv").tier == "governed"
    odd = g.propose(Definition(key="x/odd", kind="widget", title="Odd"), "agent-a")
    assert not odd.ok and real.latest("x/odd") is None


def test_real_auto_activates_fact(real):
    g = _real_gov(real)
    assert g.propose(fact(0.1), "discovery").ok
    d = real.get("gst/acme_late_rate")
    assert d is not None and d.status == "active"


def test_real_impact_reopens_and_cv(real, store, reg, board):
    cv = CV(store, reg)
    vid = reg.create_root("verifier", ["verify"], 1.0, agent_id="verifier")
    reg.create_root("worker", ["task:*"], 10.0, agent_id="agent-a")
    g = _real_gov(real, board=board, cv=cv, verifier_session=reg.wake(vid))
    r1 = g.propose(norm_inv(), "agent-a")
    g.approve("gst/norm_inv", r1.version, "human:asha")
    _done_task(board, reg, "t-done")
    real.record_use("t-done", "w", "gst/norm_inv", r1.version)
    sid = reg.create_root("steward", ["lex:steward"], 1.0, agent_id="stew")
    r2 = g.propose(norm_inv(expr="upper(s)", examples=[Example("u", {"s": "a"}, "A")]), "agent-a")
    g.approve("gst/norm_inv", r2.version, reg.wake(sid))
    imp = g.impact("gst/norm_inv", r1.version, r2.version, reopen=True)
    assert imp.tasks == ["t-done"] and imp.reopened == ["t-done"]
    assert board.task("t-done")["state"] == "open"
    assert [e["outcome"] for e in cv.entries("agent-a")] == ["pass", "pass"]


def test_real_dependency_and_dependants(real):
    g = _real_gov(real)
    r1 = g.propose(norm_inv(), "agent-a")
    g.approve("gst/norm_inv", r1.version, "human:asha")
    dep = Definition(key="gst/inv_eq", kind="function", title="Equal",
                     spec={"params": ["a", "b"], "expr": "use('gst/norm_inv', a) == use('gst/norm_inv', b)"},
                     examples=[Example("eq", {"a": " x", "b": "X"}, True)])
    rd = g.propose(dep, "agent-a")
    assert rd.ok, rd.errors
    assert real.latest("gst/inv_eq").depends_on == ["gst/norm_inv"]
    g.approve("gst/inv_eq", rd.version, "human:asha")
    r2 = g.propose(norm_inv(expr="strip(upper(s))"), "agent-a")
    imp = g.approve("gst/norm_inv", r2.version, "human:asha")
    assert imp.dependants == [f"gst/inv_eq@{rd.version}"]
    assert imp.changed_samples is not None and imp.changed_samples.differ == 0
