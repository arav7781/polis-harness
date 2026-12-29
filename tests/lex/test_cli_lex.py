"""Tests for ``polis lex ...`` (polis.cli), on a fake ``lex`` service and,
when the Lex modules are importable, on the real plugin with a temp database."""

from __future__ import annotations

import io
import json
import types
from typing import Any

import pytest

from polis import cli
from polis.kernel import Harness
from polis.kernel import Plugin as BasePlugin
from polis.lex.model import CheckReport, Definition, Disagreement, Example, ExampleResult, ImpactReport, Source
from tests.plugins import cli_fixtures as fx

FIX = "tests.plugins.cli_fixtures"
HERE = "tests.lex.test_cli_lex"

CALLS: list[tuple] = []


# -- a fake lex service ------------------------------------------------------------------

def _defn(key: str, version: int, tier: str = "governed", status: str = "active", **kw: Any) -> Definition:
    base = dict(kind="function", title=f"title of {key}", spec={"params": ["s"], "expr": "upper(s)"},
                body="Upper-cases.", synonyms=["shout"], examples=[Example("up", {"s": "a"}, "A")],
                sources=[Source("doc", "README.md")], author="pack:test", created_at=1_700_000_000.0)
    base.update(kw)
    return Definition(key=key, version=version, tier=tier, status=status, **base)


class FakeStore:
    def __init__(self) -> None:
        self.versions = {
            "gst/norm": [_defn("gst/norm", 1, status="deprecated"), _defn("gst/norm", 2)],
            "gst/rate": [_defn("gst/rate", 1, kind="fact", tier="learned", spec={"value": 18})],
            "hr/fte": [_defn("hr/fte", 1, tier="verified", status="proposed", kind="metric")],
        }

    def get(self, key, version=None, as_of=None, status="active"):
        CALLS.append(("get", key, version, status))
        vs = self.versions.get(key, [])
        if version is not None:
            vs = [d for d in vs if d.version == version]
        if status is not None:
            vs = [d for d in vs if d.status == status]
        return vs[-1] if vs else None

    def latest(self, key):
        vs = self.versions.get(key, [])
        return vs[-1] if vs else None

    def history(self, key):
        return list(self.versions.get(key, []))

    def list(self, domain=None, kind=None, tier=None, status=None):
        CALLS.append(("list", domain, kind, tier, status))
        out = []
        for key, vs in sorted(self.versions.items()):
            vs = [d for d in vs if (status is None or d.status == status) and (tier is None or d.tier == tier)
                  and (kind is None or d.kind == kind) and (domain is None or d.domain == domain)]
            if vs:
                out.append(vs[-1])
        return out

    def search(self, query, k=10):
        CALLS.append(("search", query, k))
        return [(self.versions["gst/norm"][-1], 3.5), (self.versions["gst/rate"][-1], 1.25)][:k]

    def scores(self, key, version=None):
        return {"uses": 4, "passed": 3, "failed": 1, "score": 0.5}

    def resolver(self, pins=None):
        return "RESOLVER"

    def lineage(self, key, version=None):
        if key not in self.versions:
            return None
        return {"definition": f"{key}@2", "depends_on": [], "used_by": ["gst/match@1"], "tasks": ["t1"]}

    def export(self, domain=None):
        CALLS.append(("export", domain))
        return {"format": "polis-lex/1", "definitions": [d.to_dict() for d in self.list(domain, status="active")]}

    def import_(self, data, actor, status="active", tier=None):
        CALLS.append(("import", actor, status, tier, len(data["definitions"])))
        return len(data["definitions"])


class FakeGov:
    def __init__(self, store: FakeStore) -> None:
        self.store = store

    def propose(self, defn, author, expected_version=None, rationale=""):
        CALLS.append(("propose", defn.key, author, rationale))
        ok = defn.title != "bad"
        return CheckReport(defn.key, 3, ok, errors=[] if ok else ["example 'up' failed"],
                           warnings=["a warning"] if ok else [],
                           examples=[ExampleResult("up", ok, "A" if ok else "a", "A")],
                           conflicts=[Disagreement("gst/norm@2", 10, 2, [{"input": {"s": "x"}, "ours": "X",
                                                                          "theirs": "x"}])])

    def queue(self, domain=None):
        d = self.store.versions["hr/fte"][-1]
        return [{"definition": d, "report": CheckReport(d.key, d.version, True)}]

    def approve(self, key, version, steward, note="", force=False):
        CALLS.append(("approve", key, version, steward, note, force))
        if not steward.startswith("human:"):
            raise PermissionError("not a steward")
        return ImpactReport(key, 1, version, dependants=["gst/match@1"], tasks=["t1", "t2"],
                            changed_samples=Disagreement(f"{key}@1", 5, 1))

    def reject(self, key, version, steward, reason=""):
        CALLS.append(("reject", key, version, steward, reason))
        if key == "gst/norm":
            raise ValueError(f"{key}@{version} is active, not a proposal")
        return None

    def impact(self, key, old_version, new_version, reopen=False):
        CALLS.append(("impact", key, old_version, new_version, reopen))
        return ImpactReport(key, old_version, new_version, reopened=["t1"] if reopen else [])


class FakeLexPlugin(BasePlugin):
    name = "lex"
    provides = ("lex",)

    def setup(self) -> None:
        store = FakeStore()
        self.ctx.provide("lex", types.SimpleNamespace(store=store, gov=FakeGov(store)))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    fx.reset()
    CALLS.clear()
    monkeypatch.setattr(cli, "_who", lambda: "human:tester")
    yield


def factory(*rows: dict):
    def make(args):
        return Harness([{"id": "fakes", "use": FIX}, *rows], cli.build_settings(args), args.workspace)
    return make


FAKE = factory({"id": "lex", "use": f"{HERE}:FakeLexPlugin"})


def run_cli(argv, capsys, fac=FAKE):
    code = cli.main(argv, harness_factory=fac)
    out, err = capsys.readouterr()
    return code, out, err


# -- the fake service ----------------------------------------------------------------------

def test_list_table_and_filters(capsys):
    code, out, err = run_cli(["lex", "list"], capsys)
    assert code == 0
    lines = out.splitlines()
    assert lines[0].split() == ["KEY", "KIND", "TIER", "V", "STATUS", "TITLE"]
    assert "gst/norm" in out and "[gold]" in out and "[bronze]" in out and "hr/fte" not in out
    assert lines[1].index("function") == lines[0].index("KIND")  # aligned columns
    assert "2 definitions" in out
    assert CALLS[-1] == ("list", None, None, None, "active")
    code, out, err = run_cli(["lex", "list", "--all", "--tier", "silver", "--domain", "hr", "--kind", "metric"],
                             capsys)
    assert CALLS[-1] == ("list", "hr", "metric", "verified", None) and "[silver]" in out
    code, out, err = run_cli(["--json", "lex", "list"], capsys)
    assert [d["key"] for d in json.loads(out)] == ["gst/norm", "gst/rate"]


def test_tier_badges_coloured_on_a_tty(monkeypatch):
    view = cli.LexView(io.StringIO(), color=True)
    assert "\x1b[1;38;2;232;185;35m" in view.badge("governed") and "gold" in view.badge("governed")
    assert cli.LexView(io.StringIO(), color=False).badge("learned") == "[bronze]"
    view.table(["A", "B"], [[view.badge("verified"), "x"], ["y", "z"]])
    import re
    plain = [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in view.out.getvalue().splitlines()]
    assert plain[1].index("x") == plain[2].index("z") == plain[0].index("B")  # aligned despite colour codes


def test_search(capsys):
    code, out, err = run_cli(["lex", "search", "invoice", "number", "-k", "1"], capsys)
    assert code == 0 and CALLS[-1] == ("search", "invoice number", 1)
    assert out.splitlines()[0].startswith("SCORE") and "3.50" in out and "gst/rate" not in out
    code, out, err = run_cli(["--json", "lex", "search", "x"], capsys)
    assert json.loads(out)[1] == {"score": 1.25, "definition": json.loads(out)[1]["definition"]}


def test_show_version_history(capsys):
    code, out, err = run_cli(["lex", "show", "gst/norm"], capsys)
    assert code == 0
    assert out.startswith("gst/norm@2  title of gst/norm")
    assert "expr: upper(s)" in out and "examples (1)" in out and "doc: README.md" in out
    assert "score 0.50" in out
    code, out, err = run_cli(["lex", "show", "gst/norm", "--version", "1"], capsys)
    assert out.startswith("gst/norm@1") and "deprecated" in out
    code, out, err = run_cli(["lex", "show", "hr/fte"], capsys)  # no active version: the newest
    assert code == 0 and "hr/fte@1" in out and "proposed" in out
    code, out, err = run_cli(["lex", "show", "gst/norm", "--history"], capsys)
    assert out.splitlines()[1].split()[:2] == ["V", "STATUS"] and "deprecated" in out
    code, out, err = run_cli(["--json", "lex", "show", "gst/norm"], capsys)
    assert json.loads(out)["definition"]["version"] == 2
    code, out, err = run_cli(["lex", "show", "nope/x"], capsys)
    assert code == 1 and "no definition nope/x" in err


def test_eval(monkeypatch, capsys):
    seen = {}

    def fake_eval(defn, env, resolver=None):
        seen.update(ref=defn.ref, env=env, resolver=resolver)
        return env["s"].upper()
    monkeypatch.setattr(cli, "_lex_evaluate", fake_eval)
    code, out, err = run_cli(["lex", "eval", "gst/norm", "--input", '{"s": "inv-1"}'], capsys)
    assert code == 0 and out == '"INV-1"\n' and "(gst/norm@2)" in err
    assert seen == {"ref": "gst/norm@2", "env": {"s": "inv-1"}, "resolver": "RESOLVER"}
    code, out, err = run_cli(["--json", "lex", "eval", "gst/norm", "--version", "1", "--input", '{"s": "b"}'],
                             capsys)
    assert json.loads(out) == {"key": "gst/norm", "version": 1, "ref": "gst/norm@1", "input": {"s": "b"},
                               "result": "B"}
    code, out, err = run_cli(["lex", "eval", "gst/norm", "--input", "not json"], capsys)
    assert code == 2 and "not JSON" in err
    code, out, err = run_cli(["lex", "eval", "gst/norm", "--input", "[1]"], capsys)
    assert code == 2
    code, out, err = run_cli(["lex", "eval", "hr/fte", "--input", "{}"], capsys)
    assert code == 1 and "no active version" in err


def test_propose(tmp_path, capsys):
    f = tmp_path / "d.json"
    f.write_text(json.dumps({"key": "gst/norm", "kind": "function", "title": "better",
                             "spec": {"params": ["s"], "expr": "upper(strip(s))"}}))
    code, out, err = run_cli(["lex", "propose", str(f), "--rationale", "strip spaces"], capsys)
    assert code == 0
    assert CALLS[-1] == ("propose", "gst/norm", "human:tester", "strip spaces")
    assert "✓ checks passed  gst/norm@3" in out and "warning: a warning" in out
    assert "conflict with gst/norm@2: 2 of 10 samples differ (20%)" in out and "human:tester" in out
    f.write_text(json.dumps([{"key": "a/b", "kind": "fact", "title": "bad"}]))
    code, out, err = run_cli(["lex", "propose", str(f)], capsys)
    assert code == 1 and "✗ checks failed" in out and "error: example 'up' failed" in out
    assert "✗ up: expected \"A\", got \"a\"" in out
    code, out, err = run_cli(["--json", "lex", "propose", str(f)], capsys)
    assert json.loads(out)[0]["ok"] is False
    f.write_text('"just a string"')
    code, out, err = run_cli(["lex", "propose", str(f)], capsys)
    assert code == 2 and "definition object" in err
    code, out, err = run_cli(["lex", "propose", str(tmp_path / "missing.json")], capsys)
    assert code == 2 and "cannot read JSON" in err


def test_queue_approve_reject(capsys):
    code, out, err = run_cli(["lex", "queue"], capsys)
    assert code == 0 and "hr/fte" in out and "CHECKS" in out and "✓ ok" in out and "1 waiting" in out
    code, out, err = run_cli(["lex", "approve", "hr/fte", "1", "--note", "fine"], capsys)
    assert code == 0 and CALLS[-1] == ("approve", "hr/fte", 1, "human:tester", "fine", False)
    assert "approved hr/fte@1 as [gold] by human:tester" in out
    assert "dependants        gst/match@1" in out and "t1, t2" in out and "1 of 5 samples differ" in out
    code, out, err = run_cli(["--json", "lex", "approve", "hr/fte", "1", "--force"], capsys)
    data = json.loads(out)
    assert data["steward"] == "human:tester" and data["impact"]["tasks"] == ["t1", "t2"]
    assert CALLS[-1][-1] is True
    code, out, err = run_cli(["lex", "reject", "hr/fte", "1", "--reason", "wrong unit"], capsys)
    assert code == 0 and "rejected hr/fte@1 by human:tester: wrong unit" in out
    code, out, err = run_cli(["lex", "reject", "gst/norm", "2", "--reason", "x"], capsys)
    assert code == 1 and "not a proposal" in err
    code, out, err = run_cli(["lex", "reject", "gst/norm", "2"], capsys)
    assert code == 2  # --reason is required


def test_impact_and_lineage(capsys):
    code, out, err = run_cli(["lex", "impact", "gst/norm", "1", "2", "--reopen"], capsys)
    assert code == 0 and CALLS[-1] == ("impact", "gst/norm", 1, 2, True)
    assert "impact of gst/norm v1 -> v2" in out and "reopened          t1" in out
    code, out, err = run_cli(["lex", "lineage", "gst/norm"], capsys)
    assert code == 0 and "used_by" in out and "gst/match@1" in out
    code, out, err = run_cli(["--json", "lex", "lineage", "gst/norm"], capsys)
    assert json.loads(out)["tasks"] == ["t1"]
    code, out, err = run_cli(["lex", "lineage", "no/such"], capsys)
    assert code == 1


def test_export_import(tmp_path, capsys):
    code, out, err = run_cli(["lex", "export", "--domain", "gst"], capsys)
    assert code == 0 and ("export", "gst") in CALLS
    assert len(json.loads(out)["definitions"]) == 2
    f = tmp_path / "out.json"
    code, out, err = run_cli(["lex", "export", "-o", str(f)], capsys)
    assert code == 0 and "wrote 2 definitions" in out
    code, out, err = run_cli(["lex", "import", str(f), "--tier", "bronze"], capsys)
    assert code == 0 and "imported 2 definitions" in out
    assert CALLS[-1] == ("import", "human:tester", "active", "learned", 2)
    code, out, err = run_cli(["--json", "lex", "import", str(f), "--status", "proposed"], capsys)
    assert json.loads(out)["imported"] == 2 and CALLS[-1][2] == "proposed"


def test_seed(monkeypatch, capsys):
    got = {}

    def seed(lex_store, actor="pack:x"):
        got.update(store=lex_store, actor=actor)
        return 7
    monkeypatch.setattr(cli, "_load_pack", lambda name: types.SimpleNamespace(seed=seed))
    code, out, err = run_cli(["lex", "seed", "demo"], capsys)
    assert code == 0 and "seeded pack demo: 7 definitions" in out
    assert isinstance(got["store"], FakeStore) and got["actor"] == "pack:demo"
    monkeypatch.undo()
    code, out, err = run_cli(["lex", "seed", "no_such_pack"], capsys)
    assert code == 2 and "no lex pack" in err
    code, out, err = run_cli(["lex", "seed", "../x"], capsys)
    assert code == 2


def test_seed_call_variants():
    svc = types.SimpleNamespace(store="S", gov="G")
    assert cli._seed_call(lambda lex: lex, svc, "a") is svc
    assert cli._seed_call(lambda store, gov, actor: (store, gov, actor), svc, "a") == ("S", "G", "a")
    assert cli._seed_call(lambda x: x, svc, "a") is svc


def test_lex_needs_an_action(capsys):
    code, out, err = run_cli(["lex"], capsys)
    assert code == 2


# -- the real Lex store and governance ---------------------------------------------------

def test_real_lex_plugin_round_trip(tmp_path, capsys):
    pytest.importorskip("polis.lex.store")
    pytest.importorskip("polis.lex.governance")
    pytest.importorskip("polis.lex.runtime")
    pytest.importorskip("polis.plugins.lex")
    fac = factory({"id": "lex", "use": "polis.plugins.lex", "config": {"db": str(tmp_path / "lex.db")}})

    def run(*argv):
        return run_cli(list(argv), capsys, fac)

    code, out, err = run("lex", "list")
    assert code == 0 and "no definitions" in out
    d = {"key": "demo/shout", "kind": "function", "title": "Shout a string",
         "spec": {"params": ["s"], "expr": "upper(strip(s))"},
         "examples": [{"name": "padded", "input": {"s": " hi "}, "expect": "HI"}]}
    f = tmp_path / "d.json"
    f.write_text(json.dumps(d))
    code, out, err = run("lex", "propose", str(f), "--rationale", "a test")
    assert code == 0, out + err
    assert "✓ checks passed  demo/shout@1" in out
    code, out, err = run("--json", "lex", "queue")
    assert [q["definition"]["key"] for q in json.loads(out)] == ["demo/shout"]
    code, out, err = run("lex", "approve", "demo/shout", "1", "--note", "ok")
    assert code == 0, err
    assert "approved demo/shout@1" in out and "impact of demo/shout" in out
    code, out, err = run("lex", "eval", "demo/shout", "--input", '{"s": " yo "}')
    assert code == 0 and out == '"YO"\n'
    code, out, err = run("lex", "list")
    assert "demo/shout" in out and "[gold]" in out and "active" in out
    code, out, err = run("lex", "search", "shout")
    assert "demo/shout" in out
    code, out, err = run("lex", "show", "demo/shout", "--history")
    assert "human:tester" in out
    exp = tmp_path / "exp.json"
    code, out, err = run("lex", "export", "-o", str(exp))
    assert code == 0 and "wrote 1 definition " in out + " "
    code, out, err = run("lex", "lineage", "demo/shout")
    assert code == 0 and "demo/shout@1" in out
    # a second database, filled by import
    fac2 = factory({"id": "lex", "use": "polis.plugins.lex", "config": {"db": str(tmp_path / "other.db")}})
    code, out, err = run_cli(["lex", "import", str(exp)], capsys, fac2)
    assert code == 0 and "imported 1 definition" in out
    code, out, err = run_cli(["--json", "lex", "list"], capsys, fac2)
    assert [x["key"] for x in json.loads(out)] == ["demo/shout"]


def test_real_gst_pack_seed(tmp_path, capsys):
    pytest.importorskip("polis.plugins.lex")
    pytest.importorskip("polis.lex.packs.gst")
    fac = factory({"id": "lex", "use": "polis.plugins.lex", "config": {"db": str(tmp_path / "lex.db")}})
    code, out, err = run_cli(["lex", "seed", "gst"], capsys, fac)
    assert code == 0 and "seeded pack gst:" in out
    code, out, err = run_cli(["--json", "lex", "list", "--domain", "gst"], capsys, fac)
    keys = [x["key"] for x in json.loads(out)]
    assert "gst/normalise_invoice" in keys
    code, out, err = run_cli(["lex", "eval", "gst/normalise_invoice", "--input", '{"s": "inv-0042"}'], capsys, fac)
    assert code == 0 and out == '"INV42"\n'
