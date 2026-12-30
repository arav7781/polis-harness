"""Flows: CRUD, validation messages, templating, input checks, templates."""

from __future__ import annotations

import json
import os

import pytest

from polis.studio.flows import (Flows, InvalidInputs, TemplateError, check_inputs, render, template_refs,
                                validate_flow)
from polis.studio.state import DocStore
from polis.studio.templates import TEMPLATES, get_template, templates
from polis.studio.types import Flow, Validation


# -- helpers -------------------------------------------------------------------------

def node(id, type, **config):
    return {"id": id, "type": type, "label": id.replace("_", " ").title(), "config": config}


def edge(s, t, handle=None):
    return {"id": f"{s}-{t}-{handle}", "source": s, "target": t, "source_handle": handle}


def agent(id, **kw):
    cfg = {"model": "test/scripted", "instructions": "Do the job."}
    cfg.update(kw)
    return node(id, "agent", **cfg)


def simple(nodes=None, edges=None, **settings):
    nodes = nodes if nodes is not None else [
        node("start", "input", fields=[{"name": "text", "type": "text", "required": True}]),
        agent("writer"),
        node("done", "output", template="{{writer.output}}"),
    ]
    edges = edges if edges is not None else [edge("start", "writer"), edge("writer", "done")]
    return {"id": "flow_x", "name": "x", "nodes": nodes, "edges": edges, "settings": settings}


def messages(v: Validation, severity=None):
    return [i["message"] for i in v.issues if severity is None or i["severity"] == severity]


def issue_for(v: Validation, node_id, fld=None):
    return [i for i in v.issues if i["node_id"] == node_id and (fld is None or i["field"] == fld)]


# -- DocStore ------------------------------------------------------------------------

def test_docstore_roundtrip_atomic_and_logs(tmp_path):
    s = DocStore(str(tmp_path / "state"), fsync=False)
    s.put("flows", "flow_1", {"id": "flow_1", "n": 1})
    s.put("flows", "flow_1", {"id": "flow_1", "n": 2})
    assert s.get("flows", "flow_1")["n"] == 2
    assert s.ids("flows") == ["flow_1"]
    assert [f for f in os.listdir(tmp_path / "state" / "flows") if f.endswith(".tmp")] == []
    with pytest.raises(KeyError):
        s.get("flows", "nope")
    with pytest.raises(ValueError):
        s.put("flows", "../escape", {})
    s.append("ev", "r1", {"seq": 1})
    s.append("ev", "r1", {"seq": 2})
    with open(s.path("ev", "r1", ".jsonl"), "a") as f:
        f.write('{"seq": 3, "torn')  # a crash mid-write
    assert [r["seq"] for r in s.lines("ev", "r1")] == [1, 2]
    assert s.delete("flows", "flow_1") and not s.has("flows", "flow_1")


# -- CRUD ----------------------------------------------------------------------------

def test_flow_crud_versions_and_timestamps(tmp_path):
    flows = Flows(DocStore(str(tmp_path), fsync=False))
    f = flows.create({"name": "Invoices", "nodes": simple()["nodes"], "edges": simple()["edges"]})
    assert f.id.startswith("flow_") and len(f.id) == 13
    assert f.version == 1 and f.created_at == f.updated_at > 0
    g = flows.update(f.id, {"name": "Invoices v2", "version": 99, "id": "flow_hacked"})
    assert g.id == f.id and g.version == 2 and g.name == "Invoices v2" and g.updated_at >= f.updated_at
    assert flows.get(f.id).version == 2
    assert [x.id for x in flows.list()] == [f.id]
    with pytest.raises(ValueError):
        flows.create({"nodes": [{"type": "agent"}]})
    with pytest.raises(KeyError):
        flows.get("flow_missing")
    flows.delete(f.id)
    with pytest.raises(KeyError):
        flows.get(f.id)
    with pytest.raises(KeyError):
        flows.delete(f.id)


def test_edges_get_ids_and_defaults(tmp_path):
    flows = Flows(DocStore(str(tmp_path), fsync=False))
    data = simple()
    data["edges"] = [{"source": "start", "target": "writer"}, {"source": "writer", "target": "done"}]
    f = flows.create(data)
    assert all(e["id"] for e in f.edges) and f.edges[0]["source_handle"] is None


# -- validation ----------------------------------------------------------------------

def test_valid_flow_has_order():
    v = validate_flow(simple())
    assert v.ok, v.issues
    assert v.order == ["start", "writer", "done"]


def test_unknown_type_and_missing_config():
    nodes = [node("start", "input"), node("bot", "agent", instructions=""), node("weird", "teleport"),
             node("done", "output")]
    v = validate_flow(simple(nodes, [edge("start", "bot"), edge("bot", "weird"), edge("weird", "done")]))
    assert not v.ok
    assert any("unknown step type 'teleport'" in m for m in messages(v))
    model = issue_for(v, "bot", "model")
    assert model and "Choose a model for 'Bot'" in model[0]["message"]
    assert issue_for(v, "bot", "instructions")


def test_default_model_satisfies_agents():
    nodes = [node("start", "input"), node("bot", "agent", instructions="hi"), node("done", "output")]
    v = validate_flow(simple(nodes, [edge("start", "bot"), edge("bot", "done")], default_model="c/m"))
    assert v.ok, v.issues


def test_edges_to_missing_nodes():
    v = validate_flow(simple(edges=[edge("start", "writer"), edge("writer", "ghost"), edge("writer", "done")]))
    assert not v.ok
    assert any("doesn't exist ('ghost')" in m for m in messages(v))


def test_cycle_is_named():
    nodes = [node("start", "input"), agent("draft"), agent("review"), node("done", "output")]
    edges = [edge("start", "draft"), edge("draft", "review"), edge("review", "draft"), edge("review", "done")]
    v = validate_flow(simple(nodes, edges))
    assert not v.ok and v.order == []
    loop = [m for m in messages(v) if "loop" in m]
    assert loop and "Draft → Review → Draft" in loop[0]


def test_no_input_is_error_no_output_is_warning():
    v = validate_flow(simple([agent("a")], []))
    assert not v.ok
    assert any("Add an Input step" in m for m in messages(v, "error"))
    assert any("no Output step" in m for m in messages(v, "warning"))
    v2 = validate_flow(simple([node("start", "input"), agent("a")], [edge("start", "a")]))
    assert v2.ok and any("no Output step" in m for m in messages(v2, "warning"))


def test_router_handles_must_match_edges():
    nodes = [node("start", "input"), agent("classify"),
             node("route", "router", routes=[{"handle": "billing", "when": 'contains(lower(input), "bill")'},
                                             {"handle": "tech", "when": 'contains(input, "bug")'}],
                  default="else"),
             agent("b"), agent("o"), node("done", "output")]
    edges = [edge("start", "classify"), edge("classify", "route"), edge("route", "b", "billing"),
             edge("route", "o", "refunds"), edge("b", "done"), edge("o", "done")]
    v = validate_flow(simple(nodes, edges))
    assert not v.ok
    assert any("uses the branch 'refunds', which the router doesn't have" in m for m in messages(v, "error"))
    assert any("route 'tech' isn't connected" in m for m in messages(v, "warning"))


def test_router_conditions_are_checked():
    nodes = [node("start", "input"),
             node("route", "router", routes=[{"handle": "a", "when": "input +"},
                                             {"handle": "b", "when": "ticket == 'x'"},
                                             {"handle": "c", "when": ""}]),
             node("done", "output")]
    edges = [edge("start", "route"), edge("route", "done", "a"), edge("route", "done", "b"),
             edge("route", "done", "c")]
    v = validate_flow(simple(nodes, edges))
    msgs = messages(v, "error")
    assert any("route 'a' isn't a valid condition" in m for m in msgs)
    assert any("uses 'ticket'" in m for m in msgs)
    assert any("route 'c' needs a condition" in m for m in msgs)


def test_swarm_over_must_reference_upstream():
    nodes = [node("start", "input", fields=[{"name": "items", "type": "json"}]),
             node("crowd", "swarm", model="m", instructions="x", over="just text"),
             node("done", "output")]
    v = validate_flow(simple(nodes, [edge("start", "crowd"), edge("crowd", "done")]))
    assert any("'over' should point at a list" in i["message"] for i in issue_for(v, "crowd", "over"))
    nodes[1]["config"]["over"] = "{{later.output}}"
    nodes.append(agent("later"))
    v = validate_flow(simple(nodes, [edge("start", "crowd"), edge("crowd", "done"), edge("start", "later")]))
    assert any("doesn't run before it" in i["message"] for i in issue_for(v, "crowd", "over"))
    nodes[1]["config"]["over"] = "{{input.items}}"
    assert validate_flow(simple(nodes, [edge("start", "crowd"), edge("crowd", "done"),
                                        edge("start", "later")])).ok


def test_templates_must_reference_upstream_nodes():
    nodes = [node("start", "input"), agent("a"), agent("b", instructions="Use {{a.output}} and {{ghost.output}}"),
             node("done", "output", template="{{b.output}} {{item}} {{a.result}}")]
    v = validate_flow(simple(nodes, [edge("start", "a"), edge("start", "b"), edge("b", "done")]))
    msgs = messages(v, "error")
    assert any("uses {{a.output}}, but 'A' doesn't run before it" in m for m in msgs)
    assert any("no step with the id 'ghost'" in m for m in msgs)
    assert any("{{item}} only works inside a Swarm" in m for m in msgs)
    assert any("doesn't run before it" in m and "{{a.result}}" in m for m in msgs)


def test_unreachable_is_warning_and_reserved_ids():
    nodes = simple()["nodes"] + [agent("orphan")]
    v = validate_flow(simple(nodes))
    assert v.ok
    assert any("'Orphan' isn't connected to an Input step" in m for m in messages(v, "warning"))
    v = validate_flow(simple([node("input", "input"), node("done", "output")], [edge("input", "done")]))
    assert any("reserved" in m for m in messages(v, "error"))


def test_unknown_input_field_warning_and_settings():
    nodes = simple()["nodes"]
    nodes[1]["config"]["prompt"] = "{{input.nope}}"
    v = validate_flow(simple(nodes, budget_usd=-1, max_agents=0))
    assert any("no Input step has a field 'nope'" in m for m in messages(v, "warning"))
    assert {i["field"] for i in v.issues if i["severity"] == "error"} >= {"settings.budget_usd",
                                                                          "settings.max_agents"}


# -- templating -----------------------------------------------------------------------

def test_render_paths_and_passthrough():
    ctx = {"input": {"items": [1, 2, 3], "name": "Ann"}, "a": {"output": '{"x": {"y": [10, 20]}}'},
           "b": {"output": None}, "item": {"gstin": "29ABC"}}
    assert render("{{input.items}}", ctx) == [1, 2, 3]
    assert render(" {{ a.output.x.y.1 }} ", ctx) == 20
    assert render("Hi {{input.name}}: {{input.items}}", ctx) == "Hi Ann: [1, 2, 3]"
    assert render("{{item.gstin}}", ctx) == "29ABC"
    assert render("[{{b.output}}]", ctx) == "[]"
    assert render({"q": "{{input.name}}", "n": [5, "{{input.items}}"]}, ctx) == {"q": "Ann", "n": [5, [1, 2, 3]]}
    assert render("{{input.optional}}", ctx) is None
    with pytest.raises(TemplateError, match="has no 'z'"):
        render("{{a.output.x.z}}", ctx)
    with pytest.raises(TemplateError, match="no step called 'zzz'"):
        render("{{zzz.output}}", ctx)
    assert [r[0] for r in template_refs({"a": "{{x.output}} {{input.q}}", "b": ["{{item}}"]})] == ["x", "input", "item"]


def test_check_inputs_converts_and_reports():
    flow = simple([node("start", "input", fields=[
        {"name": "n", "label": "Count", "type": "number", "required": True},
        {"name": "data", "type": "json", "required": True},
        {"name": "note", "type": "text", "required": False}]), node("done", "output")],
        [edge("start", "done")])
    values, issues = check_inputs(flow, {"n": "12", "data": '[1, {"a": 2}]', "extra": 1})
    assert issues == [] and values == {"n": 12, "data": [1, {"a": 2}], "extra": 1}
    _, issues = check_inputs(flow, {"n": "twelve", "data": "[oops"})
    msgs = [i["message"] for i in issues]
    assert any("'Count' must be a number" in m for m in msgs) and any("valid JSON" in m for m in msgs)
    _, issues = check_inputs(flow, {})
    assert {i["field"] for i in issues} == {"n", "data"}
    assert "required" in str(InvalidInputs(issues))


# -- templates ------------------------------------------------------------------------------

def test_six_templates_only_miss_models(tmp_path):
    ts = templates()
    assert len(ts) == 6 and len({t.id for t in ts}) == 6
    for t in ts:
        assert t.category and t.description and t.needs, t.id
        v = validate_flow(t.flow)
        errors = [i for i in v.issues if i["severity"] == "error"]
        assert errors, t.id  # models are left for the user to choose
        assert all(i["field"] == "model" and "Choose a model" in i["message"] for i in errors), (t.id, errors)
        warnings = [i for i in v.issues if i["severity"] == "warning"]
        assert warnings == [], (t.id, warnings)
    json.dumps([t.to_dict() for t in ts])  # JSON-able for the API


def test_instantiate_template(tmp_path):
    flows = Flows(DocStore(str(tmp_path), fsync=False))
    assert [t.id for t in flows.templates()] == [t.id for t in TEMPLATES]
    f = flows.instantiate("support-triage", name="My triage")
    assert isinstance(f, Flow) and f.name == "My triage" and f.template == "support-triage"
    assert flows.get(f.id).nodes == get_template("support-triage").flow["nodes"]
    with pytest.raises(KeyError):
        flows.instantiate("nope")
