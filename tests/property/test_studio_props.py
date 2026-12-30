"""Studio flows (polis.studio.flows) and the vault (polis.studio.vault).

Flows: random DAGs of valid steps validate, and ``order`` is a topological
order of the edges (stable in node-list order); any graph with a cycle is
rejected with a loop error, however long the cycle or the path into it;
``render`` never raises anything but ``TemplateError`` on random templates
and contexts.

Vault: put/get round-trips any secrets, a wrong key never decrypts (and
never returns garbage), an entry cannot be moved to another name, and the
file on disk never contains a secret in the clear.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile

import hypothesis.strategies as st
import pytest
from hypothesis import assume, given

from polis.studio.flows import TemplateError, render, template_refs, validate_flow
from polis.studio.vault import LocalVault, VaultError, generate_key


# -- flows ---------------------------------------------------------------------------

def _node(i: int, kind: str) -> dict:
    nid = f"n{i}"
    if kind == "rule":
        return {"id": nid, "type": "rule", "config": {"definition": "gst/amount_match"}}
    if kind == "agent":
        return {"id": nid, "type": "agent", "config": {"model": "m", "instructions": "go"}}
    return {"id": nid, "type": "output", "config": {}}


@st.composite
def dags(draw, max_nodes=14):
    n = draw(st.integers(1, max_nodes))
    kinds = [draw(st.sampled_from(["rule", "agent"])) for _ in range(n)]
    nodes = [{"id": "inp", "type": "input", "config": {"fields": [{"name": "q"}]}}]
    nodes += [_node(i, k) for i, k in enumerate(kinds)]
    nodes.append({"id": "out", "type": "output", "config": {}})
    # edges only go from a lower rank to a higher one: a DAG by construction
    rank = draw(st.permutations(range(n)))
    edges = []
    for a in range(n):
        for b in range(n):
            if rank[a] < rank[b] and draw(st.integers(0, 3)) == 0:
                edges.append((f"n{a}", f"n{b}"))
    for i in range(n):
        if draw(st.booleans()) or not any(t == f"n{i}" for _, t in edges):
            edges.append(("inp", f"n{i}"))
        edges.append((f"n{i}", "out"))
    nodes_order = draw(st.permutations(nodes))
    return {"nodes": list(nodes_order),
            "edges": [{"id": f"e{k}", "source": s, "target": t} for k, (s, t) in enumerate(edges)]}


@given(flow=dags())
def test_random_dags_validate_with_a_topological_order(flow):
    v = validate_flow(flow)
    assert v.ok, v.issues
    ids = [n["id"] for n in flow["nodes"]]
    assert sorted(v.order) == sorted(ids)
    pos = {n: i for i, n in enumerate(v.order)}
    for e in flow["edges"]:
        assert pos[e["source"]] < pos[e["target"]], (e, v.order)


@given(flow=dags(), data=st.data())
def test_any_cycle_is_rejected(flow, data):
    ids = [n["id"] for n in flow["nodes"] if n["type"] not in ("input",)]
    cyc = data.draw(st.lists(st.sampled_from(ids), min_size=1, max_size=len(ids), unique=True))
    edges = list(flow["edges"])
    for k, a in enumerate(cyc):
        b = cyc[(k + 1) % len(cyc)]
        edges.append({"id": f"c{k}", "source": a, "target": b})
    v = validate_flow({**flow, "edges": edges})
    assert not v.ok
    assert any("loop" in i["message"] for i in v.issues), v.issues
    assert v.order == []


def test_long_chain_into_a_cycle_is_rejected_without_crashing():
    """Regression (found while writing test_any_cycle_is_rejected, by scaling
    its graphs up): the cycle finder was a recursive DFS, so a long path into
    a loop blew the Python stack (RecursionError) instead of reporting it."""
    n = 1500          # well past Python's default recursion limit (1000)
    nodes = [{"id": "inp", "type": "input", "config": {"fields": [{"name": "q"}]}}]
    nodes += [_node(i, "agent") for i in range(n)]
    edges = [{"id": "e0", "source": "inp", "target": "n0"}]
    edges += [{"id": f"e{i + 1}", "source": f"n{i}", "target": f"n{i + 1}"} for i in range(n - 1)]
    edges.append({"id": "back", "source": f"n{n - 1}", "target": f"n{n - 2}"})
    v = validate_flow({"nodes": nodes, "edges": edges})
    assert not v.ok
    assert any("loop" in i["message"] for i in v.issues)


json_vals = st.recursive(st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=10),
                         lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=5), c, max_size=3),
                         max_leaves=10)
root_st = st.sampled_from(["input", "item", "n1", "n2", "missing", "_x", "a-b"])
path_st = st.lists(st.sampled_from(["output", "a", "b", "0", "1", "-1", "99", "x_y", "q"]), max_size=4)
tmpl_piece = st.one_of(
    st.tuples(root_st, path_st).map(lambda t: "{{" + ".".join([t[0], *t[1]]) + "}}"),
    st.text(max_size=12), st.sampled_from(["{{", "}}", "{{ }}", "{{input.}}", "{{.x}}", "{{{{a}}}}", "{"]))
template_st = st.recursive(st.lists(tmpl_piece, max_size=5).map("".join),
                           lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=4), c, max_size=3),
                           max_leaves=8)
ctx_st = st.fixed_dictionaries({}, optional={
    "input": st.dictionaries(st.sampled_from(["q", "a", "b"]), json_vals, max_size=3),
    "item": json_vals,
    "n1": st.fixed_dictionaries({"output": json_vals | json_vals.map(json.dumps)}),
    "n2": st.just({"output": None}),
})


@given(template=template_st, ctx=ctx_st)
def test_render_never_crashes(template, ctx):
    try:
        out = render(template, ctx)
    except TemplateError:
        return
    # nothing a step did not produce comes out, and the shape is kept
    if isinstance(template, dict):
        assert isinstance(out, dict) and set(out) == set(template)
    if isinstance(template, list):
        assert isinstance(out, list) and len(out) == len(template)
    template_refs(template)


# -- vault -----------------------------------------------------------------------------

secret_st = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), min_size=8, max_size=80)
entries_st = st.dictionaries(st.sampled_from(["api_key", "secret_access_key", "token", "base_url"]), secret_st,
                             min_size=1, max_size=4)


@given(entries=entries_st, name=st.text(min_size=1, max_size=20).filter(lambda s: "\x00" not in s))
def test_vault_round_trip_wrong_key_and_no_plaintext(entries, name):
    with tempfile.TemporaryDirectory(prefix="polis-vault-prop-") as d:
        key = generate_key()
        v = LocalVault(os.path.join(d, "vault.json"), key=key)
        v.put(name, entries)
        assert dict(v.get(name)) == entries
        # reopening with the same key reads it back
        assert dict(LocalVault(os.path.join(d, "vault.json"), key=key).get(name)) == entries
        # a wrong key fails loudly, never returns data
        with pytest.raises(VaultError):
            LocalVault(os.path.join(d, "vault.json"), key=generate_key()).get(name)
        text = open(os.path.join(d, "vault.json"), "rb").read().decode("utf-8")
        blobs = list(json.loads(text)["entries"].values())
        cipher = "".join(blobs) + "".join(base64.b64decode(b).decode("latin-1") for b in blobs)
        skeleton = text
        for b in blobs:
            skeleton = skeleton.replace(b, "")
        for s in entries.values():
            for form in (s, json.dumps(s)[1:-1], base64.b64encode(s.encode()).decode()):
                assert form not in cipher, "a secret is in the ciphertext in the clear"
                # outside the ciphertext the file holds only the entry name and fixed fields
                assert form not in skeleton or form in json.dumps(name) or form in json.dumps(
                    {"cipher": "AES-256-GCM", "entries": {}, "format": "polis-vault/1"}, indent=1)
        assert key not in text
        # repr and str never show secrets
        shown = repr(v.get(name)) + str(v.get(name))
        assert not any(s in shown for s in entries.values() if len(s) >= 8)


@given(entries=entries_st)
def test_vault_entry_is_bound_to_its_name(entries):
    """An attacker who can edit the file cannot move one entry's ciphertext
    under another name (the name is the AEAD associated data)."""
    with tempfile.TemporaryDirectory(prefix="polis-vault-prop-") as d:
        path = os.path.join(d, "vault.json")
        v = LocalVault(path, key=generate_key())
        v.put("openai", entries)
        v.put("other", {"api_key": "x" * 10})
        doc = json.load(open(path))
        doc["entries"]["other"] = doc["entries"]["openai"]
        open(path, "w").write(json.dumps(doc))
        v._cached = None
        with pytest.raises(VaultError):
            v.get("other")


@given(entries=entries_st)
def test_vault_rotate_keeps_secrets_and_drops_old_key(entries):
    with tempfile.TemporaryDirectory(prefix="polis-vault-prop-") as d:
        path = os.path.join(d, "vault.json")
        old = generate_key()
        v = LocalVault(path, key=old)
        v.put("p", entries)
        new = generate_key()
        assume(new != old)
        v.rotate(new)
        assert dict(LocalVault(path, key=new).get("p")) == entries
        with pytest.raises(VaultError):
            LocalVault(path, key=old).get("p")
