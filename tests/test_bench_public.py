"""The public benchmarks' runners: official scoring ported right, the same request for every harness."""

import json

import pytest

from bench.memory import longmemeval as lme
from bench.official.bfcl_checker import ast_checker
from bench.slm import run_bfcl, run_mab
from bench.slm.gateway import request_key


# -- LongMemEval ---------------------------------------------------------------------------

def test_longmemeval_metrics_match_hand_worked_values():
    ids = ["s1_1", "answer_a_1", "s2_1", "answer_b_3", "noans_a_2"]
    correct = {"answer_a_1", "answer_b_3"}
    assert lme.evaluate([1, 0, 2, 3, 4], correct, ids, 1) == (1.0, 0.0, 1.0)
    any_, all_, ndcg = lme.evaluate([0, 1, 2, 3, 4], correct, ids, 5)
    assert (any_, all_) == (1.0, 1.0)
    # upstream's gains: positions 1 and 2 weigh 1, position i weighs 1 / log2(i); the ideal is 1 + 1
    assert ndcg == pytest.approx((1 + 0.5) / 2)
    assert lme.evaluate([0, 2, 4, 1, 3], correct, ids, 3) == (0.0, 0.0, 0.0)


def test_longmemeval_session_level_looks_deeper_until_k_sessions():
    ids = ["s1_1", "s1_3", "answer_a_1"]
    assert lme.evaluate([0, 1, 2], {"answer_a_1"}, ids, 2)[0] == 0.0
    assert lme.evaluate_turn2session([0, 1, 2], {"answer_a_1"}, ids, 2)[0] == 1.0


def test_longmemeval_corpus_is_user_turns_and_marks_evidence():
    item = {"haystack_session_ids": ["answer_x", "s9"], "haystack_sessions": [
        [{"role": "user", "content": "hi", "has_answer": False}, {"role": "assistant", "content": "a", "has_answer": True},
         {"role": "user", "content": "the fact", "has_answer": True}],
        [{"role": "user", "content": "other"}]]}
    assert lme.corpus_of(item, "turn")[:2] == (["hi", "the fact", "other"], ["noans_x_1", "answer_x_3", "s9_1"])
    assert lme.corpus_of(item, "session")[:2] == (["hi the fact", "other"], ["answer_x", "s9"])


# -- function calling ------------------------------------------------------------------------

AREA = [{"name": "geo.area", "parameters": {"type": "dict", "required": ["base"], "properties": {
    "base": {"type": "integer"}, "unit": {"type": "string"}, "scale": {"type": "float"}}}}]
GOLD = [{"geo.area": {"base": [10], "unit": ["units", ""], "scale": [1.0, ""]}}]


def item(category="simple", gold=GOLD):
    return {"category": category, "functions": AREA, "gold": gold}


def tool(name, **args):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_bfcl_scoring_follows_the_leaderboards_rules():
    score = run_bfcl.score
    assert score(item(), [tool("geo_area", base=10)])[0]
    assert score(item(), [tool("geo_area", base=10, unit="Units")])[0]          # case and punctuation do not matter
    assert score(item(), [tool("geo_area", base=10, scale=1)])[0]               # an integer is a fine float
    assert not score(item(), [tool("geo_area", base="10")])[0]                  # a string is not an integer
    assert not score(item(), [tool("geo_area", base=10, colour="red")])[0]
    assert not score(item(), [tool("geo_area", unit="units")])[0]
    assert score(item(), [])[1] == "no call"
    assert not score(item(), [tool("geo_area", base=10)] * 2)[0]
    assert score(item("irrelevance", None), []) == (True, "")
    assert not score(item("irrelevance", None), [tool("geo_area", base=10)])[0]


def test_bfcl_parallel_calls_match_in_any_order():
    gold = [{"geo.area": {"base": [1]}}, {"geo.area": {"base": [2]}}]
    calls = [{"geo_area": {"base": 2}}, {"geo_area": {"base": 1}}]
    assert ast_checker(AREA, calls, gold, "parallel")["valid"]
    assert not ast_checker(AREA, calls[:1], gold, "parallel")["valid"]


def test_bfcl_schema_maps_types_at_any_depth_and_keeps_the_rest():
    got = run_bfcl.schema_of({"type": "dict", "properties": {"type": {"type": "string", "enum": ["a"]}, "xs": {
        "type": "tuple", "items": {"type": "float"}}}})
    assert got == {"type": "object", "properties": {"type": {"type": "string", "enum": ["a"]},
                                                    "xs": {"type": "array", "items": {"type": "number"}}}}


# -- MemoryAgentBench --------------------------------------------------------------------------

def test_mab_metric_is_a_normalised_substring():
    assert run_mab.right("It is the United Kingdom.", ["United Kingdom"])
    assert run_mab.right("Rodez", ["the Rodez!"])
    assert not run_mab.right("France", ["Rodez"])


# -- the gateway ---------------------------------------------------------------------------------

def test_gateway_key_ignores_random_call_ids_and_nothing_else():
    def body(cid, text="x", **kw):
        return {"model": "m", "temperature": 0, "messages": [
            {"role": "assistant", "tool_calls": [{"id": cid, "function": {"name": "observe", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": cid, "content": text}], **kw}

    assert request_key(body("a1")) == request_key(body("zz"))
    assert request_key(body("a1")) != request_key(body("a1", "y"))
    assert request_key(body("a1")) != request_key(body("a1", max_tokens=5))


# -- adapters ---------------------------------------------------------------------------------------

def test_harnesses_get_the_benchmarks_own_schema():
    pytest.importorskip("pydantic")
    from bench.official.harnesses import args_model
    schema = {"type": "object", "required": ["a"], "properties": {
        "a": {"type": "string", "enum": ["x", "y"], "description": "pick"}, "b": {"type": "object", "properties": {
            "c": {"type": "integer"}}}}}
    assert args_model("t", schema).model_json_schema() == schema


def test_deepseek_harness_profile_has_only_the_benchmarks_tools():
    pytest.importorskip("psutil")
    from bench.harnesses import ds
    rows = ds.patch(1234, "persona")
    off = {r["id"] for r in rows if r.get("disabled")}
    assert {"persistent-bash", "tool-fs", "llm-deepseek", "session-log-deepseek"} <= off
    inserted = next(r["insert"] for r in rows if "insert" in r)
    urls = json.dumps(inserted)
    assert "127.0.0.1:1234" in urls and "deepseek.com" not in urls
