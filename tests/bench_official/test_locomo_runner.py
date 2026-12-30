"""LoCoMo runner: official prompt construction, each system's memory wiring, resume and the cap (offline)."""

import argparse
import asyncio
import importlib.util
import json

import pytest

from bench.official import locomo_qa as L
from bench.official.llm import Meter, Price, ScriptedClient
from bench.official.store import ResultFile, read_rows

SAMPLE = {
    "sample_id": "conv-test",
    "conversation": {
        "speaker_a": "Caroline", "speaker_b": "Melanie",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Caroline", "dia_id": "D1:1", "text": "Hey Mel! I went to the LGBTQ support group yesterday."},
            {"speaker": "Melanie", "dia_id": "D1:2", "text": "That's great! I painted a lake sunrise last year.",
             "blip_caption": "a photo of a painting"},
        ],
        "session_2_date_time": "1:14 pm on 25 May, 2023",
        "session_2": [
            {"speaker": "Caroline", "dia_id": "D2:1", "text": "I am researching adoption agencies these days."},
            {"speaker": "Melanie", "dia_id": "D2:2", "text": "My kids love camping at the beach."},
        ],
    },
    "qa": [
        {"question": "When did Caroline go to the LGBTQ support group?", "answer": "7 May 2023",
         "evidence": ["D1:1"], "category": 2},
        {"question": "What is Caroline researching?", "answer": "adoption agencies", "evidence": ["D2:1"],
         "category": 4},
        {"question": "What did Melanie paint in 2023?", "adversarial_answer": "a lake sunrise",
         "evidence": ["D1:2"], "category": 5},
    ],
}

ARGS = argparse.Namespace(memory_k=3, memory_budget=600, context_tokens=128000, embed="hash", concurrency=2,
                          max_steps=4)


def test_official_prompts_and_lines():
    items = L.questions([SAMPLE], {1, 2, 3, 4, 5})
    assert [i["category"] for i in items] == [2, 4, 5]
    assert items[0]["asked"].endswith("Use DATE of CONVERSATION to answer with an approximate date.")
    assert items[0]["prompt"].startswith("\nBased on the above context, write an answer in the form of a short phrase")
    assert "Select the correct answer: (a)" in items[2]["asked"]
    assert set(items[2]["options"].values()) == {"Not mentioned in the conversation", "a lake sunrise"}
    assert items[2]["prompt"].startswith("\nBased on the above context, answer the following question.")
    # the option order is seeded: the same for every harness and every run
    assert L.questions([SAMPLE], {5})[0]["options"] == items[2]["options"]
    lines = L.rag_lines(SAMPLE)
    assert lines[0]["line"] == '1:56 pm on 8 May, 2023: Caroline said, "Hey Mel! I went to the LGBTQ support group yesterday."'
    assert lines[1]["line"].endswith(' and shared a photo of a painting')
    ctx = L.full_context(SAMPLE, 50, 128000)
    # official get_input_context: newest session first, turns in order within a session
    assert ctx.index("25 May, 2023") < ctx.index("8 May, 2023")
    assert ctx.index("researching adoption") < ctx.index("camping")


def test_select_is_deterministic_and_ordered():
    items = list(range(100))
    a = L.select([{"k": i} for i in items], 10, seed=3)
    b = L.select([{"k": i} for i in items], 10, seed=3)
    assert a == b and [x["k"] for x in a] == sorted(x["k"] for x in a)
    assert len(L.select([{"k": i} for i in items], None)) == 100


SYSTEMS = [("full-context", None), ("no-memory", None), ("polis", None), ("langgraph", "langgraph"),
           ("autogen", "autogen_agentchat"), ("openai-agents", "agents"), ("crewai", "crewai")]


@pytest.mark.parametrize("name,module", SYSTEMS)
def test_each_system_puts_its_memory_in_front_of_the_model(name, module):
    if module and importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} not installed")
    from bench.official.harnesses import quiet_frameworks
    quiet_frameworks()
    item = L.questions([SAMPLE], {4})[0]          # "What is Caroline researching?"
    c = ScriptedClient("dry/x", Meter(None, {}), L.dry_policy, max_tokens=32)

    async def go():
        s = L.make_system(name, c, ARGS)
        await s.load(SAMPLE, L.rag_lines(SAMPLE))
        try:
            return await s.answer(item)
        finally:
            await s.close()

    ans = asyncio.run(go())
    agent_reqs = [r for r in c.requests if r["purpose"] == "agent"]
    assert agent_reqs, "the system never called the model"
    seen = json.dumps(agent_reqs[-1]["messages"])
    assert "Short answer:" in seen
    assert all(r["max_tokens"] == 32 and r["temperature"] == 0.0 for r in c.requests)
    if name == "no-memory":
        assert "adoption agencies" not in seen
    else:
        assert "researching adoption agencies" in seen, f"{name} did not show the evidence turn to the model"
        assert "adoption agencies" in ans


def _run(items, out, meter, name="no-memory"):
    c = ScriptedClient("t/m", meter, L.dry_policy, max_tokens=32)
    return asyncio.run(L.run_system(name, c, None, items, [SAMPLE], out, ARGS, log=lambda *a: None))


def test_resume_skips_finished_items(tmp_path):
    items = L.questions([SAMPLE], {2, 4, 5})
    out = ResultFile(str(tmp_path / "r.jsonl"), {"bench": "locomo-qa", "harness": "no-memory"})
    st = _run(items, out, Meter(None, {}))
    assert st["done"] == 3
    out2 = ResultFile(str(tmp_path / "r.jsonl"), {"bench": "locomo-qa", "harness": "no-memory"})
    st2 = _run(items, out2, Meter(None, {}))
    assert st2["done"] == 0 and st2["skipped"] == 3
    rows = read_rows(str(tmp_path / "r.jsonl"))
    assert len(rows) == 3 and len({r["key"] for r in rows}) == 3
    assert {r["category"] for r in rows} == {2, 4, 5}
    assert all("f1" in r and "usage" in r for r in rows)


def test_cap_stops_without_writing_partial_items_then_resumes(tmp_path):
    items = L.questions([SAMPLE], {2, 4, 5})
    path = str(tmp_path / "r.jsonl")
    price = {"t/m": Price(1.0, 1.0)}
    tight = Meter(0.0002, price)          # room for about one question
    args_serial = argparse.Namespace(**{**vars(ARGS), "concurrency": 1})
    c = ScriptedClient("t/m", tight, L.dry_policy, max_tokens=32)
    st = asyncio.run(L.run_system("no-memory", c, None, items, [SAMPLE], ResultFile(path, {}), args_serial,
                                  log=lambda *a: None))
    assert st["budget_stop"] and 0 < st["done"] < 3
    assert tight.spent <= 0.0002
    done_first = st["done"]
    assert len(read_rows(path)) == done_first
    st2 = _run(items, ResultFile(path, {}), Meter(1.0, price))
    assert st2["done"] == 3 - done_first and len(read_rows(path)) == 3


def test_torn_last_line_and_changed_settings(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"key": "a", "f1": 1}\n{"key": "b", "f1"')
    rf = ResultFile(str(p), {"bench": "locomo-qa", "harness": "polis", "temperature": 0.0})
    assert rf.has("a") and not rf.has("b")
    with pytest.raises(SystemExit):
        ResultFile(str(p), {"bench": "locomo-qa", "harness": "polis", "temperature": 0.7})
