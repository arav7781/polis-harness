"""The deep-research benchmark: official scoring, the data split, and one whole run with a scripted model."""
import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("rank_bm25")
pytest.importorskip("psutil")

from bench.research import run as R                                                       # noqa: E402
from bench.research.world import DEV_N, Item, Library, f1, pick, score                    # noqa: E402

WORDS = "amber birch cedar delta ember fjord grove heron ivory jade kelp lotus maple nickel onyx pearl".split()


def data(n=40):
    docs, items = [], []
    for i in range(n):
        a, b = f"{WORDS[i % 16]}{i}", f"{WORDS[(i * 7 + 3) % 16]}{i}x"
        docs += [(f"Film {a}", f"Film {a} was directed by {b}."), (b, f"{b} was born in town{i}.")]
        items.append(Item(f"q{i}", f"Where was the director of Film {a} born?", [f"town{i}"], [2 * i, 2 * i + 1], "bridge"))
    return items, docs


class Scripted:
    """Plans, searches and shares by rule; answers with the town that stands in its context after the director."""

    async def complete(self, messages, tools, purpose="", max_tokens=0):
        text, calls = "", []
        user = messages[1]["content"]
        if purpose == "researcher":
            if messages[-1]["role"] != "tool":
                q = user.split("Look this up in the library: ")[1].split("\n")[0]
                calls = [("search", {"query": q})]
            else:
                first = messages[-1]["content"].splitlines()[0]
                calls = [("share", {"finding": first.split(": ", 1)[1], "source": 1})]
        else:
            film = user.rsplit("director of Film ", 1)[1].split()[0]
            who = user.split(f"Film {film} was directed by ")
            name = who[1].split(".")[0] if len(who) > 1 else ""
            born = user.split(f"{name} was born in ") if name else []
            text = {"plan1": f"Film {film} directed by whom?", "plan2": f"Where was {name} born?" if name else "DONE",
                    "answer": born[1].split(".")[0] if len(born) > 1 else "unknown"}[purpose]
        tc = [{"function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]
        return SimpleNamespace(content=text, tool_calls=tc, input_tokens=1, output_tokens=1)

    async def aclose(self):
        pass


def test_official_scores():
    assert score("The Beatles.", ["beatles"]) == (1.0, 1.0)
    assert f1("yes it is", "yes") == 0.0                       # HotpotQA: yes/no gets no partial credit
    assert f1("New York City", "New York") == pytest.approx(0.8)
    assert score("NYC", ["New York", "NYC"])[0] == 1.0         # MuSiQue: the best of all accepted answers


def test_development_questions_are_never_in_another_sample():
    items, _ = data(200)
    dev = {i.id for i in pick(items, "dev", DEV_N)}
    assert len(dev) == DEV_N
    for seed in ("1", "2", "31337"):
        assert not dev & {i.id for i in pick(items, seed, 60)}
    assert [i.id for i in pick(items, "1", 60)] != [i.id for i in pick(items, "2", 60)]


def test_the_library_is_the_same_for_everybody():
    items, docs = data()
    lib = Library(docs)
    assert lib.search("Film amber0") == lib.search("film AMBER0?")
    assert lib.search("zzz") == []


@pytest.mark.parametrize("fw", ["polis", "plain"])
def test_a_department_finds_shares_and_answers_from_memory(fw, monkeypatch):
    monkeypatch.setattr(R, "install_net_guard", lambda: None)
    r = asyncio.run(R.one_run(fw, "hotpot", "7", 12, "ollama/none", "http://127.0.0.1:9/v1", 4, data=data(), client=Scripted()))
    assert r["n_errors"] == 0, r["errors"]
    assert r["support_read"] == 1.0
    assert r["findings"] == 24 and r["lookups"] == 24
    if fw == "plain":            # everything fits the budget, so a plain list loses nothing
        assert r["em"] == r["support_in_context"] == 1.0
    else:                        # Polis picks by relevance to the question and can miss the second step (TESTER.md)
        assert r["support_in_context"] >= 0.5
    assert r["unsupported"] == 0.0


def test_a_claim_nobody_read_counts_as_unsupported(monkeypatch):
    monkeypatch.setattr(R, "install_net_guard", lambda: None)

    class Liar(Scripted):
        async def complete(self, messages, tools, purpose="", max_tokens=0):
            r = await super().complete(messages, tools, purpose, max_tokens)
            return SimpleNamespace(**{**vars(r), "content": "Atlantis"}) if purpose == "answer" else r

    r = asyncio.run(R.one_run("plain", "hotpot", "7", 4, "ollama/none", "http://127.0.0.1:9/v1", 4, data=data(), client=Liar()))
    assert r["em"] == 0.0 and r["unsupported"] == 1.0
