"""LoCoMo scoring: the port of the official task_eval/evaluation.py and the NLTK Porter stemmer."""

import os

import pytest

from bench.official.porter import stem
from bench.official.scoring import (bleu1, cat5_answer, exact_match, f1_multi, f1_score, normalize_answer,
                                    official_score, parse_judge)

# A sample of NLTK's own reference output (nltk_data stemmers/porter_test, porter_nltk_output.txt;
# PorterStemmer() default NLTK_EXTENSIONS mode), including the irregular forms NLTK special-cases.
NLTK_PAIRS = [
    ("attributed", "attribut"), ("barrels", "barrel"), ("bathing", "bath"), ("beaded", "bead"),
    ("bespotted", "bespot"), ("bestrides", "bestrid"), ("boldly", "boldli"), ("caphis", "caphi"),
    ("celebrated", "celebr"), ("chastely", "chast"), ("cohabitants", "cohabit"), ("consulting", "consult"),
    ("cowardice", "cowardic"), ("cucullus", "cucullu"), ("disgraced", "disgrac"), ("diviner", "divin"),
    ("entrances", "entranc"), ("espous", "espou"), ("every", "everi"), ("fernseed", "fernse"),
    ("honors", "honor"), ("inconstancy", "inconst"), ("lines", "line"), ("lowliness", "lowli"),
    ("minces", "minc"), ("obligation", "oblig"), ("ourselves", "ourselv"), ("saturnine", "saturnin"),
    ("scythe", "scyth"), ("shocks", "shock"), ("sides", "side"), ("sleided", "sleid"), ("thomas", "thoma"),
    ("thwarting", "thwart"), ("traitorous", "traitor"), ("worts", "wort"),
    # NLTK_EXTENSIONS irregular forms and rules
    ("dying", "die"), ("lying", "lie"), ("skies", "sky"), ("news", "news"), ("innings", "inning"),
    ("proceed", "proceed"), ("ties", "tie"), ("died", "die"), ("happy", "happi"), ("enjoy", "enjoy"),
    ("generously", "gener"), ("running", "run"), ("relational", "relat"), ("as", "as"),
]


@pytest.mark.parametrize("word,expected", NLTK_PAIRS)
def test_porter_matches_nltk_sample(word, expected):
    assert stem(word) == expected


def _vocab_dir():
    root = os.environ.get("POLIS_BENCHDATA") or os.path.join(os.path.expanduser("~"), "benchdata")
    d = os.path.join(root, "porter_test")
    if os.path.exists(os.path.join(d, "porter_vocabulary.txt")) and \
            os.path.exists(os.path.join(d, "porter_nltk_output.txt")):
        return d
    return None


@pytest.mark.skipif(_vocab_dir() is None, reason="nltk_data porter_test files not downloaded (see OFFICIAL.md)")
def test_porter_matches_nltk_full_vocabulary():
    d = _vocab_dir()
    words = open(os.path.join(d, "porter_vocabulary.txt"), encoding="utf-8").read().split("\n")
    want = open(os.path.join(d, "porter_nltk_output.txt"), encoding="utf-8").read().split("\n")
    bad = [(w, e, stem(w)) for w, e in zip(words, want) if w and stem(w) != e]
    assert len(words) > 20000
    assert bad == []


def test_normalize_answer_official_rules():
    # lowercase, commas and punctuation removed, a/an/the/and removed, whitespace collapsed
    assert normalize_answer("The cat, and the Hat!") == "cat hat"
    assert normalize_answer("  7 May,   2023 ") == "7 may 2023"
    assert normalize_answer(2022) == "2022"
    assert exact_match("May 7, 2023", "7 May 2023")


def test_f1_score_known_values():
    assert f1_score("7 May 2023", "7 May 2023") == 1.0
    assert f1_score("May 7, 2023", "7 May 2023") == 1.0          # token bag, commas dropped
    assert f1_score("running in the park", "ran in park") == pytest.approx(2 / 3)   # stems: run/ran differ
    assert f1_score("", "anything") == 0.0
    assert f1_score("Paris", "London") == 0.0
    # precision 1/3, recall 1/1 -> F1 = 0.5
    assert f1_score("she painted sunsets", "sunset") == pytest.approx(0.5)


def test_multi_hop_f1_splits_on_commas():
    # gold parts: psychology (1.0), counseling certification (best: counseling -> P 1, R 1/2 -> 2/3)
    assert f1_multi("Psychology, counseling", "Psychology, counseling certification") == pytest.approx((1 + 2 / 3) / 2)


def test_official_score_by_category():
    assert official_score("7 May 2023", "7 May 2023", 2) == 1.0
    # category 3: only the gold answer before the first ';'
    assert official_score("likely yes", "Likely yes; she said so", 3) == 1.0
    assert official_score("Not mentioned in the conversation", "x", 5) == 1.0
    assert official_score("No information available.", "x", 5) == 1.0
    assert official_score("self-care", "x", 5) == 0.0
    with pytest.raises(ValueError):
        official_score("a", "b", 9)


def test_cat5_option_mapping_like_get_cat_5_answer():
    opts = {"a": "Not mentioned in the conversation", "b": "researching adoption agencies"}
    assert cat5_answer("a", opts) == opts["a"]
    assert cat5_answer("(b)", opts) == opts["b"]
    assert cat5_answer("B", opts) == opts["b"]
    assert cat5_answer("Not mentioned", opts) == "not mentioned"


def test_bleu1():
    assert bleu1("a shell necklace", "a shell necklace") == pytest.approx(1.0)
    assert bleu1("", "x") == 0.0
    # 2 of 3 hypothesis tokens match; reference longer (4) -> brevity penalty exp(1 - 4/3)
    import math
    assert bleu1("shell necklace blue", "a shell necklace gift") == pytest.approx(2 / 3 * math.exp(1 - 4 / 3))


def test_parse_judge():
    assert parse_judge('The answer matches. {"label": "CORRECT"}') is True
    assert parse_judge('{"label": "WRONG"}') is False
    assert parse_judge("This is INCORRECT, so WRONG") is False
    assert parse_judge("CORRECT") is True
    assert parse_judge("no idea") is None
