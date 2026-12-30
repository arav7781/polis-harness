"""LoCoMo QA scoring: the official F1 protocol plus two clearly labelled extras.

1. **Official F1** (the number LoCoMo reports): a port of
   ``eval_question_answering`` / ``f1_score`` / ``f1`` / ``normalize_answer``
   from ``task_eval/evaluation.py`` in https://github.com/snap-research/locomo
   (read as text; the repo's code is not imported). Per category:

   * 2 temporal, 3 open-domain, 4 single-hop: token F1 after normalisation
     (lowercase, drop punctuation and commas, drop ``a an the and``) and
     Porter stemming (NLTK mode, :mod:`bench.official.porter`). For
     category 3 only the part of the gold answer before the first ``;`` is
     used.
   * 1 multi-hop: the prediction and the gold answer are split on ``,``;
     each gold part takes its best F1 against any predicted part; the score
     is the mean over gold parts.
   * 5 adversarial: 1 if the prediction contains ``no information
     available`` or ``not mentioned`` (case-insensitive), else 0. The
     question is asked as the official two-option prompt, and a bare
     ``a`` / ``(a)`` answer is mapped back to the option text
     (``get_cat_5_answer`` in ``task_eval/gpt_utils.py``).

2. **BLEU-1** (not part of the LoCoMo repo; used by later papers such as
   Mem0, Chhikara et al. 2025): clipped unigram precision times the brevity
   penalty, on lower-cased word tokens, with the add-epsilon smoothing of
   NLTK's ``SmoothingFunction().method1`` for an empty match. Tokenisation
   is a simple regex, not NLTK's ``word_tokenize``, so numbers may differ
   slightly from papers that used NLTK.

3. **LLM judge** ("J", not part of the LoCoMo repo): the CORRECT/WRONG
   grading prompt published with Mem0's LoCoMo evaluation
   (``evaluation/metrics/llm_judge.py`` in mem0ai/mem0). That file could
   not be fetched while this runner was written, so :data:`JUDGE_PROMPT` is
   reproduced from the published prompt as we know it; diff it against the
   source before you publish J numbers (docs/bench/OFFICIAL.md says how).
   The judge costs one extra model call per question and is off unless
   ``--judge`` is given.
"""

from __future__ import annotations

import json
import math
import re
import string
from collections import Counter
from typing import Any, Optional

from .porter import stem

CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the|and)\b")


def normalize_answer(s: Any) -> str:
    """``normalize_answer`` from task_eval/evaluation.py."""
    s = str(s).replace(",", "")
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def f1_score(prediction: Any, ground_truth: Any) -> float:
    """Token F1 with stemming (``f1_score`` in task_eval/evaluation.py)."""
    p = [stem(w) for w in normalize_answer(prediction).split()]
    g = [stem(w) for w in normalize_answer(ground_truth).split()]
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return (2 * precision * recall) / (precision + recall)


def f1_multi(prediction: Any, ground_truth: Any) -> float:
    """``f1`` in task_eval/evaluation.py: comma-split sub-answers (multi-hop)."""
    preds = [x.strip() for x in str(prediction).split(",")]
    golds = [x.strip() for x in str(ground_truth).split(",")]
    return sum(max(f1_score(p, g) for p in preds) for g in golds) / len(golds)


def exact_match(prediction: Any, ground_truth: Any) -> bool:
    """``exact_match_score``: same set of normalised tokens."""
    return set(normalize_answer(prediction).split()) == set(normalize_answer(ground_truth).split())


def official_score(prediction: str, answer: Any, category: int) -> float:
    """One QA item scored as ``eval_question_answering`` does."""
    prediction = "" if prediction is None else str(prediction)
    answer = str(answer)
    if category == 3:
        answer = answer.split(";")[0].strip()
    if category in (2, 3, 4):
        return float(f1_score(prediction, answer))
    if category == 1:
        return float(f1_multi(prediction, answer))
    if category == 5:
        low = prediction.lower()
        return 1.0 if ("no information available" in low or "not mentioned" in low) else 0.0
    raise ValueError(f"unknown LoCoMo category {category!r}")


def cat5_answer(prediction: str, options: dict) -> str:
    """``get_cat_5_answer`` from task_eval/gpt_utils.py: map a/(a)/b/(b) to the option text."""
    p = (prediction or "").strip().lower()
    if len(p) == 1:
        return options["a"] if "a" in p else options["b"]
    if len(p) == 3:
        return options["a"] if "(a)" in p else options["b"]
    return p


# -- BLEU-1 (secondary) --------------------------------------------------------------------

_WORD = re.compile(r"\w+|[^\w\s]")


def bleu1(prediction: str, reference: Any) -> float:
    """Sentence BLEU-1: clipped unigram precision x brevity penalty (method1 smoothing)."""
    hyp = _WORD.findall(str(prediction or "").lower())
    ref = _WORD.findall(str(reference).lower())
    if not hyp or not ref:
        return 0.0
    match = sum((Counter(hyp) & Counter(ref)).values())
    precision = (match if match else 0.1) / len(hyp)       # method1: epsilon 0.1 for a zero count
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / len(hyp))
    return bp * precision


# -- LLM judge (secondary, Mem0 protocol) ------------------------------------------------------

JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user),
    (2) a 'gold' (ground truth) answer,
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""
JUDGE_PROMPT_SOURCE = ("Mem0 LoCoMo evaluation, evaluation/metrics/llm_judge.py (mem0ai/mem0); reproduced, "
                       "verify against the source before publishing")


def judge_prompt(question: str, gold: Any, generated: str) -> str:
    return JUDGE_PROMPT.format(question=question, gold_answer=gold, generated_answer=generated)


def parse_judge(text: str) -> Optional[bool]:
    """CORRECT -> True, WRONG -> False, unreadable -> None. JSON {"label": ...} first, then the words."""
    text = text or ""
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            label = str(json.loads(m.group(0)).get("label", "")).strip().upper()
            if label in ("CORRECT", "WRONG"):
                return label == "CORRECT"
        except (ValueError, AttributeError):
            pass
    up = text.upper()
    has_c, has_w = bool(re.search(r"\bCORRECT\b", up)), bool(re.search(r"\bWRONG\b", up))
    if has_c != has_w:
        return has_c
    return None
