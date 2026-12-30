"""The Porter stemmer exactly as NLTK runs it by default (``NLTK_EXTENSIONS`` mode).

LoCoMo's official QA scorer (``task_eval/evaluation.py`` in
snap-research/locomo) stems every token with ``nltk.stem.PorterStemmer()``
before computing F1. NLTK is a large dependency for one function, so this is
a line-by-line port of ``nltk/stem/porter.py`` (NLTK, Apache License 2.0,
https://github.com/nltk/nltk), restricted to the default mode. It is checked
against NLTK's own reference output for 23,531 words
(``nltk_data/packages/stemmers/porter_test.zip``,
``porter_nltk_output.txt``) in ``tests/bench_official/test_scoring.py``.
"""

from __future__ import annotations

from functools import lru_cache

_VOWELS = frozenset("aeiou")

_IRREGULAR = {
    "sky": ["sky", "skies"], "die": ["dying"], "lie": ["lying"], "tie": ["tying"], "news": ["news"],
    "inning": ["innings", "inning"], "outing": ["outings", "outing"], "canning": ["cannings", "canning"],
    "howe": ["howe"], "proceed": ["proceed"], "exceed": ["exceed"], "succeed": ["succeed"],
}
_POOL = {v: k for k, vals in _IRREGULAR.items() for v in vals}


def _is_consonant(word: str, i: int) -> bool:
    if word[i] in _VOWELS:
        return False
    if word[i] == "y":
        negate = False
        while i > 0 and word[i] == "y":
            negate = not negate
            i -= 1
        return (word[i] not in _VOWELS) != negate
    return True


def _flags(word: str) -> list[bool]:
    out: list[bool] = []
    for i, ch in enumerate(word):
        if ch in _VOWELS:
            out.append(False)
        elif ch == "y":
            out.append(True if i == 0 else not out[i - 1])
        else:
            out.append(True)
    return out


def _measure(stem: str) -> int:
    return "".join("c" if c else "v" for c in _flags(stem)).count("vc")


def _positive(stem: str) -> bool:
    return _measure(stem) > 0


def _contains_vowel(stem: str) -> bool:
    return not all(_flags(stem))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word: str) -> bool:
    return (len(word) >= 3 and _is_consonant(word, len(word) - 3) and not _is_consonant(word, len(word) - 2)
            and _is_consonant(word, len(word) - 1) and word[-1] not in ("w", "x", "y")) or (
        len(word) == 2 and not _is_consonant(word, 0) and _is_consonant(word, 1))


def _replace(word: str, suffix: str, rep: str) -> str:
    return word + rep if suffix == "" else word[: -len(suffix)] + rep


def _apply(word: str, rules) -> str:
    for suffix, rep, cond in rules:
        if suffix == "*d" and _ends_double_consonant(word):
            stem = word[:-2]
            return stem + rep if cond is None or cond(stem) else word
        if word.endswith(suffix):
            stem = _replace(word, suffix, "")
            return stem + rep if cond is None or cond(stem) else word
    return word


def _step1a(word: str) -> str:
    if word.endswith("ies") and len(word) == 4:
        return _replace(word, "ies", "ie")
    return _apply(word, [("sses", "ss", None), ("ies", "i", None), ("ss", "ss", None), ("s", "", None)])


def _step1b(word: str) -> str:
    if word.endswith("ied"):
        return _replace(word, "ied", "ie" if len(word) == 4 else "i")
    if word.endswith("eed"):
        stem = _replace(word, "eed", "")
        return stem + "ee" if _measure(stem) > 0 else word
    ok, inter = False, ""
    for suffix in ("ed", "ing"):
        if word.endswith(suffix):
            inter = _replace(word, suffix, "")
            if _contains_vowel(inter):
                ok = True
                break
    if not ok:
        return word
    return _apply(inter, [
        ("at", "ate", None), ("bl", "ble", None), ("iz", "ize", None),
        ("*d", inter[-1], lambda stem: inter[-1] not in ("l", "s", "z")),
        ("", "e", lambda stem: _measure(stem) == 1 and _ends_cvc(stem)),
    ])


def _step1c(word: str) -> str:
    return _apply(word, [("y", "i", lambda stem: len(stem) > 1 and _is_consonant(stem, len(stem) - 1))])


def _step2(word: str) -> str:
    if word.endswith("alli") and _positive(_replace(word, "alli", "")):
        return _step2(_replace(word, "alli", "al"))
    p = _positive
    rules = [("ational", "ate", p), ("tional", "tion", p), ("enci", "ence", p), ("anci", "ance", p),
             ("izer", "ize", p), ("bli", "ble", p), ("alli", "al", p), ("entli", "ent", p), ("eli", "e", p),
             ("ousli", "ous", p), ("ization", "ize", p), ("ation", "ate", p), ("ator", "ate", p),
             ("alism", "al", p), ("iveness", "ive", p), ("fulness", "ful", p), ("ousness", "ous", p),
             ("aliti", "al", p), ("iviti", "ive", p), ("biliti", "ble", p), ("fulli", "ful", p),
             ("logi", "log", lambda stem: _positive(word[:-3]))]
    return _apply(word, rules)


def _step3(word: str) -> str:
    p = _positive
    return _apply(word, [("icate", "ic", p), ("ative", "", p), ("alize", "al", p), ("iciti", "ic", p),
                         ("ical", "ic", p), ("ful", "", p), ("ness", "", p)])


def _step4(word: str) -> str:
    g = lambda stem: _measure(stem) > 1  # noqa: E731
    return _apply(word, [("al", "", g), ("ance", "", g), ("ence", "", g), ("er", "", g), ("ic", "", g),
                         ("able", "", g), ("ible", "", g), ("ant", "", g), ("ement", "", g), ("ment", "", g),
                         ("ent", "", g), ("ion", "", lambda stem: _measure(stem) > 1 and stem[-1] in ("s", "t")),
                         ("ou", "", g), ("ism", "", g), ("ate", "", g), ("iti", "", g), ("ous", "", g),
                         ("ive", "", g), ("ize", "", g)])


def _step5a(word: str) -> str:
    if word.endswith("e"):
        stem = _replace(word, "e", "")
        if _measure(stem) > 1:
            return stem
        if _measure(stem) == 1 and not _ends_cvc(stem):
            return stem
    return word


def _step5b(word: str) -> str:
    return _apply(word, [("ll", "l", lambda stem: _measure(word[:-1]) > 1)])


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    """``nltk.stem.PorterStemmer().stem(word)`` (lowercases first)."""
    s = word.lower()
    if s in _POOL:
        return _POOL[s]
    if len(word) <= 2:
        return s
    for step in (_step1a, _step1b, _step1c, _step2, _step3, _step4, _step5a, _step5b):
        s = step(s)
    return s
