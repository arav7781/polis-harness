"""Recall: fill an agent's context window with the most useful memories.

Top-k is the wrong question for an agent. Its prompt has a fixed budget, and
what it needs is *the best set of memories that fits*, without five copies of
the same fact, with the team's big picture first. So recall is a budgeted
selection problem:

1. **The context pyramid first.** :func:`recall` fetches the digest of each
   scope in the agent's chain, outermost first (``org``, then ``team``,
   ``run``, ``task``): short, cited summaries consolidated from everything
   below them. A fresh agent reads what the whole team knows in a few hundred
   tokens before any raw record.
2. **Then the freshest relevant records.** A hybrid search over the chain's
   scopes (innermost first, so closer scopes rank higher; see
   :mod:`polis.engram.index`) returns candidates, and :func:`pack` picks
   among them greedily by *maximal marginal relevance*::

       mmr(c) = lambda * score(c) / best_score - (1 - lambda) * max_sim(c, chosen)

   where ``max_sim`` is the cosine of the embeddings (if an embedder is
   given) or the Jaccard overlap of the word sets. A candidate at least
   ``dup_threshold`` similar to one already chosen is a near-duplicate and
   is dropped. A candidate that does not fit the remaining budget is skipped
   in favour of a smaller one.

The result is a :class:`~polis.engram.model.Packed` whose ``context`` an
agent pastes into its prompt::

    ## What the team knows
    [9f31c2 org digest trust 0.95] Suppliers 27AAB.. and 29XYZ.. are ...
    ## Relevant memories
    [ab12cd task:t9 supplier/27AAB/status v3 trust 0.92] cancelled on 2026-03-02

Every line starts with a citation (short record id, scope, kind unless it is
the usual one, key and version, trust) so the agent can quote its sources and
the verifier can trace them.

Digests never take the room of the *strong* hits (scoring at least half the
best): at a generous budget that changes nothing, at a tight one it keeps the
facts the query decisively matched in context (see :func:`strong_reserve`).

Token accounting: an item costs ``max(record tokens, ceil((len(line) + 1) / 4))``
where record tokens is :meth:`Record.tokens` of the record as shown (its
content trimmed to ``max_item_chars``), and each heading costs
``ceil((len(heading) + 1) / 4)``. ``Packed.tokens`` is the sum and never
exceeds the budget, and the context is at most ``4 * tokens`` characters.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

from .model import KINDS, Actor, Hit, Packed, Query, Record, ScopeChain, scope_kind

DIGEST_HEADING = "## What the team knows"
HITS_HEADING = "## Relevant memories"
#: a hit scoring at least this share of the best hit's score is *strong*: digests never take its room
STRONG_HIT = 0.5

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_SPACE = re.compile(r"\s+")

TrustLike = Union[None, Mapping[str, float], Callable[[str], float]]


# -- rendering ---------------------------------------------------------------------

def content_text(rec: Record) -> str:
    """A record's content as one line of text (objects as ``k: v; ...``)."""
    c = rec.content
    if isinstance(c, str):
        s = c
    elif isinstance(c, dict):
        s = "; ".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, default=str)}" for k, v in c.items())
    elif c is None:
        s = ""
    else:
        s = json.dumps(c, default=str)
    return _SPACE.sub(" ", s).strip()


def _trim(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max(1, max_chars - 1)]
    sp = cut.rfind(" ")
    if sp > max_chars * 0.6:
        cut = cut[:sp]
    return cut + "…"


def _trust_of(rec: Record, trust: TrustLike) -> float:
    if trust is None:
        return rec.confidence
    if callable(trust):
        try:
            return float(trust(rec.id))
        except Exception:  # noqa: BLE001 - a display value; fall back to the record's own
            return rec.confidence
    return float(trust.get(rec.id, rec.confidence))


def short_id(record_id: str) -> str:
    """The 6 hex digits a context line shows for a record id (``m_ab12cd...`` ->
    ``ab12cd``), the same as digest citations; the plugin's ``pin`` resolves it."""
    return record_id[2:8] if record_id.startswith("m_") else record_id[:6]


#: the kind a line leaves out because it is the usual one (keyed -> semantic, unkeyed -> episodic)
_DEFAULT_KIND = {True: "semantic", False: "episodic"}


def cite(rec: Record, trust: TrustLike = None) -> str:
    """The citation prefix of a context line:
    ``[ab12cd task:t9 supplier/27AAB/status v3 trust 0.92]``: short id, scope,
    kind (left out when it is the usual one: ``semantic`` for a keyed record,
    ``episodic`` for an unkeyed one), key and version, trust. About 5 tokens
    shorter than the earlier ``[m_ab12.. | scope | kind | key vN | trust x]``
    form, which at tight budgets is one more fact in context per five lines."""
    parts = [short_id(rec.id), rec.scope]
    if rec.kind != _DEFAULT_KIND[bool(rec.key)] and rec.kind != rec.key:
        parts.append(rec.kind)
    if rec.key:
        parts.append(f"{rec.key} v{rec.version}" if rec.version else rec.key)
    parts.append(f"trust {_trust_of(rec, trust):.2f}")
    return "[" + " ".join(parts) + "]"


def render_line(rec: Record, trust: TrustLike = None, max_chars: int = 400) -> tuple[str, str]:
    """(line, shown content) for one record."""
    shown = _trim(content_text(rec), max_chars)
    return f"{cite(rec, trust)} {shown}".rstrip(), shown


#: below this trust a plain line says so; above it the number would not change what a reader does
PLAIN_DOUBT = 0.6


def plain_body(key: Optional[str], text: str) -> str:
    """``text`` as a reader needs it: with its key in front only when the text does not already say what
    it is about (``supplier/27AAB/status`` + "cancelled" needs the key; "sup27 status: cancelled" does not)."""
    if not key:
        return text
    if text.startswith(key + ": "):
        text = text[len(key) + 2:]
    parts = [x for x in key.split("/") if x]
    subject = parts[1:-1] or parts[-1:]
    low = text.lower()
    return text if all(x.lower() in low for x in subject) else f"{key}: {text}"


def plain_line(rec: Record, trust: TrustLike = None, max_chars: int = 400) -> tuple[str, str]:
    """(line, shown content) for an agent that has no tool to use a citation with: the fact itself, plus
    a word of warning when its trust is low. A citation costs about 18 tokens a line, and to a small
    model it is noise between the question and the answer."""
    shown = _trim(content_text(rec), max_chars)
    t = _trust_of(rec, trust)
    return plain_body(rec.key, shown) + (f" (unconfirmed, trust {t:.2f})" if t < PLAIN_DOUBT else ""), shown


def plain_cost(rec: Record, line: str, shown: str) -> int:
    """Token cost of a plain line: the line itself."""
    return _tokens_of(line)


def _tokens_of(text: str) -> int:
    """Tokens of a raw piece of prompt text: 4 characters per token, rounded up,
    counting the newline that follows it."""
    return max(1, -(-(len(text) + 1) // 4))


def item_cost(rec: Record, line: str, shown: str) -> int:
    """Token cost of one context line (see the module docstring)."""
    if shown == content_text(rec):
        rec_tokens = rec.tokens()
    else:   # trimmed: Record.tokens()'s formula applied to what is shown
        rec_tokens = max(1, (len(shown) + len(rec.key or "") + 1 + 40) // 4)
    return max(rec_tokens, _tokens_of(line))


_cited_line, _cited_cost = render_line, item_cost      # the defaults, by names ``pack`` does not shadow


# -- similarity ----------------------------------------------------------------------

def _wordset(text: str) -> frozenset:
    return frozenset(_WORD.findall(text.lower()))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) if inter else 0.0


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


# -- packing ---------------------------------------------------------------------------

def strong_reserve(hits: Sequence[Hit], costs: Sequence[int], budget: int, strong: float = None) -> int:
    """Tokens to keep free for the *strong* hits: those scoring at least
    ``strong`` (default :data:`STRONG_HIT`) of the best score, cheapest
    claim first in rank order, capped by the budget.

    Why: what an agent's context should maximise is the expected number of
    facts it needs per token. A digest is the same for every query; a strong
    hit matched this query decisively (a rare id, most of the query's words),
    so at a tight budget a strong hit is worth more per token than the
    digest's general picture. Reserving their room first, and giving digests
    at most ``digest_share`` of what is left, keeps the pyramid at generous
    budgets (strong hits take a small part of them) and stops it from
    crowding out the facts at small ones."""
    strong = STRONG_HIT if strong is None else strong
    if not hits:
        return 0
    best = max(h.score for h in hits)
    if best <= 0:
        return 0
    order = sorted(range(len(hits)), key=lambda i: -hits[i].score)
    reserve = 0
    for i in order:
        if hits[i].score < strong * best:
            break
        if reserve + costs[i] > budget:
            break
        reserve += costs[i]
    return reserve


def pack(hits: Sequence[Hit], budget_tokens: int, digests: Sequence[Record] = (), mmr_lambda: float = 0.7,
         header: bool = True, *, trust: TrustLike = None, embedder: Any = None, dup_threshold: float = 0.85,
         max_item_chars: int = 400, max_digest_chars: int = 1200, digest_share: float = 0.6,
         strong_hit: float = None, plain: bool = False) -> Packed:
    """Choose what goes into an agent's context under ``budget_tokens``.

    ``digests`` (outermost scope first) go in first, each if it fits; all of
    them together may use at most ``digest_share`` of the budget, and never
    the room the strong hits need (:func:`strong_reserve`: hits scoring at
    least ``strong_hit`` of the best, default :data:`STRONG_HIT`); a digest
    longer than its allowance is trimmed rather than dropped. Then ``hits``
    are chosen by MMR (see the module docstring). ``header`` adds the two
    section headings. ``trust`` (a mapping or ``fn(record_id)``) is only
    shown in the citations; it defaults to each record's confidence.

    ``plain`` renders lines without citations (:func:`plain_line`).

    Returns a :class:`Packed`: ``hits`` in context order, ``digests`` that
    went in, ``tokens`` used, and ``dropped`` = hits that are not in the
    context (no room, or a near-duplicate of one that is)."""
    budget = max(0, int(budget_tokens))
    used = 0
    lines: list[str] = []
    render_line, item_cost = (plain_line, plain_cost) if plain else (_cited_line, _cited_cost)

    # ---- 0. what the strong hits will need (so the digests leave it free)
    reserve = 0
    if digests and hits:
        given = {d.id for d in digests if d is not None}
        pre: list[Hit] = []
        seen_pre: set[str] = set()
        for h in hits:
            rid = h.record.id
            if rid not in seen_pre and rid not in given:
                seen_pre.add(rid)
                pre.append(h)
        pre_costs = [item_cost(h.record, *render_line(h.record, trust, max_item_chars)) for h in pre]
        reserve = strong_reserve(pre, pre_costs, budget, strong_hit)
        if reserve:
            reserve += _tokens_of("\n" + HITS_HEADING) if header else 0

    # ---- 1. digests, outermost first
    chosen_digests: list[Record] = []
    digest_lines: list[str] = []
    dh_cost = _tokens_of(DIGEST_HEADING) if header else 0
    d_cap = max(0, min(int(budget * digest_share), budget - reserve))
    d_used = 0
    for d in digests:
        if d is None or any(c.id == d.id for c in chosen_digests):
            continue                    # the same digest listed twice goes in once
        line, shown = render_line(d, trust, max_digest_chars)
        cost = item_cost(d, line, shown)
        head = dh_cost if not chosen_digests else 0
        room = min(d_cap - d_used, budget - used) - head
        if cost > room:
            # trim to fit the remaining digest allowance, if a useful amount is left
            # the line's cost is max(its own length, Record.tokens() of what is shown),
            # so leave room for whichever overhead is larger
            prefix = max(len(cite(d, trust)) + 1, len(d.key or "") + 41)
            chars = room * 4 - 1 - prefix
            if chars < 80:
                continue
            line, shown = render_line(d, trust, chars)
            cost = item_cost(d, line, shown)
            if cost > room:
                continue
        chosen_digests.append(d)
        digest_lines.append(line)
        used += cost + head
        d_used += cost + head
    if chosen_digests:
        if header:
            lines.append(DIGEST_HEADING)
        lines.extend(digest_lines)

    # ---- 2. hits by MMR under the remaining budget
    digest_ids = {d.id for d in chosen_digests}
    cands: list[Hit] = []
    seen: set[str] = set()
    for h in hits:
        rid = h.record.id
        if rid in seen or rid in digest_ids:
            continue
        seen.add(rid)
        cands.append(h)
    hh_text = ("\n" + HITS_HEADING) if chosen_digests else HITS_HEADING
    hh_cost = _tokens_of(hh_text) if header else 0

    rendered = [render_line(h.record, trust, max_item_chars) for h in cands]
    costs = [item_cost(h.record, ln, sh) for h, (ln, sh) in zip(cands, rendered)]
    if embedder is not None and cands:
        vecs = embedder.embed([sh for _, sh in rendered])
        sim = lambda i, j: _cos(vecs[i], vecs[j])  # noqa: E731
    else:
        sets = [_wordset(sh) for _, sh in rendered]
        sim = lambda i, j: jaccard(sets[i], sets[j])  # noqa: E731
    best = max((h.score for h in cands), default=1.0)
    best = best if best > 0 else 1.0
    rel = [h.score / best for h in cands]
    max_sim = [0.0] * len(cands)
    remaining = list(range(len(cands)))
    picked: list[int] = []
    while remaining:
        head = hh_cost if not picked else 0
        room = budget - used - head
        choice, choice_val = -1, -math.inf
        for i in remaining:
            if costs[i] > room:
                continue
            val = mmr_lambda * rel[i] - (1.0 - mmr_lambda) * max_sim[i]
            if val > choice_val:
                choice, choice_val = i, val
        if choice < 0:
            break
        picked.append(choice)
        used += costs[choice] + head
        remaining.remove(choice)
        survivors = []
        for i in remaining:
            s = sim(i, choice)
            if s >= dup_threshold:
                continue            # near-duplicate of something already in: drop it
            if s > max_sim[i]:
                max_sim[i] = s
            survivors.append(i)
        remaining = survivors
    if picked:
        if header:
            lines.append(hh_text)
        lines.extend(rendered[i][0] for i in picked)
    return Packed(hits=[cands[i] for i in picked], context="\n".join(lines), tokens=used, budget=budget,
                  dropped=len(cands) - len(picked), digests=chosen_digests)


# -- recall --------------------------------------------------------------------------------

def _actor_from_chain(chain: ScopeChain) -> Actor:
    """An Actor whose own chain is ``chain`` (for an engine's ``search``)."""
    named = {}
    for s in chain:
        k = scope_kind(s)
        if k != "org":
            named.setdefault(k, s.split(":", 1)[1])
    return Actor(agent_id=named.get("agent", "recall"), task=named.get("task"), run=named.get("run"),
                 team=named.get("team"))


def _search_fn(source: Any, chain: ScopeChain, actor: Optional[Actor], trust: TrustLike
               ) -> Callable[[Query], list[Hit]]:
    """Turn an index, an engine or a plain function into ``fn(Query) -> hits``."""
    search = getattr(source, "search", None)
    if search is None:
        if callable(source):
            return source
        raise TypeError("recall needs an Index, an engine or a search_fn(Query) -> list[Hit]")
    if hasattr(source, "add") and hasattr(source, "neighbours"):
        index_trust = trust if isinstance(trust, Mapping) else None
        return lambda q: search(q, trust=index_trust)
    who = actor or _actor_from_chain(chain)
    return lambda q: search(who, q)


def recall(source: Any, actor_chain: Union[ScopeChain, Sequence[str]], query_text: str,
           budget_tokens: int = 1500, kinds: Optional[Sequence[str]] = None, k: int = 40,
           digest_lookup: Optional[Callable[[str], Optional[Record]]] = None, *,
           trust: TrustLike = None, actor: Optional[Actor] = None, entities: Iterable[str] = (),
           as_of_hlc: Optional[str] = None, mmr_lambda: float = 0.7, embedder: Any = None,
           **pack_options: Any) -> Packed:
    """Recall what an agent should know about ``query_text``.

    ``source`` is a :class:`~polis.engram.model.Index` (``search(q, trust=)``),
    an engine (``search(actor, q)``; ``actor`` defaults to one built from
    the chain) or any ``search_fn(Query) -> list[Hit]``. The query covers the
    chain's scopes, innermost first (closer scopes rank higher), and
    ``kinds`` (default: every kind but ``digest`` when ``digest_lookup`` is
    given, since digests come in through the pyramid). ``digest_lookup(scope)``
    returns a scope's current digest or None; it is asked for every scope of
    the chain and the digests are packed outermost first. ``trust`` (mapping
    or ``fn(record_id)``) feeds the index's trust signal (mappings only) and
    the citations; with an engine that has ``trust(record_id)`` it defaults
    to that. ``entities`` and ``as_of_hlc`` are passed on as query filters
    (records carrying any of the entities; the memory as it stood then).
    Other keyword arguments go to :func:`pack`."""
    chain = actor_chain if isinstance(actor_chain, ScopeChain) else ScopeChain(tuple(actor_chain))
    if kinds is None and digest_lookup is not None:
        kinds = [x for x in KINDS if x != "digest"]
    q = Query(text=query_text, scopes=list(chain.scopes), kinds=list(kinds) if kinds is not None else None,
              entities=tuple(entities), k=k, as_of_hlc=as_of_hlc)
    if trust is None:
        engine_trust = getattr(source, "trust", None)
        if callable(engine_trust) and not hasattr(source, "neighbours"):
            trust = engine_trust
    hits = list(_search_fn(source, chain, actor, trust)(q))
    digests: list[Record] = []
    if digest_lookup is not None:
        for scope in reversed(chain.scopes):
            d = digest_lookup(scope)
            if d is not None:
                digests.append(d)
    return pack(hits, budget_tokens, digests=digests, mmr_lambda=mmr_lambda, trust=trust, embedder=embedder,
                **pack_options)


__all__ = ["pack", "recall", "render_line", "cite", "short_id", "strong_reserve", "content_text", "item_cost", "jaccard",
           "DIGEST_HEADING", "HITS_HEADING"]
