"""The context pyramid: digests, forgetting, contradictions and promotion.

No agent can read everything the collective knows (docs/ENGRAM.md, first
principle 1), so every scope keeps a short, cited *digest* consolidated from
what was written below it. A fresh agent reads the ``org`` digest, its
``team`` and ``run`` digests and its ``task`` digest, and gets the whole
picture in a few hundred tokens per level.

Digest convention
-----------------
* A digest of scope ``S`` is a record **in S itself** with ``kind="digest"``,
  ``key="digest"`` and ``merge=None``. It is written by compare-and-set with
  the previous digest's version as ``expected`` (0 for the first), so two
  consolidators racing on one scope cannot silently overwrite each other.
* Its ``content`` is the summarizer's output (``text``, ``facts``, ``open``,
  ``cites`` and, from the extractive summarizer, ``procedures`` and
  ``episodes``) plus ``scope``, ``parent`` (the scope it rolls up into, or
  None), ``covers_until_hlc`` (the highest HLC of the raw records of S it
  covers), ``children_until_hlc`` (the highest HLC of the child digests it
  consumed) and ``children`` (the child scopes rolled up so far).
* Its ``source`` is ``{"parent": <parent scope>, "consolidator": <name>}``.
  That is how a parent finds its children: it scans digest records and keeps
  the ones whose ``source["parent"]`` names it. Nothing else has to know the
  task tree; the board (or whoever runs the consolidator) declares each
  scope's parent once, through ``parent_of``.
* Its ``parents`` are the record ids it cites plus the child digest ids it
  consumed, so the provenance DAG runs from every digest line down to the
  raw records.

Consolidation is incremental: a new digest is computed from the previous
digest, the raw records of S newer than ``covers_until_hlc`` and the child
digests newer than ``children_until_hlc``. This assumes a scope's records
arrive in HLC order (true when one shard owns a scope, as the engine
does). ``since_hlc`` filters are exclusive.

Digest text is what goes into a prompt. Its size is measured with
:func:`estimate_tokens`, the same rule as ``Record.tokens()``. Note that a
digest *record's* ``tokens()`` also counts the structured lists, so prompt
builders should count ``content["text"]``.

The rest of the module keeps the pyramid healthy: :meth:`Consolidator.decay`
forgets low-value episodes already covered by a digest,
:meth:`Consolidator.contradictions` and :meth:`Consolidator.flag_contradictions`
surface disagreeing facts instead of resolving them silently, and
:meth:`Consolidator.promote` copies corroborated knowledge outward.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence, Union

from .model import (HLC, SCOPE_ORDER, Actor, Conflict, EngramError, EngramLike, Link, Record, canonical,
                    scope_kind)

#: entity tag for an open item (a question, a todo, a blocker)
OPEN = "engram:open"
#: entity tag for a record that closes open items (it links rel "closes" to them)
CLOSED = "engram:closed"
#: entity tag of a flagged contradiction
CONTRADICTION = "engram:contradiction"
#: link relation from a record to a keyed fact it restates (a task's result record names the facts it
#: repeats): the record is derived, and the fact is the canonical form of what it says
RESTATES = "restates"

DIGEST_KEY = "digest"

#: the engine's own bookkeeping records (verifier outcomes, corroborations):
#: never summarised, pushed, flagged or forgotten, since trust is rebuilt from them
SYSTEM_ENTITIES = frozenset({"engram:outcome", "engram:corroboration"})


def is_system(rec: Record) -> bool:
    return bool(SYSTEM_ENTITIES.intersection(rec.entities))

_WORD = re.compile(r"[a-z0-9]+")


def estimate_tokens(text: str) -> int:
    """Prompt cost of ``text``: the same 4-chars-per-token rule as Record.tokens()."""
    return max(1, (len(text) + 40) // 4)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _short(rid: str) -> str:
    """Six hex chars of a record id, used as an in-text citation tag."""
    return rid[2:8] if rid.startswith("m_") else rid[:6]


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def value_of(content: Any) -> Any:
    """The claim of a semantic record: ``content["value"]`` if present, else the content."""
    if isinstance(content, dict) and "value" in content:
        return content["value"]
    return content


def render_value(content: Any, n: int = 120) -> str:
    v = value_of(content)
    if isinstance(content, dict) and "text" in content and "value" not in content:
        v = content["text"]
    return _clip(v if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str), n)


def norm_value(content: Any) -> str:
    """Normalised form for comparing claims (case and spacing ignored)."""
    v = value_of(content)
    s = v if isinstance(v, str) else canonical(v).decode()
    return " ".join(s.lower().split())


def _closed_targets(records: Iterable[Record]) -> set[str]:
    return {l.target for r in records for l in r.links if l.rel == "closes"}


# -- summarizers -------------------------------------------------------------------

class Summarizer(Protocol):
    """Turns records (raw ones and child/previous digests) into a digest body.

    Returns ``{"text": str, "facts": [...], "open": [...], "cites": [ids]}``;
    ``text`` must fit in ``max_tokens`` by :func:`estimate_tokens`."""

    def summarize(self, records: list[Record], scope: str, max_tokens: int) -> dict: ...


@dataclass
class _Item:
    section: str            # "fact" | "open" | "procedure" | "episode"
    subject: str            # fact key, open item id, or dedupe signature
    body: str               # rendered line, without the citation tag
    id: str                 # primary cited record
    hlc: str
    importance: float
    trust: float
    value: str = ""         # facts: the rendered value alone (body is "key: value")
    n: int = 1              # independent writers (facts) or duplicates (episodes)
    writers: list = field(default_factory=list)
    scope: str = ""
    via: Optional[str] = None   # child scope this item was carried up through
    disputed: list = field(default_factory=list)   # [{"value","id","scope"}] for facts
    score: float = 0.0

    def line(self) -> str:
        return f"- {self.body} [{_short(self.id)}]"

    def to_dict(self) -> dict:
        d = {"subject": self.subject, "text": self.body, "value": self.value or self.body, "id": self.id,
             "hlc": self.hlc,
             "importance": round(self.importance, 3), "trust": round(self.trust, 3), "n": self.n,
             "writers": self.writers, "scope": self.scope, "via": self.via, "score": round(self.score, 4)}
        if self.disputed:
            d["disputed"] = self.disputed
        return d


_SECTION_TITLE = {"fact": "Facts", "open": "Open", "procedure": "How-to", "episode": "Events"}
_SECTION_BONUS = {"open": 0.3, "fact": 0.2, "procedure": 0.1, "episode": 0.0}
_STRUCT = {"fact": "facts", "open": "open", "procedure": "procedures", "episode": "episodes"}


class ExtractiveSummarizer:
    """Builds a digest without a model.

    * semantic records are grouped by key (unkeyed ones by entities plus
      text); the latest head per key is the fact, and the writers that
      agree with its value count as corroboration;
    * the same key arriving from *different* scopes with different values is
      kept as one fact marked ``DISPUTED`` with every value, never resolved;
    * procedural records keep their latest head per key;
    * episodic and social records are de-duplicated (digits masked, then
      token Jaccard >= ``dup_jaccard``) and ranked by importance and trust;
    * open items (entity ``engram:open`` and not closed) are carried up;
    * items carried in child digests are re-ranked with the same score, and
      each further item from the same child costs ``diversity``, so a parent
      digest covers all of its children instead of the loudest one.

    Everything is packed greedily by score under ``max_tokens`` and every
    line ends with a short citation tag of the record it came from.
    """

    name = "extractive"

    def __init__(self, trust: Optional[Callable[[str], float]] = None, dup_jaccard: float = 0.8,
                 line_chars: int = 140, diversity: float = 0.08,
                 refuted: Optional[Callable[[str], bool]] = None):
        self.trust = trust
        #: ``refuted(record_id)``: the verifier's evidence against the record outweighs the evidence
        #: for it (the engine's :meth:`~polis.engram.engine.Engram.refuted`); such claims are not
        #: knowledge and never appear in a digest, as a fact or as a side of a dispute
        self.refuted = refuted
        self.diversity = diversity
        self.dup_jaccard = dup_jaccard
        self.line_chars = line_chars

    def _trust(self, rec: Record) -> float:
        if self.trust is None:
            return rec.confidence
        try:
            return float(self.trust(rec.id))
        except Exception:
            return rec.confidence

    def _is_refuted(self, record_id: str) -> bool:
        if self.refuted is None or not record_id:
            return False
        try:
            return bool(self.refuted(record_id))
        except Exception:
            return False

    def _live_trust(self, it: "_Item") -> float:
        """An item's trust as of now (an item carried in an older digest keeps
        the trust it had then; verdicts may have moved it since)."""
        if self.trust is None:
            return it.trust
        try:
            t = float(self.trust(it.id))
        except Exception:
            return it.trust
        return t if t > 0 else it.trust

    # -- gathering --------------------------------------------------------------
    def _from_digest(self, d: Record, scope: str, closed: set[str]) -> list[_Item]:
        """Items carried in a digest record (a child's, or this scope's previous one)."""
        c = d.content if isinstance(d.content, dict) else {}
        via = d.scope if d.scope != scope else None
        out = []
        for section, field_name in _STRUCT.items():
            for x in c.get(field_name) or ():
                if section == "open" and x.get("id") in closed:
                    continue
                out.append(_Item(section=section, subject=x.get("subject") or x.get("id", ""),
                                 body=x.get("text", ""), value=x.get("value", x.get("text", "")),
                                 id=x.get("id", d.id), hlc=x.get("hlc", d.hlc),
                                 importance=float(x.get("importance", 0.5)), trust=float(x.get("trust", 0.5)),
                                 n=int(x.get("n", 1)), writers=list(x.get("writers") or ()),
                                 scope=x.get("scope", d.scope), via=x.get("via") if via is None else via,
                                 disputed=list(x.get("disputed") or ())))
        return out

    def _facts(self, recs: list[Record]) -> list[_Item]:
        groups: dict[str, list[Record]] = {}
        for r in recs:
            subj = r.key or ("ent:" + ",".join(sorted(r.entities)) + "|" + norm_value(r.content)[:60])
            groups.setdefault(subj, []).append(r)
        out = []
        for subj, rs in groups.items():
            # one chain per (scope, key) normally; if several scopes appear the
            # merge step below treats them as separate claims.
            by_scope: dict[str, list[Record]] = {}
            for r in rs:
                by_scope.setdefault(r.scope, []).append(r)
            for sc, chain in by_scope.items():
                head = max(chain, key=lambda r: (r.version, r.hlc))
                hv = norm_value(head.content)
                agree = sorted({r.writer for r in chain if norm_value(r.content) == hv})
                val = render_value(head.content, self.line_chars)
                out.append(_Item(section="procedure" if head.kind == "procedural" else "fact", subject=subj,
                                 body=f"{subj}: {val}" if head.key else val, value=val, id=head.id, hlc=head.hlc, importance=max(r.importance for r in chain),
                                 trust=self._trust(head), n=len(agree), writers=agree[:8], scope=sc))
        return out

    def _episodes(self, recs: list[Record]) -> list[_Item]:
        """Exact de-dup on a digit-masked signature; fuzzy de-dup happens at packing."""
        buckets: dict[str, list[Record]] = {}
        for r in recs:
            sig = re.sub(r"\d+", "#", " ".join(render_value(r.content, 400).lower().split()))
            buckets.setdefault(sig, []).append(r)
        out = []
        for sig, rs in buckets.items():
            best = max(rs, key=lambda r: (r.importance * (0.5 + 0.5 * self._trust(r)), r.hlc))
            body = render_value(best.content, self.line_chars)
            out.append(_Item(section="episode", subject=sig[:80], body=body, id=best.id,
                             hlc=max(r.hlc for r in rs), importance=max(r.importance for r in rs),
                             trust=self._trust(best), n=len(rs), writers=sorted({r.writer for r in rs})[:8],
                             scope=best.scope))
        return out

    def _merge_facts(self, items: list[_Item]) -> list[_Item]:
        """One item per subject, oldest first. The same value from another
        record is corroboration (writers are unioned). A later value from the
        *same* scope is an update and supersedes. A different value from
        another scope is a disagreement: the more trusted claim leads (the
        later one on a tie) and the other is kept in ``disputed``, so nothing
        is resolved silently, except what the verifier has refuted (see
        ``refuted``): a refuted claim neither leads nor is listed."""
        for it in items:
            it.trust = self._live_trust(it)
        items = [it for it in items if not self._is_refuted(it.id)]
        by: dict[str, _Item] = {}
        for it in sorted(items, key=lambda i: i.hlc):
            cur = by.get(it.subject)
            if cur is None:
                by[it.subject] = it
                continue
            if it.id == cur.id or it.value == cur.value:
                ws = set(cur.writers) | set(it.writers)
                lead = it if it.hlc >= cur.hlc else cur
                if it.id != cur.id and not set(cur.writers) & set(it.writers):
                    lead.n = cur.n + it.n          # disjoint writers (lists are capped, counts are not)
                else:
                    lead.n = max(cur.n, it.n, len(ws))
                lead.writers = sorted(ws)[:8]
                lead.importance = max(cur.importance, it.importance)
                lead.trust = max(cur.trust, it.trust)
                pool = cur.disputed + it.disputed
            elif it.scope == cur.scope:
                lead, pool = it, cur.disputed + it.disputed
            else:
                lead, other = (it, cur) if it.trust >= cur.trust else (cur, it)
                pool = cur.disputed + it.disputed + [{"value": other.value, "id": other.id, "scope": other.scope}]
                lead.importance = max(cur.importance, it.importance)
            seen: set[str] = set()
            disputed = []
            for d in pool:            # drop duplicates, the lead itself, claims it superseded, refuted claims
                if d["id"] in seen or d["id"] == lead.id or d.get("scope") == lead.scope or d["value"] == lead.value \
                        or self._is_refuted(d["id"]):
                    continue
                seen.add(d["id"])
                disputed.append(d)
            lead.disputed = disputed
            by[it.subject] = lead
        return list(by.values())

    @staticmethod
    def _merge_simple(items: list[_Item]) -> list[_Item]:
        """One item per subject; the newest wins and keeps the largest count."""
        by: dict[str, _Item] = {}
        for it in sorted(items, key=lambda i: i.hlc):
            cur = by.get(it.subject)
            if cur is not None:
                it.n = max(it.n, cur.n)
            by[it.subject] = it
        return list(by.values())

    # -- scoring and packing ------------------------------------------------------
    @staticmethod
    def _score(items: list[_Item]) -> None:
        order = sorted(range(len(items)), key=lambda i: items[i].hlc)
        rank = {i: (pos + 1) / len(items) for pos, i in enumerate(order)} if items else {}
        for i, it in enumerate(items):
            corro = min(1.0, math.log2(1 + it.n) / 3)
            s = 0.35 * it.importance + 0.25 * it.trust + 0.25 * corro + 0.15 * rank[i]
            s += _SECTION_BONUS[it.section] + (0.15 if it.disputed else 0.0)
            it.score = s

    def _render_line(self, it: _Item, scope: str) -> str:
        extra = []
        if it.section == "fact" and it.n > 1:
            extra.append(f"{it.n} agree")
        if it.section == "episode" and it.n > 1:
            extra.append(f"x{it.n}")
        if it.scope and it.scope != scope:
            extra.append(it.scope)             # where the claim was made
        body = it.body + (f" ({', '.join(extra)})" if extra else "")
        if it.disputed:
            alts = "; ".join(f"{_clip(d['value'], 60)} @{d.get('scope', '?')} [{_short(d['id'])}]"
                             for d in it.disputed[:3])
            body += f" DISPUTED vs {alts}"
        return f"- {body} [{_short(it.id)}]"

    def _pack(self, scope: str, items: list[_Item], max_tokens: int) -> tuple[str, list[_Item]]:
        header = f"# {scope} digest"
        used = len(header) + 40                       # chars, mirrors estimate_tokens
        budget_chars = max_tokens * 4
        chosen: dict[str, list[tuple[_Item, str]]] = {s: [] for s in _SECTION_TITLE}
        kept_words: list[set[str]] = []
        # Diversity: a parent digest should speak for all of its children, so
        # each further item carried through the same child costs a little.
        rank_in_group: dict[int, int] = {}
        groups: dict[str, list[_Item]] = {}
        for it in items:
            groups.setdefault(it.via or it.scope, []).append(it)
        for g in groups.values():
            for pos, it in enumerate(sorted(g, key=lambda i: (-i.score, i.hlc))):
                rank_in_group[id(it)] = pos
        multi = len(groups) > 1
        order = sorted(items, key=lambda i: (-(i.score - (self.diversity * rank_in_group[id(i)] if multi else 0)),
                                             i.hlc))
        for it in order:
            if it.section == "episode":
                w = _words(it.body)
                if any(len(w & k) / max(1, len(w | k)) >= self.dup_jaccard for k in kept_words):
                    continue
            line = self._render_line(it, scope)
            cost = len(line) + 1 + (0 if chosen[it.section] else len(_SECTION_TITLE[it.section]) + 2)
            if used + cost > budget_chars:
                continue
            used += cost
            chosen[it.section].append((it, line))
            if it.section == "episode":
                kept_words.append(_words(it.body))
        parts = [header]
        packed: list[_Item] = []
        for sec, title in _SECTION_TITLE.items():
            if chosen[sec]:
                parts.append(f"{title}:")
                for it, line in chosen[sec]:
                    parts.append(line)
                    packed.append(it)
        return "\n".join(parts), packed

    # -- entry point ----------------------------------------------------------------
    def summarize(self, records: list[Record], scope: str, max_tokens: int) -> dict:
        records = [r for r in records if not r.tombstone and not is_system(r)]
        closed = _closed_targets(records)
        digests = [r for r in records if r.kind == "digest"]
        raw = [r for r in records if r.kind != "digest"]
        # a fresh child digest replaces what this scope's previous digest carried through it
        fresh_children = {d.scope for d in digests if d.scope != scope}
        carried: list[_Item] = []
        for d in digests:
            for it in self._from_digest(d, scope, closed):
                if d.scope == scope and it.via in fresh_children and it.section == "open":
                    continue
                carried.append(it)

        opens = [r for r in raw if OPEN in r.entities and r.id not in closed and CLOSED not in r.entities]
        open_ids = {r.id for r in opens}
        sem = [r for r in raw if r.kind in ("semantic", "procedural") and r.id not in open_ids]
        # a record restating keyed facts is covered by those facts (the canonical, versioned form); a
        # refuted one is not knowledge
        epi = [r for r in raw if r.kind in ("episodic", "social") and r.id not in open_ids
               and CLOSED not in r.entities and not any(l.rel == RESTATES for l in r.links)
               and not self._is_refuted(r.id)]

        items = [it for it in carried if it.section in ("fact", "procedure")] + self._facts(sem)
        facts = self._merge_facts([i for i in items if i.section == "fact"])
        procs = self._merge_facts([i for i in items if i.section == "procedure"])
        open_items = [_Item(section="open", subject=r.id, body=render_value(r.content, self.line_chars),
                           id=r.id, hlc=r.hlc, importance=r.importance, trust=self._trust(r), scope=r.scope)
                      for r in opens] + [i for i in carried if i.section == "open"]
        open_items = self._merge_simple(open_items)
        episodes = self._merge_simple([i for i in carried if i.section == "episode"] + self._episodes(epi))

        pool = facts + procs + open_items + episodes
        self._score(pool)
        text, packed = self._pack(scope, pool, max_tokens)
        out: dict[str, Any] = {"text": text}
        for section, name in _STRUCT.items():
            out[name] = [it.to_dict() for it in packed if it.section == section]
        cites: list[str] = []
        for it in packed:
            for rid in [it.id] + [d["id"] for d in it.disputed]:
                if rid not in cites:
                    cites.append(rid)
        out["cites"] = cites
        return out


class ModelSummarizer:
    """Asks a language model to write the digest text.

    ``complete_fn(prompt) -> str`` may be sync or async (an async function is
    run with ``asyncio.run``, so call this from synchronous code). The model
    sees an extractive pre-selection (up to ``prefilter_factor`` times the
    budget) whose lines carry citation tags, and must answer JSON
    ``{"text": ..., "open": [...]}`` keeping the tags. Facts and cites are
    taken from the pre-selection lines whose tags the model kept, so every
    claim in a digest still points at a record. If the call fails or its
    answer is not usable, the extractive digest is returned instead.
    """

    name = "model"

    def __init__(self, complete_fn: Callable[[str], Any], fallback: Optional[ExtractiveSummarizer] = None,
                 prefilter_factor: int = 4):
        self.complete_fn = complete_fn
        self.fallback = fallback or ExtractiveSummarizer()
        self.prefilter_factor = prefilter_factor

    @property
    def trust(self):
        return self.fallback.trust

    @trust.setter
    def trust(self, fn):
        self.fallback.trust = fn

    def prompt(self, pre: dict, scope: str, max_tokens: int) -> str:
        return (
            f"You maintain the shared memory digest of scope {scope} for a team of AI agents.\n"
            f"Rewrite the notes below into a digest of at most {max_tokens} tokens (about "
            f"{max_tokens * 4} characters). Keep every fact that matters for future decisions, keep "
            "disagreements visible (never pick a winner), list unresolved questions, and end each line "
            "with the [tag] of the note it came from. Answer only JSON: "
            '{"text": "...", "open": ["..."]}.\n\nNotes:\n' + pre["text"])

    def summarize(self, records: list[Record], scope: str, max_tokens: int) -> dict:
        pre = self.fallback.summarize(records, scope, max_tokens * self.prefilter_factor)
        exact = self.fallback.summarize(records, scope, max_tokens)
        try:
            ans = self.complete_fn(self.prompt(pre, scope, max_tokens))
            if asyncio.iscoroutine(ans):
                ans = asyncio.run(ans)
            data = json.loads(ans) if isinstance(ans, str) else dict(ans)
            text = str(data["text"]).strip()
        except Exception:
            return exact
        if not text:
            return exact
        while estimate_tokens(text) > max_tokens and "\n" in text:
            text = text.rsplit("\n", 1)[0]          # drop trailing lines until it fits
        if estimate_tokens(text) > max_tokens:
            text = text[: max(0, max_tokens * 4 - 41)]
        tags = set(re.findall(r"\[([0-9a-f]{6})\]", text))
        out: dict[str, Any] = {"text": text}
        for name in _STRUCT.values():
            out[name] = [x for x in pre.get(name, []) if _short(x["id"]) in tags]
        out["cites"] = [rid for rid in pre["cites"] if _short(rid) in tags]
        out["model_open"] = [str(x) for x in data.get("open", [])][:20]
        return out


# -- the consolidator ----------------------------------------------------------------

@dataclass
class DecayPolicy:
    """What :meth:`Consolidator.decay` may forget. A record is forgotten only
    if *every* condition holds."""

    older_than_s: float = 7 * 86400       # by the record's HLC time
    max_importance: float = 0.3
    #: An engine's trust starts at the writer's confidence (1.0 by default),
    #: so records written without an honest confidence are never decayed by
    #: default: the safe failure mode is to keep memory.
    max_trust: float = 0.6
    kinds: tuple[str, ...] = ("episodic",)
    limit: int = 10_000                    # at most this many forgets per call


class NotCorroborated(EngramError):
    """promote() refused: not enough independent writers and not trusted enough."""


class PromotionConflict(EngramError):
    """promote() refused: the outer scope already holds a different value for the key."""

    def __init__(self, msg: str, current: Optional[Record]):
        super().__init__(msg)
        self.current = current


def _depth(scope: str) -> int:
    return SCOPE_ORDER.index(scope_kind(scope))


class Consolidator:
    """Maintains the context pyramid over an :class:`EngramLike` engine.

    ``digest_tokens`` is the text budget of each digest: an int for every
    scope, or a mapping from scope kind (``"task"``, ``"run"``, ...) to an
    int. ``parent_of`` maps a scope to the scope it rolls up into (a dict or
    a callable); a team's parent defaults to ``org``. ``max_records`` bounds
    the raw records read per consolidation call; the rest are picked up by
    the next call. ``clock`` is the wall clock used by :meth:`decay`.
    """

    def __init__(self, engine: EngramLike, summarizer: Optional[Summarizer] = None,
                 digest_tokens: Union[int, Mapping[str, int]] = 400,
                 parent_of: Union[None, Mapping[str, str], Callable[[str], Optional[str]]] = None,
                 max_records: int = 5000, clock: Callable[[], float] = time.time):
        self.engine = engine
        self.summarizer = summarizer or ExtractiveSummarizer(trust=engine.trust)
        if getattr(self.summarizer, "trust", 0) is None:
            self.summarizer.trust = engine.trust
        refuted = getattr(engine, "refuted", None)
        target = getattr(self.summarizer, "fallback", self.summarizer)
        if callable(refuted) and getattr(target, "refuted", 0) is None:
            target.refuted = refuted
        self.digest_tokens = digest_tokens
        self._parent_of = parent_of
        self.max_records = max_records
        self.clock = clock

    # -- hierarchy ---------------------------------------------------------------
    def budget(self, scope: str) -> int:
        if isinstance(self.digest_tokens, Mapping):
            return int(self.digest_tokens.get(scope_kind(scope), self.digest_tokens.get("default", 400)))
        return int(self.digest_tokens)

    def parent(self, scope: str) -> Optional[str]:
        p = None
        if callable(self._parent_of):
            p = self._parent_of(scope)
        elif isinstance(self._parent_of, Mapping):
            p = self._parent_of.get(scope)
        if p is None:
            d = self.digest(scope)
            if d is not None and isinstance(d.source, dict):
                p = d.source.get("parent")
        if p is None and scope_kind(scope) == "team":
            p = "org"
        return p

    def digest(self, scope: str) -> Optional[Record]:
        """The current digest of ``scope``, or None (recall's ``digest_lookup``)."""
        d = self.engine.head(scope, DIGEST_KEY)
        return d if d is not None and d.kind == "digest" else None

    def _child_digests(self, scope: str, since: Optional[str]) -> list[Record]:
        out = []
        depth = _depth(scope)
        for kind in SCOPE_ORDER[:depth]:
            for d in self.engine.scan(kind if kind == "org" else kind + ":", kinds=["digest"], since_hlc=since):
                if d.key == DIGEST_KEY and isinstance(d.source, dict) and d.source.get("parent") == scope:
                    out.append(d)
        return out

    # -- one scope ---------------------------------------------------------------
    def consolidate(self, scope: str, actor: Actor, parent: Optional[str] = None,
                    children: Optional[Sequence[Record]] = None, force: bool = False) -> Record:
        """Write a new digest version of ``scope`` if anything changed since the
        last one, and return the current digest. ``children`` may pass child
        digests already scanned (``consolidate_tree`` does); they are filtered
        to the ones newer than this digest's ``children_until_hlc``."""
        for attempt in range(3):
            prev = self.digest(scope)
            pc = prev.content if prev is not None and isinstance(prev.content, dict) else {}
            since = pc.get("covers_until_hlc")
            child_since = pc.get("children_until_hlc")
            raw = []
            for r in self.engine.scan(scope, since_hlc=since, include_superseded=True):
                if r.scope != scope or r.kind == "digest" or r.tombstone or is_system(r):
                    continue
                raw.append(r)
                if len(raw) >= self.max_records:
                    break
            if children is None:
                kids = self._child_digests(scope, child_since)
            else:
                kids = [c for c in children if child_since is None or c.hlc > child_since]
            if prev is not None and not raw and not kids and not force:
                return prev
            par = parent or self.parent(scope)
            inputs = ([prev] if prev is not None else []) + kids + raw
            body = dict(self.summarizer.summarize(inputs, scope, self.budget(scope)))
            covers = max([r.hlc for r in raw], default=since)
            kids_until = max([c.hlc for c in kids], default=child_since)
            body.update({
                "scope": scope, "parent": par, "covers_until_hlc": covers, "children_until_hlc": kids_until,
                "children": sorted(set(pc.get("children") or ()) | {c.scope for c in kids}),
                "n_records": int(pc.get("n_records", 0)) + len(raw),
            })
            parents = list(dict.fromkeys(list(body.get("cites") or ()) + [c.id for c in kids]))
            try:
                return self.engine.remember(
                    actor, scope, "digest", body, key=DIGEST_KEY, expected=prev.version if prev else 0,
                    merge=None, parents=parents, importance=0.9,
                    source={"parent": par, "consolidator": getattr(self.summarizer, "name", "custom")})
            except Conflict:
                if attempt == 2:
                    raise
                children = None                 # someone else consolidated: recompute from their digest
        raise AssertionError("unreachable")

    # -- many scopes -------------------------------------------------------------
    def consolidate_tree(self, root_scopes: Iterable[str], actor: Actor, max_writes: int = 500) -> dict:
        """Consolidate every scope under ``root_scopes`` bottom-up.

        The tree is ``parent_of`` (when it is a dict) plus the parents named
        by existing digests. Innermost scopes go first, so each parent sees
        its children's fresh digests. Scopes with nothing new cost one scan
        and no write. At most ``max_writes`` digests are written per call;
        the scopes not reached are returned in ``remaining`` and a later call
        continues (already-fresh scopes are skipped cheaply).

        Returns ``{"written": [Record], "unchanged": int, "remaining": [scope]}``.
        """
        edges: dict[str, str] = {}
        if isinstance(self._parent_of, Mapping):
            edges.update(self._parent_of)
        for d in self.engine.scan("", kinds=["digest"]):
            if d.key == DIGEST_KEY and isinstance(d.source, dict) and d.source.get("parent"):
                edges.setdefault(d.scope, d.source["parent"])
        kids: dict[str, set[str]] = {}
        for c, p in edges.items():
            kids.setdefault(p, set()).add(c)
        todo: set[str] = set()
        stack = list(root_scopes)
        while stack:
            s = stack.pop()
            if s in todo:
                continue
            todo.add(s)
            stack.extend(kids.get(s, ()))
        order = sorted(todo, key=lambda s: (_depth(s), s))
        written: list[Record] = []
        unchanged = 0
        fresh: dict[str, list[Record]] = {}     # parent -> child digests written in this call
        for i, s in enumerate(order):
            if len(written) >= max_writes:
                return {"written": written, "unchanged": unchanged, "remaining": order[i:]}
            prev = self.digest(s)
            pc = prev.content if prev is not None and isinstance(prev.content, dict) else {}
            # children digests: fresh ones from this call plus any others newer than ours
            known = {c.id: c for c in fresh.get(s, ())}
            for c in self._child_digests(s, pc.get("children_until_hlc")):
                known.setdefault(c.id, c)
            rec = self.consolidate(s, actor, parent=edges.get(s), children=list(known.values()))
            if prev is not None and rec.id == prev.id:
                unchanged += 1
            else:
                written.append(rec)
                par = edges.get(s) or self.parent(s)
                if par:
                    fresh.setdefault(par, []).append(rec)
        return {"written": written, "unchanged": unchanged, "remaining": []}

    def context(self, chain: Iterable[str]) -> str:
        """The digest texts of ``chain`` (outermost first), ready for a prompt."""
        parts = []
        for s in reversed(list(chain)):
            d = self.digest(s)
            if d is not None and isinstance(d.content, dict) and d.content.get("text"):
                parts.append(d.content["text"])
        return "\n\n".join(parts)

    # -- forgetting --------------------------------------------------------------
    def _live_cites(self) -> set[str]:
        cited: set[str] = set()
        for d in self.engine.scan("", kinds=["digest"]):
            cited.update(d.parents)
            if isinstance(d.content, dict):
                cited.update(d.content.get("cites") or ())
        return cited

    def decay(self, scope: str, actor: Actor, policy: Optional[DecayPolicy] = None) -> dict:
        """Forget (tombstone) low-value records of ``scope``.

        A record goes only if it is of a decaying kind (episodic by default),
        not keyed (so never a semantic head), older than the policy, already
        covered by the scope's digest, of low importance, of low trust, not
        cited by any live digest, and not an open item. Returns counts of
        what was forgotten and why the rest was kept.
        """
        p = policy or DecayPolicy()
        counts = {"scanned": 0, "forgotten": 0, "kept_keyed": 0, "kept_young": 0, "kept_uncovered": 0,
                  "kept_important": 0, "kept_trusted": 0, "kept_cited": 0, "kept_open": 0}
        dig = self.digest(scope)
        covers = dig.content.get("covers_until_hlc") if dig is not None and isinstance(dig.content, dict) else None
        cited = self._live_cites()
        now_ms = self.clock() * 1000
        victims = []
        for r in self.engine.scan(scope, kinds=list(p.kinds)):
            if r.scope != scope or r.tombstone:
                continue
            counts["scanned"] += 1
            if r.key is not None or r.kind == "semantic" or is_system(r):
                counts["kept_keyed"] += 1
            elif OPEN in r.entities:
                counts["kept_open"] += 1
            elif now_ms - HLC.millis(r.hlc) < p.older_than_s * 1000:
                counts["kept_young"] += 1
            elif covers is None or r.hlc > covers:
                counts["kept_uncovered"] += 1
            elif r.importance > p.max_importance:
                counts["kept_important"] += 1
            elif self.engine.trust(r.id) > p.max_trust:
                counts["kept_trusted"] += 1
            elif r.id in cited:
                counts["kept_cited"] += 1
            else:
                victims.append(r)
                if len(victims) >= p.limit:
                    break
        for r in victims:
            self.engine.forget(actor, r.id, reason="decay: old, covered by digest, low importance and trust")
            counts["forgotten"] += 1
        return counts

    # -- contradictions ------------------------------------------------------------
    @staticmethod
    def _subjects(r: Record) -> list[tuple[str, Optional[str], Optional[str]]]:
        """(subject, entity, attribute) triples a semantic record makes a claim about."""
        if r.key:
            return [(r.key, None, None)]
        if isinstance(r.content, dict) and "attribute" in r.content and "value" in r.content:
            attr = str(r.content["attribute"])
            ents = list(r.entities) or ([str(r.content["entity"])] if "entity" in r.content else [])
            return [(f"{e}#{attr}", e, attr) for e in ents]
        return []

    def contradictions(self, scope_prefix: str = "") -> list[dict]:
        """Semantic heads under ``scope_prefix`` that claim different values for
        the same subject: the same key in different scopes, or the same
        entity and attribute (content ``{"attribute", "value"}``)."""
        groups: dict[str, list[Record]] = {}
        meta: dict[str, tuple[Optional[str], Optional[str]]] = {}
        for r in self.engine.scan(scope_prefix, kinds=["semantic"]):
            if r.tombstone:
                continue
            for subj, ent, attr in self._subjects(r):
                groups.setdefault(subj, []).append(r)
                meta[subj] = (ent, attr)
        out = []
        for subj, rs in sorted(groups.items()):
            values: dict[str, list[Record]] = {}
            for r in rs:
                values.setdefault(norm_value(r.content), []).append(r)
            if len(values) < 2:
                continue
            ent, attr = meta[subj]
            out.append({
                "subject": subj, "key": rs[0].key if rs[0].key else None, "entity": ent, "attribute": attr,
                "records": [r.id for r in rs], "values": [value_of(v[0].content) for v in values.values()],
                "by_value": {k: [r.id for r in v] for k, v in values.items()},
                "writers": sorted({r.writer for r in rs}), "scopes": sorted({r.scope for r in rs}),
            })
        return out

    def flag_contradictions(self, scope_prefix: str, actor: Actor, into_scope: Optional[str] = None) -> list[Record]:
        """Write one episodic record per new contradiction under ``scope_prefix``,
        linked rel ``contradicts`` to every record involved and tagged as an
        open item, so stewards and agents see it. Idempotent: each
        contradiction is keyed by a hash of its record ids and written by CAS
        with ``expected=0``. Written into ``into_scope``, else the records'
        own scope when they share one, else ``org``."""
        written = []
        for c in self.contradictions(scope_prefix):
            rec = self.flag(c, actor, into_scope)
            if rec is not None:
                written.append(rec)
        return written

    def flag(self, c: dict, actor: Actor, into_scope: Optional[str] = None) -> Optional[Record]:
        """Write the flag record for one contradiction item (as returned by
        :meth:`contradictions`); None if it was already flagged."""
        scopes = c["scopes"]
        target = into_scope or (scopes[0] if len(scopes) == 1 else "org")
        key = "contradiction/" + hashlib.blake2b(canonical(sorted(c["records"])), digest_size=8).hexdigest()
        if self.engine.head(target, key) is not None:
            return None
        vals = " vs ".join(_clip(v if isinstance(v, str) else json.dumps(v, default=str), 60) for v in c["values"])
        content = {"text": f"Contradiction on {c['subject']}: {vals} (writers {', '.join(c['writers'][:6])})",
                   "type": "contradiction",
                   **{k: c[k] for k in ("subject", "values", "records", "writers", "scopes")}}
        ents = [CONTRADICTION, OPEN] + ([c["entity"]] if c.get("entity") else [])
        try:
            return self.engine.remember(
                actor, target, "episodic", content, key=key, expected=0, parents=c["records"],
                links=[Link("contradicts", rid) for rid in c["records"]], entities=ents, importance=0.8,
                source={"detector": "engram.consolidate.contradictions"})
        except Conflict:
            return None                              # flagged concurrently

    # -- promotion -------------------------------------------------------------------
    def corroboration(self, rec: Record, scope_prefix: str = "") -> set[str]:
        """Independent writers who claim what ``rec`` claims: same subject and
        value, in any scope under ``scope_prefix``, over every version of a
        key's chain. Copies made by promotion and records derived from
        ``rec`` (it is among their parents) do not count."""
        subjects = {s for s, _, _ in self._subjects(rec)} or {None}
        val = norm_value(rec.content)
        writers = {rec.writer}
        for r in self.engine.scan(scope_prefix, kinds=[rec.kind], include_superseded=True):
            if r.id == rec.id or rec.id in r.parents or is_system(r) or \
                    (isinstance(r.source, dict) and "promoted_from" in r.source):
                continue
            if subjects == {None}:
                same = not r.key and norm_value(r.content) == val and set(r.entities) == set(rec.entities)
            else:
                same = bool(subjects & {s for s, _, _ in self._subjects(r)}) and norm_value(r.content) == val
            if same:
                writers.add(r.writer)
        return writers

    def promote(self, record_id: str, to_scope: str, actor: Actor, reason: str, min_writers: int = 2,
                min_trust: Optional[float] = None, force: bool = False) -> Record:
        """Copy a record outward to ``to_scope``.

        Allowed when ``min_writers`` independent writers claim the same thing,
        or, if ``min_trust`` is given, when the record's trust is at least
        that (or with ``force``). The trust path is opt-in because an
        engine's trust starts at the writer's own ``confidence`` (1.0 by
        default), which is a claim, not evidence; pass ``min_trust`` when the
        records were written with honest confidences. The
        copy is a new record with ``parents=(orig,)`` and
        ``source={"promoted_from": orig, ...}``. A keyed copy is written by
        CAS; if the outer scope already holds the same value the existing
        head is returned, and if it holds a different value
        :class:`PromotionConflict` is raised (flag it, don't overwrite)."""
        rec = self.engine.get(record_id)
        if rec is None:
            raise KeyError(record_id)
        if _depth(to_scope) <= _depth(rec.scope):
            raise ValueError(f"{to_scope} is not outside {rec.scope}")
        writers = self.corroboration(rec)
        trust = self.engine.trust(rec.id)
        if not force and len(writers) < min_writers and (min_trust is None or trust < min_trust):
            raise NotCorroborated(f"{record_id}: {len(writers)} writer(s), trust {trust:.2f}")
        expected = None
        if rec.key is not None:
            cur = self.engine.head(to_scope, rec.key)
            if cur is not None:
                if norm_value(cur.content) == norm_value(rec.content):
                    return cur
                if rec.merge is None:
                    raise PromotionConflict(f"{to_scope}/{rec.key} holds a different value", cur)
            if rec.merge is None:
                expected = 0          # CAS: the key must still be absent (CRDT keys merge instead)
        return self.engine.remember(
            actor, to_scope, rec.kind, rec.content, key=rec.key, expected=expected,
            merge=rec.merge if rec.key is not None else None, parents=(rec.id,), links=rec.links,
            entities=rec.entities, importance=rec.importance, confidence=rec.confidence,
            source={"promoted_from": rec.id, "from_scope": rec.scope, "reason": reason,
                    "writers": sorted(writers)[:16], "trust": round(trust, 3)})

    def auto_promote(self, scope: str, actor: Actor, to_scope: Optional[str] = None, min_writers: int = 2,
                     min_trust: Optional[float] = None, kinds: Sequence[str] = ("semantic", "procedural"),
                     limit: int = 100) -> dict:
        """Promote every corroborated head of ``scope`` (default target: its
        parent). Returns ``{"promoted": [Record], "conflicts": [Record],
        "skipped": int}``; a conflict (the target already holds another value)
        is flagged with :meth:`flag` in the target scope, never overwritten.
        Cost: one corroboration scan per candidate, so keep ``limit`` modest."""
        target = to_scope or self.parent(scope)
        if target is None:
            raise ValueError(f"no parent known for {scope}")
        out: dict[str, Any] = {"promoted": [], "conflicts": [], "skipped": 0}
        for r in self.engine.scan(scope, kinds=list(kinds)):
            if r.scope != scope or r.tombstone or (isinstance(r.source, dict) and "promoted_from" in r.source):
                continue
            if len(out["promoted"]) >= limit:
                break
            try:
                before = self.engine.head(target, r.key) if r.key else None
                p = self.promote(r.id, target, actor, reason=f"auto: corroborated in {scope}",
                                 min_writers=min_writers, min_trust=min_trust)
                if before is None or before.id != p.id:
                    out["promoted"].append(p)
                else:
                    out["skipped"] += 1
            except NotCorroborated:
                out["skipped"] += 1
            except PromotionConflict as e:
                out["conflicts"].append(e.current)
                cur = e.current
                self.flag({"subject": r.key, "entity": None, "records": [r.id, cur.id],
                           "values": [value_of(r.content), value_of(cur.content)],
                           "writers": sorted({r.writer, cur.writer}), "scopes": sorted({r.scope, cur.scope})},
                          actor, into_scope=target)
        return out
