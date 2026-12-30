"""Interests: standing queries that push new memories to the agents that need them.

Pull alone is not enough: an agent cannot ask about a fact it does not know
exists. So an agent registers what it cares about (words, entities, scopes,
kinds) and every new record that matches lands in its inbox.

Why this scales (docs/ENGRAM.md, first principle 2)
---------------------------------------------------
The naive way compares every new record with every interest: N interests x
M records. Instead the interests are indexed *inverted*: term -> interest
ids and entity -> interest ids. A new record looks up only its own terms
and entities, so the work per record is the number of postings it touches
plus one exact check per candidate. Interests that share nothing with the
record cost nothing.

Common words would still make long posting lists (every interest mentioning
"supplier" would be touched by every record mentioning it). The index uses
*prefix filtering* from set-similarity joins to avoid that exactly, with no
loss of matches: an interest with ``n`` terms whose score needs at least
``k`` of them to match is posted only under its ``n - k + 1`` *rarest*
terms. Any record matching ``k`` terms must contain at least one of those
(pigeonhole), so it is still found; records sharing only common terms never
touch it. Rarity is the document frequency among interests. A term that was
rare when early interests registered can become common later, so when a
term's frequency passes ``hot_postings`` (and again each time it doubles)
the interests posted under it are re-posted under their currently rarest
terms; the cost is amortised over the registrations that made it common. Which terms are chosen
only affects speed, never correctness.

Scoring: ``term_score`` is the share of the interest's terms found in the
record; ``entity_score`` the share of its entities. With both, the score is
their mean; with one, that one. A record is delivered when the score is at
least ``min_score`` and the scope and kind filters pass. Records written by
the interested agent itself are not pushed back to it, and the engine's own
bookkeeping records (verifier outcomes, corroborations) are never pushed.

Inboxes are bounded (``inbox_size``): when one is full the oldest delivery
is dropped and counted, so a slow agent cannot grow memory without limit.
Each agent gets a record at most once per inbox even when several of its
interests match.
"""

from __future__ import annotations

import itertools
import math
import queue
import re
import threading
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Iterable, Optional, Sequence

from .model import Record

#: the engine's own bookkeeping records, never pushed (same set as consolidate.SYSTEM_ENTITIES)
SYSTEM_ENTITIES = frozenset({"engram:outcome", "engram:corroboration"})

_WORD = re.compile(r"[a-z0-9][a-z0-9_\-/]*[a-z0-9]|[a-z0-9]")
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in is it its of on or that the this to was were will "
    "with what which who when where how not no yes do does did can could should would".split())


def terms(text: str) -> frozenset[str]:
    """Normalised search terms: lower-case words (``/``, ``-`` and ``_`` kept
    inside a word, so ``gstr-2b`` stays one term), minus stopwords and
    single characters."""
    return frozenset(t for t in _WORD.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS)


@dataclass(frozen=True)
class Interest:
    id: str
    agent_id: str
    query: str
    terms: frozenset
    entities: frozenset
    scopes: Optional[tuple[str, ...]]
    kinds: Optional[frozenset]
    min_score: float
    posted_terms: tuple[str, ...]      # the prefix-filter terms it is indexed under

    def scope_ok(self, scope: str) -> bool:
        """An entry ending in ``:`` is a kind prefix (``"task:"`` = every task);
        any other entry must equal the scope."""
        if self.scopes is None:
            return True
        return any(scope == s or (s.endswith(":") and scope.startswith(s)) for s in self.scopes)


@dataclass(frozen=True)
class Delivery:
    record: Record
    interest_id: str
    score: float


class Inbox:
    """A bounded, thread-safe queue of deliveries for one agent."""

    def __init__(self, agent_id: str, maxlen: int):
        self.agent_id = agent_id
        self.maxlen = maxlen
        self._q: deque[Delivery] = deque()
        self._seen: set[str] = set()       # record ids currently queued (one delivery per record)
        self._lock = threading.Lock()
        self.delivered = 0
        self.dropped = 0

    def put(self, d: Delivery) -> bool:
        with self._lock:
            if d.record.id in self._seen:
                return False
            if len(self._q) >= self.maxlen:
                old = self._q.popleft()
                self._seen.discard(old.record.id)
                self.dropped += 1
            self._q.append(d)
            self._seen.add(d.record.id)
            self.delivered += 1
            return True

    def drain(self, max_items: Optional[int] = None) -> list[Delivery]:
        """Take up to ``max_items`` deliveries, oldest first."""
        with self._lock:
            n = len(self._q) if max_items is None else min(max_items, len(self._q))
            out = [self._q.popleft() for _ in range(n)]
            for d in out:
                self._seen.discard(d.record.id)
            return out

    def __len__(self) -> int:
        return len(self._q)


class Interests:
    """Registry of standing queries with an inverted index and per-agent inboxes.

    ``engine`` is optional and only used by :meth:`attach_engine`.
    ``stats`` counts ``postings`` (index entries touched), ``checks``
    (candidate interests scored exactly) and ``records`` seen; their sum
    is the matching cost the scaling test measures.
    """

    def __init__(self, engine: Any = None, inbox_size: int = 1000, default_min_score: float = 0.5,
                 push_own: bool = False, hot_postings: int = 256):
        self.engine = engine
        self.inbox_size = inbox_size
        self.default_min_score = default_min_score
        self.push_own = push_own
        self._interests: dict[str, Interest] = {}
        self._by_term: dict[str, set[str]] = {}
        self._by_entity: dict[str, set[str]] = {}
        self._df: dict[str, int] = {}          # term -> number of interests containing it
        self.hot_postings = hot_postings
        self._rebalanced: dict[str, int] = {}  # term -> its frequency at its last rebalance
        self._inboxes: dict[str, Inbox] = {}
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self.stats = {"records": 0, "postings": 0, "checks": 0, "matches": 0, "rebalances": 0}

    # -- registration --------------------------------------------------------------
    @staticmethod
    def _needed_terms(n: int, min_score: float, has_entities: bool) -> int:
        """Least number of the interest's ``n`` terms a record must contain to
        reach ``min_score`` without any entity match (n + 1 = impossible)."""
        if n == 0:
            return 1
        frac = min_score * 2 if has_entities else min_score      # mean of term and entity score
        if frac > 1:
            return n + 1
        return max(1, math.ceil(frac * n - 1e-9))

    def _rarest(self, ts: frozenset, n: int) -> tuple[str, ...]:
        return tuple(sorted(ts, key=lambda t: (self._df.get(t, 0), t))[:n])

    def _repost(self, iid: str) -> None:
        """Move an interest's postings to its currently rarest terms."""
        it = self._interests[iid]
        new = self._rarest(it.terms, len(it.posted_terms))
        if set(new) == set(it.posted_terms):
            return
        for t in it.posted_terms:
            p = self._by_term.get(t)
            if p is not None:
                p.discard(iid)
                if not p:
                    del self._by_term[t]
        for t in new:
            self._by_term.setdefault(t, set()).add(iid)
        self._interests[iid] = replace(it, posted_terms=new)

    def _maybe_rebalance(self, ts: Iterable[str]) -> None:
        for t in ts:
            df = self._df.get(t, 0)
            if df >= max(self.hot_postings, 2 * self._rebalanced.get(t, 0)):
                self._rebalanced[t] = df
                p = self._by_term.get(t)
                if p:
                    for iid in list(p):
                        self._repost(iid)
                    self.stats["rebalances"] += 1

    def register(self, agent_id: str, query_text: str = "", scopes: Optional[Sequence[str]] = None,
                 kinds: Optional[Sequence[str]] = None, entities: Iterable[str] = (),
                 min_score: Optional[float] = None) -> str:
        """Register a standing query; returns its interest id."""
        ts = terms(query_text)
        ents = frozenset(entities)
        if not ts and not ents:
            raise ValueError("an interest needs at least one term or entity")
        ms = self.default_min_score if min_score is None else float(min_score)
        with self._lock:
            iid = f"i{next(self._ids)}"
            k = self._needed_terms(len(ts), ms, bool(ents))
            prefix_len = max(0, len(ts) - k + 1)
            rarest = self._rarest(ts, prefix_len)
            it = Interest(id=iid, agent_id=agent_id, query=query_text, terms=ts, entities=ents,
                          scopes=tuple(scopes) if scopes is not None else None,
                          kinds=frozenset(kinds) if kinds is not None else None, min_score=ms,
                          posted_terms=tuple(rarest))
            self._interests[iid] = it
            for t in ts:
                self._df[t] = self._df.get(t, 0) + 1
            for t in rarest:
                self._by_term.setdefault(t, set()).add(iid)
            for e in ents:
                self._by_entity.setdefault(e, set()).add(iid)
            self._inboxes.setdefault(agent_id, Inbox(agent_id, self.inbox_size))
            self._maybe_rebalance(ts)          # any of its terms may have become hot
            return iid

    def unregister(self, interest_id: str) -> bool:
        with self._lock:
            it = self._interests.pop(interest_id, None)
            if it is None:
                return False
            for t in it.terms:
                self._df[t] -= 1
                if not self._df[t]:
                    del self._df[t]
            for t in it.posted_terms:
                s = self._by_term.get(t)
                if s is not None:
                    s.discard(interest_id)
                    if not s:
                        del self._by_term[t]
            for e in it.entities:
                s = self._by_entity.get(e)
                if s is not None:
                    s.discard(interest_id)
                    if not s:
                        del self._by_entity[e]
            return True

    def get(self, interest_id: str) -> Optional[Interest]:
        return self._interests.get(interest_id)

    def of(self, agent_id: str) -> list[Interest]:
        return [i for i in self._interests.values() if i.agent_id == agent_id]

    def __len__(self) -> int:
        return len(self._interests)

    def inbox(self, agent_id: str) -> Inbox:
        with self._lock:
            return self._inboxes.setdefault(agent_id, Inbox(agent_id, self.inbox_size))

    # -- matching -------------------------------------------------------------------
    @staticmethod
    def score(it: Interest, rec_terms: frozenset, rec_entities: frozenset) -> float:
        ts = len(it.terms & rec_terms) / len(it.terms) if it.terms else None
        es = len(it.entities & rec_entities) / len(it.entities) if it.entities else None
        if ts is not None and es is not None:
            return (ts + es) / 2
        return ts if ts is not None else (es or 0.0)

    def match(self, record: Record) -> list[tuple[str, str, float]]:
        """``(agent_id, interest_id, score)`` for every interest the record
        satisfies, best first. Does not deliver."""
        if record.tombstone or SYSTEM_ENTITIES.intersection(record.entities):
            return []
        rt = terms(record.text())
        re_ = frozenset(record.entities)
        cands: set[str] = set()
        with self._lock:
            self.stats["records"] += 1
            for t in rt:
                p = self._by_term.get(t)
                if p:
                    self.stats["postings"] += len(p)
                    cands |= p
            for e in re_:
                p = self._by_entity.get(e)
                if p:
                    self.stats["postings"] += len(p)
                    cands |= p
            out = []
            for iid in cands:
                it = self._interests[iid]
                self.stats["checks"] += 1
                if not self.push_own and it.agent_id == record.writer:
                    continue
                if it.kinds is not None and record.kind not in it.kinds:
                    continue
                if not it.scope_ok(record.scope):
                    continue
                s = self.score(it, rt, re_)
                if s >= it.min_score:
                    out.append((it.agent_id, iid, s))
            self.stats["matches"] += len(out)
        out.sort(key=lambda x: (-x[2], x[1]))
        return out

    def on_record(self, record: Record) -> list[tuple[str, str, float]]:
        """Match a new record and push it to each matching agent's inbox
        (once per agent, under its best interest)."""
        hits = self.match(record)
        pushed: set[str] = set()
        for agent_id, iid, s in hits:           # best first, so the first per agent is its best
            if agent_id in pushed:
                continue
            pushed.add(agent_id)
            self.inbox(agent_id).put(Delivery(record, iid, s))
        return hits

    # -- change feeds ------------------------------------------------------------------
    def attach(self, feed: Any, stop: Optional[threading.Event] = None, timeout: float = 0.1,
               max_items: Optional[int] = None) -> int:
        """Feed :meth:`on_record` from a change feed until it ends. ``feed`` is
        anything iterable, or anything with ``.get(timeout=...)`` (such as a
        ``queue.Queue`` from ``engine.subscribe()``). Items may be Records or
        record dicts; ``None`` ends the feed. With a ``.get`` feed the loop
        also ends when ``stop`` is set or, without ``stop``, on the first
        empty wait. Returns the number of records processed."""
        n = 0
        if hasattr(feed, "get") and callable(feed.get) and not isinstance(feed, dict):
            while (stop is None or not stop.is_set()) and (max_items is None or n < max_items):
                try:
                    item = feed.get(timeout=timeout)
                except queue.Empty:
                    if stop is None:
                        break
                    continue
                if item is None:
                    break
                self.on_record(item if isinstance(item, Record) else Record.from_dict(item))
                n += 1
            return n
        for item in feed:
            if item is None or (stop is not None and stop.is_set()) or (max_items is not None and n >= max_items):
                break
            self.on_record(item if isinstance(item, Record) else Record.from_dict(item))
            n += 1
        return n

    def start(self, feed: Any, timeout: float = 0.1) -> tuple[threading.Thread, threading.Event]:
        """Run :meth:`attach` on a daemon thread; set the returned event to stop it."""
        stop = threading.Event()
        th = threading.Thread(target=self.attach, args=(feed, stop, timeout), daemon=True,
                              name="engram-interests")
        th.start()
        return th, stop

    def attach_engine(self, timeout: float = 0.1) -> tuple[threading.Thread, threading.Event]:
        """Subscribe to ``self.engine``'s change feed (``engine.subscribe()``) on a thread."""
        if self.engine is None or not hasattr(self.engine, "subscribe"):
            raise RuntimeError("engine has no subscribe()")
        return self.start(self.engine.subscribe(), timeout)
