"""Lex governance: how a definition earns trust.

A definition moves through three tiers (docs/LEX.md, "Governance"):

* ``learned``: an agent (or discovery) proposed it;
* ``verified``: it passed the automatic checks: its spec has the right shape
  for its kind, its expressions parse, everything it ``use``s is active and
  acyclic, and its own test examples pass;
* ``governed``: a human steward (``"human:<name>"``) or an identity holding
  the ``lex:steward`` capability approved it. Model agents never hold that
  capability, so an agent can never approve its own (or anyone's) proposal.

Conflicts are found from evidence, not by reading prose: the proposal and the
definition it might clash with (the active version of the same key, or an
active definition of the same kind sharing a synonym or title) are run on the
same sample inputs, and the report counts where their answers differ.

Approving a new version runs an impact analysis: which definitions depend on
the key, which board tasks pinned the old version, which sample answers
change; optionally the finished tasks are reopened for re-verification.
Proposal outcomes are written to the proposer's CV (task type
``lex.proposal``) through a verifier session, since only the verifier writes
CVs.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Union

from .model import (KINDS, SPEC_FIELDS, CheckReport, Definition, Disagreement, ImpactReport)

STEWARD_CAP = "lex:steward"
PROPOSAL_TASK_TYPE = "lex.proposal"
EVALUABLE = ("function", "metric", "rule", "fact")
NEED_EXAMPLES = ("function", "metric", "rule")
GOV_ACTOR = "lex:governance"

# Required ``spec`` fields per kind: every SPEC_FIELDS entry not marked optional.
REQUIRED_FIELDS = {kind: tuple(f for f, d in fields.items() if "(optional" not in d)
                   for kind, fields in SPEC_FIELDS.items()}


class GovernanceError(Exception):
    """A governance step that the rules refuse (other than a permission)."""


# -- runtime indirection (tests may replace these) ----------------------------

def _parse(src: str) -> Any:
    from .expr import parse
    return parse(src)


def _run_examples(defn: Definition, resolver: Any = None) -> list:
    from .runtime import run_examples
    return run_examples(defn, resolver=resolver)


def _compare(a: Definition, b: Definition, samples: list[dict], resolver: Any = None) -> Disagreement:
    from .runtime import compare
    return compare(a, b, samples, resolver=resolver)


def _derive_depends_on(defn: Definition) -> list[str]:
    try:
        from .runtime import derive_depends_on
    except ImportError:  # pragma: no cover - runtime without the helper
        derive_depends_on = None
    if derive_depends_on is not None:
        return list(derive_depends_on(defn))
    return sorted(_uses(defn))


def _uses(defn: Definition) -> set[str]:
    """Keys the definition's expressions call through ``use(...)``."""
    out: set[str] = set()
    for _, src in _expressions(defn):
        try:
            out |= set(getattr(_parse(src), "uses", ()) or ())
        except Exception:
            pass
    return out


def _expressions(defn: Definition) -> list[tuple[str, str]]:
    spec = defn.spec if isinstance(defn.spec, dict) else {}
    return [(f, spec[f]) for f in ("expr",) if f in spec and isinstance(spec[f], str)]


# -- policy -------------------------------------------------------------------

@dataclass
class GovernancePolicy:
    """What may happen without a steward.

    ``auto_activate``: (kind, tier) pairs whose passing proposals become
    active at once (the tier is the proposal's tier, ``learned``).
    ``conflict_rate_block``: a disagreement rate above this is a conflict
    that needs a steward decision (0.0: any disagreement).
    """
    auto_activate: tuple = (("fact", "learned"),)
    conflict_rate_block: float = 0.0
    max_samples: int = 200
    steward_prefix: str = "human:"


Steward = Union[str, Any]  # "human:<name>" or a polis identity Session/Principal


class Governance:
    """Proposal, checks, stewardship and impact for a :class:`LexStore`."""

    def __init__(self, lex: Any, samples: Optional[Callable[[Definition], list[dict]]] = None,
                 board: Any = None, cv: Any = None, policy: Optional[GovernancePolicy] = None,
                 verifier: Any = None, verifier_session: Any = None):
        self.lex = lex
        self.samples = samples
        self.board = board
        self.cv = cv
        self.policy = policy or GovernancePolicy()
        # ``verifier`` may be a polis Verifier (has ``.session``) or a Session.
        sess = verifier_session or verifier
        self.verifier_session = getattr(sess, "session", sess)
        self._reports: dict[tuple[str, int], CheckReport] = {}

    # -- reading helpers ------------------------------------------------------
    def _version(self, key: str, version: int) -> Optional[Definition]:
        for d in self.lex.history(key) or []:
            if d.version == version:
                return d
        return None

    def _active(self, key: str) -> Optional[Definition]:
        return self.lex.get(key)

    def _resolver(self) -> Any:
        try:
            return self.lex.resolver()
        except Exception:
            return None

    # -- proposing ------------------------------------------------------------
    def propose(self, defn: Definition, author: str, expected_version: Optional[int] = None,
                rationale: str = "") -> CheckReport:
        """Write ``defn`` as a ``proposed``/``learned`` version and check it."""
        if defn.kind not in KINDS:  # the store refuses unknown kinds: report, write nothing
            return CheckReport(key=defn.key, version=0, ok=False,
                               errors=[f"unknown kind {defn.kind!r} (expected one of {', '.join(KINDS)})"])
        d = copy.deepcopy(defn)
        try:
            d.depends_on = sorted(set(_derive_depends_on(d)) | set(d.depends_on or []))
        except Exception:
            d.depends_on = list(d.depends_on or [])
        proposal_tier = "learned"
        d.status, d.tier, d.author = "proposed", proposal_tier, author
        d.reviewed_by = []
        d.meta = dict(d.meta or {})
        if rationale:
            prior = d.meta.get("rationale")
            d.meta["rationale"] = f"{prior}\n{rationale}" if prior else rationale
        if expected_version is None:
            latest = self.lex.latest(d.key)
            expected_version = latest.version if latest is not None else 0
        saved = self.lex.put(d, expected_version, author)
        report = self.auto_check(saved.key, saved.version)
        if report.ok:
            self.lex.set_state(saved.key, saved.version, tier="verified", actor=GOV_ACTOR,
                               note="passed automatic checks")
            if (saved.kind, proposal_tier) in tuple(self.policy.auto_activate) and not report.conflicts:
                self.lex.set_state(saved.key, saved.version, status="active", actor=GOV_ACTOR,
                                   note=f"auto-activated by policy ({saved.kind}, {proposal_tier})")
        return report

    # -- checking -------------------------------------------------------------
    def auto_check(self, key: str, version: int) -> CheckReport:
        """Run every automatic check on ``key@version`` and record the report."""
        defn = self._version(key, version)
        if defn is None:
            raise KeyError(f"{key}@{version}")
        rep = CheckReport(key=key, version=version, ok=False)
        err, warn = rep.errors, rep.warnings

        if defn.kind not in KINDS:
            err.append(f"unknown kind {defn.kind!r} (expected one of {', '.join(KINDS)})")
        else:
            err.extend(_spec_errors(defn))

        parsed_ok = True
        uses: set[str] = set()
        for fname, src in _expressions(defn):
            try:
                uses |= set(getattr(_parse(src), "uses", ()) or ())
            except Exception as e:
                parsed_ok = False
                err.append(f"spec.{fname} does not parse: {e}")

        deps = list(defn.depends_on or [])
        for u in sorted(uses - set(deps)):
            err.append(f"uses {u} but depends_on does not list it")
        for dep in deps:
            if dep == key:
                err.append(f"{key} depends on itself")
            elif self._active(dep) is None:
                err.append(f"depends on {dep}, which has no active version")
        cycle = self._cycle(key, deps)
        if cycle:
            err.append("dependency cycle: " + " -> ".join(cycle))

        if defn.kind in NEED_EXAMPLES and not defn.examples:
            err.append("no examples: add at least one example")
        if defn.examples and defn.kind in EVALUABLE and parsed_ok and not err:
            try:
                rep.examples = list(_run_examples(defn, resolver=self._resolver()))
            except Exception as e:
                err.append(f"examples could not run: {e}")
            for r in rep.examples:
                if not r.ok:
                    why = r.error or f"expected {r.expected!r}, got {r.got!r}"
                    err.append(f"example {r.name!r} failed: {why}")

        if not err:
            for other, dis in self._comparisons(defn):
                if dis.total == 0:
                    warn.append(f"could not compare with {other.ref}: no sample both could evaluate")
                elif dis.rate > self.policy.conflict_rate_block:
                    rep.conflicts.append(dis)
                    warn.append(f"conflict with {other.ref}: answers differ on {dis.differ} of "
                                f"{dis.total} samples; needs a steward decision")
                else:
                    warn.append(f"equivalent to {other.ref} on {dis.total} samples")
            for other in self._overlapping(defn):
                if defn.kind not in EVALUABLE:
                    warn.append(f"shares a synonym or title with {other.ref}; check they mean the same")

        rep.ok = not err
        self._reports[(key, version)] = rep
        self._record_report(rep)
        return rep

    def report(self, key: str, version: int) -> CheckReport:
        """The latest check report for ``key@version`` (runs the checks if none)."""
        rep = self._reports.get((key, version))
        return rep if rep is not None else self.auto_check(key, version)

    def _record_report(self, rep: CheckReport) -> None:
        summary = {"check": "ok" if rep.ok else "failed", "errors": rep.errors[:10],
                   "warnings": rep.warnings[:10],
                   "conflicts": [{"other": c.other, "differ": c.differ, "total": c.total}
                                 for c in rep.conflicts]}
        try:
            self.lex.set_state(rep.key, rep.version, actor=GOV_ACTOR,
                               note=json.dumps(summary, sort_keys=True, default=str))
        except Exception:
            pass  # the in-memory report still stands

    def _cycle(self, key: str, deps: Iterable[str]) -> Optional[list[str]]:
        """A path key -> ... -> key through active definitions, if any."""
        stack: list[tuple[str, list[str]]] = [(d, [key, d]) for d in deps if d != key]
        seen: set[str] = set()
        while stack:
            k, path = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            d = self._active(k)
            if d is None:
                continue
            for nxt in d.depends_on or []:
                if nxt == key:
                    return path + [key]
                stack.append((nxt, path + [nxt]))
        return None

    # -- conflicts --------------------------------------------------------------
    def _overlapping(self, defn: Definition) -> list[Definition]:
        names = {n.strip().lower() for n in [defn.title, *(defn.synonyms or [])] if n and n.strip()}
        out = []
        for other in self.lex.list(kind=defn.kind, status="active") or []:
            if other.key == defn.key or other.status != "active":
                continue
            if defn.kind == "fact" and (other.spec or {}).get("subject") != (defn.spec or {}).get("subject"):
                continue  # facts about different subjects never compete, whatever their titles
            theirs = {n.strip().lower() for n in [other.title, *(other.synonyms or [])] if n and n.strip()}
            if names & theirs:
                out.append(other)
        return out

    def _candidates(self, defn: Definition) -> list[Definition]:
        out = []
        same = self._active(defn.key)
        if same is not None and same.version != defn.version:
            out.append(same)
        out.extend(self._overlapping(defn))
        return out

    def _samples_for(self, *defs: Definition) -> list[dict]:
        out: list[dict] = []
        seen: set[str] = set()

        def add(env: Any) -> None:
            if not isinstance(env, dict):
                return
            h = json.dumps(env, sort_keys=True, default=str)
            if h not in seen:
                seen.add(h)
                out.append(env)

        if self.samples is not None and defs:
            try:
                for env in self.samples(defs[0]) or []:
                    add(env)
            except Exception:
                pass
        for d in defs:
            for ex in d.examples or []:
                add(ex.input)
        if not out and defs and defs[0].kind == "fact":
            out.append({})  # a fact needs no input; one empty sample compares the values
        return out[: self.policy.max_samples]

    def _comparisons(self, defn: Definition) -> list[tuple[Definition, Disagreement]]:
        if defn.kind not in EVALUABLE:
            return []
        out = []
        resolver = self._resolver()
        for other in self._candidates(defn):
            if other.kind != defn.kind:
                continue
            samples = self._samples_for(defn, other)
            try:
                dis = _compare(defn, other, samples, resolver=resolver)
            except Exception as e:  # treat as "could not compare"
                dis = Disagreement(other=other.ref, total=0, differ=0,
                                   examples=[{"error": f"{type(e).__name__}: {e}"}])
            out.append((other, dis))
        return out

    def conflicts(self, defn: Definition) -> list[Disagreement]:
        """Disagreements of ``defn`` with active definitions it may clash with,
        above the policy's threshold."""
        return [d for _, d in self._comparisons(defn)
                if d.total and d.rate > self.policy.conflict_rate_block]

    # -- the steward's queue --------------------------------------------------
    def queue(self, domain: Optional[str] = None) -> list[dict]:
        """Proposals waiting for a steward, each with its check report."""
        out = []
        keys = {d.key for d in self.lex.list(domain=domain) or []}
        for key in sorted(keys):
            # every waiting version, not only the newest: competing proposals
            # for one key are reviewed side by side
            for d in self.lex.history(key) or []:
                if d.status == "proposed":
                    out.append({"definition": d, "report": self.report(d.key, d.version)})
        return out

    def _steward_id(self, steward: Steward) -> str:
        if isinstance(steward, str):
            p = self.policy.steward_prefix
            if steward.startswith(p) and len(steward) > len(p):
                return steward
            raise PermissionError(f"{steward!r} is not a steward (people are {p!r}<name>; agents need "
                                  f"an identity with {STEWARD_CAP})")
        caps = getattr(steward, "caps", None)
        agent_id = getattr(steward, "agent_id", None)
        if caps is None or agent_id is None:
            raise PermissionError(f"{steward!r} is not a steward")
        from ..identity import has_cap
        if not has_cap(caps, STEWARD_CAP):
            raise PermissionError(f"{agent_id} lacks the {STEWARD_CAP} capability")
        registry = getattr(self.cv, "registry", None) or getattr(self.board, "registry", None)
        if registry is not None:
            from ..identity import IdentityError, check_current
            try:
                with registry.store.tx() as c:
                    row = check_current(registry.store, c, steward)
                    stored = json.loads(row["caps"])
            except IdentityError as e:
                raise PermissionError(str(e)) from None
            if not has_cap(stored, STEWARD_CAP):
                raise PermissionError(f"{agent_id} lacks the {STEWARD_CAP} capability")
        return agent_id

    def _pending(self, key: str, version: int) -> Definition:
        d = self._version(key, version)
        if d is None:
            raise KeyError(f"{key}@{version}")
        if d.status not in ("proposed", "draft"):
            raise GovernanceError(f"{d.ref} is {d.status}, not a proposal")
        return d

    def approve(self, key: str, version: int, steward: Steward, note: str = "",
                force: bool = False) -> ImpactReport:
        """Activate a proposal as ``governed``; returns the impact of the change."""
        who = self._steward_id(steward)
        d = self._pending(key, version)
        rep = self.report(key, version)
        if not rep.ok and not force:
            raise GovernanceError(f"{d.ref} failed its checks: " + "; ".join(rep.errors[:5]))
        prev = self._active(key)
        text = note or "approved"
        if rep.conflicts:
            text += " (over conflicts: " + ", ".join(c.other for c in rep.conflicts) + ")"
        if not rep.ok:
            text += " (forced past failing checks)"
        self.lex.set_state(key, version, status="active", tier="governed", actor=who, note=text)
        old = prev.version if prev is not None and prev.version != version else 0
        impact = self.impact(key, old, version)
        self._record_cv(d.author, "pass")
        return impact

    def reject(self, key: str, version: int, steward: Steward, reason: str = "") -> Definition:
        """Reject a proposal; the proposer's CV records a failed proposal."""
        who = self._steward_id(steward)
        d = self._pending(key, version)
        self.lex.set_state(key, version, status="rejected", actor=who, note=reason or "rejected")
        self._record_cv(d.author, "fail")
        return self._version(key, version) or d

    def _record_cv(self, author: str, outcome: str) -> bool:
        if self.cv is None or self.verifier_session is None or not author:
            return False
        if author.startswith(self.policy.steward_prefix):
            return False
        registry = getattr(self.cv, "registry", None)
        if registry is not None and registry.get(author) is None:
            return False  # not a polis identity
        with self.cv.store.tx() as c:
            self.cv.record(c, self.verifier_session, author, None, PROPOSAL_TASK_TYPE, outcome, 0)
        return True

    def reviewed_by(self, key: str, version: int) -> list[str]:
        """Stewards who approved or rejected ``key@version``, from the review
        log (stored versions are immutable, so ``Definition.reviewed_by`` is
        not rewritten on approval)."""
        out: list[str] = []
        for r in self.lex.reviews(key) or []:
            if r.get("version") != version or r.get("actor") in ("", GOV_ACTOR, None):
                continue
            if (r.get("status"), r.get("tier")) == ("active", "governed") or r.get("status") == "rejected":
                if r["actor"] not in out:
                    out.append(r["actor"])
        return out

    # -- impact -----------------------------------------------------------------
    def impact(self, key: str, old_version: int, new_version: int, reopen: bool = False) -> ImpactReport:
        """What changes when ``key`` moves from ``old_version`` to ``new_version``."""
        rep = ImpactReport(key=key, old_version=old_version, new_version=new_version)
        for d in self.lex.list(status="active") or []:
            if d.key != key and key in (d.depends_on or []):
                rep.dependants.append(d.ref)
        if old_version:
            seen: set[str] = set()
            for u in self.lex.uses(key=key, version=old_version) or []:
                tid = _task_id(u)
                if tid and tid not in seen:
                    seen.add(tid)
                    rep.tasks.append(tid)
            old, new = self._version(key, old_version), self._version(key, new_version)
            if old is not None and new is not None and new.kind in EVALUABLE and old.kind == new.kind:
                try:
                    rep.changed_samples = _compare(new, old, self._samples_for(new, old),
                                                   resolver=self._resolver())
                except Exception:
                    rep.changed_samples = None
        if reopen and self.board is not None:
            rep.reopened = self._reopen(rep.tasks, key, old_version, new_version)
        return rep

    def _reopen(self, task_ids: list[str], key: str, old_version: int, new_version: int) -> list[str]:
        board = self.board
        out: list[str] = []
        with board.store.tx() as c:
            now = board.store.now()
            for tid in task_ids:
                row = c.execute("SELECT state FROM tasks WHERE task_id=?", (tid,)).fetchone()
                if row is None or row["state"] != "done":
                    continue
                board._reopen(c, tid, now)
                board.store.event(c, "lex_reopened", None, None, tid, None, key=key,
                                  old_version=old_version, new_version=new_version)
                out.append(tid)
        return out

    # -- outcomes ---------------------------------------------------------------
    def on_verdict(self, task_id: str, passed: bool) -> Any:
        """Feed a verifier verdict into the scores of every definition the task used."""
        return self.lex.record_outcome(task_id, passed)


def _task_id(use: Any) -> Optional[str]:
    if isinstance(use, str):
        return use
    if isinstance(use, dict):
        return use.get("task_id")
    if isinstance(use, (tuple, list)) and use:
        return use[0]
    return getattr(use, "task_id", None)


def _spec_errors(defn: Definition) -> list[str]:
    spec = defn.spec
    if not isinstance(spec, dict):
        return ["spec must be an object"]
    errs = [f"spec is missing {f!r} for a {defn.kind}" for f in REQUIRED_FIELDS.get(defn.kind, ())
            if f not in spec]

    def str_list(f: str) -> None:
        v = spec.get(f)
        if v is not None and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            errs.append(f"spec.{f} must be a list of strings")

    if "expr" in spec and not isinstance(spec["expr"], str):
        errs.append("spec.expr must be a string")
    str_list("params")
    if defn.kind == "rule" and "severity" in spec and spec["severity"] not in ("error", "warn"):
        errs.append("spec.severity must be 'error' or 'warn'")
    if defn.kind == "relation" and "cardinality" in spec and spec["cardinality"] not in ("1:1", "1:n", "n:n"):
        errs.append("spec.cardinality must be '1:1', '1:n' or 'n:n'")
    if defn.kind == "concept":
        if "attributes" in spec and not isinstance(spec["attributes"], dict):
            errs.append("spec.attributes must be an object of name -> type")
        str_list("key")
    if defn.kind == "term" and "meaning" in spec and not (isinstance(spec["meaning"], str) and spec["meaning"].strip()):
        errs.append("spec.meaning must be a non-empty string")
    return errs
