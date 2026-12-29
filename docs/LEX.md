# Lex: shared business definitions for agents

Lex is the Polis layer that makes many agents use **the same business
definitions**: what "eligible input tax credit" means, how an invoice number
is normalised, when a late filing counts. It is the answer to the problem
Databricks' Unity Ontology addresses, built on the Polis guarantees:
versioned memory, fenced writes, a verifier gate and agent CVs.

## How it differs from Unity Ontology

Unity Ontology, as Databricks describes it in its announcement (Dec 2026),
stores knowledge as **Pages** (governed, Markdown) and **Ontology Snippets**
(learned "bronze" knowledge), ranks them with OntoRank, and gives agents
three MCP tools: search, submit feedback, create a draft page for a steward
to review. The announcement does not describe versioning, a formal lineage
graph, a schema for rules, or how clashing definitions are detected.

| | Unity Ontology (as announced) | Polis Lex |
|---|---|---|
| What a definition is | Markdown page, metric views | typed record: term, concept, relation, function, metric, rule, fact, with an **executable** spec in a safe expression language |
| Is it correct? | a steward reads it | it carries **test examples** that must pass before review; the same expression runs in agents and in the verifier |
| Versions | draft and published | every version immutable, history, **as-of reads**, tasks **pin** the version they used |
| Two agents disagree | not described | **evidence-based conflicts**: both definitions run on the same sample data and the report shows where answers differ |
| Feedback | "was it useful" signal | **outcome scores**: a definition gains or loses score when tasks that pinned it pass or fail the verifier |
| Who proposed it | top contributors | proposals land on the proposer's **CV**; the verifier-written track record weighs future proposals |
| A definition changes | not described | **impact analysis**: which tasks used the old version, which definitions depend on it, which sample answers change; optionally reopen those tasks |
| Concurrent edits | not described | compare-and-set versions, so two agents can never silently overwrite each other |
| Trust | learned vs governed | learned → verified (passed automatic checks) → governed (human steward); agents can never approve |
| Access | MCP tools, API | tools for Polis agents, the same tools over a stdio **MCP server** for any outside agent, CLI, Python API |

## Model (`polis/lex/model.py`)

`Definition(key "domain/name", kind, title, spec, body, synonyms, examples,
sources, depends_on, tier, status, version, author, reviewed_by,
created_at, meta)`. Kinds and their `spec` fields are in `SPEC_FIELDS`.
Tiers: `learned`, `verified`, `governed`. Statuses: `draft`, `proposed`,
`active`, `rejected`, `deprecated`. One key has at most one `active`
version at a time.

## The expression language (`polis/lex/expr.py`)

A safe subset of Python expressions parsed with `ast` (no `eval`):
literals, names bound in the environment, `a.b` reads a dict key, `a[i]`,
arithmetic, comparisons, `and/or/not`, `x if c else y`, list/generator
comprehensions with `if`, and calls to a fixed set of functions:
`sum count min max avg abs round len int float str lower upper strip
replace startswith endswith contains matches(s, regex) re_sub(pattern, repl, s)
coalesce(a, b, ...) any all sorted distinct get(d, key, default) days_between(a, b)`
and `use("domain/name", *args)`, which evaluates another definition at its
pinned version (that is how `depends_on` is found). No attribute starting
with `_`, no imports, no lambdas, a step limit and a size limit.

API: `parse(src) -> Expr` (raises `ExprError`), `Expr.names`, `Expr.uses`,
`Expr.evaluate(env, resolver=None, max_steps=100_000)`; module function
`evaluate(src, env, resolver=None)`.

`polis/lex/runtime.py`: `evaluate_definition(defn, env, resolver=None)`
(function: env holds the params; metric: env has `rows` and params; rule:
env has `row` and params, returns bool; fact: returns `spec["value"]`;
term/concept/relation: not evaluable, raises `ExprError`),
`run_examples(defn, resolver=None) -> list[ExampleResult]`,
`compare(a, b, samples, resolver=None) -> Disagreement`.

## Store (`polis/lex/store.py`, `polis/lex/search.py`)

`LexStore(store: polis.store.Store)` keeps definitions in the Polis SQLite
database (tables `lex_*`), so they share its durability.

* `put(defn, expected_version, actor) -> Definition`: compare-and-set on the
  key's latest version (0 for a new key); assigns `version`, `created_at`;
  versions are immutable; raises `polis.memory.Conflict` on a mismatch.
* `get(key, version=None, as_of=None, status="active") -> Definition | None`,
  `latest(key)` (any status), `history(key)`,
  `set_state(key, version, status=None, tier=None, actor="", note="")`
  (lifecycle, logged in an append-only review log; activating a version
  deprecates the previously active one), `reviews(key)`.
* `list(domain=None, kind=None, tier=None, status=None)` latest per key.
* `search(query, k=10, domain=None, kinds=None, min_tier=None,
  include_inactive=False) -> list[tuple[Definition, float]]`: BM25 over key,
  title, synonyms and body, boosted by tier and by outcome score.
* Usage and outcomes: `record_use(task_id, agent_id, key, version,
  purpose="")`, `uses(key=None, version=None, task_id=None)`,
  `record_outcome(task_id, passed)` (scores every key@version the task used),
  `record_feedback(key, version, agent_id, useful, note)`,
  `scores(key, version=None) -> {"uses", "passed", "failed", "useful", "not_useful", "score"}`.
* `pins(keys) -> {key: active version}`, `resolver(pins=None)` returning a
  callable for `use(...)`, `lineage(key, version=None)`,
  `export(domain=None) -> dict`, `import_(data, actor, status, tier) -> int`.

## Governance (`polis/lex/governance.py`)

`Governance(lex: LexStore, samples=None, board=None, cv=None, policy=None)`
where `samples(defn) -> list[dict]` supplies sample environments for
evidence (e.g. real rows from the data).

* `propose(defn, author, expected_version=None, rationale="") -> CheckReport`:
  writes a `proposed`/`learned` version and runs `auto_check`; passing
  checks raise its tier to `verified`.
* `auto_check(key, version) -> CheckReport`: spec shape for the kind,
  expressions parse, `depends_on` exist and are active, examples pass,
  conflicts with the active version of the same key and with active
  definitions sharing a synonym (evidence on samples).
* `queue(domain=None)`: every proposal waiting for a steward, including
  competing proposals for the same key, each with its check report.
* `approve(key, version, steward, note="", force=False) -> ImpactReport`:
  only identities or people holding the `lex:steward` capability (people:
  `"human:<name>"`); requires a passing check unless `force`; activates as
  `governed`; the previous active version is deprecated; runs `impact`;
  records the proposal outcome on the proposer's CV (task type
  `lex.proposal`) when a CV is given.
* `reject(key, version, steward, reason)`.
* Policy: kinds whose learned proposals may activate without a steward
  (default: `fact` at tier `learned` only), conflict threshold.
* `impact(key, old_version, new_version, reopen=False) -> ImpactReport`.
* `on_verdict(task_id, passed)`: feed outcomes from the verifier.

## Plugin, tools, MCP (`polis/plugins/lex.py`, `polis/lex/mcp_server.py`)

Service `lex` with `.store`, `.gov` and async wrappers. Tools for agents:
`lex_search`, `lex_get`, `lex_eval`, `lex_propose`, `lex_feedback`,
`lex_lineage`. Every `lex_get` / `lex_eval` during a board task pins the
version: `record_use(task, agent, key, version)` and a journal note, so the
verifier, the impact analysis and the outcome scores know exactly which
definitions a result rests on. A system prompt section lists the governed
definitions most relevant to the agent's task with their pins. Verdicts on
the board feed `on_verdict`. `python -m polis.lex.mcp_server --db PATH`
serves the same tools to outside agents over stdio.

## The GST pack (`polis/lex/packs/gst.py`) and discovery

Seeds the GST reconciliation rules (invoice normalisation, amount and
tax-head matching, late-filing carry-over, ITC totals) as governed
definitions with examples. The GST verifier and the scripted workers use
these definitions, so agents and checker share one source of truth.
`polis/lex/discovery.py` mines learned facts from finished work (for
example a supplier's invoice-number formats and how often it files late)
and proposes them as `learned` definitions.

## Try it

```bash
python -m polis.lex_demo                       # the full story, scripted model, about 3 s
polis --profile gst lex list                   # the governed GST definitions
polis --profile gst lex eval gst/normalise_invoice --input '{"s": "inv/42"}'
polis --profile gst lex search "invoice amount tolerance"
python -m polis.lex.mcp_server --db .polis/polis.db --packs gst   # for outside agents
```

Notes on behaviour: a conflict does not fail a check (a change in meaning is
exactly what a steward decides on), but it stops auto-activation. Examples of
terms, concepts and relations are illustrations and are not run. Facts about
different subjects never count as competing definitions.
