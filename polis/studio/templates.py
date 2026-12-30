"""Starter templates for Polis Studio's flow builder.

Each template is a complete flow a business user can open, connect a model
to, and run. Model refs are left empty (``""``): ``needs`` says what kind of
model to connect, and validation asks for the model on every Agent and Swarm
step until one is chosen (or the flow's ``settings.default_model`` is set).

The six templates cover the shapes people ask for first: a swarm checked by
a governed business rule and signed off by a person (finance), parallel
research merged into one brief, routing by category (support), a review
with a human gate (legal), enrichment at scale that feeds team memory
(sales), and a digest written from team memory (operations).
"""

from __future__ import annotations

import copy
from typing import Any, Optional

from .types import Template

__all__ = ["TEMPLATES", "templates", "get_template"]


def _node(id: str, type: str, label: str, col: int, row: float = 0, **config: Any) -> dict:
    return {"id": id, "type": type, "label": label, "position": {"x": 80 + col * 300, "y": 120 + row * 160},
            "config": config}


def _edge(source: str, target: str, handle: Optional[str] = None) -> dict:
    return {"id": f"e_{source}_{handle or 'out'}_{target}", "source": source, "target": target,
            "source_handle": handle, "target_handle": None}


def _agent(**kw: Any) -> dict:
    """Agent config with the builder's defaults."""
    cfg = {"model": "", "instructions": "", "tools": [], "max_steps": 8, "temperature": 0.2,
           "memory": {"read": ["run", "team"], "write": "run", "recall_budget": 1200}}
    cfg.update(kw)
    return cfg


_INVOICE = Template(
    id="invoice-reconciliation",
    name="Invoice reconciliation swarm",
    category="finance",
    description=("One agent per supplier reconciles the purchase register against GSTR-2B, the shared "
                 "GST rule checks every supplier's totals tie out, and finance signs off before filing."),
    needs=["a fast, low-cost model that supports tools (it runs once per supplier)",
           "the GST rule pack in Lex (loaded by default)"],
    flow={
        "name": "Invoice reconciliation swarm",
        "description": "Reconcile every supplier for a return period, check the totals, get sign-off.",
        "settings": {"memory_team": "finance", "max_agents": 2000, "budget_usd": 25},
        "nodes": [
            _node("suppliers", "input", "Suppliers and period", 0,
                  fields=[{"name": "suppliers", "label": "Suppliers (a JSON list, one entry per supplier)",
                           "type": "json", "required": True},
                          {"name": "period", "label": "Return period, e.g. 2026-11", "type": "text",
                           "required": True}]),
            _node("reconcile", "swarm", "Reconcile each supplier", 1, **_agent(
                instructions=("You reconcile one supplier's purchase register against GSTR-2B for "
                              "{{input.period}}. Use the shared GST definitions (gst/classify, gst/itc_now, "
                              "gst/itc_held) instead of your own rules. Answer with JSON only: "
                              '{"gstin": "...", "itc_now": 0.0, "itc_held": 0.0, "register_total": 0.0, '
                              '"notes": "..."}'),
                tools=["lex_search", "lex_get", "lex_eval"],
                over="{{input.suppliers}}", concurrency=32, max_agents=2000, reduce="list")),
            _node("tie_out", "rule", "Totals tie out", 2, definition="gst/totals_tie_out",
                  input="{{reconcile.output}}"),
            _node("signoff", "approval", "Finance sign-off", 3,
                  message=("{{tie_out.output.passed}} of {{tie_out.output.total}} suppliers tie out for "
                           "{{input.period}}. Approve to mark the reconciliation ready for filing.")),
            _node("result", "output", "Reconciliation", 4, template="{{reconcile.output}}"),
        ],
        "edges": [_edge("suppliers", "reconcile"), _edge("reconcile", "tie_out"),
                  _edge("tie_out", "signoff"), _edge("signoff", "result")],
    },
)

_RESEARCH = Template(
    id="research-brief",
    name="Research brief",
    category="research",
    description=("Three agents research a topic from different angles at the same time (market, "
                 "technology, risks); an editor merges them into one brief."),
    needs=["a model with good writing (for the editor)", "any capable model for the three researchers"],
    flow={
        "name": "Research brief",
        "description": "Parallel research from three angles, merged into one brief.",
        "settings": {"memory_team": "research", "budget_usd": 5},
        "nodes": [
            _node("topic", "input", "Topic", 0,
                  fields=[{"name": "topic", "label": "Topic", "type": "text", "required": True},
                          {"name": "audience", "label": "Who the brief is for", "type": "text",
                           "required": False}]),
            _node("market", "agent", "Market view", 1, -1, **_agent(
                instructions="Research the market side of the topic: who buys, who sells, size and trends.",
                prompt="Topic: {{input.topic}}")),
            _node("technology", "agent", "Technology view", 1, 0, **_agent(
                instructions="Research the technology side of the topic: how it works and what is changing.",
                prompt="Topic: {{input.topic}}")),
            _node("risks", "agent", "Risks view", 1, 1, **_agent(
                instructions="Research the risks: regulation, competition, what could go wrong.",
                prompt="Topic: {{input.topic}}")),
            _node("editor", "agent", "Editor", 2, **_agent(
                instructions=("Merge the three research notes into one brief of at most one page for "
                              "{{input.audience}}: a summary, then market, technology and risks, then open "
                              "questions."),
                memory={"read": ["team"], "write": "team", "recall_budget": 1200})),
            _node("brief", "output", "Brief", 3, template="{{editor.output}}"),
        ],
        "edges": [_edge("topic", "market"), _edge("topic", "technology"), _edge("topic", "risks"),
                  _edge("market", "editor"), _edge("technology", "editor"), _edge("risks", "editor"),
                  _edge("editor", "brief")],
    },
)

_TRIAGE = Template(
    id="support-triage",
    name="Support ticket triage",
    category="support",
    description=("An agent reads the ticket and names its category; a router sends it to a billing, "
                 "technical or general specialist, who drafts the reply."),
    needs=["a small, fast model for classification", "a model with good writing for the replies"],
    flow={
        "name": "Support ticket triage",
        "description": "Classify a ticket and route it to the right specialist.",
        "settings": {"memory_team": "support", "budget_usd": 2},
        "nodes": [
            _node("ticket", "input", "Ticket", 0,
                  fields=[{"name": "ticket", "label": "Ticket text", "type": "text", "required": True},
                          {"name": "customer", "label": "Customer", "type": "text", "required": False}]),
            _node("classify", "agent", "Classify", 1, **_agent(
                instructions=("Read the support ticket and answer with exactly one word: billing, technical "
                              "or other."),
                prompt="{{input.ticket}}", max_steps=2)),
            _node("route", "router", "By category", 2,
                  routes=[{"handle": "billing", "when": 'contains(lower(input), "billing")'},
                          {"handle": "technical", "when": 'contains(lower(input), "technical")'}],
                  default="else"),
            _node("billing", "agent", "Billing specialist", 3, -1, **_agent(
                instructions="You handle billing questions. Draft a short, friendly reply that solves the issue.",
                prompt="Customer: {{input.customer}}\n\n{{input.ticket}}")),
            _node("technical", "agent", "Technical specialist", 3, 0, **_agent(
                instructions="You handle technical problems. Draft a reply with clear steps to fix the issue.",
                prompt="Customer: {{input.customer}}\n\n{{input.ticket}}")),
            _node("general", "agent", "General support", 3, 1, **_agent(
                instructions="You handle everything else. Draft a short, helpful reply.",
                prompt="Customer: {{input.customer}}\n\n{{input.ticket}}")),
            _node("reply", "output", "Draft reply", 4, template=""),
        ],
        "edges": [_edge("ticket", "classify"), _edge("classify", "route"),
                  _edge("route", "billing", "billing"), _edge("route", "technical", "technical"),
                  _edge("route", "general", "else"),
                  _edge("billing", "reply"), _edge("technical", "reply"), _edge("general", "reply")],
    },
)

_CONTRACT = Template(
    id="contract-review",
    name="Contract review with sign-off",
    category="legal",
    description=("An agent reviews a contract against your playbook and lists the risky clauses; a "
                 "person from legal approves or rejects the review before it goes out."),
    needs=["a strong reasoning model with a long context window"],
    flow={
        "name": "Contract review with sign-off",
        "description": "Review a contract, then wait for legal to sign off.",
        "settings": {"memory_team": "legal", "budget_usd": 3},
        "nodes": [
            _node("contract", "input", "Contract", 0,
                  fields=[{"name": "contract", "label": "Contract text", "type": "text", "required": True},
                          {"name": "counterparty", "label": "Counterparty", "type": "text", "required": False}]),
            _node("review", "agent", "Review", 1, **_agent(
                instructions=("Review the contract with {{input.counterparty}}. List every clause that is "
                              "unusual or risky (liability, termination, payment, IP, data), say why, and "
                              "suggest a safer wording. End with an overall risk: low, medium or high."),
                prompt="{{input.contract}}",
                memory={"read": ["team"], "write": "team", "recall_budget": 1500})),
            _node("legal", "approval", "Legal sign-off", 2,
                  message="Please check the review of the contract with {{input.counterparty}} before it is sent."),
            _node("approved", "output", "Approved review", 3, template="{{review.output}}"),
        ],
        "edges": [_edge("contract", "review"), _edge("review", "legal"), _edge("legal", "approved")],
    },
)

_LEADS = Template(
    id="lead-enrichment",
    name="Lead enrichment at scale",
    category="sales",
    description=("A swarm enriches every lead in a list (company, size, likely need, next step), one agent "
                 "per lead, and saves what it learns to the sales team's shared memory."),
    needs=["a fast, low-cost model (it runs once per lead)"],
    flow={
        "name": "Lead enrichment at scale",
        "description": "Enrich thousands of leads in parallel and remember the results.",
        "settings": {"memory_team": "sales", "max_agents": 5000, "budget_usd": 50},
        "nodes": [
            _node("leads", "input", "Leads", 0,
                  fields=[{"name": "leads", "label": "Leads (a JSON list of names, emails or companies)",
                           "type": "json", "required": True}]),
            _node("enrich", "swarm", "Enrich each lead", 1, **_agent(
                instructions=("Enrich this lead: company, industry, size, the likely need for our product "
                              "and a suggested next step. Answer with JSON only."),
                prompt="Lead: {{item}}",
                over="{{input.leads}}", concurrency=64, max_agents=5000, reduce="list",
                memory={"read": ["team"], "write": "team", "recall_budget": 600})),
            _node("save", "memory", "Save to team memory", 2, op="remember", scope="team",
                  key="leads/latest-enrichment", value="{{enrich.output}}"),
            _node("enriched", "output", "Enriched leads", 3, template="{{enrich.output}}"),
        ],
        "edges": [_edge("leads", "enrich"), _edge("enrich", "save"), _edge("save", "enriched")],
    },
)

_DIGEST = Template(
    id="weekly-digest",
    name="Weekly team digest",
    category="operations",
    description=("Recalls what the team's agents learned and did this week from shared memory, and an "
                 "agent writes a short digest: wins, open issues, decisions, next week."),
    needs=["a model with good writing"],
    flow={
        "name": "Weekly team digest",
        "description": "Turn the week's team memory into a digest.",
        "settings": {"memory_team": "operations", "budget_usd": 1},
        "nodes": [
            _node("week", "input", "Team and week", 0,
                  fields=[{"name": "team", "label": "Team", "type": "text", "required": True},
                          {"name": "week", "label": "Week, e.g. 2026-W52", "type": "text", "required": True}]),
            _node("recall", "memory", "Recall the week", 1, op="recall", scope="team",
                  query="{{input.team}} work, decisions and open issues in {{input.week}}", budget_tokens=1500),
            _node("writer", "agent", "Write the digest", 2, **_agent(
                instructions=("Write the weekly digest for the {{input.team}} team: wins, open issues, "
                              "decisions and next week, in short bullet points. Use only the notes given."),
                prompt="Notes from team memory for {{input.week}}:\n\n{{recall.output}}",
                memory={"read": [], "write": "team", "recall_budget": 0})),
            _node("digest", "output", "Digest", 3, template="{{writer.output}}"),
        ],
        "edges": [_edge("week", "recall"), _edge("recall", "writer"), _edge("writer", "digest")],
    },
)

TEMPLATES: list[Template] = [_INVOICE, _RESEARCH, _TRIAGE, _CONTRACT, _LEADS, _DIGEST]


def templates() -> list[Template]:
    """Copies of the starter templates (callers may change them freely)."""
    return [copy.deepcopy(t) for t in TEMPLATES]


def get_template(template_id: str) -> Template:
    """A copy of one template; ``KeyError`` for an unknown id."""
    for t in TEMPLATES:
        if t.id == template_id:
            return copy.deepcopy(t)
    raise KeyError(f"template {template_id!r} not found")
