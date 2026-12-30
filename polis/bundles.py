"""The default bundles and profiles.

Rows are loaded in order; later plugins may consume services of earlier
ones. Swap a part with a patch, for example a scripted model for tests::

    Harness.from_profile("headless", patches=[[{"id": "llm", "use": "polis.plugins.llm_scripted"}]])
"""

from __future__ import annotations

CORE = [
    {"id": "settings", "use": "polis.plugins.settings"},       # settings, credentials
    {"id": "cost", "use": "polis.plugins.cost"},               # cost meter
    {"id": "session", "use": "polis.plugins.session"},         # sessions (event log)
    {"id": "system_prompt", "use": "polis.plugins.system_prompt"},
    {"id": "sandbox", "use": "polis.plugins.sandbox"},
    {"id": "approval", "use": "polis.plugins.approval"},
    {"id": "tools", "use": "polis.plugins.tools"},             # registry + guarded pipeline
    {"id": "guard", "use": "polis.plugins.guard"},             # loop hygiene, timeouts, budgets
    {"id": "compaction", "use": "polis.plugins.compaction"},   # token meter, compaction, spill
    {"id": "llm", "use": "polis.plugins.llm_openai"},          # DeepSeek / OpenAI-compatible
    {"id": "agent_loop", "use": "polis.plugins.agent_loop"},   # agents
    {"id": "subagents", "use": "polis.plugins.subagents"},     # spawn, fan_out, task tools
]

TOOLS = [
    {"id": "tool_fs", "use": "polis.plugins.tool_fs"},
    {"id": "tool_shell", "use": "polis.plugins.tool_shell"},
    {"id": "tool_web", "use": "polis.plugins.tool_web"},
    {"id": "tool_todo", "use": "polis.plugins.tool_todo"},
    {"id": "skills", "use": "polis.plugins.skills"},
    {"id": "hooks", "use": "polis.plugins.hooks"},
    {"id": "mcp", "use": "polis.plugins.mcp"},
]

POLIS = [
    {"id": "polis_core", "use": "polis.plugins.polis_core"},   # board, memory, journal, CV, verifier
    {"id": "engram", "use": "polis.plugins.engram"},           # collective agent memory (docs/ENGRAM.md)
    {"id": "lex", "use": "polis.plugins.lex"},                 # shared, versioned business definitions
    {"id": "tool_memory", "use": "polis.plugins.tool_memory"}, # memory + journal tools for agents
    {"id": "orchestrator", "use": "polis.plugins.orchestrator"},  # planner -> board -> workers -> verifier
    {"id": "telemetry", "use": "polis.plugins.telemetry"},
]

GST = [
    {"id": "gst", "use": "polis.plugins.gst_agents"},          # seeds the GST Lex pack when lex is loaded
]

WEB = [
    {"id": "web", "use": "polis.plugins.web"},
]

BUNDLES = {"core": CORE, "tools": TOOLS, "polis": POLIS, "gst": GST, "web": WEB}

PROFILES = {
    "headless": {"bundles": ["core", "tools", "polis"], "patch": [], "settings": {}},
    "gst": {"bundles": ["core", "tools", "polis", "gst"], "patch": [], "settings": {}},
    "web": {"bundles": ["core", "tools", "polis", "gst", "web"], "patch": [], "settings": {}},
    # tests and demos: no network, deterministic model
    "test": {"bundles": ["core", "tools", "polis", "gst"],
             "patch": [{"id": "llm", "use": "polis.plugins.llm_scripted"},
                       {"id": "engram", "config": {"url": "mem://"}},
                       {"id": "tool_web", "disable": True},
                       {"id": "mcp", "disable": True}],
             "settings": {}},
}


def profile_rows(name: str) -> tuple[list[dict], dict]:
    from .kernel.loader import apply_patch
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}; have {sorted(PROFILES)}")
    p = PROFILES[name]
    rows: list[dict] = []
    for b in p["bundles"]:
        rows.extend(BUNDLES[b])
    return apply_patch(rows, p["patch"]), dict(p["settings"])
