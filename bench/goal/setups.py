"""How each harness is set up in the goal benchmark, and which setups were tried for it.

Every harness gets the same number of tries: its first setup and two more, each built on the harness's own way
to share knowledge, chosen with the small model on the tuning seed only (docs/bench/TESTER.md). ``CHOSEN`` is
what the published runs use. A setup may use anything the framework offers (or, where it has no shared memory,
anything the application writes into the place the framework reads), but not the shape of the benchmark: no
adapter may parse the question or the ids in it.

``worker.py`` takes ``langgraph@top80``; a bare name means the chosen setup.
"""

from __future__ import annotations

SETUPS: dict = {
    "polis": {"default": "Engram's automatic context, all settings at their defaults"},
    "langgraph": {
        "fill": "Store, one item per team and key, semantic search; the best hits that fit the budget",
        "top80": "the same, the 80 best hits",
        "top120": "the same, the 120 best hits"},
    "autogen": {
        "log": "ListMemory, every finding; the newest that fit the budget",
        "keyed": "ListMemory, a correction replaces the old entry of the same team and key; the newest that fit",
        "vector": "ChromaDBVectorMemory (autogen-ext), a correction replaces the old entry; its 140 best hits, "
                  "about what fits the budget"},
    "crewai": {
        "auto": "Memory, recalled by the agent itself (CrewAI fixes that at 5 memories)",
        "recall": "Memory.recall(question, limit=300) put into the task's context, a correction replaces the old "
                  "memory; the best hits that fit the budget",
        "recall80": "the same, the 80 best hits"},
    "agents": {
        "log": "notes in the shared run context, shown by dynamic instructions; the newest that fit the budget",
        "keyed": "the same, a correction replaces the old note of the same team and key",
        "keyed80": "the same, only the 80 newest notes"},
    "opencode": {
        "log": "an instructions file with the newest notes that fit the budget",
        "keyed": "the same, a correction replaces the old note of the same team and key",
        "keyed80": "the same, only the 80 newest notes"},
    "dsh": {
        "log": "AGENTS.md with the newest notes that fit the budget",
        "keyed": "the same, a correction replaces the old note of the same team and key",
        "keyed80": "the same, only the 80 newest notes"},
    "plain": {
        "log": "a shared Python list; the newest notes that fit the budget",
        "keyed": "the same, a correction replaces the old note of the same team and key",
        "keyed80": "the same, only the 80 newest notes"},
    "search": {
        "fill": "a shared Python list with one note per team and key, ranked by BM25 (rank_bm25); the best that fit",
        "top40": "the same, the 40 best notes",
        "top20": "the same, the 20 best notes"},
}

#: the setup with the most right answers on the tuning world (bench/results/slm/dev/tuning.json)
CHOSEN = {"polis": "default", "langgraph": "top120", "autogen": "vector", "crewai": "recall", "agents": "keyed",
          "opencode": "keyed", "dsh": "keyed", "plain": "keyed", "search": "fill"}


def split(fw: str) -> tuple:
    """``"autogen@vector"`` -> ("autogen", "vector"); a bare name -> its chosen setup ("" for special rows)."""
    base, _, name = fw.partition("@")
    if name and name not in SETUPS.get(base, {}):
        raise SystemExit(f"{base} has no setup {name!r}: {', '.join(SETUPS.get(base, {})) or 'none'}")
    return base, name or CHOSEN.get(base, "")
