"""Scripted model behaviours for the shared-state contention benchmark.

Each of N agents must add 1 to a shared counter and append its own id to a
shared list. Three behaviours, the same in every framework:

* ``rmw_policy`` (naive read-modify-write over two agent steps): call
  ``read_shared``; after a model turn (the simulated latency) call
  ``write_shared`` with counter+1 and the list plus its id. Any other agent
  that wrote in between is overwritten: a lost update.
* ``retry_policy`` (compare-and-set with retry): like rmw, but the read
  returns a version and the write sends it back; when the write answers
  ``conflict`` the agent reads again and retries.
* ``atomic_policy`` (the framework's best primitive): one call to
  ``add_shared(delta=1, item=<id>)``, which the adapter maps onto the
  framework's own atomic/merging primitive where one exists.
"""

from __future__ import annotations

import json
import re

AGENT_RE = re.compile(r"agent (\S+) contention")
MAX_RETRIES = 200


def agent_id(user_text: str) -> str:
    m = AGENT_RE.search(user_text or "")
    return m.group(1) if m else "?"


def rmw_policy(user_text: str, results: list[str]):
    aid = agent_id(user_text)
    if not results:
        return "tool", ("read_shared", {})
    if len(results) == 1:
        cur = json.loads(results[0])
        return "tool", ("write_shared", {"counter": int(cur["counter"]) + 1, "items": list(cur["items"]) + [aid]})
    return "final", f"done {aid}"


def retry_policy(user_text: str, results: list[str]):
    aid = agent_id(user_text)
    if not results:
        return "tool", ("read_shared", {})
    last = results[-1]
    if len(results) % 2 == 1:                           # last result was a read
        cur = json.loads(last)
        return "tool", ("write_shared", {"counter": int(cur["counter"]) + 1,
                                         "items": list(cur["items"]) + [aid], "version": int(cur["version"])})
    if "conflict" in last and len(results) < 2 * MAX_RETRIES:
        return "tool", ("read_shared", {})              # re-read and try again
    return "final", f"done {aid}: {last[:40]}"


def atomic_policy(user_text: str, results: list[str]):
    aid = agent_id(user_text)
    if not results:
        return "tool", ("add_shared", {"delta": 1, "item": aid})
    return "final", f"done {aid}"


POLICIES = {"naive": rmw_policy, "cas_retry": retry_policy, "atomic": atomic_policy}
