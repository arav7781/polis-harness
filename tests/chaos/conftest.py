"""Chaos tests start real processes and kill them; they run only when asked
for: ``pytest -m chaos tests/chaos`` (or POLIS_CHAOS=1)."""

import os

import pytest


def pytest_collection_modifyitems(config, items):
    if "chaos" in (config.getoption("-m") or "") or os.environ.get("POLIS_CHAOS") == "1":
        return
    skip = pytest.mark.skip(reason="chaos test: run with -m chaos")
    for item in items:
        if "chaos" in item.keywords:
            item.add_marker(skip)
