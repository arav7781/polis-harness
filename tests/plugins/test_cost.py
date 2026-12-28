"""Tests for polis.plugins.cost (the cost meter)."""

from __future__ import annotations

import asyncio
import logging
import math
import threading

import pytest

from polis.kernel import Context
from polis.kernel.types import Usage
from polis.plugins import cost as C
from polis.plugins import settings as S


def approx(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def test_price_defaults_and_cache_split():
    m = C.CostMeter()
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000, cached_tokens=0)
    assert approx(m.price("deepseek-v4-flash", u), 0.15 + 0.60)
    assert approx(m.price("deepseek-flash", u), 0.75)
    assert approx(m.price("deepseek-v4-pro", u), 0.66 + 1.98)
    assert approx(m.price("deepseek-chat", u), 0.27 + 1.10)
    assert approx(m.price("deepseek-reasoner", u), 0.55 + 2.19)
    half = Usage(input_tokens=1_000_000, output_tokens=0, cached_tokens=400_000)
    assert approx(m.price("deepseek-chat", half), 0.6 * 0.27 + 0.4 * 0.07)
    # cached more than input is clamped; negatives are ignored
    over = Usage(input_tokens=100, output_tokens=-5, cached_tokens=500)
    assert approx(m.price("deepseek-v4-flash", over), 100 * 0.003 / 1e6)


def test_name_matching():
    m = C.CostMeter()
    u = Usage(1_000_000, 0)
    assert approx(m.price("DeepSeek-Chat", u), 0.27)
    assert approx(m.price("deepseek/deepseek-reasoner", u), 0.55)
    assert approx(m.price("gpt-4o-mini-2024-07-18", u), 0.15)   # longest prefix, not gpt-4o
    assert approx(m.price("gpt-4o-2024-08-06", u), 2.50)
    assert approx(m.price("claude-sonnet-4-5-20250929", u), 3.00)


def test_free_and_unknown_models_warn_once(caplog):
    m = C.CostMeter()
    u = Usage(1000, 1000)
    with caplog.at_level(logging.WARNING, logger="polis.cost"):
        assert m.price("fake-model", u) == 0.0
        assert m.price("scripted", u) == 0.0
        assert m.price("replay/deepseek-chat", u) == 0.0  # provider-prefixed fake
        assert caplog.text == ""
        assert m.price("mystery-9000", u) == 0.0
        assert m.price("mystery-9000", u) == 0.0
        assert m.record("s", "mystery-9000", u).cost == 0.0
    assert caplog.text.count("mystery-9000") == 1


def test_overrides_layering():
    settings = S.Settings({"cost": {"prices": {
        "deepseek-chat": [1.0, 0.5, 2.0],
        "my-local": {"input": 0.1, "output": 0.2},
        "broken": "nope"}}})
    m = C.CostMeter(prices={"deepseek-chat": {"input": 9.0, "cached_input": 1.0, "output": 9.0}},
                    settings=settings)
    u = Usage(1_000_000, 1_000_000, 1_000_000)
    assert approx(m.price("deepseek-chat", u), 1.0 + 9.0)  # config beats settings
    assert approx(m.price("my-local", u), 0.1 + 0.2)        # hit defaults to miss
    assert m.lookup("broken") is None
    m.set_price("deepseek-chat", 2.0, 0.0, 0.0)
    assert approx(m.price("deepseek-chat", u), 0.0)
    settings.set("cost.prices.new-model", [3, 3, 3])        # re-read on change
    assert approx(m.price("new-model", u), 6.0)
    assert m.prices()["new-model"] == (3.0, 3.0, 3.0)
    with pytest.raises(ValueError):
        C.parse_price({"output": 1})


def test_record_hierarchy_total_remaining():
    m = C.CostMeter()
    u = Usage(1_000_000, 0)  # 0.27 on deepseek-chat
    r = m.record("run1/agentA/child3", "deepseek-chat", u)
    assert approx(r.cost, 0.27) and u.cost == 0.0  # input not mutated
    m.record("run1/agentA", "deepseek-chat", u)
    m.record("/run1//agentB/", "deepseek-chat", u)
    m.record("run2", "deepseek-chat", u)
    m.record(None, "deepseek-chat", u)
    assert approx(m.total("run1/agentA/child3").cost, 0.27)
    assert approx(m.total("run1/agentA").cost, 0.54)
    assert approx(m.own("run1/agentA").cost, 0.27)
    assert approx(m.total("run1").cost, 0.81)
    assert m.total("run1").input_tokens == 3_000_000
    assert approx(m.total().cost, 1.35)
    assert m.total("run1/agent").cost == 0.0  # not a prefix match on names
    assert set(m.children("run1")) == {"run1/agentA", "run1/agentB"}
    assert set(m.children()) == {"run1", "run2"}
    assert approx(m.remaining("run1", 1.0), 0.19)
    assert m.remaining("run1", 0.5) == 0.0
    assert m.remaining("run1", None) == math.inf
    assert m.exceeded("run1", 0.5) and not m.exceeded("run1", None)
    assert approx(m.by_model()["deepseek-chat"].cost, 1.35)
    assert "run1/agentA" in m.summary()["scopes"]
    # totals are copies
    t = m.total("run1")
    t.cost = 99
    assert approx(m.total("run1").cost, 0.81)
    m.reset("run1/agentA")
    assert approx(m.total("run1").cost, 0.27) and approx(m.total().cost, 0.81)
    assert m.total("run1/agentA/child3").cost == 0.0
    m.reset()
    assert m.total().cost == 0.0 and m.scopes() == []


def test_thread_safety():
    m = C.CostMeter()
    u = Usage(1000, 1000, 100)

    def work(i: int):
        for _ in range(500):
            m.record(f"run/a{i % 4}/c{i}", "deepseek-v4-flash", u)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert m.total().input_tokens == 8 * 500 * 1000
    assert m.total("run").output_tokens == 8 * 500 * 1000
    one = m.price("deepseek-v4-flash", u)
    assert approx(m.total().cost, one * 4000)
    assert approx(sum(v.cost for v in m.children("run").values()), m.total("run").cost)


def test_plugin_emits_and_reads_settings():
    async def main():
        root = Context(config={"cost": {"prices": {"house-model": [1, 1, 1]}}})
        root.workspace = None  # type: ignore[attr-defined]
        await root.plugin(C.Plugin, C.Plugin.Config())  # settings absent: still works
        meter = root.cost
        assert meter.price("house-model", Usage(1_000_000)) == 0.0  # no settings service yet
        sctx = await root.plugin(S.Plugin, S.Plugin.Config(credentials_file="/nonexistent/x.toml"))
        assert approx(meter.price("house-model", Usage(1_000_000)), 1.0)
        seen = []

        def listener(scope, model, usage):
            seen.append((scope, model, usage.cost, meter.total(scope).cost))  # re-entrant
        root.on("cost/recorded", listener)
        out = meter.record("r/a", "house-model", Usage(500_000, 500_000))
        assert approx(out.cost, 1.0)
        assert seen == [("r/a", "house-model", out.cost, out.cost)]
        await sctx.dispose()
        await root.dispose()
        assert root.get("cost") is None
    asyncio.run(main())


def test_plugin_config_prices_via_dict_config():
    async def main():
        root = Context(config={})
        root.workspace = None  # type: ignore[attr-defined]
        await root.plugin(C.Plugin, {"prices": {"m1": [2, 1, 4]}})
        assert approx(root.cost.price("m1", Usage(1_000_000, 1_000_000, 500_000)), 0.5 * 2 + 0.5 * 1 + 4)
        await root.dispose()
    asyncio.run(main())
