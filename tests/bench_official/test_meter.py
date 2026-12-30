"""The spending cap, the price table, per-item ledgers and message repair (no network)."""

import asyncio
import json

import pytest

from bench.official.llm import (LEDGER, BudgetExceeded, Ledger, Meter, Price, ScriptedClient, StepLimit,
                                load_prices, price_for, sanitize_messages)


def _client(meter, model="t/m", max_tokens=100, reply="ok"):
    return ScriptedClient(model, meter, lambda m, t, p: {"content": reply}, max_tokens=max_tokens)


def test_price_cost_per_million():
    p = Price(input=2.0, output=8.0, cached_input=0.5)
    assert p.cost(1_000_000, 0) == pytest.approx(2.0)
    assert p.cost(0, 1_000_000) == pytest.approx(8.0)
    assert p.cost(1_000_000, 0, cached=500_000) == pytest.approx(1.0 + 0.25)


def test_price_table_skips_nulls_and_requires_a_price(tmp_path):
    f = tmp_path / "prices.json"
    f.write_text(json.dumps({"models": {"a/x": {"input": 1, "output": 2}, "b/y": {"input": None, "output": None}}}))
    table = load_prices(str(f))
    assert set(table) == {"a/x"}
    assert price_for("a/x", table=table).output == 2
    with pytest.raises(SystemExit):
        price_for("b/y", table=table, required=True)
    assert price_for("b/y", table=table, required=False) is None
    assert price_for("b/y", 3, 4, table=table).input == 3          # --price-in/--price-out win


def test_shipped_price_table_states_no_prices():
    # the repo's table is a template: every value is null until the owner fills it in
    assert load_prices() == {}


def test_cap_refuses_before_sending():
    # price: $1 per 1M in, $1 per 1M out; each call reserves ceil(len/3) in + 100 out tokens
    meter = Meter(0.0002, {"t/m": Price(1.0, 1.0)})
    c = _client(meter)
    sent = 0

    async def go():
        nonlocal sent
        for _ in range(100):
            try:
                await c.complete([{"role": "user", "content": "hello " * 10}])
                sent += 1
            except BudgetExceeded:
                break

    asyncio.run(go())
    assert 0 < sent < 100
    assert meter.refused == 1
    assert meter.spent <= 0.0002
    assert len(c.requests) == sent                 # the refused call never reached the model


def test_cap_holds_under_concurrency():
    meter = Meter(0.001, {"t/m": Price(1.0, 1.0)})
    c = ScriptedClient("t/m", meter, lambda m, t, p: {"content": "x" * 400}, max_tokens=100, latency=0.001,
                       concurrency=64)

    async def one():
        try:
            await c.complete([{"role": "user", "content": "q" * 300}])
        except BudgetExceeded:
            pass

    async def go():
        await asyncio.gather(*(one() for _ in range(200)))

    asyncio.run(go())
    assert meter.spent <= 0.001 + 1e-12
    assert meter.reserved == pytest.approx(0.0)
    assert meter.refused > 0


def test_free_model_in_dry_run_is_not_capped():
    meter = Meter(0.0, {"dry/x": None})
    c = _client(meter, model="dry/x")
    r = asyncio.run(c.complete([{"role": "user", "content": "hi"}]))
    assert r.cost == 0.0 and r.estimated and r.input_tokens > 0


def test_ledger_counts_and_step_limit():
    meter = Meter(None, {})
    c = _client(meter)

    async def go():
        led = Ledger(max_calls=2, limited=("agent",))
        tok = LEDGER.set(led)
        try:
            await c.complete([{"role": "user", "content": "a"}])
            await c.complete([{"role": "user", "content": "b"}], purpose="user")    # not limited
            await c.complete([{"role": "user", "content": "c"}])
            with pytest.raises(StepLimit):
                await c.complete([{"role": "user", "content": "d"}])
        finally:
            LEDGER.reset(tok)
        return led

    led = asyncio.run(go())
    assert led.calls == 2 and led.step_limit_hit
    assert led.by_purpose["agent"]["calls"] == 2 and led.by_purpose["user"]["calls"] == 1
    assert meter.calls == 3


def test_budget_hit_is_flagged_on_the_ledger():
    meter = Meter(0.0, {"t/m": Price(1.0, 1.0)})
    c = _client(meter)

    async def go():
        led = Ledger()
        tok = LEDGER.set(led)
        try:
            with pytest.raises(BudgetExceeded):
                await c.complete([{"role": "user", "content": "a"}])
        finally:
            LEDGER.reset(tok)
        return led

    assert asyncio.run(go()).budget_hit


def test_every_call_carries_the_same_temperature_and_limit():
    meter = Meter(None, {})
    c = ScriptedClient("t/m", meter, lambda m, t, p: {"content": "ok"}, temperature=0.0, max_tokens=32)
    asyncio.run(c.complete([{"role": "user", "content": "a"}]))
    assert c.requests[0]["temperature"] == 0.0 and c.requests[0]["max_tokens"] == 32


def test_sanitize_messages_repairs_orphans():
    msgs = [{"role": "user", "content": "q"},
            {"role": "tool", "tool_call_id": "zz", "name": "lookup", "content": "42"},          # no call announced
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "user", "content": "next"}]                                                 # c1 never answered
    out = sanitize_messages(msgs)
    assert out[1] == {"role": "user", "content": "Tool result (lookup): 42"}
    assert out[3]["role"] == "tool" and out[3]["tool_call_id"] == "c1"
    assert out[4]["content"] == "next"
