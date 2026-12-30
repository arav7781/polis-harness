"""tau-bench runner: pass^k, the fake environment's reward, the metered user, every harness end to end."""

import asyncio
import importlib.util
from math import comb

import pytest

from bench.official import fake_tau
from bench.official import tau as T
from bench.official.llm import Meter, Price, ScriptedClient
from bench.official.store import ResultFile, read_rows


def test_pass_hat_k_matches_tau_bench_formula():
    # task 0: 3/3 successes, task 1: 1/3, task 2: 0/3
    rows = []
    for task, succ in ((0, 3), (1, 1), (2, 0)):
        for trial in range(3):
            rows.append({"task_id": task, "trial": trial, "reward": 1.0 if trial < succ else 0.0})
    pk = T.pass_hat_k(rows)
    assert pk["tasks"] == 3 and pk["trials"] == 3
    for k in (1, 2, 3):
        want = sum(comb(c, k) / comb(3, k) for c in (3, 1, 0)) / 3
        assert pk[f"pass^{k}"] == pytest.approx(want)
    assert pk["pass^1"] == pytest.approx(4 / 9)
    assert pk["pass^3"] == pytest.approx(1 / 3)
    assert pk["avg_reward"] == pytest.approx(4 / 9)


def test_pass_hat_k_ignores_tasks_with_missing_trials():
    rows = [{"task_id": 0, "trial": 0, "reward": 1.0}, {"task_id": 0, "trial": 1, "reward": 1.0},
            {"task_id": 1, "trial": 0, "reward": 1.0}]
    pk = T.pass_hat_k(rows)
    assert pk["tasks"] == 1 and pk["tasks_partial"] == 1 and pk["pass^2"] == 1.0


class ScriptUser:
    def __init__(self, lines):
        self.lines = list(lines)

    def reset(self, instruction=None):
        return self.lines.pop(0)

    def step(self, content):
        return self.lines.pop(0)

    def get_total_cost(self):
        return 0.0


def test_fake_env_reward_is_data_hash_plus_outputs():
    env = fake_tau.get_env("retail", task_index=0)
    env.user = ScriptUser(["cancel #W1001", "yes", fake_tau.Action and "###STOP###"])
    env.reset(0)
    A = fake_tau.Action
    env.step(A("find_user_id_by_email", {"email": "ana@example.com"}))
    env.step(A("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"}))
    env.step(A("respond", {"content": "ok?"}))
    r = env.step(A("respond", {"content": "done"}))
    assert r.done and r.reward == 1.0
    # wrong reason -> different database -> reward 0
    env = fake_tau.get_env("retail", task_index=0)
    env.user = ScriptUser(["hi", "###STOP###"])
    env.reset(0)
    env.step(A("cancel_pending_order", {"order_id": "#W1001", "reason": "ordered by mistake"}))
    assert env.step(A("respond", {"content": "done"})).reward == 0.0
    # outputs: task 2 needs the agent to say "delivered"
    env = fake_tau.get_env("retail", task_index=2)
    env.user = ScriptUser(["status?", "###STOP###"])
    env.reset(2)
    assert env.step(A("respond", {"content": "It is on its way"})).reward == 0.0


def test_metered_user_uses_the_simulator_prompt_and_the_meter():
    meter = Meter(1.0, {"u/m": Price(1.0, 1.0)})
    c = ScriptedClient("u/m", meter, T.dry_user_policy, max_tokens=512)

    async def go():
        u = T.MeteredUser(c, T._fallback_user_prompt)
        u.loop = asyncio.get_running_loop()
        first = await asyncio.to_thread(u.reset, "You are Ana, ana@example.com. Cancel order #W1001.")
        second = await asyncio.to_thread(u.step, "Do you want me to cancel it? Please answer yes or no.")
        return u, first, second

    u, first, second = asyncio.run(go())
    assert "ana@example.com" in first and second == "yes"
    req = c.requests[0]
    assert req["purpose"] == "user"
    assert req["messages"][0]["role"] == "system" and "Instruction: You are Ana" in req["messages"][0]["content"]
    assert req["messages"][1] == {"role": "user", "content": T.FIRST_USER_TURN}
    assert meter.by_purpose["user"]["calls"] == 2 and u.get_total_cost() > 0


HARNESSES = [("polis", None), ("langgraph", "langgraph"), ("autogen", "autogen_agentchat"),
             ("openai-agents", "agents"), ("crewai", "crewai")]


@pytest.mark.parametrize("harness,module", HARNESSES)
def test_every_harness_completes_the_fake_tasks(harness, module, tmp_path):
    if module and importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} not installed")
    from bench.official.harnesses import quiet_frameworks
    quiet_frameworks()
    meter = Meter(None, {})
    client = ScriptedClient("dry/agent", meter, T.dry_policy, max_tokens=1024)
    user = ScriptedClient("dry/user", meter, T.dry_policy, max_tokens=512)
    mods = T.TauModules(fake=True)
    out = ResultFile(str(tmp_path / f"{harness}.jsonl"), {})
    st = asyncio.run(T.run_harness(harness, mods, client, user, "retail", "test", [0, 1, 2, 3], 2, 30, out,
                                   concurrency=2, log=lambda *a: None))
    rows = read_rows(str(tmp_path / f"{harness}.jsonl"))
    assert st["done"] == 8 and len(rows) == 8
    assert all(r["reward"] == 1.0 for r in rows), [(r["task_id"], r["actions"], r["error"]) for r in rows]
    # the cancel tasks really went through the tools, in the right order, with the user's yes in between
    r0 = next(r for r in rows if r["task_id"] == 0)
    names = [a["name"] for a in r0["actions"]]
    assert names[:2] == ["find_user_id_by_email", "get_order_details"]
    assert names.index("cancel_pending_order") > names.index("respond")
    assert r0["usage"]["by_purpose"]["agent"]["calls"] == r0["model_calls"] >= 4
    assert r0["usage"]["by_purpose"]["user"]["calls"] >= 2
    # the agent saw the policy wiki and the environment's tools
    first = next(rq for rq in client.requests if rq["purpose"] == "agent")
    assert "Toy retail agent policy" in str(first["messages"])
    assert {t["function"]["name"] for t in first["tools"]} == {t["function"]["name"] for t in fake_tau.TOOLS_INFO}
    assert T.pass_hat_k(rows)["pass^2"] == 1.0


def test_step_limit_ends_a_task_with_reward_zero(tmp_path):
    meter = Meter(None, {})
    # an agent that never stops calling a tool
    client = ScriptedClient("dry/agent", meter, lambda m, t, p: {"tool_calls": [("get_order_details", {"order_id": "#W1001"})]},
                            max_tokens=64)
    user = ScriptedClient("dry/user", meter, T.dry_policy, max_tokens=64)
    row = asyncio.run(T.run_task("polis", T.TauModules(True), client, user, "retail", "test", 0, 0, 5))
    assert row["reward"] == 0.0 and not row["done"] and row["model_calls"] <= 5 and row["step_limit_hit"]


def test_cap_stops_a_tau_run_without_writing_the_task(tmp_path):
    price = {"dry/agent": Price(1.0, 1.0), "dry/user": Price(1.0, 1.0)}
    meter = Meter(0.002, price)
    client = ScriptedClient("dry/agent", meter, T.dry_policy, max_tokens=1024)
    user = ScriptedClient("dry/user", meter, T.dry_policy, max_tokens=512)
    out = ResultFile(str(tmp_path / "p.jsonl"), {})
    st = asyncio.run(T.run_harness("polis", T.TauModules(True), client, user, "retail", "test", [0, 1, 2, 3], 1,
                                   30, out, concurrency=1, log=lambda *a: None))
    assert st["budget_stop"]
    assert meter.spent <= 0.002
    rows = read_rows(str(tmp_path / "p.jsonl"))
    assert all(not r["budget_hit"] for r in rows) and len(rows) < 4
