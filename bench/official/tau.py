"""tau-bench (Yao et al. 2024): tool-agent-user goal completion, pass^k, across harnesses.

Benchmark: "tau-bench: A Benchmark for Tool-Agent-User Interaction in
Real-World Domains", https://github.com/sierra-research/tau-bench (MIT),
domains ``retail`` (115 test tasks) and ``airline`` (50 test tasks).

The official package is imported **at run time** on the machine that runs
the benchmark (``pip install git+https://github.com/sierra-research/tau-bench``):
its environment (``tau_bench.envs.get_env``: database, tools, policy wiki,
tasks, reward) is used unchanged. What this runner adds:

* the *agent* is each harness's own agent loop
  (:mod:`bench.official.harnesses`) instead of tau-bench's
  ``ToolCallingAgent``: the wiki is the agent's instructions, every tool in
  ``env.tools_info`` becomes a harness tool whose call is
  ``env.step(Action(name, kwargs))``, and every reply the harness gives the
  user is ``env.step(Action("respond", {"content": reply}))``, exactly the
  two kinds of step tau-bench's own agents take;
* the *user simulator* is tau-bench's ``LLMUserSimulationEnv`` behaviour
  (its own system prompt, taken from the installed package at run time, the
  same message flow, ``###STOP###`` to end), but its model calls go through
  the benchmark's metered client, so they count against ``--max-usd``
  (tau-bench's own simulator calls litellm, which the cap cannot see). The
  environment is built with ``user_strategy="human"`` (which makes no call)
  and its ``user`` is then replaced;
* the step limit is tau-bench's ``max_num_steps = 30`` model calls per task
  (``--max-steps``), counted across the whole conversation;
* the reward is the environment's own (``calculate_reward``: database hash
  equals the ground truth's, and every required output was said);
* ``--trials k`` runs every task k times and reports pass^k exactly as
  ``tau_bench.run.display_metrics`` computes it: for each task with c
  successes in n trials, ``C(c, k) / C(n, k)``, averaged over tasks.

``--dry-run`` uses :mod:`bench.official.fake_tau` (a toy environment written
from tau-bench's interface) with a scripted agent and a scripted user.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from math import comb
from typing import Any, Optional

from .harnesses import ToolDef, open_conversation
from .llm import LEDGER, BudgetExceeded, Ledger, ModelClient, StepLimit, _text

FIRST_USER_TURN = "Hi! How can I help you today?"     # tau_bench.envs.user.LLMUserSimulationEnv.reset
STOP = "###STOP###"


# -- the environment ----------------------------------------------------------------------------

class TauModules:
    """Where Action and get_env come from: the official package, or the offline fake."""

    def __init__(self, fake: bool):
        self.fake = fake
        if fake:
            from . import fake_tau
            self.Action = fake_tau.Action
            self.get_env = fake_tau.get_env
            self.RESPOND = fake_tau.RESPOND
            self.user_prompt = _fallback_user_prompt
            self.version = "fake_tau (offline stand-in)"
        else:
            try:
                from tau_bench.envs import get_env
                from tau_bench.envs.user import LLMUserSimulationEnv
                from tau_bench.types import RESPOND_ACTION_NAME, Action
            except ImportError as e:
                raise SystemExit("tau-bench is not installed. Install it yourself (it is not bundled):\n"
                                 "  pip install git+https://github.com/sierra-research/tau-bench\n"
                                 f"({e})") from None
            self.Action, self.get_env, self.RESPOND = Action, get_env, RESPOND_ACTION_NAME
            # the official simulator's own prompt builder (needs no instance state)
            self.user_prompt = lambda instruction: LLMUserSimulationEnv.build_system_prompt(None, instruction)
            try:
                from importlib.metadata import version
                self.version = "tau-bench " + version("tau_bench")
            except Exception:
                self.version = "tau-bench (version unknown)"

    def make_env(self, env_name: str, task_split: str, task_index: int) -> Any:
        return self.get_env(env_name, user_strategy="human", user_model="none", task_split=task_split,
                            user_provider="none", task_index=task_index)


def _fallback_user_prompt(instruction: Optional[str]) -> str:
    """For the fake environment only (the real run uses the installed tau-bench's own prompt)."""
    shown = ("\n\nInstruction: " + instruction + "\n") if instruction is not None else ""
    return (f"You are a user interacting with an agent.{shown}\nRules:\n- Just generate one line at a time to "
            "simulate the user's message.\n- If the instruction goal is satisified, generate '###STOP###' as a "
            "standalone message without anything else to end the conversation.")


class MeteredUser:
    """tau-bench's LLM user simulator (``LLMUserSimulationEnv``) with its calls on the metered client."""

    def __init__(self, client: ModelClient, prompt_fn: Any, max_tokens: int = 512):
        self.client, self.prompt_fn, self.max_tokens = client, prompt_fn, max_tokens
        self.messages: list[dict] = []
        self.cost = 0.0
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.ledger: Optional[Ledger] = None

    def _generate(self) -> str:
        assert self.loop is not None
        fut = asyncio.run_coroutine_threadsafe(self._agenerate(), self.loop)
        return fut.result()

    async def _agenerate(self) -> str:
        tok = LEDGER.set(self.ledger) if self.ledger is not None else None
        try:
            res = await self.client.complete(self.messages, None, purpose="user", max_tokens=self.max_tokens)
        finally:
            if tok is not None:
                LEDGER.reset(tok)
        self.cost += res.cost
        self.messages.append({"role": "assistant", "content": res.content})
        return res.content

    def reset(self, instruction: Optional[str] = None) -> str:
        self.messages = [{"role": "system", "content": self.prompt_fn(instruction)},
                         {"role": "user", "content": FIRST_USER_TURN}]
        return self._generate()

    def step(self, content: str) -> str:
        self.messages.append({"role": "user", "content": content})
        return self._generate()

    def get_total_cost(self) -> float:
        return self.cost


# -- pass^k (tau_bench.run.display_metrics) ------------------------------------------------------------

def is_success(reward: float) -> bool:
    return (1 - 1e-6) <= reward <= (1 + 1e-6)


def pass_hat_k(rows: list[dict]) -> dict:
    """``{"avg_reward", "pass^1".."pass^n", "tasks", "trials"}`` from rows with task_id, trial, reward.
    Only tasks with the full number of trials count (a partly resumed run is not mixed in)."""
    if not rows:
        return {}
    trials = max(r["trial"] for r in rows) + 1
    per: dict = {}
    for r in rows:
        per.setdefault(r["task_id"], []).append(r)
    full = {t: rs for t, rs in per.items() if len({r["trial"] for r in rs}) >= trials}
    out: dict[str, Any] = {"tasks": len(full), "trials": trials, "tasks_partial": len(per) - len(full)}
    if not full:
        return out
    all_r = [r["reward"] for rs in full.values() for r in rs]
    out["avg_reward"] = sum(all_r) / len(all_r)
    for k in range(1, trials + 1):
        s = 0.0
        for rs in full.values():
            c = sum(1 for r in rs if is_success(r["reward"]))
            s += comb(c, k) / comb(trials, k)
        out[f"pass^{k}"] = s / len(full)
    return out


# -- one task -----------------------------------------------------------------------------------------

async def run_task(harness: str, mods: TauModules, client: ModelClient, user_client: ModelClient,
                   env_name: str, task_split: str, task_id: int, trial: int, max_steps: int) -> dict:
    loop = asyncio.get_running_loop()
    env = await asyncio.to_thread(mods.make_env, env_name, task_split, task_id)
    led = Ledger(max_calls=max_steps, limited=("agent",))
    user = MeteredUser(user_client, mods.user_prompt)
    user.loop, user.ledger = loop, led
    env.user = user
    state: dict = {"done": False, "reward": 0.0, "info": {}, "actions": [], "env_lock": asyncio.Lock()}
    t0 = time.perf_counter()
    tok = LEDGER.set(led)
    error = None
    try:
        reset = await asyncio.to_thread(env.reset, task_id)
        obs = reset.observation

        async def step(name: str, kwargs: dict) -> str:
            async with state["env_lock"]:
                if state["done"]:
                    return "The conversation has ended."
                res = await asyncio.to_thread(env.step, mods.Action(name=name, kwargs=kwargs))
                state["actions"].append({"name": name, "kwargs": kwargs if name != mods.RESPOND else
                                         {"content": str(kwargs.get("content", ""))[:500]}})
                if res.done:
                    state["done"] = True
                    state["reward"] = float(res.reward)
                    try:
                        state["info"] = res.info.model_dump()
                    except Exception:
                        state["info"] = {}
                return res.observation

        tools = []
        for spec in env.tools_info:
            fn = spec["function"]
            tools.append(ToolDef(fn["name"], fn.get("description", ""), fn.get("parameters") or
                                 {"type": "object", "properties": {}},
                                 (lambda n: (lambda args: step(n, args)))(fn["name"])))
        conv = await open_conversation(harness, client, env.wiki, tools, max_steps)
        try:
            while not state["done"] and led.calls < max_steps:
                try:
                    reply = await conv.turn(obs)
                except StepLimit:
                    break
                if state["done"]:
                    break
                if not reply and (led.step_limit_hit or led.calls >= max_steps):
                    break          # the step budget ran out inside the turn: nothing left to say (as tau-bench)
                obs = await step(mods.RESPOND, {"content": reply or ""})
                if led.step_limit_hit:
                    break
        finally:
            await conv.close()
    except BudgetExceeded:
        led.budget_hit = True
    except Exception as e:
        if not led.budget_hit:
            error = f"{type(e).__name__}: {str(e)[:400]}"
    finally:
        LEDGER.reset(tok)
    reward_info = (state["info"] or {}).get("reward_info")
    return {"key": f"{env_name}#{task_id}#{trial}", "env": env_name, "task_id": task_id, "trial": trial,
            "reward": state["reward"] if state["done"] else 0.0, "done": state["done"],
            "success": is_success(state["reward"]) if state["done"] else False,
            "model_calls": led.calls, "step_limit_hit": led.step_limit_hit or led.calls >= max_steps,
            "actions": state["actions"], "n_tool_actions": sum(1 for a in state["actions"] if a["name"] != mods.RESPOND),
            "reward_info": reward_info, "usage": led.summary(), "user_usd": round(user.cost, 6),
            "seconds": round(time.perf_counter() - t0, 2), "error": error, "harness_errors": led.errors[:3],
            "budget_hit": led.budget_hit}


async def run_harness(harness: str, mods: TauModules, client: ModelClient, user_client: ModelClient,
                      env_name: str, task_split: str, task_ids: list[int], trials: int, max_steps: int,
                      out: Any, concurrency: int = 4, log: Any = print) -> dict:
    todo = [(t, k) for k in range(trials) for t in task_ids if not out.has(f"{env_name}#{t}#{k}")]
    stats = {"done": 0, "skipped": len(task_ids) * trials - len(todo), "budget_stop": False, "errors": 0}
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(t: int, k: int) -> None:
        async with sem:
            if stats["budget_stop"]:
                return
            row = await run_task(harness, mods, client, user_client, env_name, task_split, t, k, max_steps)
            if row["budget_hit"]:
                stats["budget_stop"] = True
                return                      # not written: a later run resumes this task
            stats["errors"] += bool(row["error"])
            out.append(row)
            stats["done"] += 1
            log(f"tau-{env_name} {harness}: task {t} trial {k} reward {row['reward']:.0f} "
                f"({row['model_calls']} model calls, ${row['usage']['usd']:.4f})")

    await asyncio.gather(*(one(t, k) for t, k in todo))
    return stats


# -- scripted agent and user for --dry-run (fake environment) ---------------------------------------------

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.\w+")
_ORDER = re.compile(r"#W\d+")


def dry_agent_policy(messages: list[dict], tools: list[dict], purpose: str) -> dict:
    """A scripted customer-service agent for the toy shop: authenticate, look up, confirm, act."""
    names = {(t.get("function") or t).get("name") for t in tools or []}
    # frameworks may wrap the user's words (CrewAI: "\nCurrent Task: <words>")
    user_texts = [re.sub(r"^\s*(Current Task:)?\s*", "", _text(m.get("content")))
                  for m in messages if m.get("role") == "user"]
    tool_texts = [_text(m.get("content")) for m in messages if m.get("role") == "tool"]
    tool_texts += [t for t in user_texts if t.startswith("Tool result")]
    # CrewAI and others may fold the conversation into one text; search everything as a fallback
    everything = "\n".join(_text(m.get("content")) for m in messages)
    said = "\n".join(t for t in user_texts if not t.startswith("Tool result"))
    email = (_EMAIL.findall(said) or _EMAIL.findall(everything) or [None])[0]
    order = (_ORDER.findall(said) or [None])[0]
    uid = next((t.strip() for t in tool_texts if re.fullmatch(r"[a-z_]+_\d+", t.strip())), None)
    details = next((t for t in tool_texts if order and order in t and '"status"' in t), None)
    cancelled = any('"cancelled"' in t for t in tool_texts)
    last_user = said.strip().split("\n")[-1].lower() if said.strip() else ""
    if email and not uid and "find_user_id_by_email" in names and "user not found" not in everything:
        return {"tool_calls": [("find_user_id_by_email", {"email": email})]}
    if uid and order and not details and "get_order_details" in names:
        return {"tool_calls": [("get_order_details", {"order_id": order})]}
    wants_cancel = "cancel" in said.lower()
    if details and wants_cancel and not cancelled:
        status = json.loads(details[details.index("{"):]).get("status") if "{" in details else ""
        if status != "pending":
            return {"content": f"Order {order} is {status}, so it cannot be cancelled."}
        if last_user.startswith("yes") and "cancel_pending_order" in names:
            reason = "ordered by mistake" if "mistake" in said.lower() else "no longer needed"
            return {"tool_calls": [("cancel_pending_order", {"order_id": order, "reason": reason})]}
        return {"content": f"Order {order} is pending. Do you want me to cancel it? Please answer yes or no."}
    if cancelled:
        return {"content": f"Order {order} has been cancelled."}
    if details:
        status = json.loads(details[details.index("{"):]).get("status") if "{" in details else "unknown"
        return {"content": f"Order {order} is {status}."}
    return {"content": "Could you give me your e-mail address and the order id?"}


def dry_user_policy(messages: list[dict], tools: list[dict], purpose: str) -> dict:
    """The scripted user: states the goal from the instruction, says yes to a confirmation, stops when done."""
    system = _text(messages[0].get("content")) if messages else ""
    instr = system.split("Instruction:", 1)[1].split("\n")[0] if "Instruction:" in system else system
    email = (_EMAIL.findall(instr) or ["me@example.com"])[0]
    order = (_ORDER.findall(instr) or ["#W0"])[0]
    agent = _text(messages[-1].get("content")).lower() if messages else ""
    if agent.startswith("hi! how can i help"):
        verb = "check the status of" if "status" in instr else "cancel"
        why = " I ordered it by mistake." if "mistake" in instr else (" I no longer need it." if verb == "cancel" else "")
        return {"content": f"Hi, I'm {email}. I want to {verb} order {order}.{why}"}
    if "yes or no" in agent:
        return {"content": "yes"}
    if any(w in agent for w in ("has been cancelled", "cannot be cancelled", " is delivered", " is pending.")):
        return {"content": STOP}
    if "e-mail" in agent or "email" in agent:
        return {"content": f"My e-mail is {email} and the order is {order}."}
    return {"content": STOP}


def dry_policy(messages: list[dict], tools: list[dict], purpose: str) -> dict:
    return dry_user_policy(messages, tools, purpose) if purpose == "user" else dry_agent_policy(messages, tools, purpose)
