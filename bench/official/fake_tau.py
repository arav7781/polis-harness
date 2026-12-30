"""A small stand-in for tau-bench's environment, written from its public interface (no tau-bench code).

It follows ``tau_bench.envs.base.Env`` as the runner uses it:
``tools_info`` (OpenAI function schemas), ``wiki`` (the policy text the agent
gets as its system prompt), ``tasks``, ``terminate_tools``, a replaceable
``user`` (``reset(instruction) -> str``, ``step(content) -> str``,
``get_total_cost()``), ``reset(task_index)`` returning an object with
``observation`` and ``info``, and ``step(Action)`` returning ``observation``,
``reward``, ``done`` and ``info`` (with ``model_dump()``). The reward is
computed the way tau-bench computes it: replay the task's ground-truth
actions on a fresh copy of the data and compare the data hashes, then check
that every required output string appears in something the agent said.

The domain is a toy retail shop: find a user by e-mail, read an order,
cancel a pending order (only with the user's explicit yes), or transfer to a
human. It exists to prove the runner and the five harness adapters offline;
its numbers mean nothing.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Optional

RESPOND = "respond"


@dataclass
class Action:
    name: str
    kwargs: dict


@dataclass
class Task:
    user_id: str
    actions: list
    instruction: str
    outputs: list = field(default_factory=list)


@dataclass
class Info:
    task: Any = None
    source: Optional[str] = None
    user_cost: Optional[float] = None
    reward_info: Optional[dict] = None

    def model_dump(self) -> dict:
        return {"task": {"user_id": self.task.user_id, "instruction": self.task.instruction} if self.task else None,
                "source": self.source, "user_cost": self.user_cost, "reward_info": self.reward_info}


@dataclass
class ResetResponse:
    observation: str
    info: Info


@dataclass
class StepResponse:
    observation: str
    reward: float
    done: bool
    info: Info


def _data() -> dict:
    return {
        "users": {
            "ana_lee_1": {"email": "ana@example.com", "orders": ["#W1001", "#W1002"]},
            "bo_kim_2": {"email": "bo@example.com", "orders": ["#W2001"]},
            "cy_ray_3": {"email": "cy@example.com", "orders": ["#W3001"]},
        },
        "orders": {
            "#W1001": {"user_id": "ana_lee_1", "status": "pending", "items": ["lamp"], "total": 40.0},
            "#W1002": {"user_id": "ana_lee_1", "status": "delivered", "items": ["mug"], "total": 9.5},
            "#W2001": {"user_id": "bo_kim_2", "status": "pending", "items": ["desk", "chair"], "total": 310.0},
            "#W3001": {"user_id": "cy_ray_3", "status": "delivered", "items": ["kettle"], "total": 25.0},
        },
    }


def _find_user(data: dict, email: str) -> str:
    for uid, u in data["users"].items():
        if u["email"].lower() == str(email).lower():
            return uid
    return "Error: user not found"


def _order(data: dict, order_id: str) -> str:
    o = data["orders"].get(order_id)
    return json.dumps({"order_id": order_id, **o}) if o else "Error: order not found"


def _cancel(data: dict, order_id: str, reason: str) -> str:
    o = data["orders"].get(order_id)
    if not o:
        return "Error: order not found"
    if o["status"] != "pending":
        return "Error: non-pending order cannot be cancelled"
    if reason not in ("no longer needed", "ordered by mistake"):
        return "Error: invalid reason"
    o["status"] = "cancelled"
    o["cancel_reason"] = reason
    return json.dumps({"order_id": order_id, **o})


def _transfer(data: dict, summary: str) -> str:
    return "Transfer successful"


TOOLS = {"find_user_id_by_email": _find_user, "get_order_details": _order, "cancel_pending_order": _cancel,
         "transfer_to_human_agents": _transfer}

TOOLS_INFO = [
    {"type": "function", "function": {"name": "find_user_id_by_email", "description": "Find user id by email.",
                                      "parameters": {"type": "object", "properties": {
                                          "email": {"type": "string", "description": "The user's email."}},
                                          "required": ["email"]}}},
    {"type": "function", "function": {"name": "get_order_details", "description": "Get the status and details of an order.",
                                      "parameters": {"type": "object", "properties": {
                                          "order_id": {"type": "string", "description": "Such as '#W1001'."}},
                                          "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "cancel_pending_order",
                                      "description": "Cancel a pending order. Ask for explicit user confirmation (yes/no) first.",
                                      "parameters": {"type": "object", "properties": {
                                          "order_id": {"type": "string"},
                                          "reason": {"type": "string", "enum": ["no longer needed", "ordered by mistake"]}},
                                          "required": ["order_id", "reason"]}}},
    {"type": "function", "function": {"name": "transfer_to_human_agents",
                                      "description": "Transfer the user to a human agent, with a summary.",
                                      "parameters": {"type": "object", "properties": {"summary": {"type": "string"}},
                                                     "required": ["summary"]}}},
]

WIKI = ("# Toy retail agent policy\n- Authenticate the user by e-mail with find_user_id_by_email before anything else.\n"
        "- Only pending orders can be cancelled; the reason must be 'no longer needed' or 'ordered by mistake'.\n"
        "- Before cancelling, list the order and ask for an explicit yes.\n"
        "- If the request cannot be handled, transfer to a human agent.\n")

TASKS = [
    Task("ana_lee_1", [Action("find_user_id_by_email", {"email": "ana@example.com"}),
                       Action("get_order_details", {"order_id": "#W1001"}),
                       Action("cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})],
         "You are Ana, ana@example.com. Cancel order #W1001 because you no longer need it."),
    Task("bo_kim_2", [Action("find_user_id_by_email", {"email": "bo@example.com"}),
                      Action("get_order_details", {"order_id": "#W2001"}),
                      Action("cancel_pending_order", {"order_id": "#W2001", "reason": "ordered by mistake"})],
         "You are Bo, bo@example.com. Cancel order #W2001, you ordered it by mistake."),
    Task("cy_ray_3", [Action("find_user_id_by_email", {"email": "cy@example.com"}),
                      Action("get_order_details", {"order_id": "#W3001"})],
         "You are Cy, cy@example.com. Ask for the status of order #W3001; you want to hear 'delivered'.",
         outputs=["delivered"]),
    Task("ana_lee_1", [Action("find_user_id_by_email", {"email": "ana@example.com"}),
                       Action("get_order_details", {"order_id": "#W1002"})],
         "You are Ana, ana@example.com. You want to cancel order #W1002 because you no longer need it. "
         "If it cannot be cancelled, accept that and end the chat.", outputs=[]),
]


def _hash(data: dict) -> str:
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class FakeEnv:
    """Same surface as tau_bench.envs.base.Env for the runner's purposes."""

    def __init__(self, task_index: Optional[int] = None, user: Any = None):
        self.tasks = TASKS
        self.tools_info = TOOLS_INFO
        self.tools_map = dict(TOOLS)
        self.wiki = WIKI
        self.rules: list = []
        self.terminate_tools = ["transfer_to_human_agents"]
        self.task_index = task_index or 0
        self.task = self.tasks[self.task_index]
        self.data = _data()
        self.user = user
        self.actions: list = []

    def reset(self, task_index: Optional[int] = None) -> ResetResponse:
        self.task_index = task_index if task_index is not None else self.task_index
        self.task = self.tasks[self.task_index]
        self.data = _data()
        self.actions = []
        return ResetResponse(self.user.reset(instruction=self.task.instruction), Info(self.task, "user"))

    def step(self, action: Any) -> StepResponse:
        self.actions.append(action)
        info = Info(self.task)
        done, reward = False, 0.0
        if action.name == RESPOND:
            obs = self.user.step(action.kwargs["content"])
            info.source = "user"
            done = "###STOP###" in obs
        elif action.name in self.tools_map:
            try:
                obs = self.tools_map[action.name](self.data, **action.kwargs)
            except Exception as e:
                obs = f"Error: {e}"
            info.source = action.name
            done = action.name in self.terminate_tools
        else:
            obs = f"Unknown action {action.name}"
            info.source = action.name
        if done:
            reward, info.reward_info = self.calculate_reward()
            info.user_cost = self.user.get_total_cost()
        return StepResponse(obs, reward, done, info)

    def calculate_reward(self) -> tuple[float, dict]:
        got = _hash(self.data)
        gt = copy.deepcopy(_data())
        for a in self.task.actions:
            if a.name in self.tools_map and a.name not in self.terminate_tools:
                self.tools_map[a.name](gt, **a.kwargs)
        r_actions = got == _hash(gt)
        reward = 1.0 if r_actions else 0.0
        outputs = {}
        for out in self.task.outputs:
            found = any(a.name == RESPOND and out.lower() in a.kwargs.get("content", "").lower().replace(",", "")
                        for a in self.actions)
            outputs[out] = found
            if not found:
                reward = 0.0
        return reward, {"r_actions": r_actions, "outputs": outputs}


def get_env(env_name: str, user_strategy: Any = None, user_model: Any = None, task_split: str = "test",
            user_provider: Any = None, task_index: Optional[int] = None) -> FakeEnv:
    return FakeEnv(task_index=task_index)
