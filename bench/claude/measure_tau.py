"""Measure tau-bench's real prompt pieces and conversation lengths, for the cost estimate.

    git clone --depth 1 https://github.com/sierra-research/tau-bench /tmp/tau-bench
    python -I bench/claude/measure_tau.py /tmp/tau-bench > bench/claude/measured/tau_tokens.json

Reads the checkout as data and never imports or runs it: the policy wikis as
text, the tool schemas parsed out of each tool's ``get_info`` with ``ast``,
the test tasks' instructions with ``ast``, and the published trajectories
(``historical_trajectories/*.json``) as JSON. From the trajectories, per task:
agent calls, the sum over calls of the conversation sent (system prompt and
every earlier message, tool results included), the final conversation length
(what prompt caching writes), agent output, and the user simulator's turns and
the conversation it sees (messages without tool calls or tool results).
All sizes are characters; the estimate turns them into tokens.
"""

import ast
import json
import os
import statistics as st
import sys


def tool_infos(d: str) -> list:
    out = []
    for f in sorted(os.listdir(os.path.join(d, "tools"))):
        if not f.endswith(".py") or f == "__init__.py":
            continue
        tree = ast.parse(open(os.path.join(d, "tools", f), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "get_info":
                for r in ast.walk(node):
                    if isinstance(r, ast.Return):
                        out.append(ast.literal_eval(r.value))
    return out


def size(m: dict) -> int:
    c = m.get("content") or ""
    n = len(c if isinstance(c, str) else json.dumps(c))
    if m.get("tool_calls"):
        n += len(json.dumps(m["tool_calls"]))
    return n


def trajectories(path: str) -> dict:
    data = json.load(open(path, encoding="utf-8"))
    rows = []
    for r in data:
        msgs = r.get("traj") or []
        calls = hist_sum = out = 0
        cum = 0
        user_turns = user_in = 0
        visible = 0
        for m in msgs:
            s = size(m)
            role = m.get("role")
            if role == "assistant":
                calls += 1
                hist_sum += cum
                out += s
                if not m.get("tool_calls"):
                    visible += s
            elif role == "user":
                user_turns += 1
                user_in += visible           # the simulator sees the visible conversation so far
                visible += s
            cum += s
        rows.append({"calls": calls, "hist_sum": hist_sum, "final": cum, "out": out,
                     "user_turns": user_turns, "user_conv_sum": user_in, "reward": r.get("reward")})

    def mean(k):
        return round(st.mean(x[k] for x in rows), 1)
    return {"file": os.path.basename(path), "trials": len(rows),
            "agent_calls_per_task": mean("calls"),
            "agent_calls_p90": sorted(x["calls"] for x in rows)[int(0.9 * len(rows))],
            "history_chars_sum_per_task": mean("hist_sum"), "final_conversation_chars": mean("final"),
            "agent_output_chars_per_task": mean("out"), "user_turns_per_task": mean("user_turns"),
            "user_visible_conversation_chars_sum": mean("user_conv_sum"),
            "mean_reward": round(st.mean(float(x["reward"] or 0) for x in rows), 3)}


def main(root: str) -> dict:
    out = {"source": "https://github.com/sierra-research/tau-bench (MIT), read as data, not run"}
    for env in ("retail", "airline"):
        d = os.path.join(root, "tau_bench", "envs", env)
        tools = tool_infos(d)
        tree = ast.parse(open(os.path.join(d, "tasks_test.py"), encoding="utf-8").read())
        ins = [len(ast.literal_eval(k.value)) for n in ast.walk(tree) if isinstance(n, ast.Call)
               for k in n.keywords if k.arg == "instruction" and isinstance(k.value, ast.Constant)]
        trajs = sorted(f for f in os.listdir(os.path.join(root, "historical_trajectories")) if env in f)
        out[env] = {"wiki_chars": len(open(os.path.join(d, "wiki.md"), encoding="utf-8").read()),
                    "tools": len(tools), "tool_schema_chars": len(json.dumps(tools)),
                    "test_tasks": len(ins), "instruction_chars_mean": round(st.mean(ins)),
                    "trajectories": [trajectories(os.path.join(root, "historical_trajectories", f)) for f in trajs]}
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
