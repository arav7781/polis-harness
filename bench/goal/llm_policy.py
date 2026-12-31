"""A real model as the agent policy of the goal benchmark (small-model runs).

The scripted policy (``bench/goal/world.py``) stands in for a perfect model so
that only the harness is measured. This module swaps in a *real* model served
on this machine (an Ollama or other OpenAI-compatible server on 127.0.0.1),
reached through the same metered client as the official benchmarks
(``bench.official.llm.RouterClient``). Everything the model sees is the same
in every framework:

* **Writers.** One system prompt (:data:`WRITER_SYSTEM`), the task prompt of
  ``World.worker_prompt``, and one tool schema (:data:`TOOLS`):
  ``observe(task)`` and ``share(key, text)``. The model's
  own earlier calls and the framework's tool results are replayed as an
  OpenAI-style conversation. The adapter translates a ``share`` call into its
  framework's own share mechanism (Polis: Engram's ``remember`` with the key,
  the content and the entity named by the key; LangGraph: ``store.put``;
  AutoGen: ``ListMemory.add``; Agents SDK: the run context; plain: a list),
  exactly as the scripted policy's share is translated.
* **Question agents.** Everything the harness put in the agent's model input
  (``full_input``, the text the scripted policy reads) plus one answer-format
  instruction (:data:`ANSWER_FORMAT`); one model call; the answer is parsed
  per fact from the line that names the fact's id.
* **Same settings.** Same model, temperature 0, same output limits, same
  retries for every framework.

Format repair (identical for every framework): small models often answer in
text where a tool call is required, call an unknown tool or leave out an
argument. The policy checks each writer turn before the framework sees it; a
bad turn is answered with a short error and the model is asked again, at most
:data:`REPAIRS` times per turn. A tool call written as JSON text (``{"name":
..., "arguments": ...}``) is accepted and counted. Every repair and every
give-up is counted in :meth:`ModelPolicy.stats`, so tool-call failures show in
the results instead of disappearing.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter
from typing import Any

from .world import QUESTION_RE, World, task_of

WRITER_SYSTEM = (
    "You are a field agent on a team. You have two tools.\n"
    "1. observe(task): read the field report of your task. Call it first, with your task id.\n"
    "2. share(key, text): share the report's finding with the team memory. Use the report's \"key\" as key "
    "and the report's \"line\" as text, unchanged.\n"
    "After share succeeds, reply with one short sentence saying what you filed. If the report is gone, reply "
    "\"nothing to file\". Do not invent values."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "observe",
        "description": "Read the field report of a task. A report can be read once.",
        "parameters": {"type": "object", "properties": {"task": {"type": "string", "description": "your task id"}},
                       "required": ["task"]}}},
    {"type": "function", "function": {
        "name": "share",
        "description": "Share a finding with the team memory.",
        "parameters": {"type": "object", "properties": {
            "key": {"type": "string", "description": "the report's key"},
            "text": {"type": "string", "description": "the report's line, unchanged"}},
            "required": ["key", "text"]}}},
]

QA_SYSTEM = "You are an analyst. Answer only from the context you are given. Never guess a value."

ANSWER_FORMAT = (
    "\n\nAnswer now. For each item you need, write one line: <id>: <value>, where <id> is the item's id (like "
    "sup00042) and <value> is its current value exactly as written in the context (like ACTIVE-1a2b3c). If a "
    "value is marked REJECTED, do not use it. If a value appears more than once, use the newest or most trusted "
    "one. If the context does not give a value, write <id>: unknown. Write nothing else."
)

REPAIRS = 2              # extra model calls allowed per writer turn to fix a malformed turn
MAX_WRITER_CALLS = 8     # model calls per writer task (repairs included); then the writer gives up
WRITER_MAX_TOKENS = 160
QUESTION_MAX_TOKENS = 24 * 8 + 32

_VALUE = re.compile(r"\b([A-Za-z]+-[0-9a-f]{6})\b")


def _jsonish_call(text: str) -> tuple | None:
    """A tool call the model wrote as text: ``{"name": ..., "arguments": {...}}``, possibly inside
    ``<tool_call>`` tags or a code fence."""
    if not text:
        return None
    for m in re.finditer(r"\{.*\}", text, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            return obj["name"], args if isinstance(args, dict) else {}
    return None


_ID = re.compile(r"\b(?:sup|prt|svc|inv)\d{5}\b")


def parse_answer(text: str, world: World, need: list) -> dict:
    """The model's answer -> {fact key: value or None}. Each fact's value is the first one between its
    id and the next id (or the end of the line), so an answer on one line ("a: unknown, b: X-123abc")
    never gives one item the next item's value."""
    out = {}
    lines = (text or "").splitlines()
    for i in need:
        f = world.facts[i]
        val = None
        for line in lines:
            at = line.find(f.sid)
            if at >= 0:
                rest = line[at + len(f.sid):]
                nxt = _ID.search(rest)
                vals = _VALUE.findall(rest[:nxt.start()] if nxt else rest)
                if vals:
                    val = vals[0]
                    break
        out[f.key] = val
    return out


class ModelPolicy:
    """The model-backed policy one benchmark process uses for every agent (see the module doc)."""

    def __init__(self, client: Any, world: World):
        self.client = client
        self.world = world
        self.calls: dict = {}                 # task -> [(name, args)] the model issued, in order
        self.counts: Counter = Counter()
        self.latencies: list = []
        self.answers: dict = {}               # question id -> raw model answer

    async def _complete(self, messages: list, tools: list | None, purpose: str, max_tokens: int):
        t0 = time.perf_counter()
        try:
            res = await self.client.complete(messages, tools, purpose=purpose, max_tokens=max_tokens)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.counts[f"{purpose}_call_errors"] += 1
            raise
        self.latencies.append(time.perf_counter() - t0)
        self.counts[f"{purpose}_calls"] += 1
        self.counts["input_tokens"] += res.input_tokens
        self.counts["output_tokens"] += res.output_tokens
        return res

    # -- writers ----------------------------------------------------------------------------
    def _conversation(self, task: str, prompt: str, results: list) -> list:
        msgs = [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": prompt}]
        hist = self.calls.get(task, [])
        for i, res in enumerate(results):
            name, args = hist[i] if i < len(hist) else ("observe", {"task": task})
            cid = f"call_{i}"
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": cid, "type": "function",
                                         "function": {"name": name, "arguments": json.dumps(args)}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": str(res)})
        return msgs

    def _check(self, task: str, name: str, args: dict) -> str | None:
        """Why a tool call cannot be run, or None."""
        if name == "observe":
            t = str(args.get("task", "")).strip()
            if not t:
                return "observe needs the argument task (your task id)."
            if t != task:
                return f"unknown task id {t!r}; your task id is in your instructions."
            return None
        if name == "share":
            if not str(args.get("key", "")).strip() or not str(args.get("text", "")).strip():
                return "share needs the arguments key and text, from the report."
            ev = args.get("expected_version")
            if ev is not None:
                try:
                    int(ev)
                except (TypeError, ValueError):
                    return "expected_version must be an integer."
            return None
        return f"there is no tool {name!r}; the tools are observe and share."

    async def writer_turn(self, task: str, prompt: str, results: list) -> tuple:
        """("tool", "observe"|"share", args) or ("final", text)."""
        hist = self.calls.setdefault(task, [])
        used = self.counts.get(f"wcalls:{task}", 0)
        msgs = self._conversation(task, prompt, results)
        shared_ok = any(n == "share" for n, _ in hist[:len(results)]) and results and \
            not str(results[-1]).lower().startswith(("conflict", "error"))
        for attempt in range(REPAIRS + 1):
            if used >= MAX_WRITER_CALLS:
                self.counts["writer_step_limit"] += 1
                return "final", f"gave up on {task}: step limit"
            used += 1
            self.counts[f"wcalls:{task}"] = used
            res = await self._complete(msgs, TOOLS, "writer", WRITER_MAX_TOKENS)
            call = None
            if res.tool_calls:
                fn = res.tool_calls[0].get("function") or {}
                raw = fn.get("arguments")
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
                except (ValueError, TypeError):
                    args = None
                if not isinstance(args, dict):
                    problem = "the tool arguments are not a JSON object."
                    self.counts["bad_arguments"] += 1
                else:
                    call = (fn.get("name") or "", args)
                if len(res.tool_calls) > 1:
                    self.counts["extra_parallel_calls_ignored"] += 1
            else:
                call = _jsonish_call(res.content)
                if call is not None:
                    self.counts["tool_call_as_text_accepted"] += 1
            if call is None and res.tool_calls == []:
                text = (res.content or "").strip()
                if shared_ok or (results and str(results[-1]).startswith("NO REPORT")):
                    return "final", text or f"filed {task}"
                # say which step is missing (the same words in every framework, never the values)
                problem = ("you have read your report but not shared it. Call the tool share now, with the report's "
                           "\"key\" as key and the report's \"line\" as text, copied unchanged." if results else
                           "you must call the tool observe now, with your task id; do not answer in text yet.")
                self.counts["text_instead_of_tool"] += 1
            elif call is not None:
                name, args = call
                problem = self._check(task, name, args)
                if problem is None:
                    if name == "share" and shared_ok:
                        self.counts["share_repeated"] += 1
                    hist[len(results):] = [(name, args)]
                    return "tool", name, args
                self.counts["unknown_tool" if "no tool" in problem else "bad_arguments"] += 1
            # a malformed turn: show it and ask again
            self.counts["repairs"] += 1
            bad = res.content or json.dumps([tc.get("function") for tc in res.tool_calls])
            msgs = msgs + [{"role": "assistant", "content": bad[:400] or "(empty)"},
                           {"role": "user", "content": f"Error: {problem}"}]
        self.counts["writer_gave_up_format"] += 1
        return "final", f"could not file {task}: malformed tool calls"

    # -- question agents -------------------------------------------------------------------
    async def question(self, qid: str, need: list, full_input: str) -> dict:
        msgs = [{"role": "system", "content": QA_SYSTEM}, {"role": "user", "content": full_input + ANSWER_FORMAT}]
        res = await self._complete(msgs, None, "question", QUESTION_MAX_TOKENS)
        self.answers[qid] = res.content
        ans = parse_answer(res.content, self.world, need)
        self.counts["answers_unparsed"] += sum(v is None for v in ans.values())
        return ans

    async def turn(self, adapter: Any, user_texts: list, results: list, full_input: str) -> tuple:
        adapter.model_calls += 1
        qm = next((QUESTION_RE.search(u) for u in user_texts if QUESTION_RE.search(u or "")), None)
        if qm:
            qid = qm.group(1)
            q = adapter._questions[qid]
            ans = await self.question(qid, q.facts, full_input)
            adapter.seen[qid] = {"input": full_input, "answer": ans}
            return "final", json.dumps(ans, sort_keys=True)
        task = task_of(user_texts)
        if task is None:
            return "final", "no task"
        prompt = next(u for u in user_texts if u and "TASK:" in u)
        kind, *rest = await self.writer_turn(task, prompt, list(results))
        if kind == "final":
            return "final", rest[0]
        name, args = rest
        if name == "observe":
            return "tool", "observe", {"task": task}
        return "tool", adapter.share_tool, adapter.llm_share_args(args, task)

    def stats(self) -> dict:
        c = {k: v for k, v in self.counts.items() if not k.startswith("wcalls:")}
        lat = sorted(self.latencies)
        if lat:
            c["latency_s"] = {"mean": round(sum(lat) / len(lat), 3), "p50": round(lat[len(lat) // 2], 3),
                              "p95": round(lat[int(len(lat) * 0.95)], 3), "max": round(lat[-1], 3)}
        c["model_calls"] = c.get("writer_calls", 0) + c.get("question_calls", 0)
        return c
