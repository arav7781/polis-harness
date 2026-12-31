"""What the model is asked in a research project, the same words in every harness.

Lead (plan) -> researchers (search, share) -> lead (plan again from memory) -> researchers -> lead (answer from
memory). A lead sees only what its harness put in its context. Nobody sees another agent's conversation.
"""

from __future__ import annotations

import json
import re

from bench.goal.llm_policy import ModelPolicy, _jsonish_call
from bench.goal.world import QUESTION_RE, task_of

RESEARCHER = (
    "You are a researcher. You have two tools.\n"
    "1. search(query): search the library with a few words, best with names. You get numbered paragraphs.\n"
    "2. share(finding, source): tell the department in one full sentence, with all names, what the paragraphs say "
    "about your task, and give the number of the paragraph it comes from.\n"
    "Search first. If the paragraphs don't help, you may search once more with other words. Then share. Only share "
    "what a paragraph says."
)
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the library.", "parameters": {
        "type": "object", "properties": {"query": {"type": "string", "description": "a few words"}}, "required": ["query"]}}}
SHARE = {"type": "function", "function": {
    "name": "share", "description": "Share one finding with the department.", "parameters": {
        "type": "object", "properties": {
            "finding": {"type": "string", "description": "one full sentence with all names"},
            "source": {"type": "integer", "description": "number of the paragraph it comes from"}},
        "required": ["finding", "source"]}}}
LEAD = "You lead research projects. Use only the context you are given."
ASK = {
    "plan1": "\n\nNothing has been looked up yet. A researcher will search the library for you. Give the researcher one or two "
             "short questions to look up first, each on its own line and ending with a question mark. Do not answer them.",
    "plan2": "\n\nYour context has what the department found out so far, for this and other projects. A researcher will search "
             "the library for you once more. Give the researcher one or two short questions about what is still missing, "
             "with the names you already know, each on its own line and ending with a question mark. Do not answer them. "
             "If nothing is missing, write only DONE.",
    "answer": "\n\nYour context has what the department found out, for this and other projects. Answer this question from "
              "it. Write only the answer itself, in a few words, with no explanation. If the context does not give the "
              "answer, write only: unknown"}
MAX_SEARCHES = 2
REPAIRS = 2


class ResearchPolicy(ModelPolicy):
    """The model behind every agent of the research benchmark (``bench/goal/base.py`` calls ``turn``)."""

    async def turn(self, adapter, user_texts: list, results: list, full_input: str) -> tuple:
        adapter.model_calls += 1
        qm = next((QUESTION_RE.search(u) for u in user_texts if QUESTION_RE.search(u or "")), None)
        if qm:
            q = self.world.asks[qm.group(1)]
            res = await self._complete([{"role": "system", "content": LEAD},
                                        {"role": "user", "content": full_input + ASK[q.kind]}], None, q.kind,
                                       48 if q.kind == "answer" else 96)
            text = (res.content or "").strip()
            adapter.seen[q.id] = {"input": full_input, "answer": text}
            return "final", text or "unknown"
        tid = task_of(user_texts)
        if tid is None:
            return "final", "no task"
        return await self.researcher(tid, next(u for u in user_texts if u and "TASK:" in u), [str(r) for r in results])

    async def researcher(self, tid: str, prompt: str, results: list) -> tuple:
        hist = self.calls.setdefault(tid, [])
        if hist and hist[-1][0] == "share" and len(results) >= len(hist):
            return "final", "shared"
        msgs = [{"role": "system", "content": RESEARCHER}, {"role": "user", "content": prompt}]
        for i, (res, (name, args)) in enumerate(zip(results, hist)):
            msgs += [{"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": f"call_{i}", "name": name, "content": res}]
        searched = sum(n == "search" for n, _ in hist)
        tools = [SEARCH] if not searched else [SHARE] if searched >= MAX_SEARCHES else [SEARCH, SHARE]
        for _ in range(REPAIRS + 1):
            res = await self._complete(msgs, tools, "researcher", 160)
            call = None
            if res.tool_calls:
                fn = res.tool_calls[0].get("function") or {}
                try:
                    call = (fn.get("name") or "", json.loads(fn.get("arguments") or "{}"))
                except (ValueError, TypeError):
                    self.counts["bad_arguments"] += 1
            else:
                call = _jsonish_call(res.content)
            problem = self._problem(call, tools, tid)
            if problem is None:
                name, args = call
                hist.append((name, args))
                if name == "search":
                    return "tool", "observe", {"task": f"{tid}|{args['query']}"}
                self.world.shared[tid] = self._finding(tid, args)
                return "tool", self.adapter.share_tool, self.adapter.llm_share_args(
                    {"key": f"finding/{tid}/text", "text": self.world.shared[tid]["line"]}, tid)
            self.counts["repairs"] += 1
            msgs = msgs + [{"role": "assistant", "content": (res.content or json.dumps(res.tool_calls))[:400] or "(empty)"},
                           {"role": "user", "content": f"Error: {problem}"}]
        self.counts["gave_up"] += 1
        return "final", "nothing found"

    def _problem(self, call, tools: list, tid: str) -> str | None:
        names = [t["function"]["name"] for t in tools]
        if call is None or not isinstance(call[1], dict) or call[0] not in names:
            return f"call the tool {' or '.join(names)} now, with its arguments."
        if call[0] == "search":
            return None if str(call[1].get("query", "")).strip() else "search needs the argument query."
        if len(str(call[1].get("finding", "")).split()) < 3:
            return "share needs the argument finding: one full sentence."
        return None

    def _finding(self, tid: str, args: dict) -> dict:
        ids = self.world.hits.get(tid) or []
        try:
            n = int(re.sub(r"\D", "", str(args.get("source", ""))) or 0)
        except ValueError:
            n = 0
        doc = ids[n - 1] if 1 <= n <= len(ids) else None
        text = " ".join(str(args["finding"]).split())[:400]
        title = self.world.library.docs[doc][0] if doc is not None else "no source"
        return {"text": text, "doc": doc, "line": f"{text} (source: {title})"}
