"""What the model is asked in a research project, the same words in every harness.

Lead (plan) -> researchers (search, share) -> lead (plan again from memory) -> researchers -> lead (answer from
memory). A lead sees only what its harness put in its context. Nobody sees another agent's conversation.
"""

from __future__ import annotations

import json

from bench.goal.llm_policy import ModelPolicy, _jsonish_call
from bench.goal.world import QUESTION_RE, task_of

RESEARCHER = ("You are a researcher. Call the tool search with a few words, best with names. You get some paragraphs. Then "
              "write what they tell about your task in one full sentence, with all names. Write only what a paragraph says.")
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the library.", "parameters": {
        "type": "object", "properties": {"query": {"type": "string", "description": "a few words"}}, "required": ["query"]}}}
LEAD = "You lead research projects. Use only the context you are given."
ASK = {
    "plan1": "\nNothing has been looked up yet. A researcher will search the library for you. Give the researcher one or two "
             "short questions to look up first, each on its own line and ending with a question mark. Do not answer them.",
    "plan2": "\nYour context has what the department found out so far, for this and other projects. A researcher will search "
             "the library for you one last time. Give the researcher one or two short questions about what is still missing "
             "to answer this question. Use the names you already know from the context. Write each on its own line, ending "
             "with a question mark. Do not answer them.",
    "answer": "\nYour context has what the department found out, for this and other projects. Answer this question from "
              "it. Write only the answer itself, in a few words, with no explanation. If the context does not give the "
              "answer, write only: unknown"}
REPAIRS = 2


def again(world, q) -> str:
    """The question once more, right before the instruction: some harnesses put memory after it, others before."""
    return f"\n\nThe question again: {world.items[q.project].question}"


class ResearchPolicy(ModelPolicy):
    """The model behind every agent of the research benchmark (``bench/goal/base.py`` calls ``turn``)."""

    async def turn(self, adapter, user_texts: list, results: list, full_input: str) -> tuple:
        adapter.model_calls += 1
        qm = next((QUESTION_RE.search(u) for u in user_texts if QUESTION_RE.search(u or "")), None)
        if qm:
            q = self.world.asks[qm.group(1)]
            res = await self._complete([{"role": "system", "content": LEAD},
                                        {"role": "user", "content": full_input + again(self.world, q) + ASK[q.kind]}], None, q.kind,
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
        if hist:                                    # it has searched: its sentence is what the harness's share tool stores
            res = await self._complete(msgs, None, "finding", 96)
            text = " ".join((res.content or "").split())
            if len(text.split()) < 3:
                self.counts["gave_up"] += 1
                return "final", "nothing found"
            hist.append(("share", {}))
            self.world.shared[tid] = f = self._finding(tid, text)
            return "tool", self.adapter.share_tool, self.adapter.llm_share_args(
                {"key": f"finding/{tid}/text", "text": f["line"]}, tid)
        for _ in range(REPAIRS + 1):
            res = await self._complete(msgs, [SEARCH], "search", 64)
            call = None
            if res.tool_calls:
                fn = res.tool_calls[0].get("function") or {}
                try:
                    call = (fn.get("name") or "", json.loads(fn.get("arguments") or "{}"))
                except (ValueError, TypeError):
                    self.counts["bad_arguments"] += 1
            else:
                call = _jsonish_call(res.content)
            if call and call[0] == "search" and isinstance(call[1], dict) and str(call[1].get("query", "")).strip():
                hist.append(call)
                return "tool", "observe", {"task": f"{tid}|{call[1]['query']}"}
            self.counts["repairs"] += 1
            msgs = msgs + [{"role": "assistant", "content": (res.content or json.dumps(res.tool_calls))[:400] or "(empty)"},
                           {"role": "user", "content": "Error: call the tool search now, with its argument query."}]
        self.counts["gave_up"] += 1
        return "final", "nothing found"

    def _finding(self, tid: str, text: str) -> dict:
        """The sentence and its source: the paragraph it shares most words with (asked for a number, the small model wrote
        little else)."""
        lib, ids = self.world.library, self.world.hits.get(tid) or []
        text = text[:400]
        words = set(lib.words(text))
        doc = max(ids, key=lambda d: len(words & set(lib.words(" ".join(lib.docs[d])))), default=None)
        title = lib.docs[doc][0] if doc is not None else "no source"
        return {"text": text, "doc": doc, "line": f"{text} (source: {title})"}
