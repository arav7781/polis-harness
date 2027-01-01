# Review of the setups, adapters and scoring, before any scored run

Independent tester, written 2026-12-31 21:20 UTC. Code read: tag `frozen-for-testing`, commit 308a83c. No result of
this round existed when this was written. The builder's development results file was not opened. TESTER.md, SLM.md and
GOAL.md quote some development numbers, so I have seen those.

## Checked and found equal

* Same model, temperature, output limits, prompts, tools, retries, budget and time limit in every goal and research run;
  all adapters call the same `turn` function. Harness order is shuffled per world.
* `accuracy`, `goal_completion` and `clean` are computed from what the model was sent and what it answered, by one
  function for everybody. Unanswered questions count as wrong. A dead run stays in the file.
* Verdicts reach every memory: each rival really deletes a refuted claim, each keyed setup really replaces a corrected one.
* The adapters don't parse the question or its ids. The setup of each rival was the best of three on the tuning world.
* Public benchmarks: the clean question goes to every memory as its query; every ranked memory gives its best 300, cut to
  the same budget; official prompts and metrics.

## What favours Polis, or holds a rival back

1. **Polis's search was changed on this very task.** Commit 90aa4d7 ("Memory keeps the best hit for each rare thing a
   query names") was written after seeing Polis miss 8 % of the facts at 200 writers. Questions here name eight rare
   ids, which is what the change is for. It is general code with no ids in it, but the rivals got three setups, not code.
2. **The entity.** Polis's adapter turns the key into an entity (`supplier:sup00042`) and Polis's ranking weights
   entities named in the query. No rival is given that field (LangGraph's index covers only the text). The id is also in
   the text, so nothing is hidden from the others, but Polis gets a second, exact signal.
3. **The embedder.** LangGraph, AutoGen and CrewAI search with Polis's own hashing embedder. Their documentation uses
   learned ones: LangGraph `text-embedding-3-small`, CrewAI `text-embedding-3-large` (a local model for offline use),
   AutoGen `all-MiniLM-L6-v2`, which runs locally and for free. So the claim that no learned embedder runs offline here
   is wrong. Polis itself gives this embedder a weight of only 0.1 beside keyword search; for the rivals it is all they
   have. **This is the largest handicap I found.** What I do about it: extra rows for these three with all-MiniLM-L6-v2, from a
   wrapper outside the frozen code (`tester/learned/sitecustomize.py`), fixed before any scored run. Where such a row is
   better than the rival's normal one, Polis is compared with the better one.
4. **CrewAI's LLM steps are off** in the goal and research runs (query analysis, consolidation). Its docs recommend
   `depth="shallow"` for routine context, which is the same thing, so this is defensible; the README should say it.
   In LoCoMo and MemoryAgentBench they are on.
5. **One turn, no tools for the question agent.** Harnesses whose documentation lets the agent search memory by tool
   (LangGraph) or read files (OpenCode, DeepSeek Harness, whose file and search tools are switched off) can't do so. Polis's own
   `recall` tool is off too, but Polis is built around automatic context and loses least by this rule.
6. **OpenCode and DeepSeek Harness are coding agents without a shared memory store.** Confirmed from their
   docs and from the packages DeepSeek Harness installs (session search and instruction files, no memory store; the memory
   plugins on npm are third-party). Their rows measure a notes file cut to the newest 1,500 tokens. They can't
   rank, so at 200 writers they lose facts by design of the test. Fair to show, not fair to call a memory failure.
7. **The answer instructions use Polis's words** ("If a value is marked REJECTED", "most trusted"). Nobody's context
   had such marks in the adapters I read, so I expect no effect.
8. **LangGraph's verdict deletes by the true key**, the others by the task. If the small model files a wrong claim under
   a miswritten key, only LangGraph keeps it. Small, against LangGraph; `wrong_rate` will show it.
9. **The task itself** (many agents, corrections, refuted claims, questions that quote exact ids) was designed by the
   Polis team around what Polis does. Exact ids suit keyword matching, which Polis and the plain baseline use.

## What works against Polis

* Its deep-research findings are stored under a random key (`finding/<id>/text`), which its plain lines then print in
  front of the sentence. The others print only the sentence.
* Its automatic context leaves out weak matches, which can drop findings while there is room.
* The memory part of a rival's prompt is cut at 1,500 tokens of facts; Polis's 1,500 includes its header.

## Conclusion

I found no scoring error and no adapter that is broken, so the frozen adapters run unchanged. Points 1, 2, 3 and 9 are real advantages for Polis.
Point 3 can be measured, and is. The others belong in the README next to the scores.

Sources: docs.langchain.com (LangGraph stores), docs.crewai.com v1.15.56 (memory), microsoft.github.io/autogen (memory
and RAG), opencode.ai (instructions), openai.github.io/openai-agents-python (context, sessions), the lockfiles in the repository.
