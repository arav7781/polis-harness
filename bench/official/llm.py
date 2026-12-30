"""The one model client every harness under test talks to, and the spending cap.

Why one client
--------------
The comparison is between *harnesses* (agent loop, prompt assembly, memory,
tool handling), not between HTTP clients. So every harness gets a small
bridge (``bench/official/bridges.py``) that plugs into its documented
custom-model interface (a LangChain ``BaseChatModel``, an AutoGen
``ChatCompletionClient``, an Agents SDK ``Model``, a CrewAI ``BaseLLM``,
the Polis ``llm`` service) and forwards each call, in OpenAI Chat
Completions shape, to one :class:`ModelClient`. Every harness therefore uses
the same provider, model, temperature and output limit, its usage is
counted the same way, and one :class:`Meter` enforces the spending cap for
all of them (and for the tau-bench user simulator and the LoCoMo judge).

Real calls go through ``polis.studio.router.RouterLLM`` (22 providers:
OpenAI, Anthropic, Gemini, DeepSeek, Mistral, Groq, xAI, Together,
Fireworks, OpenRouter, Bedrock, Azure, Ollama, ...), with the key read from
the provider's usual environment variable (``OPENAI_API_KEY``,
``ANTHROPIC_API_KEY``, ``DEEPSEEK_API_KEY``, ...) by the router's
``EnvVault``. Keys are never logged, stored or written to result files.
``--dry-run`` swaps in :class:`ScriptedClient`, which never touches the
network and reports token counts estimated from the real request text, so
a dry run measures how many tokens each harness would send.

The cap
-------
Before a call, the meter reserves its worst case: input tokens estimated as
``ceil(len(request JSON) / 3)`` (deliberately pessimistic; English text is
about 4 characters per token) times the input price, plus the call's
``max_tokens`` times the output price. If ``spent + reserved + worst`` would
pass ``--max-usd`` the call is refused with :class:`BudgetExceeded` and the
run stops cleanly (results so far are kept; a later run resumes). After the
call the reservation is replaced by the provider's reported usage. Every
call carries ``max_tokens``, so no single answer can overrun its
reservation. Prices come from ``bench/official/prices.json``, which *you*
fill in from your provider's pricing page; a model without a price refuses
to run (``--price-in``/``--price-out`` override it).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
PRICES_FILE = os.path.join(HERE, "prices.json")


class BudgetExceeded(RuntimeError):
    """The next call could push spending past the cap; nothing was sent."""


class ModelError(RuntimeError):
    """A model call failed after the client's own retries."""


class StepLimit(RuntimeError):
    """The item's model-call budget (``--max-steps``) is used up; nothing was sent."""


@dataclass
class Ledger:
    """Usage of one benchmark item (a question, a tau-bench task trial), across every harness call.

    Set with ``LEDGER.set(Ledger(...))`` around the item; asyncio tasks and the bridges' helper
    threads inherit it. ``max_calls`` limits model calls for purposes in ``limited``."""
    max_calls: Optional[int] = None
    limited: tuple = ("agent",)
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    usd: float = 0.0
    by_purpose: dict = field(default_factory=dict)
    step_limit_hit: bool = False
    budget_hit: bool = False
    errors: list = field(default_factory=list)

    def add(self, purpose: str, r: "ChatResult") -> None:
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.cached_tokens += r.cached_tokens
        self.usd += r.cost
        b = self.by_purpose.setdefault(purpose, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        b["calls"] += 1
        b["input_tokens"] += r.input_tokens
        b["output_tokens"] += r.output_tokens
        b["usd"] += r.cost

    def summary(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cached_tokens": self.cached_tokens, "usd": round(self.usd, 6),
                "by_purpose": {k: dict(v, usd=round(v["usd"], 6)) for k, v in self.by_purpose.items()}}


LEDGER: contextvars.ContextVar = contextvars.ContextVar("polis_bench_ledger", default=None)


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list = field(default_factory=list)   # OpenAI shape: {"id", "type", "function": {"name", "arguments"}}
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost: float = 0.0
    model: str = ""
    estimated: bool = False                          # usage estimated (dry run), not reported by a provider


# -- prices ---------------------------------------------------------------------------------

@dataclass
class Price:
    input: float          # USD per 1M input tokens
    output: float         # USD per 1M output tokens
    cached_input: Optional[float] = None

    def cost(self, inp: int, out: int, cached: int = 0) -> float:
        cached = min(cached, inp)
        c_in = self.cached_input if self.cached_input is not None else self.input
        return ((inp - cached) * self.input + cached * c_in + out * self.output) / 1e6


def load_prices(path: str = PRICES_FILE) -> dict[str, Price]:
    """``{"provider/model": Price}`` from the user-edited table; entries with nulls are skipped."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, Price] = {}
    for k, v in (raw.get("models") or {}).items():
        if not isinstance(v, dict) or v.get("input") is None or v.get("output") is None:
            continue
        out[k] = Price(float(v["input"]), float(v["output"]),
                       None if v.get("cached_input") is None else float(v["cached_input"]))
    return out


# -- local models ---------------------------------------------------------------------------
#
# A model served on this machine (Ollama, LM Studio: the catalog's ``"local": true`` providers)
# costs nothing per token, needs no key and must never leave the machine: its price is 0 (the
# meter still counts calls and tokens) and its address must be loopback.

LOCAL_PROVIDERS = frozenset({"ollama", "lmstudio"})
LOCAL_DEFAULT_URL = {"ollama": "http://127.0.0.1:11434/v1", "lmstudio": "http://127.0.0.1:1234/v1"}


def is_local_model(model: str) -> bool:
    """``"ollama/qwen2.5:1.5b"`` -> True."""
    return model.partition("/")[0] in LOCAL_PROVIDERS


def local_base_url(model: str, base_url: str = "") -> str:
    """The server address for a local model: ``base_url`` or the provider's default on 127.0.0.1;
    anything that is not a loopback address is refused."""
    from polis.studio.connections import is_loopback
    url = base_url or LOCAL_DEFAULT_URL.get(model.partition("/")[0], "")
    if not url or not is_loopback(url):
        raise SystemExit(f"a local model must be served on a loopback address (127.0.0.1); got {url!r}")
    return url


def local_client(model: str, meter: Optional["Meter"] = None, base_url: str = "", **kw: Any) -> "RouterClient":
    """A :class:`RouterClient` for a model on a local server, free and uncapped unless ``meter`` says
    otherwise."""
    if not is_local_model(model):
        raise SystemExit(f"{model!r} is not a local model (providers: {sorted(LOCAL_PROVIDERS)})")
    meter = meter or Meter(None, {model: Price(0.0, 0.0)})
    return RouterClient(model, meter, base_url=local_base_url(model, base_url), **kw)


def price_for(model: str, price_in: Optional[float] = None, price_out: Optional[float] = None,
              table: Optional[dict] = None, required: bool = True) -> Optional[Price]:
    if price_in is not None and price_out is not None:
        return Price(float(price_in), float(price_out))
    if is_local_model(model):
        return Price(0.0, 0.0)            # a model on this machine: no per-token price
    table = load_prices() if table is None else table
    p = table.get(model)
    if p is None and required:
        raise SystemExit(f"No price for {model!r}. Add it to {PRICES_FILE} (USD per 1M tokens, from your "
                         "provider's pricing page) or pass --price-in and --price-out. The spending cap "
                         "cannot work without a price.")
    return p


# -- the meter --------------------------------------------------------------------------------

def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    return int(math.ceil(len(text) / chars_per_token)) if text else 0


class Meter:
    """Thread-safe spending ledger with a hard cap (USD) and per-purpose token counts."""

    def __init__(self, max_usd: Optional[float], prices: dict[str, Optional[Price]]):
        self.max_usd = max_usd
        self.prices = prices              # model id -> Price (None = free, e.g. dry run without a price)
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = 0
        self.refused = 0
        self.by_purpose: dict[str, dict] = {}
        self._lock = threading.Lock()

    def _price(self, model: str) -> Optional[Price]:
        return self.prices.get(model)

    def reserve(self, model: str, request_text: str, max_tokens: int) -> float:
        p = self._price(model)
        worst = 0.0 if p is None else p.cost(estimate_tokens(request_text, 3.0), int(max_tokens))
        with self._lock:
            if self.max_usd is not None and self.spent + self.reserved + worst > self.max_usd + 1e-12:
                self.refused += 1
                raise BudgetExceeded(f"spending cap ${self.max_usd:.2f} reached: spent ${self.spent:.4f}, "
                                     f"in flight ${self.reserved:.4f}, next call up to ${worst:.4f}")
            self.reserved += worst
        return worst

    def settle(self, model: str, reservation: float, purpose: str, inp: int, out: int, cached: int = 0) -> float:
        p = self._price(model)
        cost = 0.0 if p is None else p.cost(inp, out, cached)
        with self._lock:
            self.reserved = max(0.0, self.reserved - reservation)
            self.spent += cost
            self.calls += 1
            b = self.by_purpose.setdefault(purpose, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                     "cached_tokens": 0, "usd": 0.0})
            b["calls"] += 1
            b["input_tokens"] += inp
            b["output_tokens"] += out
            b["cached_tokens"] += cached
            b["usd"] += cost
        return cost

    def release(self, reservation: float) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - reservation)

    def external(self, purpose: str, usd: float, inp: int = 0, out: int = 0) -> None:
        """Spending that did not go through a ModelClient (e.g. litellm inside tau-bench's user simulator)."""
        with self._lock:
            self.spent += usd
            b = self.by_purpose.setdefault(purpose, {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                                     "cached_tokens": 0, "usd": 0.0})
            b["calls"] += 1
            b["input_tokens"] += inp
            b["output_tokens"] += out
            b["usd"] += usd

    def check_room(self, worst: float) -> None:
        with self._lock:
            if self.max_usd is not None and self.spent + self.reserved + worst > self.max_usd + 1e-12:
                self.refused += 1
                raise BudgetExceeded(f"spending cap ${self.max_usd:.2f} reached: spent ${self.spent:.4f}")

    def snapshot(self) -> dict:
        with self._lock:
            return {"max_usd": self.max_usd, "spent_usd": round(self.spent, 6), "calls": self.calls,
                    "refused": self.refused,
                    "by_purpose": {k: dict(v, usd=round(v["usd"], 6)) for k, v in self.by_purpose.items()}}


# -- message shapes ------------------------------------------------------------------------------

def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text") or p.get("content") or ""))
            else:
                parts.append(str(p))
        return "".join(parts)
    return str(content)


def tool_call(call_id: str, name: str, args: Any) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def sanitize_messages(messages: list[dict]) -> list[dict]:
    """Make a harness's message list valid for every provider: a ``tool`` message whose call id
    no assistant message announced (some frameworks send tool output without the call) becomes a
    user message, and an assistant tool call that never got a result gets a placeholder result.
    Logged as ``repaired`` in the call record by the caller when anything changed."""
    out: list[dict] = []
    open_ids: dict[str, str] = {}
    for m in messages:
        m = dict(m)
        role = m.get("role")
        if role != "tool" and open_ids and role != "assistant":
            for cid, name in list(open_ids.items()):
                out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": "(no result)"})
            open_ids.clear()
        if role == "assistant":
            for cid, name in list(open_ids.items()):
                out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": "(no result)"})
            open_ids.clear()
            for tc in m.get("tool_calls") or []:
                open_ids[tc.get("id") or ""] = (tc.get("function") or {}).get("name", "")
            if not m.get("tool_calls"):
                m.pop("tool_calls", None)
            out.append(m)
        elif role == "tool":
            cid = m.get("tool_call_id") or ""
            if cid in open_ids:
                open_ids.pop(cid)
                out.append(m)
            else:
                out.append({"role": "user", "content": f"Tool result ({m.get('name') or 'tool'}): "
                                                        f"{_text(m.get('content'))}"})
        else:
            out.append(m)
    return out


def to_polis_request(messages: list[dict], tools: Optional[list[dict]], model: str, temperature: Optional[float],
                     max_tokens: Optional[int]) -> Any:
    """OpenAI-shape chat messages and tools -> a ``polis.kernel.types.LLMRequest``."""
    from polis.kernel.types import LLMRequest, Message, ToolCall, ToolSpec
    from polis.plugins.llm_openai import parse_arguments
    system: list[str] = []
    msgs: list[Message] = []
    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            if not msgs:
                system.append(_text(m.get("content")))
            else:
                msgs.append(Message("system", _text(m.get("content"))))
        elif role == "assistant":
            calls = [ToolCall(tc.get("id") or f"call_{i}", (tc.get("function") or {}).get("name", ""),
                              parse_arguments((tc.get("function") or {}).get("arguments")))
                     for i, tc in enumerate(m.get("tool_calls") or [])]
            msgs.append(Message("assistant", _text(m.get("content")), calls))
        elif role == "tool":
            msgs.append(Message("tool", _text(m.get("content")), tool_call_id=m.get("tool_call_id") or "",
                                name=m.get("name")))
        else:
            msgs.append(Message("user", _text(m.get("content"))))
    specs = []
    for t in tools or []:
        fn = t.get("function", t)
        specs.append(ToolSpec(fn.get("name", ""), fn.get("description") or "",
                              fn.get("parameters") or {"type": "object", "properties": {}}))
    return LLMRequest(msgs, specs, model, "\n\n".join(s for s in system if s), temperature, max_tokens)


# -- clients ----------------------------------------------------------------------------------

class ModelClient:
    """``await client.complete(messages, tools, purpose=..., max_tokens=...)`` -> :class:`ChatResult`."""

    def __init__(self, model: str, meter: Meter, temperature: Optional[float] = 0.0, max_tokens: int = 1024,
                 concurrency: int = 8):
        self.model = model                # "provider/model-id"
        self.meter = meter
        self.temperature = temperature
        self.max_tokens = int(max_tokens)
        self._sem_n = max(1, int(concurrency))
        self._sems: dict[int, asyncio.Semaphore] = {}

    def _sem(self) -> asyncio.Semaphore:
        loop = id(asyncio.get_running_loop())
        s = self._sems.get(loop)
        if s is None:
            s = self._sems[loop] = asyncio.Semaphore(self._sem_n)
        return s

    async def complete(self, messages: list[dict], tools: Optional[list[dict]] = None, *, purpose: str = "agent",
                       max_tokens: Optional[int] = None, temperature: Any = "default") -> ChatResult:
        led: Optional[Ledger] = LEDGER.get()
        if led is not None and purpose in led.limited:
            if led.max_calls is not None and led.calls >= led.max_calls:
                led.step_limit_hit = True
                raise StepLimit(f"model-call limit {led.max_calls} reached for this item")
            led.calls += 1
        messages = sanitize_messages(messages)
        mt = int(max_tokens or self.max_tokens)
        temp = self.temperature if temperature == "default" else temperature
        text = json.dumps({"m": messages, "t": tools or []}, ensure_ascii=False, default=str)
        try:
            reservation = self.meter.reserve(self.model, text, mt)
        except BudgetExceeded:
            if led is not None:
                led.budget_hit = True
            raise
        try:
            async with self._sem():
                res = await self._call(messages, tools or [], mt, temp, purpose)
        except BaseException as e:
            self.meter.release(reservation)
            if led is not None and not isinstance(e, asyncio.CancelledError):
                led.errors.append(f"{type(e).__name__}: {str(e)[:300]}")
            raise
        res.cost = self.meter.settle(self.model, reservation, purpose, res.input_tokens, res.output_tokens,
                                     res.cached_tokens)
        res.model = res.model or self.model
        if led is not None:
            led.add(purpose, res)
        return res

    async def _call(self, messages, tools, max_tokens, temperature, purpose) -> ChatResult:  # pragma: no cover
        raise NotImplementedError

    async def aclose(self) -> None:
        pass


class _MemVault:
    """A vault that holds nothing: keys come only from the environment (the router's EnvVault)."""

    def put(self, name, secrets):
        raise PermissionError("the benchmark runner never stores keys")

    def get(self, name):
        raise KeyError(name)

    def delete(self, name):
        pass

    def has(self, name):
        return False


class RouterClient(ModelClient):
    """Real calls through ``polis.studio.router.RouterLLM``; ``model`` is ``"<provider>/<model id>"``.

    ``base_url`` overrides the provider's address (Ollama, a gateway);
    ``extra`` goes to the connection (``api_version`` for Azure, ``region``
    for Bedrock, ``prompt_caching`` for Anthropic, default off so the cost
    estimate stays simple). ``transport`` is for tests (a fake transport, so
    the real request path is exercised without a network)."""

    def __init__(self, model: str, meter: Meter, *, base_url: str = "", extra: Optional[dict] = None,
                 transport: Any = None, environ: Optional[dict] = None, **kw: Any):
        super().__init__(model, meter, **kw)
        provider, sep, model_id = model.partition("/")
        if not sep or not model_id:
            raise SystemExit(f"--model must look like provider/model (e.g. openai/gpt-4.1-mini), got {model!r}")
        from polis.studio.connections import Connections
        from polis.studio.router import RouterLLM
        from polis.studio.vault import EnvVault
        self._tmp = tempfile.mkdtemp(prefix="polis-official-")
        extra = {"prompt_caching": False, **(extra or {})}
        self.connections = Connections(self._tmp, _MemVault(), transport,
                                       env_vault=EnvVault(environ) if environ is not None else None)
        try:
            conn = self.connections.create_connection(provider, f"bench {provider}", {}, base_url=base_url,
                                                      extra=extra)
        except ValueError as e:
            raise SystemExit(f"cannot set up {provider}: {e} (set the provider's API key environment variable)")
        self.ref = f"{conn.id}/{model_id}"
        self.router = RouterLLM(self.connections, default_model=self.ref, max_retries=4)

    async def _call(self, messages, tools, max_tokens, temperature, purpose) -> ChatResult:
        from polis.studio.router import RouterError
        req = to_polis_request(messages, tools, self.ref, temperature, max_tokens)
        try:
            resp = await self.router.complete(req)
        except RouterError as e:
            raise ModelError(str(e)) from None
        u = resp.usage
        return ChatResult(resp.message.content or "",
                          [tool_call(c.id, c.name, c.arguments.get("_raw") if set(c.arguments) == {"_raw"}
                                     else c.arguments) for c in resp.message.tool_calls],
                          int(u.input_tokens), int(u.output_tokens), int(u.cached_tokens), model=self.model)

    async def aclose(self) -> None:
        t = getattr(self.connections, "transport", None)
        close = getattr(t, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception:
                pass


Policy = Callable[[list[dict], list[dict], str], dict]


class ScriptedClient(ModelClient):
    """No network. ``policy(messages, tools, purpose)`` returns ``{"content": str}`` or
    ``{"tool_calls": [(name, args), ...]}``. Usage is estimated from the request and answer
    text (``chars/4``), so dry runs measure the prompt sizes each harness produces."""

    def __init__(self, model: str, meter: Meter, policy: Policy, latency: float = 0.0, **kw: Any):
        super().__init__(model, meter, **kw)
        self.policy = policy
        self.latency = latency
        self.requests: list[dict] = []        # last requests, for tests (bounded)

    async def _call(self, messages, tools, max_tokens, temperature, purpose) -> ChatResult:
        if self.latency:
            await asyncio.sleep(self.latency)
        if len(self.requests) < 5000:
            self.requests.append({"messages": messages, "tools": tools, "max_tokens": max_tokens,
                                  "temperature": temperature, "purpose": purpose})
        out = self.policy(messages, tools, purpose) or {}
        content = str(out.get("content") or "")
        calls = [tool_call(f"call_{int(time.time() * 1e6) % 10**9}_{j}", n, a)
                 for j, (n, a) in enumerate(out.get("tool_calls") or [])]
        inp = estimate_tokens(json.dumps({"m": messages, "t": tools}, ensure_ascii=False, default=str))
        outp = min(max_tokens, max(1, estimate_tokens(content + json.dumps([c["function"] for c in calls]))))
        return ChatResult(content, calls, inp, outp, 0, model=self.model, estimated=True)


def last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return _text(m.get("content"))
    return ""


def all_text(messages: list[dict]) -> str:
    return "\n".join(_text(m.get("content")) for m in messages)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") or "x"
