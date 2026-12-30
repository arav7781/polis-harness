"""Make the benchmark's model path fit the current Claude models, without editing it.

The benchmark client (``bench/official/llm.py``) sends every model call through
``polis.studio.router`` -> ``polis.plugins.llm_anthropic.build_payload``. That
payload was written for older Claude models. For Claude Opus 5.6, Sonnet 5.6
and Haiku 5.5 these things must change, or calls fail or answers are empty:

0. **The model id.** The router hands ``build_payload`` the request's model
   ref, ``"<connection id>/<model id>"``, and it lands unchanged in the body's
   ``model`` field, which the Messages API would reject (found while testing
   this runner against a fake transport; the existing test doesn't check the
   field). The patch sends the bare model id, for every Anthropic request.

1. **No sampling parameters.** ``temperature`` (the benchmarks send 0) returns
   a 400 on these models; it is removed from the request.
2. **Thinking.** Opus 5.6 and Sonnet 5.6 always think (``disabled`` is a 400);
   their depth is set with ``output_config.effort`` and thinking counts toward
   ``max_tokens``, so their output limits are raised (models.json). Haiku 5.5
   can turn thinking off at effort high or below; the runner does, so Haiku
   keeps the benchmarks' official output limits.
3. **Prompt caching (optional, ``cache=True``).** Top-level automatic caching
   (``cache_control: {"type": "ephemeral"}``) caches the longest repeated
   prefix of each request (system prompt, tools, conversation so far).

:func:`install` patches ``build_payload`` in this process only; other models'
requests pass through unchanged. :func:`price_table` gives the meter the
models.json prices (with caching on, uncached input is priced at the cache-write
rate, so the cap stays on the safe side).

Thinking blocks from earlier turns are not sent back by the benchmark client
(it normalises every harness's messages to one shape); that is valid for these
models (the API answers without the earlier reasoning) and is the same for every
harness under test.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_FILE = os.path.join(HERE, "models.json")
SAMPLING = ("temperature", "top_p", "top_k")

_installed: dict = {}


def load_models(path: str = MODELS_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def model_ref(name: str, models: Optional[dict] = None) -> str:
    """``opus`` / ``claude-opus-5-6`` / ``anthropic/claude-opus-5-6`` -> ``anthropic/claude-opus-5-6``."""
    models = models or load_models()["models"]
    for ref, m in models.items():
        if name in (ref, ref.split("/", 1)[1], m.get("short")):
            return ref
    raise SystemExit(f"unknown Claude model {name!r}; choose from "
                     f"{sorted(m['short'] for m in models.values())} (bench/claude/models.json)")


def settings_for(model_id: str, models: Optional[dict] = None, effort: Optional[str] = None) -> Optional[dict]:
    """What the payload patch sends for a bare model id (``claude-opus-5-6``), or None for other models."""
    models = models or load_models()["models"]
    m = models.get(f"anthropic/{model_id}") or models.get(model_id)
    if m is None:
        return None
    sends = dict(m.get("sends") or {})
    if effort:
        sends["effort"] = effort
    return sends


def transform(payload: dict, sends: dict, cache: bool) -> dict:
    """The request body for a current Claude model (see the module doc)."""
    for k in SAMPLING:
        payload.pop(k, None)
    out_cfg = dict(payload.get("output_config") or {})
    if sends.get("effort"):
        out_cfg["effort"] = sends["effort"]
    if out_cfg:
        payload["output_config"] = out_cfg
    if sends.get("thinking"):
        payload["thinking"] = dict(sends["thinking"])
    if cache:
        payload["cache_control"] = {"type": "ephemeral"}
    return payload


def install(effort: Optional[str] = None, cache: bool = False, models: Optional[dict] = None) -> None:
    """Patch ``llm_anthropic.build_payload`` for this process (idempotent; last settings win)."""
    from polis.plugins import llm_anthropic as anth
    models = models or load_models()["models"]
    _installed.update(effort=effort, cache=cache, models=models)
    if getattr(anth.build_payload, "_claude_compat", False):
        return
    original = anth.build_payload

    def build_payload(req: Any, cfg: Any, stream: bool = False) -> dict:
        payload = original(req, cfg, stream=stream)
        # the router passes the request's model ref ("<connection id>/<model id>") through to the body;
        # the Messages API needs the bare model id (Anthropic ids never contain "/")
        payload["model"] = str(payload.get("model") or getattr(cfg, "model", "")).rsplit("/", 1)[-1]
        sends = settings_for(str(payload.get("model", "")), _installed["models"], _installed["effort"])
        if sends is None:
            return payload
        return transform(payload, sends, _installed["cache"])

    build_payload._claude_compat = True          # type: ignore[attr-defined]
    build_payload._original = original           # type: ignore[attr-defined]
    anth.build_payload = build_payload


def claude_client(model: str, meter: Any, *, key: Optional[str], models: Optional[dict] = None, **kw: Any) -> Any:
    """A ``bench.official.llm.RouterClient`` for a Claude model that

    * gets the API key handed in (``environ``), not from the process environment;
    * never sends a temperature (``temperature=None``);
    * raises every call's output limit to the model's ``min_output_tokens``
      (models that always think need room for thinking before the answer),
      *before* the meter reserves the call, so the cap still holds.
    """
    from bench.official.llm import RouterClient
    models = models or load_models()["models"]
    floor = int((models.get(model) or {}).get("min_output_tokens") or 0)
    kw["temperature"] = None
    kw["max_tokens"] = max(int(kw.get("max_tokens") or 0), floor) or 1024

    class ClaudeClient(RouterClient):
        async def complete(self, messages, tools=None, *, purpose="agent", max_tokens=None, temperature="default"):
            mt = max(int(max_tokens or self.max_tokens), floor)
            return await super().complete(messages, tools, purpose=purpose, max_tokens=mt, temperature=None)

    return ClaudeClient(model, meter, environ={"ANTHROPIC_API_KEY": key or ""}, **kw)


def uninstall() -> None:
    from polis.plugins import llm_anthropic as anth
    orig = getattr(anth.build_payload, "_original", None)
    if orig is not None:
        anth.build_payload = orig


def price_table(cache: bool = False, models: Optional[dict] = None) -> dict:
    """``{"anthropic/<id>": bench.official.llm.Price}`` for the meter."""
    from bench.official.llm import Price
    models = models or load_models()["models"]
    out = {}
    for ref, m in models.items():
        if cache:
            out[ref] = Price(float(m["cache_write_5m"]), float(m["output"]), float(m["cache_read"]))
        else:
            out[ref] = Price(float(m["input"]), float(m["output"]), float(m["cache_read"]))
    return out


def use_prices(cache: bool = False) -> None:
    """Make ``bench.official`` read these prices (merged over bench/official/prices.json)."""
    import bench.official.estimate as est
    import bench.official.llm as llm
    import bench.official.run as run
    base = llm.load_prices
    if getattr(base, "_claude_compat", False):
        base = base._original                      # type: ignore[attr-defined]

    def load_prices(path: str = llm.PRICES_FILE) -> dict:
        table = dict(base(path))
        table.update(price_table(cache))
        return table

    load_prices._claude_compat = True              # type: ignore[attr-defined]
    load_prices._original = base                   # type: ignore[attr-defined]
    for mod in (llm, run, est):
        mod.load_prices = load_prices
