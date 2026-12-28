---
name: plugin-development
description: How to write a Polis harness plugin - module layout, the Plugin class, Config dataclass, provide/on/effect/task, events, and testing with polis.testing. Load before adding or changing anything under polis/plugins/.
---
# Writing a Polis plugin

Everything in Polis is a plugin: the agent loop, the model adapter, tools,
sessions, the board. A plugin gets a child `Context`, registers things on it,
and **everything it registers is undone when that context is disposed**.

## Layout

* `polis/plugins/<id>.py` (or a package `polis/plugins/<id>/__init__.py`).
* A module docstring explaining the design.
* `class Plugin(polis.kernel.Plugin)` with `name`, `requires` (services that
  must already exist), `provides` (services you register), an optional
  `Config` dataclass, and `setup()` (sync or async).
* Tests in `tests/plugins/test_<id>.py`, using `asyncio.run` (no
  pytest-asyncio), fast and deterministic, no network, never a paid model.

Shared types live in `polis/kernel/types.py`; service protocols, `Tool`,
`ToolInvocation`, `ToolDenied`, `AgentStop` and the `EVENTS` list live in
`polis/kernel/services.py`. Do not redefine them.

## The rules

* Register only through the context: `ctx.provide(name, impl)`,
  `ctx.on(event, fn, priority=0)`, `ctx.effect(undo_fn)`, `ctx.task(coro)`.
  If another service hands you a remover (e.g. `tools.register(...)`), wrap
  it: `ctx.effect(tools.register(tool))`.
* Optional services may be absent: `ctx.get("cost")` can be `None`. Never
  crash because of it. `ctx.require(name)` / `ctx.<name>` only for what you
  list in `requires`.
* Workspace: `ctx.root().workspace` (may be `None` in tests; fall back to
  `os.getcwd()`), or `inv.workspace` / `agent.workspace` when you have one.
* Global settings: `ctx.get("settings").get("section.key", default)`.
* Events: `emit` (sync notify), `serial`, `bail` (first non-None wins),
  `parallel`, `waterfall` (`fn(value, next)`; `await next(value)` to go on).
  Use names from `EVENTS`; add your own under your plugin's prefix.
* Tool handlers return a `ToolResult` or a str / JSON-able value. Raise for
  errors; the pipeline turns exceptions into error results for the model.

## Minimal example

```python
"""Echo: a tiny example plugin providing a service and a tool."""
from __future__ import annotations

from dataclasses import dataclass

from polis.kernel import Plugin as BasePlugin
from polis.kernel.services import Tool


@dataclass
class Config:
    prefix: str = "echo: "


class Echo:
    def __init__(self, prefix: str):
        self.prefix = prefix

    def say(self, text: str) -> str:
        return self.prefix + text


class Plugin(BasePlugin):
    name = "echo"
    provides = ("echo",)
    Config = Config

    def setup(self) -> None:
        cfg = self.config or Config()
        svc = Echo(cfg.prefix)
        self.ctx.provide("echo", svc)
        tools = self.ctx.get("tools")
        if tools is not None:
            self.ctx.effect(tools.register(Tool(
                "echo", "Repeat the text back.",
                {"type": "object", "properties": {"text": {"type": "string"}},
                 "required": ["text"]},
                lambda args, inv: svc.say(args["text"]), permission="none")))
        self.ctx.on("agent/finish", lambda agent, result: None)
```

## Testing it

```python
import asyncio
from polis.kernel.services import ToolInvocation
from polis.kernel.types import ToolCall
from polis.testing import SimpleTools, make_ctx
from polis.plugins import echo


def test_echo_tool_and_dispose():
    async def go():
        tools = SimpleTools()
        root = await make_ctx(tools=tools)
        child = await root.plugin(echo.Plugin, echo.Config(prefix="> "))
        res = await tools.execute(ToolInvocation(ToolCall("c1", "echo", {"text": "hi"}), None))
        assert res.content == "> hi"
        await child.dispose()               # everything unwinds
        assert root.get("echo") is None and tools.get("echo") is None
    asyncio.run(go())
```

Other fakes in `polis.testing`: `FakeLLM` (queued responses or a function),
`tool_call(name, **args)`, `MemorySessions`, `AllowAll`, `fake_plugin`,
`project_messages`.

## Composing

Plugins are loaded from ordered rows (`polis/bundles.py`). Swap one with a
patch row, e.g. `{"id": "llm", "use": "polis.plugins.llm_scripted"}`, or
disable it with `{"id": "mcp", "disable": true}`. A user can also patch rows
in `~/.polis/config.toml` or `./polis.toml`.
