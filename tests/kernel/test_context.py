import asyncio

import pytest

from polis.kernel import Context, Harness, KernelError, MissingService, Plugin, apply_patch


def run(coro):
    return asyncio.run(coro)


def test_services_and_effects_unwind_on_dispose():
    async def main():
        root = Context()

        class P(Plugin):
            name = "p"
            provides = ("greeter",)

            def setup(self):
                self.ctx.provide("greeter", lambda: "hi")
                self.ctx.on("ping", lambda: "pong")

        child = await root.plugin(P)
        assert root.greeter() == "hi"
        assert await root.serial("ping") == ["pong"]
        assert "p" in root.loaded()
        await child.dispose()
        assert not root.has("greeter")
        assert await root.serial("ping") == []
        with pytest.raises(MissingService):
            root.greeter
    run(main())


def test_requires_is_checked():
    class Needs(Plugin):
        name = "needs"
        requires = ("llm",)

    with pytest.raises(MissingService):
        run(Context().plugin(Needs))


def test_waterfall_can_rewrite_and_short_circuit():
    async def main():
        root = Context()
        root.on("x", lambda v, nxt: nxt(v + 1), priority=10)
        root.on("x", lambda v, nxt: nxt(v * 10))
        assert await root.waterfall("x", 1, final=lambda v: v + 0.5) == 20.5

        async def stop(v, nxt):
            return "intercepted"
        root.on("y", stop)
        root.on("y", lambda v, nxt: pytest.fail("must not run"), priority=-1)
        assert await root.waterfall("y", 0, final=lambda v: "final") == "intercepted"
    run(main())


def test_bail_serial_parallel_emit():
    async def main():
        root = Context()
        seen = []
        root.on("b", lambda: None)
        root.on("b", lambda: "first")
        root.on("b", lambda: "second")
        assert await root.bail("b") == "first"

        async def slow(i):
            await asyncio.sleep(0.01)
            return i
        root.on("p", lambda: slow(1))
        root.on("p", lambda: slow(2))
        assert sorted(await root.parallel("p")) == [1, 2]
        root.on("e", lambda x: seen.append(x))
        root.on("e", lambda x: 1 / 0)  # a broken listener does not break emit
        root.emit("e", 5)
        assert seen == [5]
    run(main())


def test_background_tasks_are_cancelled():
    async def main():
        root = Context()
        child = Context(root, "c")
        t = child.task(asyncio.sleep(100))
        await child.dispose()
        await asyncio.sleep(0)
        assert t.cancelled()
    run(main())


def test_replace_service_restores_previous():
    async def main():
        root = Context()
        root.provide("llm", "default")
        c = Context(root, "override")
        c.provide("llm", "mock", replace=True)
        assert root.llm == "mock"
        await c.dispose()
        assert root.llm == "default"
        with pytest.raises(KernelError):
            root.provide("llm", "again")
    run(main())


def test_patch_layers():
    rows = [{"use": "a.b.llm"}, {"use": "a.b.tools", "config": {"x": 1}}, {"use": "a.b.web"}]
    out = apply_patch(rows, [
        {"id": "llm", "use": "a.b.llm_scripted"},
        {"id": "tools", "config": {"y": 2}},
        {"id": "web", "disable": True},
        {"id": "extra", "use": "a.b.extra", "after": "llm"},
    ])
    assert [r["id"] for r in out] == ["llm", "extra", "tools"]
    assert out[0]["use"] == "a.b.llm_scripted"
    assert out[2]["config"] == {"x": 1, "y": 2}


def test_harness_loads_rows_and_config_dataclass(tmp_path):
    import dataclasses
    import sys
    import types

    mod = types.ModuleType("polis_test_plugin_mod")

    class P(Plugin):
        name = "thing"

        @dataclasses.dataclass
        class Config:
            n: int = 1

        def setup(self):
            self.ctx.provide("thing", self.config.n)

    mod.Plugin = P
    sys.modules["polis_test_plugin_mod"] = mod

    async def main():
        h = Harness([{"use": "polis_test_plugin_mod", "config": {"n": 7}}], workspace=str(tmp_path))
        async with h:
            assert h.ctx.thing == 7
        assert not h.ctx.has("thing")
        with pytest.raises(KernelError):
            await Harness([{"use": "polis_test_plugin_mod", "config": {"bad": 1}}]).start()
    run(main())
