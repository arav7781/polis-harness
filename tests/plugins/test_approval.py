import asyncio

import pytest

from polis.kernel import KernelError
from polis.kernel.services import ToolInvocation
from polis.kernel.types import AgentSpec, ApprovalRequest, Decision, ToolCall
from polis.plugins import approval as ap
from polis.testing import make_ctx


def run(coro):
    return asyncio.run(coro)


def req(tool="t", permission="read", agent_id="", **args):
    return ApprovalRequest(tool=tool, arguments=args, permission=permission, agent_id=agent_id)


async def load(config=None, **services):
    root = await make_ctx(**services)
    child = await root.plugin(ap.Plugin, config)
    return root, child, root.approval


class Settings:
    def __init__(self, d):
        self.d = d

    def get(self, key, default=None):
        return self.d.get(key, default)

    def section(self, name):
        return {}


def test_workspace_write_is_default_preset():
    async def main():
        root, _, a = await load()
        for perm in ("read", "write", "memory", "board", "spawn", "none"):
            assert (await a.check(req(permission=perm))).verdict == "allow", perm
        for perm in ("exec", "network"):  # ask -> unattended deny
            d = await a.check(req(permission=perm))
            assert d.verdict == "deny" and d.reason == ap.UNATTENDED_REASON
    run(main())


def test_read_only_and_full_auto_presets():
    async def main():
        _, _, a = await load(ap.Plugin.Config(default_preset="read-only"))
        allowed = {p for p in ap.PERMISSIONS if (await a.check(req(permission=p))).verdict == "allow"}
        assert allowed == {"read", "none", "memory", "board"}
        _, _, b = await load(ap.Plugin.Config(default_preset="full-auto"))
        for p in ap.PERMISSIONS:
            assert (await b.check(req(permission=p))).verdict == "allow"
    run(main())


def test_check_never_returns_ask():
    async def main():
        _, _, a = await load(ap.Plugin.Config(rules=[{"tool": "*", "verdict": "ask"}]))
        for p in ap.PERMISSIONS:
            assert (await a.check(req(permission=p))).verdict in ("allow", "deny")
    run(main())


def test_unknown_preset_falls_back_to_read_only():
    async def main():
        _, _, a = await load(ap.Plugin.Config(default_preset="nonsense"))
        assert (await a.check(req(permission="read"))).verdict == "allow"
        assert (await a.check(req(permission="write"))).verdict == "deny"
    run(main())


def test_preset_resolver_and_undo():
    async def main():
        _, _, a = await load()
        undo = a.set_preset_resolver(lambda r: "read-only" if r.agent_id == "ro" else None)
        assert (await a.check(req(permission="write", agent_id="ro"))).verdict == "deny"
        assert (await a.check(req(permission="write", agent_id="other"))).verdict == "allow"
        undo()
        assert (await a.check(req(permission="write", agent_id="ro"))).verdict == "allow"
    run(main())


def test_resolver_exception_does_not_crash():
    async def main():
        _, _, a = await load()
        a.set_preset_resolver(lambda r: 1 / 0)
        assert (await a.check(req(permission="write"))).verdict == "allow"
    run(main())


def test_preset_linked_through_tool_pipeline_listener():
    async def main():
        root, _, a = await load()

        class FakeAgent:
            id = "agent_x"
            spec = AgentSpec(permission_preset="full-auto")
        inv = ToolInvocation(ToolCall("c1", "sh", {}), None, agent=FakeAgent())
        out = await root.waterfall("tools/pre-execute", inv)
        assert out is inv
        assert (await a.check(req(permission="exec", agent_id="agent_x"))).verdict == "allow"
    run(main())


def test_preset_from_optional_agents_service():
    class Agents:
        def get(self, aid):
            class A:
                spec = AgentSpec(permission_preset="read-only")
            return A() if aid == "a1" else None

    async def main():
        _, _, a = await load(agents=Agents())
        assert (await a.check(req(permission="write", agent_id="a1"))).verdict == "deny"
        assert (await a.check(req(permission="write", agent_id="zz"))).verdict == "allow"
    run(main())


def test_rules_first_match_wins_and_globs():
    async def main():
        rules = [
            {"tool": "shell", "permission": "exec", "verdict": "allow", "args_match": {"command": r"^git status"}},
            {"tool": "shell", "verdict": "deny"},
            {"tool": "web_*", "verdict": "allow"},
        ]
        _, _, a = await load(ap.Plugin.Config(rules=rules))
        d = await a.check(req("shell", "exec", command="git status -s"))
        assert d.verdict == "deny"  # a deny rule wins over an earlier allow
        _, _, b = await load(ap.Plugin.Config(rules=[rules[0], rules[2]]))
        assert (await b.check(req("shell", "exec", command="git status -s"))).verdict == "allow"
        assert (await b.check(req("shell", "exec", command="ls"))).verdict == "deny"  # preset ask, unattended
        assert (await b.check(req("web_fetch", "network", url="x"))).verdict == "allow"
        assert (await b.check(req("webfetch", "network"))).verdict == "deny"
    run(main())


def test_first_non_deny_match_wins():
    async def main():
        rules = [{"tool": "x", "verdict": "allow"}, {"tool": "x", "verdict": "ask"}]
        _, _, a = await load(ap.Plugin.Config(rules=rules))
        d = await a.check(req("x", "exec"))
        assert d.verdict == "allow" and d.by == "rule:rules[0]"
    run(main())


def test_args_match_all_keys_and_star_key():
    async def main():
        rules = [{"tool": "t", "verdict": "deny", "args_match": {"a": "^1$", "b": "two"}},
                 {"tool": "u", "verdict": "deny", "args_match": {"*": "secret"}}]
        _, _, a = await load(ap.Plugin.Config(rules=rules))
        assert (await a.check(req("t", a="1", b="two"))).verdict == "deny"
        assert (await a.check(req("t", a="1"))).verdict == "allow"          # b missing: no match
        assert (await a.check(req("t", a="2", b="two"))).verdict == "allow"
        assert (await a.check(req("u", x="ok", y="my secret"))).verdict == "deny"
        assert (await a.check(req("u", x="ok", y=["a", "secret"]))).verdict == "deny"  # lists joined
        assert (await a.check(req("u", x="ok"))).verdict == "allow"
    run(main())


def test_default_deny_rules_beat_full_auto():
    async def main():
        _, _, a = await load(ap.Plugin.Config(default_preset="full-auto",
                                               rules=[{"tool": "*", "verdict": "allow"}]))
        bad = ["rm -rf /", "sudo rm -rf / ", "rm -fr /*", "rm -rf ~", "rm -r -f --no-preserve-root /",
               ":(){ :|:& };:", "mkfs.ext4 /dev/sda1", "dd if=/dev/zero of=/dev/sda"]
        for cmd in bad:
            d = await a.check(req("shell", "exec", command=cmd))
            assert d.verdict == "deny", cmd
            assert d.by.startswith("rule:deny_rules")
        for cmd in ["rm -rf ./build", "rm -rf /tmp/x", "ls /", "rm foo"]:
            assert (await a.check(req("shell", "exec", command=cmd))).verdict == "allow", cmd
        assert (await a.check(req("shell", "exec", argv=["rm", "-rf", "/"]))).verdict == "deny"
    run(main())


def test_deny_rules_can_be_replaced():
    async def main():
        _, _, a = await load(ap.Plugin.Config(default_preset="full-auto", deny_rules=[]))
        assert (await a.check(req("shell", "exec", command="rm -rf /"))).verdict == "allow"
    run(main())


def test_rules_from_settings_and_settings_preset():
    async def main():
        s = Settings({"approval.rules": [{"tool": "net", "verdict": "allow"}],
                      "approval.default_preset": "read-only"})
        _, _, a = await load(settings=s)
        assert (await a.check(req("net", "network"))).verdict == "allow"
        assert (await a.check(req("w", "write"))).verdict == "deny"
    run(main())


def test_bad_rules_rejected():
    async def main():
        for bad in [{"verdict": "maybe"}, {"tool": "x", "args_match": {"a": "("}}, {"tool": "x", "oops": 1}]:
            with pytest.raises(KernelError):
                await load(ap.Plugin.Config(rules=[bad]))
    run(main())


def test_asker_resolves_and_always_is_cached():
    async def main():
        _, _, a = await load()
        calls = []

        async def asker(r):
            calls.append(r.tool)
            if r.tool == "once":
                return Decision("allow", "ok", "user")
            if r.tool == "always":
                return Decision("allow", "ok", "always")
            return Decision("deny", "no", "user")
        a.set_asker(asker)
        assert (await a.check(req("once", "exec"))).verdict == "allow"
        assert (await a.check(req("once", "exec"))).verdict == "allow"
        assert calls == ["once", "once"]
        assert (await a.check(req("always", "exec"))).verdict == "allow"
        d = await a.check(req("always", "exec"))
        assert d.verdict == "allow" and d.by == "always"
        assert calls.count("always") == 1
        # cached per (tool, permission): another permission asks again
        await a.check(req("always", "network"))
        assert calls.count("always") == 2
        assert (await a.check(req("nope", "exec"))).verdict == "deny"
        # deny rules still win over the cache
        a.add_rule({"tool": "always", "verdict": "deny"})
        assert (await a.check(req("always", "exec"))).verdict == "deny"
    run(main())


def test_asker_is_serialized_and_bad_answers_deny():
    async def main():
        _, _, a = await load()
        active, peak = 0, 0

        async def asker(r):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return Decision("allow", "", "always")
        a.set_asker(asker)
        ds = await asyncio.gather(*(a.check(req("s", "exec")) for _ in range(5)))
        assert all(d.verdict == "allow" for d in ds) and peak == 1

        a.set_asker(lambda r: Decision("ask"))
        assert (await a.check(req("q", "exec"))).verdict == "deny"

        async def boom(r):
            raise RuntimeError("x")
        a.set_asker(boom)
        d = await a.check(req("q", "exec"))
        assert d.verdict == "deny" and "asker failed" in d.reason
    run(main())


def test_assume_yes_allows_asks_but_not_denies():
    async def main():
        _, _, a = await load(ap.Plugin.Config(assume_yes=True))
        assert (await a.check(req("sh", "exec", command="ls"))).verdict == "allow"
        assert (await a.check(req("sh", "exec", command="rm -rf /"))).verdict == "deny"
        _, _, b = await load(settings=Settings({"approval.yes": True}))
        assert (await b.check(req("sh", "exec"))).verdict == "allow"
    run(main())


def test_emits_decision_event():
    async def main():
        root, _, a = await load()
        seen = []
        root.on("approval/decision", lambda r, d: seen.append((r.tool, d.verdict)))
        await a.check(req("x", "read"))
        await a.check(req("y", "exec"))
        assert seen == [("x", "allow"), ("y", "deny")]
    run(main())


def test_register_preset_and_dispose_unwinds():
    async def main():
        root, child, a = await load()
        undo = a.register_preset("exec-only", {"exec": "allow"})
        a.set_preset_resolver(lambda r: "exec-only")
        assert (await a.check(req(permission="exec"))).verdict == "allow"
        assert (await a.check(req(permission="read"))).verdict == "deny"
        undo()
        assert "exec-only" not in a.presets
        await child.dispose()
        assert not root.has("approval")
        assert root.bus.listeners("tools/pre-execute") == []
    run(main())
