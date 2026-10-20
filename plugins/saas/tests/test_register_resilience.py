"""M1: optional registrations must never unload the governance hooks (RC5)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import hermes as mod


def _ctx(**missing_or_raising):
    names = ["register_hook", "register_cli_command", "register_tool", "register_skill", "register_middleware"]
    ctx = SimpleNamespace(**{n: Mock() for n in names})
    for name, behaviour in missing_or_raising.items():
        if behaviour is None:
            delattr(ctx, name)
        else:
            setattr(ctx, name, Mock(side_effect=behaviour))
    ctx.hooks = ctx.register_hook
    return ctx


def _hook_names(ctx):
    return [c.args[0] for c in ctx.register_hook.call_args_list]


class RegisterSurvivesTests(unittest.TestCase):
    def _register(self, ctx):
        with patch.object(mod, "_register_exit_finalizer"), patch.object(mod, "_log_short_host_limits"), \
             self.assertLogs("hermes", level="ERROR"):
            mod.register(ctx)

    def test_register_survives_ctx_without_register_cli_command(self):
        ctx = _ctx(register_cli_command=None)
        self._register(ctx)
        self.assertIn("pre_tool_call", _hook_names(ctx))
        self.assertEqual(ctx.register_tool.call_count, 3)

    def test_register_survives_register_tool_typeerror(self):
        ctx = _ctx(register_tool=TypeError("renamed kwarg"))
        self._register(ctx)
        self.assertIn("pre_tool_call", _hook_names(ctx))
        self.assertEqual(len(_hook_names(ctx)), 9)

    def test_register_survives_register_middleware_failure(self):
        ctx = _ctx(register_middleware=RuntimeError("gone"))
        with patch.object(mod._PLUGIN, "_config", SimpleNamespace(
                llm_governance_enabled=True, llm_governance_mode="enforce", hitl_timeout_minutes=10)), \
             patch.object(mod, "_LLM_BLOCKED_AVAILABLE", True):
            self._register(ctx)
        self.assertIn("pre_tool_call", _hook_names(ctx))

    def test_pre_tool_call_hook_registered_before_optional_apis(self):
        order = []
        ctx = _ctx()
        ctx.register_hook.side_effect = lambda *a, **k: order.append(("hook", a[0]))
        ctx.register_cli_command.side_effect = lambda **k: order.append(("opt", "cli"))
        ctx.register_tool.side_effect = lambda **k: order.append(("opt", "tool"))
        with patch.object(mod, "_register_exit_finalizer"), patch.object(mod, "_log_short_host_limits"):
            mod.register(ctx)
        last_hook = max(i for i, (k, _) in enumerate(order) if k == "hook")
        first_opt = min(i for i, (k, _) in enumerate(order) if k == "opt")
        self.assertLess(last_hook, first_opt)
        self.assertEqual(sum(1 for k, _ in order if k == "hook"), 9)


if __name__ == "__main__":
    unittest.main()
