"""M2 (plan 04 4.1 rule, no __version__) and M8 (version headers, untested-host guard)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import hermes as mod
from hermes import amp_client, host_limits
from hermes.amp_client import AmpClient

PLUGIN_YAML = Path(__file__).resolve().parent.parent / "plugin.yaml"


def _missing(name):
    return patch("hermes_cli.plugins." + name, create=True, new=None)


class HostProbeTests(unittest.TestCase):
    def test_missing_resolver_with_cap_key_assumes_30s(self):
        with patch.object(host_limits, "_cap_key_present", lambda: True), _missing("_resolve_hook_callback_timeout"):
            self.assertEqual(host_limits.hook_timeout_seconds(), 30.0)

    def test_raising_resolver_with_cap_key_assumes_30s(self):
        with patch.object(host_limits, "_cap_key_present", lambda: True), \
             patch("hermes_cli.plugins._resolve_hook_callback_timeout", side_effect=RuntimeError, create=True):
            self.assertEqual(host_limits.hook_timeout_seconds(), 30.0)

    def test_unreadable_cap_key_assumes_30s(self):
        with patch.object(host_limits, "_cap_key_present", lambda: None), _missing("_resolve_hook_callback_timeout"):
            self.assertEqual(host_limits.hook_timeout_seconds(), 30.0)

    def test_missing_resolver_without_cap_key_is_unbounded(self):
        with patch.object(host_limits, "_cap_key_present", lambda: False), _missing("_resolve_hook_callback_timeout"):
            self.assertIsNone(host_limits.hook_timeout_seconds())

    def test_zero_resolver_means_unbounded(self):
        with patch("hermes_cli.plugins._resolve_hook_callback_timeout", return_value=0, create=True):
            self.assertIsNone(host_limits.hook_timeout_seconds())

    def test_missing_tool_resolvers_assume_420s_when_cap_key_present(self):
        with patch.object(host_limits, "_cap_key_present", lambda: True), \
             patch("agent.tool_executor._resolve_sequential_tool_timeout", new=None, create=True), \
             patch("agent.tool_executor._resolve_concurrent_tool_timeout", new=None, create=True):
            self.assertEqual(host_limits.tool_deadline_seconds(), 420.0)

    def test_missing_tool_resolvers_without_cap_key_are_unbounded(self):
        with patch.object(host_limits, "_cap_key_present", lambda: False), \
             patch("agent.tool_executor._resolve_sequential_tool_timeout", new=None, create=True), \
             patch("agent.tool_executor._resolve_concurrent_tool_timeout", new=None, create=True):
            self.assertIsNone(host_limits.tool_deadline_seconds())


class VersionHeaderTests(unittest.TestCase):
    def test_plugin_version_matches_plugin_yaml(self):
        declared = re.search(r'^version:\s*"?([\d.]+)"?', PLUGIN_YAML.read_text(), re.M).group(1)
        self.assertEqual(amp_client.PLUGIN_VERSION, declared)
        self.assertEqual(declared, "0.5.3")

    def test_every_request_carries_version_headers(self):
        client = AmpClient(SimpleNamespace(backend_url="http://amp.invalid", api_key="k"))
        with patch.object(amp_client, "host_version", lambda: "0.21.4"):
            headers = client._headers()
        self.assertEqual(headers["X-AMP-Plugin-Version"], "0.5.3")
        self.assertEqual(headers["X-AMP-Host-Version"], "0.21.4")

    def test_host_version_unknown_when_unreadable(self):
        with patch.dict("sys.modules", {"hermes_cli": None}):
            self.assertEqual(amp_client.host_version(), "unknown")


class UntestedHostGuardTests(unittest.TestCase):
    def test_untested_host_logs_error_once_and_never_raises(self):
        with patch.object(host_limits, "host_version", lambda: "9.9.9", create=True), \
             patch.object(mod, "host_version", lambda: "9.9.9", create=True), \
             self.assertLogs("hermes", level="ERROR") as logs:
            mod._warn_if_untested_host()
        self.assertIn("9.9.9", "\n".join(logs.output))

    def test_tested_or_unknown_host_is_silent(self):
        for version in ("0.21.4", "0.20.1", "0.22.2", "unknown", "0.0.0"):
            with patch.object(mod, "host_version", lambda v=version: v, create=True), \
                 self.assertNoLogs("hermes", level="ERROR"):
                mod._warn_if_untested_host()


if __name__ == "__main__":
    unittest.main()
