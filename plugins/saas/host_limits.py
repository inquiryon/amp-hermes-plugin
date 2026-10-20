"""Hermes host time limits that bound how long a governed call may wait for AMP.

A governed tool call waits for a human reviewer inside Hermes's ``pre_tool_call``
hook. Three limits apply, and the shortest one wins:

* ``AMP_HITL_TIMEOUT_MINUTES`` — the plugin's own review window;
* ``plugins.hook_callback_timeout`` — Hermes >= v2026.9 abandons a hook after
  this many seconds (default 30, max 600, ``0`` = unbounded) and suppresses the
  plugin for 60 s;
* ``timeouts.tools.sequential_call`` / ``timeouts.tools.concurrent_batch`` —
  Hermes's per-call / per-batch tool deadline (default 420 s), which also covers
  time spent in ``pre_tool_call``.

The plugin returns its own block message shortly before the binding limit so
Hermes never has to time the hook or tool out. Both Hermes resolvers are private
APIs; a failure to resolve them falls back to the documented defaults on hosts that
have the setting, and to "no limit" (None) on older hosts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

# Stop waiting this long before the binding limit, capped at a quarter of the
# limit so small budgets (e.g. a 10 s hook timeout) still leave time to poll.
MARGIN_CAP_SECONDS = 15.0
MARGIN_FRACTION = 0.25

HOOK_LIMIT_NAME = "plugins.hook_callback_timeout"
TOOL_LIMIT_NAME = "timeouts.tools.sequential_call/concurrent_batch"


def _positive(value: object) -> Optional[float]:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


# Documented Hermes defaults, used when a private resolver is missing or raises on a host
# that has the setting (plan 04 4.1). The shorter budget costs availability, never safety.
DEFAULT_HOOK_SECONDS = 30.0
DEFAULT_TOOL_SECONDS = 420.0


def _cap_key_present() -> Optional[bool]:
    """Whether this host knows ``plugins.hook_callback_timeout`` (Hermes >= 0.20.6).

    A capability probe, not ``__version__`` (0.22.x reports "0.0.0" without an install
    stamp). None = unreadable; callers treat that like True (shorter budget).
    """
    try:
        from hermes_cli.config_defaults import DEFAULT_CONFIG
        return "hook_callback_timeout" in (DEFAULT_CONFIG.get("plugins") or {})
    except Exception:
        return None


def hook_timeout_seconds() -> Optional[float]:
    """Hermes ``pre_tool_call`` budget in seconds; None when unbounded.

    A missing or raising resolver means 30 s unless the host has no such setting (older
    hosts have no hook cap). ``0`` from the resolver is "unbounded".
    """
    try:
        from hermes_cli.plugins import _resolve_hook_callback_timeout as resolver
        if not callable(resolver):
            raise AttributeError("resolver missing")
        return _positive(resolver())
    except Exception:
        return None if _cap_key_present() is False else DEFAULT_HOOK_SECONDS


def tool_deadline_seconds() -> Optional[float]:
    """Shortest Hermes tool deadline (sequential or concurrent); None when unbounded.

    The hook cannot tell which executor runs the call, so it assumes the stricter one.
    If no resolver yields a value on a host that has the setting, assume 420 s.
    """
    try:
        from agent import tool_executor
    except Exception:
        tool_executor = None
    limits: List[float] = []
    for resolver_name in ("_resolve_sequential_tool_timeout", "_resolve_concurrent_tool_timeout"):
        resolver = getattr(tool_executor, resolver_name, None)
        if not callable(resolver):
            continue
        try:
            value = _positive(resolver())
        except Exception:
            continue
        if value is not None:
            limits.append(value)
    if limits:
        return min(limits)
    return None if _cap_key_present() is False else DEFAULT_TOOL_SECONDS


@dataclass(frozen=True)
class WaitBudget:
    """How long one governed call may wait for an AMP decision."""

    deadline: float          # absolute time.time() value
    limit_seconds: float     # the binding limit before the safety margin
    host_limit_name: str     # Hermes setting that binds; "" when AMP_HITL_TIMEOUT_MINUTES binds
    margin_seconds: float = 0.0  # deadline = start + limit - margin

    @property
    def grace_seconds(self) -> float:
        """Extra time a post-deadline bookkeeping write (e.g. the late-workitem marker) may
        wait for the session-store lock: at most half the margin, so it stays inside the
        Hermes limit even for small hook budgets."""
        return min(1.0, 0.5 * self.margin_seconds)

    @property
    def host_limited(self) -> bool:
        return bool(self.host_limit_name)


def compute_budget(
    started_at: float,
    hitl_timeout_seconds: float,
    *,
    hook_timeout: Optional[float],
    tool_deadline: Optional[float],
) -> WaitBudget:
    candidates: List[Tuple[float, str]] = [(max(float(hitl_timeout_seconds), 0.0), "")]
    if hook_timeout is not None:
        candidates.append((hook_timeout, HOOK_LIMIT_NAME))
    if tool_deadline is not None:
        candidates.append((tool_deadline, TOOL_LIMIT_NAME))
    # Ties go to the AMP timeout (listed first): its message is the familiar one.
    limit, name = min(candidates, key=lambda item: item[0])
    margin = min(MARGIN_CAP_SECONDS, MARGIN_FRACTION * limit)
    return WaitBudget(
        deadline=started_at + limit - margin, limit_seconds=limit, host_limit_name=name, margin_seconds=margin
    )


def limits_shorter_than(seconds: float) -> List[Tuple[str, float]]:
    """Hermes limits that would cut an AMP review shorter than ``seconds``."""
    found: List[Tuple[str, float]] = []
    for name, value in ((HOOK_LIMIT_NAME, hook_timeout_seconds()), (TOOL_LIMIT_NAME, tool_deadline_seconds())):
        if value is not None and value < seconds:
            found.append((name, value))
    return found
