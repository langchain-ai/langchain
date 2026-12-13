"""Process-global tracing defaults for agent middleware.

`TracePolicy` (from langgraph) shapes what a middleware hook span records. This module
adds a process-wide default that individual middleware override via their own
`trace_policy` attribute. Set it once at startup with `configure_trace_policy`; the
default is read at span-creation time, so it applies to agents built before or after
the call.

`configure_trace_wrap_hooks` is the same kind of default for whether a wrap-style hook
(`wrap_*`) gets a span at all. Individual middleware override it via `trace_wrap_hooks`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from langgraph.types import TracePolicy

if TYPE_CHECKING:
    from collections.abc import Callable

_DEFAULT_TRACE_POLICY: TracePolicy | None = None
_TRACE_WRAP_HOOKS_BY_DEFAULT: bool = True


def configure_trace_policy(policy: TracePolicy | None) -> None:
    """Set the process-wide default `TracePolicy` for agent middleware hook spans.

    Call once at startup. A middleware's own `trace_policy` overrides this wholesale
    (no field-level merge). Pass `None` to clear the default.
    """
    global _DEFAULT_TRACE_POLICY  # noqa: PLW0603 - process-wide default, set once at startup
    _DEFAULT_TRACE_POLICY = policy


def configure_trace_wrap_hooks(*, enabled: bool) -> None:
    """Set the process-wide default for tracing agent middleware wrap-style hooks.

    By default, each middleware's `wrap_model_call` and `wrap_tool_call` hook runs in a
    trace span of its own, so every model call and tool call is nested inside one span
    per middleware that defines the hook. Pass `enabled=False` to run the hooks without
    those spans, which removes their cost from agents with many middleware.

    Call once at startup; it applies to agents built before or after the call. A
    middleware's own `trace_wrap_hooks` overrides this, so the spans can be turned off
    here and kept for the middleware whose timing is worth recording. Only the hooks'
    own spans are affected: the model call, the tool call and the node-style hooks
    (`before_*`/`after_*`) are traced as before.

    Args:
        enabled: Whether wrap-style hooks get a trace span when the middleware does not
            say otherwise.
    """
    global _TRACE_WRAP_HOOKS_BY_DEFAULT  # noqa: PLW0603 - process-wide default, set once at startup
    _TRACE_WRAP_HOOKS_BY_DEFAULT = enabled


def _trace_wrap_hooks_by_default() -> bool:
    """Whether a middleware that leaves `trace_wrap_hooks` unset has its hooks traced."""
    return _TRACE_WRAP_HOOKS_BY_DEFAULT


def _resolve(mw_policy: TracePolicy | None) -> TracePolicy | None:
    """The effective policy: the middleware's own if set, else the global default."""
    return mw_policy if mw_policy is not None else _DEFAULT_TRACE_POLICY


def _resolved_transform(
    mw_policy: TracePolicy | None,
    field: Literal["process_inputs", "process_outputs"],
) -> Callable[[Any], Any]:
    """A trace processor that resolves the effective policy at call time.

    Reading the global at call time (not build time) means `configure_trace_policy` can
    run after `create_agent` and still apply. Passes the value through unchanged when no
    effective policy defines `field`.
    """

    def process(value: Any) -> Any:
        effective = _resolve(mw_policy)
        fn = getattr(effective, field) if effective is not None else None
        return fn(value) if fn is not None else value

    return process


def _node_trace_policy(mw_policy: TracePolicy | None) -> TracePolicy:
    """Build the resolver-backed `TracePolicy` for a middleware's node hook."""
    return TracePolicy(
        process_inputs=_resolved_transform(mw_policy, "process_inputs"),
        process_outputs=_resolved_transform(mw_policy, "process_outputs"),
    )
