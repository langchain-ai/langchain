"""Tool timeout middleware for agents."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import ToolMessage

from langchain.agents.middleware.types import AgentMiddleware, AgentState, ContextT, ResponseT

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from langgraph.types import Command

    from langchain.agents.middleware.types import ToolCallRequest

logger = logging.getLogger(__name__)


class ToolTimeoutError(TimeoutError):
    """A tool call ran past its time limit."""

    def __init__(self, tool: str, timeout: float) -> None:
        """Record which tool timed out and after how long.

        Args:
            tool: Name of the tool that was called.
            timeout: The limit the call ran past, in seconds.
        """
        msg = (
            f"Tool {tool!r} timed out after {timeout:g} seconds. It may still be running, "
            "so retrying may repeat its work."
        )
        super().__init__(msg)
        self.tool = tool
        self.timeout = timeout


class ToolTimeoutMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Stop tool calls that run past a per-tool wall-clock limit.

    Limits come from a table keyed by tool name, with a `default` for tools the table
    does not list. `None` (in the table or as `default`) means no limit, so a long-running
    tool such as a subagent call can be exempted while everything else is bounded.

    On timeout the call is cancelled and, by default, the model receives an error
    `ToolMessage` naming the tool and the limit, so it can retry, narrow the request,
    or move on instead of the run hanging.

    Only the async path is bounded. A sync tool runs in a thread that cannot be
    cancelled, so on the sync path calls pass through unchanged.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import ToolTimeoutMiddleware

        timeouts = ToolTimeoutMiddleware(
            {
                "web_search": 60,
                "run_tests": 600,
                "task": None,  # never time out subagents
            },
            default=300,
        )

        agent = create_agent(model, tools=[...], middleware=[timeouts])
        ```
    """

    def __init__(
        self,
        timeouts: Mapping[str, float | None] | None = None,
        *,
        default: float | None = None,
        on_timeout: Literal["continue", "error"] = "continue",
    ) -> None:
        """Initialize `ToolTimeoutMiddleware`.

        Args:
            timeouts: Seconds each named tool may run. A tool listed with `None` is
                never bounded, even when `default` is set.
            default: Seconds any tool not in `timeouts` may run. `None` leaves
                unlisted tools unbounded.
            on_timeout: `'continue'` returns the timeout to the model as an error
                `ToolMessage`. `'error'` raises `ToolTimeoutError`, for composing
                with `ToolErrorMiddleware` or `ToolRetryMiddleware` placed outer.

        Raises:
            ValueError: If any limit is not positive.
        """
        super().__init__()
        self.timeouts = dict(timeouts or {})
        self.default = default
        self.on_timeout = on_timeout
        for name, limit in [*self.timeouts.items(), ("default", default)]:
            if limit is not None and limit <= 0:
                msg = f"Tool timeout for {name!r} must be positive, got {limit!r}"
                raise ValueError(msg)
        self.tools = []

    def limit_for(self, tool_name: str) -> float | None:
        """Return the limit for a tool, or `None` if it runs unbounded.

        Args:
            tool_name: Name of the tool being called.
        """
        return self.timeouts.get(tool_name, self.default)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Pass sync calls through; a running sync tool cannot be cancelled."""
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run the tool call under its limit.

        Raises:
            ToolTimeoutError: If the call times out and `on_timeout` is `'error'`.
        """
        tool_name = request.tool.name if request.tool else request.tool_call["name"]
        limit = self.limit_for(tool_name)
        if limit is None:
            return await handler(request)
        scope = asyncio.timeout(limit)
        try:
            async with scope:
                return await handler(request)
        except TimeoutError:
            if not scope.expired():
                # The tool raised its own `TimeoutError`; that is not ours to report.
                raise
            error = ToolTimeoutError(tool_name, limit)
            logger.warning("%s", error)
            if self.on_timeout == "error":
                raise error from None
            return ToolMessage(
                content=f"Error: {error}",
                tool_call_id=request.tool_call["id"],
                name=tool_name,
                status="error",
            )
