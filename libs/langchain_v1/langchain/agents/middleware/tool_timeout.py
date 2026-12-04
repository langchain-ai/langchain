"""Tool timeout middleware for agents."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import ToolMessage

from langchain.agents.middleware.types import AgentMiddleware, AgentState, ContextT, ResponseT

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain_core.tools import BaseTool
    from langgraph.types import Command

    from langchain.agents.middleware.types import ToolCallRequest

logger = logging.getLogger(__name__)

MAX_RUNNING_SYNC_CALLS = 32
"""Sync tool calls one middleware instance lets run at once, timed-out ones included.

A timed-out sync call keeps its thread until the tool returns, so this caps how many
threads tools that hang can hold.
"""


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


def _run_in_thread(
    handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    request: ToolCallRequest,
    on_exit: Callable[[], object],
) -> Future[ToolMessage | Command[Any]]:
    """Start a sync tool call on a daemon thread and return its pending result.

    The thread is a daemon so a call that never returns cannot block interpreter
    exit. It runs in a copy of the caller's context, so the run config stays visible.
    `on_exit` runs when the call returns, however long after its limit that is.
    """
    future: Future[ToolMessage | Command[Any]] = Future()
    context = contextvars.copy_context()

    def run() -> None:
        try:
            future.set_result(context.run(handler, request))
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            on_exit()

    try:
        threading.Thread(target=run, daemon=True, name="tool-timeout").start()
    except BaseException:
        on_exit()
        raise
    return future


class ToolTimeoutMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Stop tool calls that run past a per-tool wall-clock limit.

    Limits come from a table keyed by tool name, or a list of `(tool, seconds)`
    pairs, with a `default` for tools the table does not list. `None` (in the table
    or as `default`) means no limit, so a long-running tool such as a subagent call
    can be exempted while everything else is bounded.

    On timeout, by default, the model receives an error `ToolMessage` naming the
    tool and the limit, so it can retry, narrow the request, or move on instead of
    the run hanging.

    An async call is cancelled. A sync call runs on a separate thread, which Python
    cannot stop, so on timeout the agent stops waiting while the thread finishes
    in the background and its result is discarded. To bound those threads, at most
    `MAX_RUNNING_SYNC_CALLS` sync calls run at once; a call that finds every slot
    held waits for one within its own limit, then times out without starting.
    To stop a model from retrying a hung tool, add `ToolCallLimitMiddleware`.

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

        # Tool objects work as keys when given as pairs:
        timeouts = ToolTimeoutMiddleware([(web_search, 60), (run_tests, 600)])

        agent = create_agent(model, tools=[...], middleware=[timeouts])
        ```
    """

    def __init__(
        self,
        timeouts: Mapping[str, float | None]
        | Iterable[tuple[str | BaseTool, float | None]]
        | None = None,
        *,
        default: float | None = None,
        on_timeout: Literal["continue", "error"] = "continue",
    ) -> None:
        """Initialize `ToolTimeoutMiddleware`.

        Args:
            timeouts: Seconds each tool may run, as a mapping from tool name, or as
                `(tool, seconds)` pairs where the tool is a name or a `BaseTool`
                (tools are unhashable, so they cannot be mapping keys). A tool
                listed with `None` is never bounded, even when `default` is set.
            default: Seconds any tool not in `timeouts` may run. `None` leaves
                unlisted tools unbounded.
            on_timeout: `'continue'` returns the timeout to the model as an error
                `ToolMessage`. `'error'` raises `ToolTimeoutError`, for composing
                with `ToolErrorMiddleware` or `ToolRetryMiddleware` placed outer.

        Raises:
            ValueError: If any limit is not positive.
        """
        super().__init__()
        pairs = timeouts.items() if isinstance(timeouts, Mapping) else timeouts or ()
        self.timeouts = {key if isinstance(key, str) else key.name: limit for key, limit in pairs}
        self.default = default
        self.on_timeout = on_timeout
        for name, limit in [*self.timeouts.items(), ("default", default)]:
            if limit is not None and limit <= 0:
                msg = f"Tool timeout for {name!r} must be positive, got {limit!r}"
                raise ValueError(msg)
        self._sync_slots = threading.BoundedSemaphore(MAX_RUNNING_SYNC_CALLS)
        self.tools = []

    def limit_for(self, tool_name: str) -> float | None:
        """Return the limit for a tool, or `None` if it runs unbounded.

        Args:
            tool_name: Name of the tool being called.
        """
        return self.timeouts.get(tool_name, self.default)

    def _timed_out(self, request: ToolCallRequest, tool_name: str, limit: float) -> ToolMessage:
        """Report a call that ran past its limit, as a message or by raising."""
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

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Run the tool call on a thread and stop waiting at its limit.

        Raises:
            ToolTimeoutError: If the call times out and `on_timeout` is `'error'`.
        """
        tool_name = _tool_name(request)
        limit = self.limit_for(tool_name)
        if limit is None:
            return handler(request)
        deadline = time.monotonic() + limit
        if not self._sync_slots.acquire(timeout=limit):
            logger.warning(
                "All %d sync tool slots are held by calls still running; %r was not started",
                MAX_RUNNING_SYNC_CALLS,
                tool_name,
            )
            return self._timed_out(request, tool_name, limit)
        future = _run_in_thread(handler, request, self._sync_slots.release)
        try:
            return future.result(timeout=max(deadline - time.monotonic(), 0))
        except TimeoutError:
            if future.done():
                # The call finished after all, or raised its own `TimeoutError`.
                return future.result()
            return self._timed_out(request, tool_name, limit)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run the tool call under its limit, cancelling it on timeout.

        Raises:
            ToolTimeoutError: If the call times out and `on_timeout` is `'error'`.
        """
        tool_name = _tool_name(request)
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
            return self._timed_out(request, tool_name, limit)


def _tool_name(request: ToolCallRequest) -> str:
    """Return the name of the tool the request calls."""
    return request.tool.name if request.tool else request.tool_call["name"]
