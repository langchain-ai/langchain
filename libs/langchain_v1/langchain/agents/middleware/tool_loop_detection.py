"""Tool loop detection middleware for agents."""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    add_notification_metadata,
    get_notification_metadata,
)
from typing_extensions import override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ResponseT,
    TracePolicy,
    hook_config,
    omit_payload,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from langchain_core.messages import AnyMessage, ToolCall
    from langchain_core.tools import BaseTool
    from langgraph.runtime import Runtime
    from langgraph.types import Command

    from langchain.agents.middleware.types import ToolCallRequest

LoopReason = Literal["repeated_call", "unknown_tool"]
"""Why `ToolLoopDetectionMiddleware` blocked or stopped a tool call.

- `'repeated_call'`: The tool was called with the same arguments and kept returning
    the same result.
- `'unknown_tool'`: The tool is not available, and the model kept calling it.
"""

_SOURCE = "tool_loop_detection"
"""Notification source of the `ToolMessage`s this middleware adds or marks."""

_MIN_THRESHOLD = 2

_BLOCKED = "blocked"
_STOPPED = "stopped"
_UNKNOWN_TOOL = "unknown_tool"

_STOPPED_OTHER_CALL_TEXT = (
    "Not executed: execution stopped because another tool call in the same response was "
    "repeated too many times."
)


class _Repeat(NamedTuple):
    """A pending tool call, numbered among the identical calls counted before it."""

    position: int
    """Position of the tool call among the pending tool calls."""
    tool_call: ToolCall
    attempt: int
    reason: LoopReason


def _dumps(value: Any) -> str:
    """Serialize `value` so that equal values give equal strings, whatever the key order."""
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"


def _nudge_text(name: str, attempt: int, reason: LoopReason) -> str:
    """The error the model gets for a repeated tool call that was not executed."""
    earlier = _times(attempt - 1)
    if reason == "unknown_tool":
        return (
            f"Not executed: '{name}' is not an available tool, and calling it has already "
            f"failed {earlier}. Do not call it again. Use one of the available tools or ask "
            "the user for help."
        )
    return (
        f"Not executed: '{name}' was already called {earlier} with these exact arguments "
        "without a different result. Do not repeat it. Use the earlier result, try a "
        "different approach, or ask the user for help."
    )


def _stopped_text(name: str, attempt: int, reason: LoopReason) -> str:
    """The error the model gets for the tool call that stopped the agent."""
    if reason == "unknown_tool":
        return (
            f"Not executed: '{name}' is not an available tool and was called "
            f"{_times(attempt)}, so execution stopped."
        )
    return (
        f"Not executed: '{name}' was called {_times(attempt)} with the same arguments "
        "without a different result, so execution stopped."
    )


def _final_text(name: str, attempt: int, reason: LoopReason) -> str:
    """The explanation the user gets when the agent is stopped."""
    if reason == "unknown_tool":
        return f"Stopped: '{name}' was called {_times(attempt)}, but it is not an available tool."
    return (
        f"Stopped: '{name}' was called {_times(attempt)} with the same arguments without "
        "a different result."
    )


def _tool_message(tool_call: ToolCall, content: str, data: dict[str, Any]) -> ToolMessage:
    """An error `ToolMessage` answering `tool_call`, marked as added by this middleware."""
    return add_notification_metadata(
        ToolMessage(
            content=content,
            name=tool_call["name"],
            tool_call_id=tool_call["id"],
            status="error",
        ),
        source=_SOURCE,
        data=data,
    )


def _turn_start(messages: Sequence[AnyMessage]) -> int:
    """Index of the first message after the last message the user typed.

    Human messages with notification metadata were added by the agent harness, not
    typed by the user, so they don't start a new turn.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage) and get_notification_metadata(message) is None:
            return index + 1
    return 0


def _loop_data(message: ToolMessage) -> dict[str, Any] | None:
    """The data this middleware attached to `message`, or `None` if it didn't mark it."""
    metadata = get_notification_metadata(message)
    if metadata is None or metadata["source"] != _SOURCE:
        return None
    return metadata.get("data", {})


def _history(
    turn: Sequence[AnyMessage], responses: Sequence[tuple[int, AIMessage]]
) -> list[tuple[ToolCall, ToolMessage]]:
    """Pair each tool call made before the latest model response with its result.

    A call is matched with the first `ToolMessage` for its id between its response and
    the next one, so providers that reuse tool call ids across responses are handled.
    Calls without a result are left out.
    """
    history: list[tuple[ToolCall, ToolMessage]] = []
    for (start, response), (end, _) in itertools.pairwise(responses):
        results: dict[str | None, ToolMessage] = {}
        for message in turn[start + 1 : end]:
            if isinstance(message, ToolMessage):
                results.setdefault(message.tool_call_id, message)
        history.extend(
            (tool_call, result)
            for tool_call in response.tool_calls
            if (result := results.get(tool_call["id"])) is not None
        )
    return history


def _signature(tool_call: ToolCall, unknown_tools: set[str]) -> tuple[str, ...]:
    """The key under which identical tool calls are counted.

    Calls to tools that are not available are counted by name, whatever their arguments.
    """
    name = tool_call["name"]
    if name in unknown_tools:
        return (name,)
    return (name, _dumps(tool_call["args"]))


def _outcome(result: ToolMessage) -> str | None:
    """Summarize a tool call's result so that identical results compare equal.

    Returns `None` for results that are not counted: calls left unanswered because the
    agent was stopped.
    """
    data = _loop_data(result)
    kind = data.get("kind") if data is not None else None
    if kind == _STOPPED:
        return None
    if kind == _BLOCKED:
        return _BLOCKED
    if kind == _UNKNOWN_TOOL:
        return _UNKNOWN_TOOL
    content = result.content if isinstance(result.content, str) else _dumps(result.content)
    return f"{result.status}:{content}"


def _streak(outcomes: Sequence[str]) -> int:
    """Count the latest identical calls that did not return a different result.

    Blocked calls were never executed, so they always count. Executed calls count as
    long as they returned the same result as the latest executed call.
    """
    streak = 0
    reference: str | None = None
    for outcome in reversed(outcomes):
        if outcome != _BLOCKED:
            if reference is None:
                reference = outcome
            elif outcome != reference:
                break
        streak += 1
    return streak


def _find_repeats(
    pending: Sequence[ToolCall],
    history: Sequence[tuple[ToolCall, ToolMessage]],
    exclude_tools: frozenset[str],
) -> list[_Repeat]:
    """Number each pending tool call among the identical calls counted before it."""
    unknown_tools = {
        tool_call["name"]
        for tool_call, result in history
        if (data := _loop_data(result)) is not None
        and _UNKNOWN_TOOL in (data.get("kind"), data.get("reason"))
    }
    signatures = {
        position: _signature(tool_call, unknown_tools)
        for position, tool_call in enumerate(pending)
        if tool_call["name"] not in exclude_tools
    }
    wanted = set(signatures.values())
    wanted_names = {signature[0] for signature in wanted}

    outcomes: defaultdict[tuple[str, ...], list[str]] = defaultdict(list)
    for tool_call, result in history:
        if tool_call["name"] not in wanted_names:
            continue
        signature = _signature(tool_call, unknown_tools)
        if signature in wanted and (outcome := _outcome(result)) is not None:
            outcomes[signature].append(outcome)
    streaks = {signature: _streak(outcomes[signature]) for signature in wanted}

    # Identical calls in the same response count as made one after the other.
    seen: Counter[tuple[str, ...]] = Counter()
    repeats: list[_Repeat] = []
    for position, signature in signatures.items():
        tool_call = pending[position]
        reason: LoopReason = (
            "unknown_tool" if tool_call["name"] in unknown_tools else "repeated_call"
        )
        attempt = 1 + streaks[signature] + seen[signature]
        seen[signature] += 1
        repeats.append(_Repeat(position, tool_call, attempt, reason))
    return repeats


class ToolLoopDetectedError(Exception):
    """Exception raised when an agent is stopped for repeating a tool call.

    Raised by `ToolLoopDetectionMiddleware` when `exit_behavior` is `'error'` and a
    tool call reaches the stop threshold.
    """

    def __init__(self, tool_name: str, attempts: int, reason: LoopReason) -> None:
        """Initialize the exception.

        Args:
            tool_name: Name of the tool that was called repeatedly.
            attempts: Number of identical calls counted, including the one that
                stopped the agent.
            reason: Why the agent was stopped.
        """
        self.tool_name = tool_name
        self.attempts = attempts
        self.reason = reason
        super().__init__(_final_text(tool_name, attempts, reason))


class ToolLoopDetectionMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Detect agents stuck repeating a tool call, then nudge and stop them.

    !!! warning "Beta"

        This middleware is in beta. Its API may change without notice.

    Agents sometimes get stuck: they call the same tool with the same arguments over
    and over and get the same result every time, or they keep calling a tool that
    doesn't exist. This middleware notices such loops. It first skips the repeated call
    and tells the model to change course (a nudge). If the model keeps going, it stops
    the agent.

    Identical calls (same tool, same arguments, in any key order) are counted as long
    as each one returned the same result as the one before; calls to other tools in
    between don't matter. A different result starts the count again. Calls to a tool
    that is not available are counted by tool name, whatever their arguments. The
    count starts again at every message the user types; human messages added by other
    middleware (marked with `add_notification_metadata`) don't reset it.

    With the default thresholds:

    - The 3rd identical call is not executed. The model gets an error `ToolMessage`
        telling it to use the earlier result or try something else.
    - The 5th identical call stops the agent. With `exit_behavior='end'`, every
        pending tool call gets an error `ToolMessage` and the run ends with an
        `AIMessage` explaining why. With `exit_behavior='error'`,
        `ToolLoopDetectedError` is raised.

    The middleware keeps no state of its own: it reads the message history, so it
    works the same with or without a checkpointer.

    The `ToolMessage`s this middleware adds or marks carry notification metadata (see
    `get_notification_metadata`) with source `'tool_loop_detection'`. Their `data` has
    a `kind`:

    - `'blocked'`: the call was not executed (a nudge). Also has `reason`, a
        `LoopReason`, and `attempt`, the number of the call among identical calls.
    - `'stopped'`: the call was not executed because the agent stopped. The call
        that caused the stop also has `reason` and `attempt`.
    - `'unknown_tool'`: the error returned for a call to a tool that is not
        available.

    Middleware that runs tools added at runtime by passing them to the handler with
    `request.override(tool=...)` in `wrap_tool_call` must come before this middleware
    in the `middleware` list. Otherwise, failed calls to those tools may be counted as
    calls to tools that are not available.

    Examples:
        !!! example "Nudge, then stop (default)"

            ```python
            from langchain.agents import create_agent
            from langchain.agents.middleware import ToolLoopDetectionMiddleware

            agent = create_agent(
                "openai:gpt-5.5",
                tools=[search],
                middleware=[ToolLoopDetectionMiddleware()],
            )
            ```

        !!! example "Raise an exception instead of ending the run"

            ```python
            from langchain.agents.middleware import (
                ToolLoopDetectedError,
                ToolLoopDetectionMiddleware,
            )

            detector = ToolLoopDetectionMiddleware(stop_threshold=4, exit_behavior="error")
            agent = create_agent("openai:gpt-5.5", tools=[search], middleware=[detector])

            try:
                agent.invoke({"messages": [HumanMessage("Find the latest release")]})
            except ToolLoopDetectedError as e:
                print(f"'{e.tool_name}' was called {e.attempts} times ({e.reason})")
            ```

        !!! example "Only nudge, and never count a status check"

            ```python
            detector = ToolLoopDetectionMiddleware(
                nudge_threshold=3,
                stop_threshold=None,
                exclude_tools=["check_job_status"],
            )
            ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(
        self,
        *,
        nudge_threshold: int | None = 3,
        stop_threshold: int | None = 5,
        exit_behavior: Literal["end", "error"] = "end",
        exclude_tools: Sequence[BaseTool | str] = (),
    ) -> None:
        """Initialize the tool loop detection middleware.

        Args:
            nudge_threshold: Number of identical calls, counting the first, at which a
                call is not executed and the model is told to change course instead.
                `None` disables nudges. Without a `stop_threshold`, a model that ignores
                the nudges keeps getting them until it changes course or the run
                reaches its recursion limit.
            stop_threshold: Number of identical calls, counting the first, at which the
                agent is stopped. `None` never stops the agent.
            exit_behavior: What to do when the agent is stopped.

                - `'end'`: Answer every pending tool call with an error `ToolMessage`
                    and end the run with an `AIMessage` explaining why.
                - `'error'`: Raise a `ToolLoopDetectedError`.
            exclude_tools: Tools, or tool names, this middleware never counts. Use it
                for tools expected to return the same result several times in a row,
                such as status checks.

        Raises:
            ValueError: If both thresholds are `None`, if a threshold is less than 2,
                if `nudge_threshold` is not less than `stop_threshold`, or if
                `exit_behavior` is invalid.
        """
        super().__init__()

        if nudge_threshold is None and stop_threshold is None:
            msg = "At least one of nudge_threshold or stop_threshold must be set."
            raise ValueError(msg)

        for label, value in (
            ("nudge_threshold", nudge_threshold),
            ("stop_threshold", stop_threshold),
        ):
            if value is not None and value < _MIN_THRESHOLD:
                msg = f"{label} must be at least {_MIN_THRESHOLD}, got {value}."
                raise ValueError(msg)

        if (
            nudge_threshold is not None
            and stop_threshold is not None
            and nudge_threshold >= stop_threshold
        ):
            msg = (
                f"nudge_threshold ({nudge_threshold}) must be less than "
                f"stop_threshold ({stop_threshold})."
            )
            raise ValueError(msg)

        valid_behaviors = ("end", "error")
        if exit_behavior not in valid_behaviors:
            msg = f"Invalid exit_behavior: {exit_behavior!r}. Must be one of {valid_behaviors}."
            raise ValueError(msg)

        self.nudge_threshold = nudge_threshold
        self.stop_threshold = stop_threshold
        self.exit_behavior = exit_behavior
        self.exclude_tools = frozenset(
            tool if isinstance(tool, str) else tool.name for tool in exclude_tools
        )
        self.tools = []  # No additional tools registered by this middleware

    @hook_config(can_jump_to=["end"])
    @override
    def after_model(
        self,
        state: AgentState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, Any] | None:
        """Skip or stop repeated tool calls in the latest model response.

        Args:
            state: The current agent state.
            runtime: The langgraph runtime.

        Returns:
            `None` if no pending tool call reaches a threshold. Otherwise, error
                `ToolMessage`s for the calls that are not executed. When the agent is
                stopped, also a final `AIMessage` and a jump to the end.

        Raises:
            ToolLoopDetectedError: If a tool call reaches `stop_threshold` and
                `exit_behavior` is `'error'`.
        """
        messages = state.get("messages", [])
        turn = messages[_turn_start(messages) :]
        responses = [(index, m) for index, m in enumerate(turn) if isinstance(m, AIMessage)]
        if not responses:
            return None

        last_index, last_response = responses[-1]
        answered = {m.tool_call_id for m in turn[last_index + 1 :] if isinstance(m, ToolMessage)}
        pending = [tc for tc in last_response.tool_calls if tc["id"] not in answered]
        if not pending:
            return None

        repeats = _find_repeats(pending, _history(turn, responses), self.exclude_tools)

        stops = [
            repeat
            for repeat in repeats
            if self.stop_threshold is not None and repeat.attempt >= self.stop_threshold
        ]
        if stops:
            return self._stop(pending, stops)

        nudges = [
            repeat
            for repeat in repeats
            if self.nudge_threshold is not None and repeat.attempt >= self.nudge_threshold
        ]
        if not nudges:
            return None
        return {
            "messages": [
                _tool_message(
                    repeat.tool_call,
                    _nudge_text(repeat.tool_call["name"], repeat.attempt, repeat.reason),
                    {"kind": _BLOCKED, "reason": repeat.reason, "attempt": repeat.attempt},
                )
                for repeat in nudges
            ]
        }

    @hook_config(can_jump_to=["end"])
    @override
    async def aafter_model(
        self,
        state: AgentState[ResponseT],
        runtime: Runtime[ContextT],
    ) -> dict[str, Any] | None:
        """Async version of `after_model`."""
        return self.after_model(state, runtime)

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Mark the error returned for a call to a tool that is not available.

        Args:
            request: Tool call request with call dict, `BaseTool`, state, and runtime.
            handler: Callable to execute the tool.

        Returns:
            The handler's result. An error `ToolMessage` for a tool that is not
                available is marked so that calls to it can be counted by name.
        """
        return self._mark_unknown_tool(request, handler(request))

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Async version of `wrap_tool_call`."""
        return self._mark_unknown_tool(request, await handler(request))

    def _mark_unknown_tool(
        self, request: ToolCallRequest, result: ToolMessage | Command[Any]
    ) -> ToolMessage | Command[Any]:
        if (
            request.tool is None
            and isinstance(result, ToolMessage)
            and result.status == "error"
            and request.tool_call["name"] not in self.exclude_tools
            and get_notification_metadata(result) is None
        ):
            return add_notification_metadata(result, source=_SOURCE, data={"kind": _UNKNOWN_TOOL})
        return result

    def _stop(self, pending: Sequence[ToolCall], stops: Sequence[_Repeat]) -> dict[str, Any]:
        """Raise, or answer every pending tool call and end the run."""
        first = stops[0]
        tool_name = first.tool_call["name"]
        if self.exit_behavior == "error":
            raise ToolLoopDetectedError(tool_name, first.attempt, first.reason)

        # Jumping to the end skips tool execution, so every pending call needs an answer
        # to keep the message history valid.
        stopped = {repeat.position: repeat for repeat in stops}
        messages: list[AIMessage | ToolMessage] = []
        for position, tool_call in enumerate(pending):
            repeat = stopped.get(position)
            if repeat is None:
                messages.append(
                    _tool_message(tool_call, _STOPPED_OTHER_CALL_TEXT, {"kind": _STOPPED})
                )
            else:
                messages.append(
                    _tool_message(
                        tool_call,
                        _stopped_text(tool_call["name"], repeat.attempt, repeat.reason),
                        {"kind": _STOPPED, "reason": repeat.reason, "attempt": repeat.attempt},
                    )
                )
        messages.append(AIMessage(content=_final_text(tool_name, first.attempt, first.reason)))
        return {"jump_to": "end", "messages": messages}
