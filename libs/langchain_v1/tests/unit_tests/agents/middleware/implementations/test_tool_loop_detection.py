"""Unit tests for ToolLoopDetectionMiddleware."""

from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
    add_notification_metadata,
    get_notification_metadata,
)
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command

from langchain.agents.factory import create_agent
from langchain.agents.middleware.tool_loop_detection import (
    ToolLoopDetectedError,
    ToolLoopDetectionMiddleware,
)
from langchain.agents.middleware.types import AgentState, ToolCallRequest
from tests.unit_tests.agents.model import FakeToolCallingModel


@tool
def search(query: str) -> str:
    """Search the web."""
    return f"Results for {query}"


def _call(call_id: str, args: dict[str, Any] | None = None, *, name: str = "search") -> ToolCall:
    return ToolCall(name=name, args={"query": "weather"} if args is None else args, id=call_id)


def _exchange(*calls: ToolCall, result: str = "No results") -> list[AnyMessage]:
    """A model response with tool calls, followed by the same result for each call."""
    return [
        AIMessage("", tool_calls=list(calls)),
        *(ToolMessage(result, tool_call_id=call["id"], name=call["name"]) for call in calls),
    ]


def _marked_exchange(call: ToolCall, data: dict[str, Any]) -> list[AnyMessage]:
    """A model response with a tool call answered by a message the middleware marked."""
    result = ToolMessage("Error", tool_call_id=call["id"], name=call["name"], status="error")
    return [
        AIMessage("", tool_calls=[call]),
        add_notification_metadata(result, source="tool_loop_detection", data=data),
    ]


def _after_model(
    middleware: ToolLoopDetectionMiddleware, messages: list[AnyMessage]
) -> dict[str, Any] | None:
    return middleware.after_model(AgentState[Any](messages=messages), Runtime())


def _data(message: AnyMessage) -> dict[str, Any]:
    """The data the middleware attached to `message`."""
    metadata = get_notification_metadata(message)
    assert metadata is not None
    assert metadata["source"] == "tool_loop_detection"
    return metadata.get("data", {})


def _loop_kinds(messages: list[AnyMessage]) -> list[str | None]:
    """The kind the middleware recorded on each tool message, or `None` if unmarked."""
    return [
        _data(message)["kind"] if get_notification_metadata(message) else None
        for message in messages
        if isinstance(message, ToolMessage)
    ]


def _first_kind(result: dict[str, Any] | None) -> str | None:
    return None if result is None else _data(result["messages"][0])["kind"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"nudge_threshold": None, "stop_threshold": None}, "At least one of"),
        ({"nudge_threshold": 1}, "nudge_threshold must be at least 2, got 1"),
        ({"nudge_threshold": None, "stop_threshold": 1}, "stop_threshold must be at least 2"),
        ({"nudge_threshold": 5, "stop_threshold": 5}, r"nudge_threshold \(5\) must be less"),
        ({"exit_behavior": "continue"}, "Invalid exit_behavior"),
    ],
)
def test_init_rejects_invalid_configuration(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ToolLoopDetectionMiddleware(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "earlier_calls", "expected_kind"),
    [
        ({}, 1, None),
        ({}, 2, "blocked"),
        ({}, 4, "stopped"),
        ({"nudge_threshold": None}, 3, None),
        ({"nudge_threshold": None}, 4, "stopped"),
        ({"stop_threshold": None}, 20, "blocked"),
        ({"nudge_threshold": 2, "stop_threshold": 3}, 1, "blocked"),
        ({"nudge_threshold": 2, "stop_threshold": 3}, 2, "stopped"),
    ],
)
def test_thresholds(kwargs: dict[str, Any], earlier_calls: int, expected_kind: str | None) -> None:
    messages: list[AnyMessage] = [HumanMessage("What's the weather?")]
    for index in range(earlier_calls):
        messages.extend(_exchange(_call(f"call_{index}")))
    messages.append(AIMessage("", tool_calls=[_call("pending")]))

    result = _after_model(ToolLoopDetectionMiddleware(**kwargs), messages)

    assert _first_kind(result) == expected_kind


def test_repeated_call_is_not_executed_and_model_is_told_to_change_course() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_1")),
        *_exchange(_call("call_2")),
        AIMessage("", tool_calls=[_call("call_3"), _call("call_4", {"query": "news"})]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert result is not None
    assert "jump_to" not in result
    # Only the repeated call is answered; the other call still runs.
    [blocked] = result["messages"]
    assert isinstance(blocked, ToolMessage)
    assert blocked.tool_call_id == "call_3"
    assert blocked.name == "search"
    assert blocked.status == "error"
    assert blocked.content == (
        "Not executed: 'search' was already called 2 times with these exact arguments "
        "without a different result. Do not repeat it. Use the earlier result, try a "
        "different approach, or ask the user for help."
    )
    assert _data(blocked) == {"kind": "blocked", "reason": "repeated_call", "attempt": 3}


def test_different_result_starts_the_count_again() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("Wait for the report."),
        *_exchange(_call("call_1"), result="Pending"),
        *_exchange(_call("call_2"), result="Pending"),
        *_exchange(_call("call_3"), result="Ready"),
        AIMessage("", tool_calls=[_call("call_4")]),
    ]

    assert _after_model(ToolLoopDetectionMiddleware(), messages) is None


def test_other_calls_in_between_do_not_reset_the_count() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_1")),
        *_exchange(_call("call_2", {}, name="get_time")),
        *_exchange(_call("call_3", {"query": "forecast"})),
        *_exchange(_call("call_4")),
        AIMessage("", tool_calls=[_call("call_5")]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert result is not None
    assert _data(result["messages"][0])["attempt"] == 3


def test_arguments_are_compared_whatever_their_key_order() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_1", {"query": "weather", "city": "Paris"})),
        *_exchange(_call("call_2", {"city": "Paris", "query": "weather"})),
        AIMessage("", tool_calls=[_call("call_3", {"query": "weather", "city": "Paris"})]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert _first_kind(result) == "blocked"


def test_identical_calls_in_one_response_count_one_after_the_other() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        AIMessage("", tool_calls=[_call("call_1"), _call("call_2"), _call("call_3")]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert result is not None
    [blocked] = result["messages"]
    assert blocked.tool_call_id == "call_3"
    assert _data(blocked)["attempt"] == 3


def test_tool_call_ids_reused_across_responses() -> None:
    """Some providers number tool calls per response, so ids repeat across responses."""
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_0")),
        *_exchange(_call("call_0")),
        AIMessage("", tool_calls=[_call("call_0")]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert result is not None
    assert _data(result["messages"][0])["attempt"] == 3


def test_call_already_answered_by_another_middleware_is_left_alone() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_1")),
        *_exchange(_call("call_2")),
        *_exchange(_call("call_3"), result="Rejected by the user."),
    ]

    assert _after_model(ToolLoopDetectionMiddleware(), messages) is None


@pytest.mark.parametrize(
    ("message", "expected_kind"),
    [
        (HumanMessage("Try again."), None),
        (
            add_notification_metadata(HumanMessage("Report ready."), source="async_subagent"),
            "blocked",
        ),
    ],
    ids=["user-message", "notification"],
)
def test_count_starts_again_at_each_user_message(
    message: HumanMessage, expected_kind: str | None
) -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_1")),
        *_exchange(_call("call_2")),
        message,
        AIMessage("", tool_calls=[_call("call_3")]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert _first_kind(result) == expected_kind


def test_stop_answers_every_pending_call_and_ends_the_run() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("What's the weather?"),
        *_exchange(_call("call_1")),
        *_exchange(_call("call_2")),
        *_marked_exchange(_call("call_3"), {"kind": "blocked", "reason": "repeated_call"}),
        *_marked_exchange(_call("call_4"), {"kind": "blocked", "reason": "repeated_call"}),
        AIMessage("", tool_calls=[_call("call_5"), _call("call_6", {"query": "news"})]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert result is not None
    assert result["jump_to"] == "end"
    stopped, other, final = result["messages"]
    assert stopped.tool_call_id == "call_5"
    assert stopped.status == "error"
    assert stopped.content == (
        "Not executed: 'search' was called 5 times with the same arguments without a "
        "different result, so execution stopped."
    )
    assert _data(stopped) == {"kind": "stopped", "reason": "repeated_call", "attempt": 5}
    assert other.tool_call_id == "call_6"
    assert other.status == "error"
    assert other.content == (
        "Not executed: execution stopped because another tool call in the same response "
        "was repeated too many times."
    )
    assert _data(other) == {"kind": "stopped"}
    assert isinstance(final, AIMessage)
    assert not final.tool_calls
    assert final.content == (
        "Stopped: 'search' was called 5 times with the same arguments without a different result."
    )


@pytest.mark.parametrize("excluded", ["search", search], ids=["name", "tool"])
def test_excluded_tools_are_never_counted(excluded: str | BaseTool) -> None:
    messages: list[AnyMessage] = [HumanMessage("What's the weather?")]
    for index in range(4):
        messages.extend(_exchange(_call(f"call_{index}")))
    messages.append(AIMessage("", tool_calls=[_call("pending")]))

    result = _after_model(ToolLoopDetectionMiddleware(exclude_tools=[excluded]), messages)

    assert result is None


def test_unknown_tool_is_counted_by_name_whatever_the_arguments() -> None:
    messages: list[AnyMessage] = [
        HumanMessage("Convert 255 to hex."),
        *_marked_exchange(_call("call_1", {"value": 255}, name="hex"), {"kind": "unknown_tool"}),
        *_marked_exchange(_call("call_2", {"number": "255"}, name="hex"), {"kind": "unknown_tool"}),
        AIMessage("", tool_calls=[_call("call_3", {"n": 255}, name="hex")]),
    ]

    result = _after_model(ToolLoopDetectionMiddleware(), messages)

    assert result is not None
    [blocked] = result["messages"]
    assert blocked.content == (
        "Not executed: 'hex' is not an available tool, and calling it has already failed "
        "2 times. Do not call it again. Use one of the available tools or ask the user for "
        "help."
    )
    assert _data(blocked) == {"kind": "blocked", "reason": "unknown_tool", "attempt": 3}


def _tool_request(name: str = "hex", registered: BaseTool | None = None) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call=_call("call_1", {}, name=name),
        tool=registered,
        state={"messages": []},
        runtime=None,  # type: ignore[arg-type]
    )


def _unknown_tool_error() -> ToolMessage:
    return ToolMessage(
        "Error: hex is not a valid tool, try one of [search].",
        tool_call_id="call_1",
        name="hex",
        status="error",
    )


def test_wrap_tool_call_marks_error_for_unknown_tool() -> None:
    error = _unknown_tool_error()

    result = ToolLoopDetectionMiddleware().wrap_tool_call(_tool_request(), lambda _: error)

    assert isinstance(result, ToolMessage)
    assert result.content == error.content
    assert result.status == "error"
    assert _data(result) == {"kind": "unknown_tool"}


@pytest.mark.parametrize(
    ("tool_request", "result"),
    [
        (_tool_request(), ToolMessage("Done", tool_call_id="call_1", name="hex")),
        (
            _tool_request("search", search),
            ToolMessage("Timeout", tool_call_id="call_1", name="search", status="error"),
        ),
        (_tool_request(), add_notification_metadata(_unknown_tool_error(), source="other")),
        (_tool_request(), Command(update={"messages": []})),
    ],
    ids=["success", "registered-tool", "already-marked", "command"],
)
def test_wrap_tool_call_leaves_other_results_alone(
    tool_request: ToolCallRequest, result: ToolMessage | Command[Any]
) -> None:
    middleware = ToolLoopDetectionMiddleware()

    assert middleware.wrap_tool_call(tool_request, lambda _: result) is result


def test_agent_skips_then_stops_a_repeated_tool_call() -> None:
    executed: list[str] = []

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        executed.append(city)
        return "The weather service is unavailable."

    model = FakeToolCallingModel(
        tool_calls=[
            [ToolCall(name="get_weather", args={"city": "Paris"}, id=f"call_{index}")]
            for index in range(10)
        ]
    )
    agent = create_agent(
        model=model,
        tools=[get_weather],
        middleware=[ToolLoopDetectionMiddleware()],
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage("What's the weather in Paris?")]},
        {"configurable": {"thread_id": "1"}},
    )

    assert executed == ["Paris", "Paris"]
    assert _loop_kinds(result["messages"]) == [None, None, "blocked", "blocked", "stopped"]
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    assert final.content == (
        "Stopped: 'get_weather' was called 5 times with the same arguments without a "
        "different result."
    )

    # The middleware reads the history, so a new user message starts a new count.
    result = agent.invoke(
        {"messages": [HumanMessage("Try once more.")]}, {"configurable": {"thread_id": "1"}}
    )

    assert executed == ["Paris"] * 4
    assert _loop_kinds(result["messages"]) == [None, None, "blocked", "blocked", "stopped"] * 2


def test_agent_raises_when_exit_behavior_is_error() -> None:
    model = FakeToolCallingModel(tool_calls=[[_call(f"call_{index}")] for index in range(5)])
    middleware = ToolLoopDetectionMiddleware(
        nudge_threshold=None, stop_threshold=3, exit_behavior="error"
    )
    agent = create_agent(model=model, tools=[search], middleware=[middleware])

    with pytest.raises(ToolLoopDetectedError, match=r"^Stopped: 'search' was called 3 times") as e:
        agent.invoke({"messages": [HumanMessage("What's the weather?")]})

    assert e.value.tool_name == "search"
    assert e.value.attempts == 3
    assert e.value.reason == "repeated_call"


async def test_agent_stops_calling_an_unknown_tool_async() -> None:
    model = FakeToolCallingModel(
        tool_calls=[[_call(f"call_{index}", {"value": index}, name="hex")] for index in range(5)]
    )
    agent = create_agent(model=model, tools=[search], middleware=[ToolLoopDetectionMiddleware()])

    result = await agent.ainvoke({"messages": [HumanMessage("Convert 255 to hex.")]})

    kinds = _loop_kinds(result["messages"])
    assert kinds == ["unknown_tool", "unknown_tool", "blocked", "blocked", "stopped"]
    assert result["messages"][-1].content == (
        "Stopped: 'hex' was called 5 times, but it is not an available tool."
    )
