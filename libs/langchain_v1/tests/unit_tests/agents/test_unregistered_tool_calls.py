"""Tests for unregistered tool call handling when no client-side tools are registered."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from tests.unit_tests.agents.model import FakeToolCallingModel


class WeatherReport(BaseModel):
    temperature: float
    conditions: str


def _assert_no_orphaned_tool_calls(messages: list) -> None:
    tool_msg_ids = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in msg.tool_calls:
                assert tc["id"] in tool_msg_ids, f"Orphaned tool_call_id: {tc['id']}"


def test_unregistered_tool_call_without_registered_tools_sync() -> None:
    """create_agent emits an error ToolMessage for unregistered tool calls when tool_node is None."""
    model = FakeToolCallingModel(
        tool_calls=[
            [
                {
                    "name": "get_weather",
                    "id": "call_unregistered_1",
                    "args": {"city": "Seattle"},
                }
            ],
            [
                {
                    "name": "WeatherReport",
                    "id": "call_structured_2",
                    "args": {"temperature": 65.0, "conditions": "cloudy"},
                }
            ],
        ]
    )
    agent = create_agent(
        model=model,
        response_format=ToolStrategy(schema=WeatherReport),
    )

    result = agent.invoke({"messages": [HumanMessage("What is the weather in Seattle?")]})

    assert result["structured_response"] == WeatherReport(
        temperature=65.0, conditions="cloudy"
    )
    _assert_no_orphaned_tool_calls(result["messages"])

    error_msgs = [
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_unregistered_1"
    ]
    assert len(error_msgs) == 1
    assert error_msgs[0].status == "error"
    assert error_msgs[0].name == "get_weather"
    assert "get_weather is not a valid tool" in error_msgs[0].content


def test_mixed_structured_and_unregistered_tool_calls_without_registered_tools() -> None:
    """Both structured and unregistered tool calls in one AIMessage receive ToolMessages."""
    model = FakeToolCallingModel(
        tool_calls=[
            [
                {
                    "name": "WeatherReport",
                    "id": "call_structured_1",
                    "args": {"temperature": 70.0, "conditions": "sunny"},
                },
                {
                    "name": "get_weather",
                    "id": "call_unregistered_2",
                    "args": {"city": "NYC"},
                },
            ]
        ]
    )
    agent = create_agent(
        model=model,
        response_format=ToolStrategy(schema=WeatherReport),
    )

    result = agent.invoke({"messages": [HumanMessage("What is the weather in NYC?")]})

    assert result["structured_response"] == WeatherReport(
        temperature=70.0, conditions="sunny"
    )
    _assert_no_orphaned_tool_calls(result["messages"])


async def test_unregistered_tool_call_without_registered_tools_async() -> None:
    """Async ainvoke also emits an error ToolMessage for unregistered tool calls when tool_node is None."""
    model = FakeToolCallingModel(
        tool_calls=[
            [
                {
                    "name": "get_weather",
                    "id": "call_unregistered_async",
                    "args": {"city": "Boston"},
                }
            ],
            [
                {
                    "name": "WeatherReport",
                    "id": "call_structured_async",
                    "args": {"temperature": 55.0, "conditions": "windy"},
                }
            ],
        ]
    )
    agent = create_agent(
        model=model,
        response_format=ToolStrategy(schema=WeatherReport),
    )

    result = await agent.ainvoke({"messages": [HumanMessage("Weather in Boston?")]})

    assert result["structured_response"] == WeatherReport(
        temperature=55.0, conditions="windy"
    )
    _assert_no_orphaned_tool_calls(result["messages"])
