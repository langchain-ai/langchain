"""Tests for ToolTimeoutMiddleware functionality."""

import asyncio

import pytest
from langchain_core.messages import HumanMessage, ToolCall, ToolMessage
from langchain_core.tools import tool

from langchain.agents.factory import create_agent
from langchain.agents.middleware import ToolTimeoutError, ToolTimeoutMiddleware
from tests.unit_tests.agents.model import FakeToolCallingModel


@tool
async def fetch(seconds: float) -> str:
    """Wait, then answer."""
    await asyncio.sleep(seconds)
    return "fetched"


@tool
async def search(seconds: float) -> str:
    """Wait, then answer."""
    await asyncio.sleep(seconds)
    return "searched"


@tool
async def flaky() -> str:
    """Fail with the tool's own timeout."""
    msg = "upstream timed out"
    raise TimeoutError(msg)


def _model(name: str, args: dict[str, float]) -> FakeToolCallingModel:
    return FakeToolCallingModel(tool_calls=[[ToolCall(name=name, args=args, id="1")], []])


async def _tool_message(
    middleware: ToolTimeoutMiddleware, name: str, args: dict[str, float]
) -> ToolMessage:
    agent = create_agent(
        model=_model(name, args), tools=[fetch, search, flaky], middleware=[middleware]
    )
    result = await agent.ainvoke({"messages": [HumanMessage("go")]})
    return next(m for m in result["messages"] if isinstance(m, ToolMessage))


async def test_timed_out_call_returns_error_message() -> None:
    message = await _tool_message(ToolTimeoutMiddleware({"fetch": 0.05}), "fetch", {"seconds": 10})

    assert message.status == "error"
    assert message.name == "fetch"
    assert "'fetch' timed out after 0.05 seconds" in message.text


async def test_call_within_limit_passes_through() -> None:
    message = await _tool_message(ToolTimeoutMiddleware({"fetch": 5}), "fetch", {"seconds": 0})

    assert message.status == "success"
    assert message.text == "fetched"


async def test_default_applies_to_unlisted_tools() -> None:
    middleware = ToolTimeoutMiddleware({"fetch": 5}, default=0.05)

    message = await _tool_message(middleware, "search", {"seconds": 10})

    assert message.status == "error"
    assert "'search' timed out" in message.text


async def test_unlisted_tool_unbounded_without_default() -> None:
    middleware = ToolTimeoutMiddleware({"fetch": 0.05})

    message = await _tool_message(middleware, "search", {"seconds": 0.2})

    assert message.text == "searched"


async def test_none_in_table_exempts_tool_from_default() -> None:
    middleware = ToolTimeoutMiddleware({"search": None}, default=0.05)

    message = await _tool_message(middleware, "search", {"seconds": 0.2})

    assert message.text == "searched"


async def test_error_mode_raises() -> None:
    middleware = ToolTimeoutMiddleware({"fetch": 0.05}, on_timeout="error")

    with pytest.raises(ToolTimeoutError, match="'fetch' timed out"):
        await _tool_message(middleware, "fetch", {"seconds": 10})


async def test_tool_own_timeout_error_is_not_reported_as_limit() -> None:
    middleware = ToolTimeoutMiddleware(default=5)

    with pytest.raises(TimeoutError, match="upstream timed out"):
        await _tool_message(middleware, "flaky", {})


@pytest.mark.parametrize(
    ("timeouts", "default"), [({"fetch": 0}, None), ({}, -1)], ids=["table", "default"]
)
def test_limits_must_be_positive(timeouts: dict[str, float], default: float | None) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ToolTimeoutMiddleware(timeouts, default=default)
