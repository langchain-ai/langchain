"""Tests for ToolTimeoutMiddleware functionality."""

import asyncio
import threading
import time
from typing import Any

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


@tool
def nap(seconds: float) -> str:
    """Wait on a thread, then answer."""
    time.sleep(seconds)
    return "napped"


@tool
def sync_flaky() -> str:
    """Fail with the tool's own timeout."""
    msg = "upstream timed out"
    raise TimeoutError(msg)


def _sync_tool_message(
    middleware: ToolTimeoutMiddleware, name: str, args: dict[str, float]
) -> ToolMessage:
    agent = create_agent(model=_model(name, args), tools=[nap, sync_flaky], middleware=[middleware])
    result = agent.invoke({"messages": [HumanMessage("go")]})
    return next(m for m in result["messages"] if isinstance(m, ToolMessage))


def test_sync_timed_out_call_returns_error_message() -> None:
    message = _sync_tool_message(ToolTimeoutMiddleware({"nap": 0.05}), "nap", {"seconds": 1})

    assert message.status == "error"
    assert "'nap' timed out after 0.05 seconds" in message.text


def test_sync_call_within_limit_passes_through() -> None:
    message = _sync_tool_message(ToolTimeoutMiddleware({"nap": 5}), "nap", {"seconds": 0})

    assert message.status == "success"
    assert message.text == "napped"


def test_sync_tool_own_timeout_error_is_not_reported_as_limit() -> None:
    with pytest.raises(TimeoutError, match="upstream timed out"):
        _sync_tool_message(ToolTimeoutMiddleware(default=5), "sync_flaky", {})


class _Hang:
    """A sync tool that blocks until released, recording each start."""

    def __init__(self) -> None:
        self.starts = 0
        self.release = threading.Event()
        self.done = threading.Event()

        @tool
        def hang() -> str:
            """Block until released."""
            self.starts += 1
            self.release.wait(5)
            self.done.set()
            return "released"

        self.tool = hang


def _invoke_sync(
    middleware: ToolTimeoutMiddleware, tools: list[Any], calls: list[ToolCall]
) -> list[ToolMessage]:
    model = FakeToolCallingModel(tool_calls=[calls, []])
    agent = create_agent(model=model, tools=tools, middleware=[middleware])
    result = agent.invoke({"messages": [HumanMessage("go")]})
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def test_refuses_sync_calls_once_abandoned_cap_is_reached() -> None:
    hang = _Hang()
    middleware = ToolTimeoutMiddleware({"hang": 0.05}, default=5, max_abandoned_sync_calls=1)
    tools = [hang.tool, nap]
    try:
        (first,) = _invoke_sync(middleware, tools, [ToolCall(name="hang", args={}, id="1")])
        started = time.monotonic()
        (second,) = _invoke_sync(
            middleware, tools, [ToolCall(name="nap", args={"seconds": 0}, id="2")]
        )
        elapsed = time.monotonic() - started
    finally:
        hang.release.set()

    assert "'hang' timed out" in first.text
    assert second.status == "error"
    assert "'nap' was not run: 1 earlier tool calls that timed out" in second.text
    # Refused at once, not after waiting out the 5 second limit.
    assert elapsed < 2


def test_slot_frees_when_abandoned_call_returns() -> None:
    hang = _Hang()
    middleware = ToolTimeoutMiddleware({"hang": 0.05}, max_abandoned_sync_calls=1)
    tools = [hang.tool]
    _invoke_sync(middleware, tools, [ToolCall(name="hang", args={}, id="1")])
    hang.release.set()
    assert hang.done.wait(5)
    deadline = time.monotonic() + 5
    while middleware._abandoned and time.monotonic() < deadline:  # thread resolves its future
        time.sleep(0.01)

    (message,) = _invoke_sync(middleware, tools, [ToolCall(name="hang", args={}, id="2")])

    assert message.text == "released"
    assert hang.starts == 2


def test_calls_within_limit_are_not_capped() -> None:
    middleware = ToolTimeoutMiddleware(default=5, max_abandoned_sync_calls=1)
    calls = [ToolCall(name="nap", args={"seconds": 0.1}, id=str(i)) for i in range(4)]

    messages = _invoke_sync(middleware, [nap], calls)

    assert [m.text for m in messages] == ["napped"] * 4


def test_max_abandoned_sync_calls_must_be_positive() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ToolTimeoutMiddleware(max_abandoned_sync_calls=0)


async def test_tool_object_works_as_key() -> None:
    message = await _tool_message(ToolTimeoutMiddleware([(fetch, 0.05)]), "fetch", {"seconds": 10})

    assert message.status == "error"
    assert "'fetch' timed out" in message.text


@pytest.mark.parametrize(
    ("timeouts", "default"), [({"fetch": 0}, None), ({}, -1)], ids=["table", "default"]
)
def test_limits_must_be_positive(timeouts: dict[str, float], default: float | None) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ToolTimeoutMiddleware(timeouts, default=default)
