"""Tests for ToolTimeoutMiddleware functionality."""

import asyncio
import threading
import time

import pytest
from langchain_core.messages import HumanMessage, ToolCall, ToolMessage
from langchain_core.tools import tool

from langchain.agents.factory import create_agent
from langchain.agents.middleware import ToolTimeoutError, ToolTimeoutMiddleware
from langchain.agents.middleware import tool_timeout as tool_timeout_module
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


def test_sync_calls_still_running_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_timeout_module, "MAX_RUNNING_SYNC_CALLS", 1)
    started: list[str] = []
    release = threading.Event()

    @tool
    def hang() -> str:
        """Block until released."""
        started.append("hang")
        release.wait(5)
        return "released"

    middleware = ToolTimeoutMiddleware(default=0.05)

    def call() -> ToolMessage:
        agent = create_agent(model=_model("hang", {}), tools=[hang], middleware=[middleware])
        result = agent.invoke({"messages": [HumanMessage("go")]})
        return next(m for m in result["messages"] if isinstance(m, ToolMessage))

    try:
        first, second = call(), call()
    finally:
        release.set()

    assert first.status == second.status == "error"
    assert "'hang' timed out" in second.text
    # The second call found the only slot held by the first, so it never started.
    assert started == ["hang"]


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
