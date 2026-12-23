"""Tests for handle_event and _ahandle_event_for_handler fallback behavior.

Covers the NotImplementedError fallback from on_chat_model_start to on_llm_start.
Handlers must declare `serialized` and `messages` as explicit positional args
(not *args) — see on_chat_model_start docstring for details.

See: https://github.com/langchain-ai/langchain/issues/31576
See: https://github.com/langchain-ai/langchain/issues/30870
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from typing_extensions import override

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.callbacks.manager import (
    _ahandle_event_for_handler,
    handle_event,
)
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tracers.base import AsyncBaseTracer

if TYPE_CHECKING:
    from langchain_core.tracers.schemas import Run

SERIALIZED = {"id": ["chat_model"]}


class _FallbackChatHandler(BaseCallbackHandler):
    """Handler that correctly declares the required args but raises NotImplementedError.

    This triggers the fallback to on_llm_start, as documented.
    """

    @override
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError

    @override
    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        pass


class _FallbackChatHandlerAsync(BaseCallbackHandler):
    """Async-compatible handler; raises NotImplementedError for on_chat_model_start."""

    run_inline = True

    @override
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError

    @override
    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        pass


class _NoOpAsyncTracer(AsyncBaseTracer):
    """Async tracer that does not override on_chat_model_start."""

    def __init__(self) -> None:
        super().__init__()
        self.runs: list[Run] = []
        self.llm_start_calls: list[dict[str, Any]] = []

    @override
    async def _persist_run(self, run: Run) -> None:
        self.runs.append(run)

    @override
    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        self.llm_start_calls.append(
            {
                "serialized": serialized,
                "prompts": prompts,
                "run_id": run_id,
            }
        )


class _WorkingAsyncTracer(AsyncBaseTracer):
    """Async tracer that implements on_chat_model_start."""

    def __init__(self) -> None:
        super().__init__()
        self.runs: list[Run] = []
        self.chat_model_start_calls: list[dict[str, Any]] = []

    @override
    async def _persist_run(self, run: Run) -> None:
        self.runs.append(run)

    @override
    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        self.chat_model_start_calls.append(
            {
                "serialized": serialized,
                "messages": messages,
                "run_id": run_id,
            }
        )


def test_handle_event_chat_model_start_fallback_to_llm_start() -> None:
    """on_chat_model_start raises NotImplementedError → falls back to on_llm_start."""
    handler = _FallbackChatHandler()
    handler.on_llm_start = MagicMock()  # type: ignore[method-assign]

    messages = [[HumanMessage(content="hello")]]

    handle_event(
        [handler],
        "on_chat_model_start",
        "ignore_chat_model",
        SERIALIZED,
        messages,
    )

    handler.on_llm_start.assert_called_once()


def test_handle_event_other_event_not_implemented_logs_warning() -> None:
    """Non-chat_model_start events that raise NotImplementedError log a warning."""

    class _Handler(BaseCallbackHandler):
        @override
        def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
            raise NotImplementedError

    handler = _Handler()

    handle_event(
        [handler],
        "on_llm_start",
        "ignore_llm",
        {"name": "test"},
        ["prompt"],
    )


@pytest.mark.asyncio
async def test_ahandle_event_chat_model_start_fallback_to_llm_start() -> None:
    """Async: on_chat_model_start NotImplementedError falls back to on_llm_start."""
    handler = _FallbackChatHandlerAsync()
    handler.on_llm_start = MagicMock()  # type: ignore[method-assign]

    messages = [[HumanMessage(content="hello")]]

    await _ahandle_event_for_handler(
        handler,
        "on_chat_model_start",
        "ignore_chat_model",
        SERIALIZED,
        messages,
    )

    handler.on_llm_start.assert_called_once()


@pytest.mark.asyncio
async def test_ahandle_event_other_event_not_implemented_logs_warning() -> None:
    """Async: non-chat_model_start events log warning on NotImplementedError."""

    class _Handler(BaseCallbackHandler):
        run_inline = True

        @override
        def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
            raise NotImplementedError

    handler = _Handler()

    await _ahandle_event_for_handler(
        handler,
        "on_llm_start",
        "ignore_llm",
        {"name": "test"},
        ["prompt"],
    )


def test_async_tracer_falls_back_to_on_llm_start_in_sync_context() -> None:
    """Async tracer without on_chat_model_start falls back in handle_event."""
    tracer = _NoOpAsyncTracer()
    run_id = uuid4()
    messages = [[SystemMessage(content="sys"), HumanMessage(content="hi")]]

    handle_event(
        [tracer],
        "on_chat_model_start",
        "ignore_chat_model",
        SERIALIZED,
        messages,
        run_id=run_id,
    )

    assert len(tracer.llm_start_calls) == 1
    call = tracer.llm_start_calls[0]
    assert call["serialized"] == SERIALIZED
    assert isinstance(call["prompts"], list)
    assert len(call["prompts"]) == 1
    assert isinstance(call["prompts"][0], str)


def test_async_tracer_no_fallback_when_implemented() -> None:
    """Async tracer with on_chat_model_start does not fall back."""
    tracer = _WorkingAsyncTracer()
    messages = [[HumanMessage(content="hello")]]

    handle_event(
        [tracer],
        "on_chat_model_start",
        "ignore_chat_model",
        SERIALIZED,
        messages,
        run_id=uuid4(),
    )

    assert len(tracer.chat_model_start_calls) == 1
    call = tracer.chat_model_start_calls[0]
    assert call["serialized"] == SERIALIZED
    assert call["messages"] == messages


def test_async_tracer_fallback_no_error_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Async tracer fallback path should not produce warning logs."""
    tracer = _NoOpAsyncTracer()
    messages = [[HumanMessage(content="test")]]

    with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"):
        handle_event(
            [tracer],
            "on_chat_model_start",
            "ignore_chat_model",
            SERIALIZED,
            messages,
            run_id=uuid4(),
        )

    assert not caplog.records, (
        f"Expected no warnings but got: {[r.message for r in caplog.records]}"
    )


class _AsyncToolStartHandler(BaseCallbackHandler):
    """Async handler whose `on_tool_start` rejects, like an approval gate."""

    def __init__(self, *, raise_error: bool, message: str = "rejected") -> None:
        self.raise_error = raise_error
        self.message = message
        self.calls = 0

    @override
    async def on_tool_start(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self.calls += 1
        raise PermissionError(self.message)


class _AsyncRecordingHandler(BaseCallbackHandler):
    """Async handler that records that it received `on_tool_start`."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    @override
    async def on_tool_start(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self.calls.append("on_tool_start")


def test_handle_event_async_handler_raise_error_true_propagates() -> None:
    """An async handler with `raise_error=True` must propagate from sync dispatch."""
    handler = _AsyncToolStartHandler(raise_error=True, message="tool not approved")

    with pytest.raises(PermissionError, match="tool not approved"):
        handle_event(
            [handler],
            "on_tool_start",
            "ignore_agent",
            {"name": "tool"},
            "input",
            run_id=uuid4(),
        )


def test_handle_event_async_handler_raise_error_false_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An async handler with `raise_error=False` is logged and swallowed."""
    handler = _AsyncToolStartHandler(raise_error=False)

    with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"):
        handle_event(
            [handler],
            "on_tool_start",
            "ignore_agent",
            {"name": "tool"},
            "input",
            run_id=uuid4(),
        )

    assert any("Error in callback coroutine" in r.message for r in caplog.records)


def test_handle_event_async_handlers_all_run_and_first_rejection_raised() -> None:
    """Every async handler runs, and the first `raise_error` failure is raised."""
    first = _AsyncToolStartHandler(raise_error=True, message="first rejection")
    recorder = _AsyncRecordingHandler()
    second = _AsyncToolStartHandler(raise_error=True, message="second rejection")

    with pytest.raises(PermissionError, match="first rejection"):
        handle_event(
            [first, recorder, second],
            "on_tool_start",
            "ignore_agent",
            {"name": "tool"},
            "input",
            run_id=uuid4(),
        )

    assert recorder.calls == ["on_tool_start"]
    assert second.calls == 1


def test_handle_event_sync_error_not_masked_by_async_raise_error() -> None:
    """A propagating sync-handler error wins over an async `raise_error` failure.

    The async handler still runs (and its failure is logged), but it must not
    replace the sync exception already propagating out of `handle_event`.
    """

    class _SyncRejectingHandler(BaseCallbackHandler):
        raise_error = True

        @override
        def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
            msg = "sync rejection"
            raise ValueError(msg)

    async_handler = _AsyncToolStartHandler(raise_error=True, message="async rejection")

    with pytest.raises(ValueError, match="sync rejection"):
        handle_event(
            [async_handler, _SyncRejectingHandler()],
            "on_tool_start",
            "ignore_agent",
            {"name": "tool"},
            "input",
            run_id=uuid4(),
        )

    assert async_handler.calls == 1
