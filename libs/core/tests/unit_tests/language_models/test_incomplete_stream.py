"""Tests for raising `IncompleteStreamError` on streams without a finish signal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from pydantic import Field

from langchain_core.caches import InMemoryCache
from langchain_core.exceptions import IncompleteStreamError, ModelError
from langchain_core.language_models._compat_bridge import (
    achunks_to_events,
    chunks_to_events,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langchain_protocol.protocol import MessagesData

    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.messages import BaseMessage


pytestmark = pytest.mark.filterwarnings(
    r'ignore:Calling `a?stream_events\(version="v3"\)` on a chat model is deprecated'
    ":langchain_core._api.deprecation.LangChainDeprecationWarning"
)


class _StreamModel(BaseChatModel):
    """Streams `"Hello"` in two chunks, then an optional finish chunk."""

    finish: dict[str, Any] = Field(default_factory=dict)
    streaming: bool = False

    @property
    def _llm_type(self) -> str:
        return "incomplete-stream-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        message = AIMessage(content="Hello", response_metadata=dict(self.finish))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        yield ChatGenerationChunk(message=AIMessageChunk(content="Hel"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="lo"))
        if self.finish:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=""), generation_info=dict(self.finish)
            )


class _FinishByDefaultModel(_StreamModel):
    """An integration that turns the check on unless the user turns it off."""

    def _requires_finish_signal(self) -> bool:
        return self.require_finish_signal is not False


class _NativeEventsModel(_StreamModel):
    """A native event producer that stops without a `message-finish` event."""

    def _stream_chat_model_events(
        self, messages: list[BaseMessage], **kwargs: Any
    ) -> Iterator[MessagesData]:
        for event in chunks_to_events(self._stream(messages, **kwargs)):
            if event["event"] != "message-finish":
                yield event

    async def _astream_chat_model_events(
        self, messages: list[BaseMessage], **kwargs: Any
    ) -> AsyncIterator[MessagesData]:
        async for event in achunks_to_events(self._astream(messages, **kwargs)):
            if event["event"] != "message-finish":
                yield event


_FINISHED = {"finish_reason": "stop"}


def _consume_stream(model: BaseChatModel) -> str:
    return "".join(str(chunk.content) for chunk in model.stream("hi"))


async def _consume_astream(model: BaseChatModel) -> str:
    return "".join([str(chunk.content) async for chunk in model.astream("hi")])


def _invoke(model: BaseChatModel) -> str:
    return str(model.invoke("hi").content)


async def _ainvoke(model: BaseChatModel) -> str:
    return str((await model.ainvoke("hi")).content)


def _stream_events_v3(model: BaseChatModel) -> str:
    return model.stream_events("hi", version="v3").output.text


async def _astream_events_v3(model: BaseChatModel) -> str:
    stream = await model.astream_events("hi", version="v3")
    return (await stream).text


_SYNC_CALLS = [_consume_stream, _invoke, _stream_events_v3]
_ASYNC_CALLS = [_consume_astream, _ainvoke, _astream_events_v3]


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_raises_without_finish_signal(call: Any) -> None:
    model = _StreamModel(streaming=True, require_finish_signal=True)
    with pytest.raises(IncompleteStreamError, match="_StreamModel stream ended"):
        call(model)


@pytest.mark.parametrize("call", _ASYNC_CALLS)
async def test_araises_without_finish_signal(call: Any) -> None:
    model = _StreamModel(streaming=True, require_finish_signal=True)
    with pytest.raises(IncompleteStreamError, match="_StreamModel stream ended"):
        await call(model)


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_passes_with_finish_signal(call: Any) -> None:
    model = _StreamModel(streaming=True, require_finish_signal=True, finish=_FINISHED)
    assert call(model) == "Hello"


@pytest.mark.parametrize("call", _ASYNC_CALLS)
async def test_apasses_with_finish_signal(call: Any) -> None:
    model = _StreamModel(streaming=True, require_finish_signal=True, finish=_FINISHED)
    assert await call(model) == "Hello"


@pytest.mark.parametrize(
    "finish",
    [
        {"normalized_finish_reason": "stop"},
        {"finish_state": "complete"},
    ],
)
def test_any_finish_field_counts(finish: dict[str, Any]) -> None:
    model = _StreamModel(require_finish_signal=True, finish=finish)
    assert _consume_stream(model) == "Hello"


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_off_by_default(call: Any) -> None:
    assert call(_StreamModel(streaming=True)) == "Hello"


def test_integration_default_and_opt_out() -> None:
    with pytest.raises(IncompleteStreamError):
        _consume_stream(_FinishByDefaultModel())
    model = _FinishByDefaultModel(require_finish_signal=False)
    assert _consume_stream(model) == "Hello"


def test_error_is_retryable_and_keeps_partial_message() -> None:
    model = _StreamModel(streaming=True, require_finish_signal=True)
    with pytest.raises(IncompleteStreamError) as exc_info:
        model.invoke("hi")
    assert isinstance(exc_info.value, ModelError)
    assert exc_info.value.is_retryable
    assert exc_info.value.raw_message is not None
    assert exc_info.value.raw_message.content == "Hello"
    assert "set `require_finish_signal=False`" in str(exc_info.value)


def test_incomplete_stream_is_not_cached() -> None:
    cache = InMemoryCache()
    model = _StreamModel(streaming=True, require_finish_signal=True, cache=cache)
    with pytest.raises(IncompleteStreamError):
        model.invoke("hi")
    assert cache._cache == {}


def test_native_producer_without_message_finish_raises() -> None:
    model = _NativeEventsModel(require_finish_signal=True)
    with pytest.raises(IncompleteStreamError):
        _stream_events_v3(model)
    assert _stream_events_v3(_NativeEventsModel()) == "Hello"


async def test_anative_producer_without_message_finish_raises() -> None:
    model = _NativeEventsModel(require_finish_signal=True)
    with pytest.raises(IncompleteStreamError):
        await _astream_events_v3(model)
    assert await _astream_events_v3(_NativeEventsModel()) == "Hello"
