"""The model's own run is the tracing parent while the provider call runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import pytest
from langsmith import Client, get_current_run_tree
from typing_extensions import override

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers._streaming import _V2StreamingCallbackHandler
from langchain_core.tracers.langchain import LangChainTracer

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Generator, Iterator
    from uuid import UUID

    from langchain_core.callbacks import (
        AsyncCallbackManagerForLLMRun,
        CallbackManagerForLLMRun,
    )


def _current_run_id() -> UUID | None:
    run = get_current_run_tree()
    return run.id if run is not None else None


# (provider method, current LangSmith run id) pairs, recorded by the model below.
seen_calls: list[tuple[str, UUID | None]] = []


class _ParentRecordingModel(BaseChatModel):
    """Records the current LangSmith run while each provider method runs."""

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        seen_calls.append(("_generate", _current_run_id()))
        return ChatResult(generations=[ChatGeneration(message=AIMessage("hi"))])

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        seen_calls.append(("_agenerate", _current_run_id()))
        return ChatResult(generations=[ChatGeneration(message=AIMessage("hi"))])

    @override
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for text in ("a", "b"):
            seen_calls.append(("_stream", _current_run_id()))
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for text in ("a", "b"):
            seen_calls.append(("_astream", _current_run_id()))
            yield ChatGenerationChunk(message=AIMessageChunk(content=text))

    @property
    def _llm_type(self) -> str:
        return "parent-recording"


class _ModelRunIds(BaseCallbackHandler):
    def __init__(self) -> None:
        self.ids: list[UUID] = []

    @override
    def on_chat_model_start(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        self.ids.append(run_id)


class _V2Handler(BaseCallbackHandler, _V2StreamingCallbackHandler):
    """Routes `invoke` through the v2 protocol-event path."""


def _tracer() -> LangChainTracer:
    return LangChainTracer(client=MagicMock(spec=Client))


@pytest.fixture
def model() -> _ParentRecordingModel:
    seen_calls.clear()
    return _ParentRecordingModel()


def test_invoke_parent_is_model_run(model: _ParentRecordingModel) -> None:
    ids = _ModelRunIds()
    model.invoke("hi", config={"callbacks": [_tracer(), ids]})
    assert seen_calls == [("_generate", ids.ids[0])]


def test_stream_parent_is_model_run(model: _ParentRecordingModel) -> None:
    ids = _ModelRunIds()
    list(model.stream("hi", config={"callbacks": [_tracer(), ids]}))
    assert seen_calls == [("_stream", ids.ids[0])] * 2


def test_invoke_with_streaming_handler_parent_is_model_run(
    model: _ParentRecordingModel,
) -> None:
    ids = _ModelRunIds()
    model.invoke("hi", config={"callbacks": [_tracer(), ids, _V2Handler()]})
    assert seen_calls
    assert all(parent == ids.ids[0] for _, parent in seen_calls)


async def test_ainvoke_parent_is_model_run(model: _ParentRecordingModel) -> None:
    ids = _ModelRunIds()
    await model.ainvoke("hi", config={"callbacks": [_tracer(), ids]})
    assert seen_calls == [("_agenerate", ids.ids[0])]


async def test_astream_parent_is_model_run(model: _ParentRecordingModel) -> None:
    ids = _ModelRunIds()
    async for _ in model.astream("hi", config={"callbacks": [_tracer(), ids]}):
        pass
    assert seen_calls == [("_astream", ids.ids[0])] * 2


async def test_ainvoke_with_streaming_handler_parent_is_model_run(
    model: _ParentRecordingModel,
) -> None:
    ids = _ModelRunIds()
    await model.ainvoke("hi", config={"callbacks": [_tracer(), ids, _V2Handler()]})
    assert seen_calls
    assert all(parent == ids.ids[0] for _, parent in seen_calls)


def test_untraced_call_is_unchanged(model: _ParentRecordingModel) -> None:
    model.invoke("hi")
    list(model.stream("hi"))
    assert {parent for _, parent in seen_calls} == {None}


def test_stream_consumer_keeps_its_own_parent(model: _ParentRecordingModel) -> None:
    """Code between chunks still sees the enclosing run, not the model run."""
    consumer_parents: list[UUID | None] = []

    def outer(_: str) -> str:
        consumer_parents.extend(_current_run_id() for _chunk in model.stream("hi"))
        return "done"

    ids = _ModelRunIds()
    RunnableLambda(outer).invoke("hi", config={"callbacks": [_tracer(), ids]})

    model_run_id = ids.ids[0]
    assert all(parent == model_run_id for _, parent in seen_calls)
    assert consumer_parents
    assert model_run_id not in consumer_parents
    assert None not in consumer_parents


async def test_astream_consumer_keeps_its_own_parent(
    model: _ParentRecordingModel,
) -> None:
    consumer_parents: list[UUID | None] = []

    async def outer(_: str) -> str:
        consumer_parents.extend([_current_run_id() async for _ in model.astream("hi")])
        return "done"

    ids = _ModelRunIds()
    await RunnableLambda(outer).ainvoke("hi", config={"callbacks": [_tracer(), ids]})

    model_run_id = ids.ids[0]
    assert all(parent == model_run_id for _, parent in seen_calls)
    assert consumer_parents
    assert model_run_id not in consumer_parents
    assert None not in consumer_parents


def test_stream_closed_early_closes_provider_iterator() -> None:
    closed: list[bool] = []

    class _Model(_ParentRecordingModel):
        @override
        def _stream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> Iterator[ChatGenerationChunk]:
            try:
                while True:
                    yield ChatGenerationChunk(message=AIMessageChunk(content="x"))
            finally:
                closed.append(True)

    stream = cast(
        "Generator[AIMessageChunk, None, None]",
        _Model().stream("hi", config={"callbacks": [_tracer()]}),
    )
    next(stream)
    stream.close()
    assert closed == [True]
