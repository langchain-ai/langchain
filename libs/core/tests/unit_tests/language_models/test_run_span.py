"""Provider calls run inside the span that `langsmith` keeps open for the model run."""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from langsmith import Client, run_helpers
from typing_extensions import override

from langchain_core.language_models import BaseChatModel, BaseLLM
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
    Generation,
    GenerationChunk,
    LLMResult,
)
from langchain_core.tracers.langchain import LangChainTracer

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from uuid import UUID

    from langchain_core.runnables import RunnableConfig

_current_run: ContextVar[UUID | None] = ContextVar("_current_run", default=None)


class _RunSpanContext:
    """Stand-in for `langsmith.run_helpers.RunSpanContext`."""

    active = True

    def __init__(self, run: Any) -> None:
        self._run_id: UUID = run.id
        self._token: Token[UUID | None] | None = None

    def __enter__(self) -> None:
        self._token = _current_run.set(self._run_id)

    def __exit__(self, *_: object) -> None:
        assert self._token is not None
        _current_run.reset(self._token)


class _InactiveRunSpanContext(_RunSpanContext):
    active = False


class _ChatModel(BaseChatModel):
    """Records which run is current whenever the provider is called."""

    seen: list[Any]
    streaming: bool = True

    @property
    @override
    def _llm_type(self) -> str:
        return "recording"

    @override
    def _generate(self, *_: Any, **__: Any) -> ChatResult:
        self.seen.append(_current_run.get())
        return ChatResult(generations=[ChatGeneration(message=AIMessage("ab"))])

    @override
    async def _agenerate(self, *_: Any, **__: Any) -> ChatResult:
        return self._generate()

    @override
    def _stream(
        self, messages: list[BaseMessage], *_: Any, **__: Any
    ) -> Iterator[ChatGenerationChunk]:
        try:
            for token in "ab":
                self.seen.append(_current_run.get())
                yield ChatGenerationChunk(message=AIMessageChunk(content=token))
        finally:
            self.seen.append(_current_run.get())

    @override
    async def _astream(
        self, messages: list[BaseMessage], *_: Any, **__: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._stream(messages):
            yield chunk
        self.seen.append(_current_run.get())


class _LLM(BaseLLM):
    """Records which run is current whenever the provider is called."""

    seen: list[Any]

    @property
    @override
    def _llm_type(self) -> str:
        return "recording"

    @override
    def _generate(self, prompts: list[str], *_: Any, **__: Any) -> LLMResult:
        self.seen.append(_current_run.get())
        return LLMResult(generations=[[Generation(text="ab")] for _ in prompts])

    @override
    async def _agenerate(self, prompts: list[str], *_: Any, **__: Any) -> LLMResult:
        return self._generate(prompts)

    @override
    def _stream(self, prompt: str, *_: Any, **__: Any) -> Iterator[GenerationChunk]:
        for token in "ab":
            self.seen.append(_current_run.get())
            yield GenerationChunk(text=token)

    @override
    async def _astream(
        self, prompt: str, *_: Any, **__: Any
    ) -> AsyncIterator[GenerationChunk]:
        for chunk in self._stream(prompt):
            yield chunk


async def _call(model: BaseChatModel | BaseLLM, method: str, client: Client) -> None:
    """Call `model` and check that the caller never runs inside the model's span."""
    config: RunnableConfig = {"callbacks": [LangChainTracer(client=client)]}
    if method == "invoke":
        model.invoke("hi", config)
    elif method == "ainvoke":
        await model.ainvoke("hi", config)
    elif method == "batch":
        model.batch(["hi"], config)
    elif method == "stream":
        for _ in model.stream("hi", config):
            assert _current_run.get() is None
    elif method == "astream":
        async for _ in model.astream("hi", config):
            assert _current_run.get() is None
    elif method == "stream_events":
        assert isinstance(model, BaseChatModel)
        for _ in model.stream_events("hi", config, version="v3"):
            assert _current_run.get() is None
    else:
        assert isinstance(model, BaseChatModel)
        async for _ in await model.astream_events("hi", config, version="v3"):
            assert _current_run.get() is None
    assert _current_run.get() is None


def _model_run_ids(client: MagicMock) -> set[UUID]:
    return {call.kwargs["id"] for call in client.create_run.call_args_list}


@pytest.fixture
def client() -> MagicMock:
    return MagicMock(spec=Client)


@pytest.mark.filterwarnings("ignore::langchain_core._api.LangChainBetaWarning")
@pytest.mark.parametrize(
    "method",
    [
        "invoke",
        "ainvoke",
        "batch",
        "stream",
        "astream",
        "stream_events",
        "astream_events",
    ],
)
async def test_chat_model_calls_provider_in_run_span(
    method: str, client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_helpers, "RunSpanContext", _RunSpanContext, raising=False)
    model = _ChatModel(seen=[])
    await _call(model, method, client)
    assert model.seen
    assert set(model.seen) == _model_run_ids(client)


@pytest.mark.parametrize("method", ["invoke", "ainvoke", "batch", "stream", "astream"])
async def test_llm_calls_provider_in_run_span(
    method: str, client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_helpers, "RunSpanContext", _RunSpanContext, raising=False)
    model = _LLM(seen=[])
    await _call(model, method, client)
    assert model.seen
    assert set(model.seen) == _model_run_ids(client)


def test_each_message_list_uses_its_own_run_span(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_helpers, "RunSpanContext", _RunSpanContext, raising=False)
    model = _ChatModel(seen=[], disable_streaming=True)
    model.generate(
        [[AIMessage("one")], [AIMessage("two")]],
        callbacks=[LangChainTracer(client=client)],
    )
    assert len(set(model.seen)) == 2
    assert set(model.seen) == _model_run_ids(client)


def test_provider_stream_closes_in_run_span(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_helpers, "RunSpanContext", _RunSpanContext, raising=False)
    model = _ChatModel(seen=[])
    stream = model.stream("hi", {"callbacks": [LangChainTracer(client=client)]})
    next(stream)
    stream.close()  # type: ignore[attr-defined]
    assert len(model.seen) == 2
    assert set(model.seen) == _model_run_ids(client)
    assert _current_run.get() is None


@pytest.mark.filterwarnings("ignore::langchain_core._api.LangChainBetaWarning")
@pytest.mark.parametrize("method", ["invoke", "ainvoke", "stream", "astream"])
@pytest.mark.parametrize("supported", [True, False])
async def test_model_calls_without_a_run_span(
    method: str,
    supported: bool,  # noqa: FBT001
    client: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The span is off by default, and older `langsmith` versions do not have it."""
    if supported:
        monkeypatch.setattr(
            run_helpers, "RunSpanContext", _InactiveRunSpanContext, raising=False
        )
    else:
        monkeypatch.delattr(run_helpers, "RunSpanContext", raising=False)
    model = _ChatModel(seen=[])
    await _call(model, method, client)
    assert set(model.seen) == {None}
