"""Tests for the `require_finish_signal` default in `ChatAnthropic`."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from functools import cached_property
from typing import Any

import pytest
from langchain_core.exceptions import IncompleteStreamError
from langchain_core.utils._gateway import langsmith_gateway

from langchain_anthropic import ChatAnthropic
from tests.unit_tests._httpx_compat import httpx

MODEL_NAME = "claude-sonnet-4-5-20250929"


def _sse(data: dict[str, Any]) -> bytes:
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n".encode()


_MESSAGE_START = _sse(
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL_NAME,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    }
)
_TEXT_START = _sse(
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    }
)


def _text_delta(text: str) -> bytes:
    return _sse(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        }
    )


_TEXT_STOP = _sse({"type": "content_block_stop", "index": 0})


def _message_delta(stop_reason: str) -> bytes:
    return _sse(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 2},
        }
    )


_MESSAGE_STOP = _sse({"type": "message_stop"})

_BODY = [_MESSAGE_START, _TEXT_START, _text_delta("Hel"), _text_delta("lo")]
_COMPLETE = [*_BODY, _TEXT_STOP, _message_delta("end_turn"), _MESSAGE_STOP]

# Each stream closes cleanly at a different point before `message_delta`.
_TRUNCATED = {
    "mid_text_block": _BODY,
    "after_text_block": [*_BODY, _TEXT_STOP],
}


def _response(events: list[bytes]) -> Any:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=b"".join(events)
    )


def _model(events: list[bytes], **kwargs: Any) -> ChatAnthropic:
    """Build a streaming model whose HTTP clients replay `events`."""
    transport = httpx.MockTransport(lambda _: _response(events))
    return ChatAnthropic(
        model=MODEL_NAME,
        api_key="sk-placeholder",
        max_retries=0,
        streaming=True,
        http_client=httpx.Client(transport=transport),
        http_async_client=httpx.AsyncClient(transport=transport),
        **kwargs,
    )


def _stream(llm: ChatAnthropic) -> str:
    return "".join(chunk.text for chunk in llm.stream("hi"))


def _invoke(llm: ChatAnthropic) -> str:
    return llm.invoke("hi").text


def _stream_events_v3(llm: ChatAnthropic) -> str:
    return llm.stream_events("hi", version="v3").output.text


async def _astream(llm: ChatAnthropic) -> str:
    return "".join([chunk.text async for chunk in llm.astream("hi")])


async def _ainvoke(llm: ChatAnthropic) -> str:
    return (await llm.ainvoke("hi")).text


async def _astream_events_v3(llm: ChatAnthropic) -> str:
    stream = await llm.astream_events("hi", version="v3")
    return (await stream).text


_SYNC_CALLS: list[Callable[[ChatAnthropic], str]] = [
    _stream,
    _invoke,
    _stream_events_v3,
]
_ASYNC_CALLS: list[Callable[[ChatAnthropic], Awaitable[str]]] = [
    _astream,
    _ainvoke,
    _astream_events_v3,
]


@pytest.fixture(autouse=True)
def _no_endpoint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL", "LANGSMITH_GATEWAY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("call", _SYNC_CALLS)
@pytest.mark.parametrize("events", _TRUNCATED.values(), ids=_TRUNCATED.keys())
def test_truncated_stream_raises(
    call: Callable[[ChatAnthropic], str], events: list[bytes]
) -> None:
    with pytest.raises(IncompleteStreamError):
        call(_model(events))


@pytest.mark.parametrize("call", _ASYNC_CALLS)
@pytest.mark.parametrize("events", _TRUNCATED.values(), ids=_TRUNCATED.keys())
async def test_truncated_astream_raises(
    call: Callable[[ChatAnthropic], Awaitable[str]], events: list[bytes]
) -> None:
    with pytest.raises(IncompleteStreamError):
        await call(_model(events))


@pytest.mark.parametrize("call", _SYNC_CALLS)
def test_complete_stream_passes(call: Callable[[ChatAnthropic], str]) -> None:
    assert call(_model(_COMPLETE)) == "Hello"


@pytest.mark.parametrize("call", _ASYNC_CALLS)
async def test_complete_astream_passes(
    call: Callable[[ChatAnthropic], Awaitable[str]],
) -> None:
    assert await call(_model(_COMPLETE)) == "Hello"


def test_partial_message_is_kept_on_error() -> None:
    with pytest.raises(IncompleteStreamError) as exc_info:
        _stream(_model(_BODY))
    assert exc_info.value.raw_message is not None
    assert exc_info.value.raw_message.text == "Hello"


@pytest.mark.parametrize(
    ("events", "kwargs"),
    [
        # `message_delta` is the finish signal; a lost `message_stop` after it
        # loses nothing.
        ([*_BODY, _TEXT_STOP, _message_delta("end_turn")], {}),
        # `stream_usage=False` drops usage, not the stop reason.
        (_COMPLETE, {"stream_usage": False}),
        # A paused turn still ends with a stop reason.
        ([*_BODY, _TEXT_STOP, _message_delta("pause_turn"), _MESSAGE_STOP], {}),
    ],
    ids=["no_message_stop", "stream_usage_off", "pause_turn"],
)
def test_finished_stream_passes(events: list[bytes], kwargs: dict[str, Any]) -> None:
    assert _stream(_model(events, **kwargs)) == "Hello"


def test_opt_out_returns_partial_reply() -> None:
    assert _stream(_model(_BODY, require_finish_signal=False)) == "Hello"


def test_custom_base_url_returns_partial_reply() -> None:
    llm = _model(_BODY, base_url="http://localhost:8000")
    assert _stream(llm) == "Hello"


class _ProxyChatAnthropic(ChatAnthropic):
    """Stands in for subclasses that build their own client, like Bedrock's."""

    @cached_property
    def _client_params(self) -> dict[str, Any]:
        return super()._client_params


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"base_url": "https://api.anthropic.com/"}, True),
        ({"base_url": "http://localhost:8000"}, False),
        ({"require_finish_signal": False}, False),
        ({"base_url": "http://localhost:8000", "require_finish_signal": True}, True),
    ],
)
def test_default_is_on_only_for_anthropic_api(
    kwargs: dict[str, Any], *, expected: bool
) -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="sk-placeholder", **kwargs)
    assert llm._requires_finish_signal() is expected


@pytest.mark.parametrize("name", ["ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL"])
def test_default_is_off_with_base_url_env(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, "http://localhost:8000")
    llm = ChatAnthropic(model=MODEL_NAME, api_key="sk-placeholder")
    assert llm._requires_finish_signal() is False


@pytest.mark.parametrize("field", ["client", "async_client"])
def test_default_is_off_with_custom_sdk_client(field: str) -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="sk-placeholder", **{field: object()})
    assert llm._requires_finish_signal() is False


def test_default_is_off_for_subclass_with_own_client() -> None:
    llm = _ProxyChatAnthropic(model=MODEL_NAME, api_key="sk-placeholder")
    assert llm._requires_finish_signal() is False


def test_default_is_on_through_langsmith_gateway() -> None:
    with langsmith_gateway(api_key="lsv2_pt_example"):
        llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.anthropic_api_url != "https://api.anthropic.com"
    assert llm._requires_finish_signal() is True


def test_default_is_on_with_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    llm = ChatAnthropic(model=MODEL_NAME, api_key="lsv2_pt_example")
    assert llm.anthropic_api_url != "https://api.anthropic.com"
    assert llm._requires_finish_signal() is True
