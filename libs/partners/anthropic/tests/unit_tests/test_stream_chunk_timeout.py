"""Tests for `ChatAnthropic.stream_chunk_timeout`."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import Any
from unittest.mock import patch

import pytest

from langchain_anthropic import ChatAnthropic, StreamChunkTimeoutError
from langchain_anthropic._stream_timeout import (
    STREAM_CHUNK_TIMEOUT_ENV_VAR,
    _astream_with_chunk_timeout,
)
from tests.unit_tests._httpx_compat import httpx

MODEL_NAME = "claude-sonnet-4-5-20250929"
HANG = 10.0  # Far longer than any timeout used below.


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


MESSAGE_START = _sse(
    "message_start",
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
    },
)
TEXT_START = _sse(
    "content_block_start",
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
)
TEXT_DELTA = _sse(
    "content_block_delta",
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "hello"},
    },
)
PING = _sse("ping", {"type": "ping"})
END = [
    _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
    ),
    _sse("message_stop", {"type": "message_stop"}),
]

# A script is a list of bytes (sent immediately) or floats (sleep seconds).
Script = list[bytes | float]


def _model(handler: Callable[[Any], Any], **kwargs: Any) -> ChatAnthropic:
    return ChatAnthropic(
        model=MODEL_NAME,
        api_key="sk-placeholder",
        max_retries=0,
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


def _streaming_handler(script: Script) -> Callable[[Any], Any]:
    async def body() -> AsyncIterator[bytes]:
        for step in script:
            if isinstance(step, float):
                await asyncio.sleep(step)
            else:
                yield step

    async def handler(_: Any) -> Any:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body()
        )

    return handler


async def _collect(llm: ChatAnthropic) -> str:
    text = ""
    async for chunk in llm.astream("hi"):
        text += chunk.text
    return text


async def test_stream_open_hang_fails_fast() -> None:
    async def handler(_: Any) -> Any:
        await asyncio.sleep(HANG)
        msg = "unreachable"
        raise AssertionError(msg)

    llm = _model(handler, stream_chunk_timeout=0.1)
    start = time.monotonic()
    with pytest.raises(StreamChunkTimeoutError) as exc_info:
        await _collect(llm)
    assert time.monotonic() - start < 2
    err = exc_info.value
    assert err.phase == "stream_open"
    assert err.chunks_received == 0
    assert err.model_name == MODEL_NAME
    assert str(err).startswith(
        "Stream did not open within 0.1s, including SDK retries and backoff."
    )
    assert "stream_chunk_timeout" in str(err)
    assert STREAM_CHUNK_TIMEOUT_ENV_VAR in str(err)


async def test_mid_stream_silence_fails_with_chunks_received() -> None:
    llm = _model(
        _streaming_handler([MESSAGE_START, TEXT_START, TEXT_DELTA, HANG]),
        stream_chunk_timeout=0.1,
    )
    start = time.monotonic()
    with pytest.raises(StreamChunkTimeoutError) as exc_info:
        await _collect(llm)
    assert time.monotonic() - start < 2
    assert exc_info.value.phase == "stream"
    assert exc_info.value.chunks_received == 3


async def test_pings_keep_stream_alive() -> None:
    """Pings are dropped by the SDK but still count as liveness."""
    pings: Script = [step for _ in range(8) for step in (0.05, PING)]
    llm = _model(
        _streaming_handler([MESSAGE_START, TEXT_START, *pings, TEXT_DELTA, *END]),
        stream_chunk_timeout=0.2,
    )
    # 0.4s of ping-only silence, twice the timeout.
    assert await _collect(llm) == "hello"


async def test_pings_stop_then_silence_fails() -> None:
    llm = _model(
        _streaming_handler([MESSAGE_START, 0.05, PING, 0.05, PING, HANG]),
        stream_chunk_timeout=0.15,
    )
    with pytest.raises(StreamChunkTimeoutError) as exc_info:
        await _collect(llm)
    assert exc_info.value.chunks_received == 1


async def test_healthy_stream_passes() -> None:
    llm = _model(
        _streaming_handler([MESSAGE_START, TEXT_START, TEXT_DELTA, *END]),
        stream_chunk_timeout=5.0,
    )
    assert await _collect(llm) == "hello"


@pytest.mark.parametrize("value", [None, 0, 0.0])
async def test_disabled_does_not_wrap(value: float | None) -> None:
    llm = _model(
        _streaming_handler([MESSAGE_START, TEXT_START, TEXT_DELTA, *END]),
        stream_chunk_timeout=value,
    )
    with patch(
        "langchain_anthropic.chat_models._astream_with_chunk_timeout"
    ) as wrapper:
        assert await _collect(llm) == "hello"
    wrapper.assert_not_called()


def test_default_is_120s(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(STREAM_CHUNK_TIMEOUT_ENV_VAR, raising=False)
    assert ChatAnthropic(model=MODEL_NAME).stream_chunk_timeout == 120.0


def test_env_var_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(STREAM_CHUNK_TIMEOUT_ENV_VAR, "7.5")
    assert ChatAnthropic(model=MODEL_NAME).stream_chunk_timeout == 7.5
    monkeypatch.setenv(STREAM_CHUNK_TIMEOUT_ENV_VAR, "0")
    assert ChatAnthropic(model=MODEL_NAME).stream_chunk_timeout == 0


@pytest.mark.parametrize("raw", ["-5", "not-a-number"])
def test_invalid_env_var_falls_back(
    raw: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(STREAM_CHUNK_TIMEOUT_ENV_VAR, raw)
    with caplog.at_level(logging.WARNING):
        llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.stream_chunk_timeout == 120.0
    assert STREAM_CHUNK_TIMEOUT_ENV_VAR in caplog.text


def test_negative_kwarg_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(STREAM_CHUNK_TIMEOUT_ENV_VAR, "30")
    with caplog.at_level(logging.WARNING):
        llm = ChatAnthropic(model=MODEL_NAME, stream_chunk_timeout=-1)
    assert llm.stream_chunk_timeout == 30.0
    assert "stream_chunk_timeout=-1" in caplog.text


def test_not_serialized() -> None:
    llm = ChatAnthropic(model=MODEL_NAME, stream_chunk_timeout=5)
    assert "stream_chunk_timeout" not in llm.model_dump()


def test_error_is_timeout_error() -> None:
    assert issubclass(StreamChunkTimeoutError, TimeoutError)
    assert issubclass(StreamChunkTimeoutError, asyncio.TimeoutError)


async def _slow_source(delay: float) -> AsyncIterator[int]:
    yield 1
    await asyncio.sleep(delay)
    yield 2


async def test_wrapper_excludes_time_spent_by_consumer() -> None:
    async with aclosing(_astream_with_chunk_timeout(_slow_source(0), 0.05)) as stream:
        assert await anext(stream) == 1
        await asyncio.sleep(0.1)
        assert await anext(stream) == 2


async def test_wrapper_ignores_untracked_keepalives() -> None:
    """Without `last_activity`, only yielded items reset the timer."""
    with pytest.raises(StreamChunkTimeoutError) as exc_info:
        async for _ in _astream_with_chunk_timeout(_slow_source(HANG), 0.05):
            pass
    assert exc_info.value.chunks_received == 1


async def test_wrapper_logs_on_fire(caplog: pytest.LogCaptureFixture) -> None:
    with (
        caplog.at_level(logging.WARNING, logger="langchain_anthropic"),
        pytest.raises(StreamChunkTimeoutError),
    ):
        async for _ in _astream_with_chunk_timeout(
            _slow_source(HANG), 0.05, model_name="m"
        ):
            pass
    records = [
        r
        for r in caplog.records
        if getattr(r, "source", None) == "stream_chunk_timeout"
    ]
    assert len(records) == 1
    assert records[0].model_name == "m"  # type: ignore[attr-defined]
    assert records[0].chunks_received == 1  # type: ignore[attr-defined]
    assert records[0].phase == "stream"  # type: ignore[attr-defined]


async def test_wrapper_closes_source_on_early_exit() -> None:
    closed = False

    async def source() -> AsyncIterator[int]:
        nonlocal closed
        try:
            yield 1
            yield 2
        finally:
            closed = True

    async with aclosing(_astream_with_chunk_timeout(source(), 5.0)) as stream:
        async for _ in stream:
            break
    assert closed
