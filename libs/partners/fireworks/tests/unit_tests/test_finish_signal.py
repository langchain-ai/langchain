"""Tests for the `require_finish_signal` default in `ChatFireworks`."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.exceptions import IncompleteStreamError

from langchain_fireworks import ChatFireworks


def _chunk(content: str, finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "accounts/fireworks/models/kimi-k3p1-pro",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


_TRUNCATED = [_chunk("Hel"), _chunk("lo")]
_FINISHED = [*_TRUNCATED, _chunk("", finish_reason="stop")]


def _model(**kwargs: Any) -> ChatFireworks:
    return ChatFireworks(
        model="accounts/fireworks/models/kimi-k3p1-pro",
        api_key="fake-key",  # type: ignore[arg-type]
        **kwargs,
    )


def _stream(model: ChatFireworks, raw_chunks: list[dict[str, Any]]) -> str:
    model.client = MagicMock()
    model.client.create.return_value = iter(raw_chunks)
    return "".join(chunk.text for chunk in model.stream("hi"))


async def _astream(model: ChatFireworks, raw_chunks: list[dict[str, Any]]) -> str:
    async def _aiter() -> Any:
        for chunk in raw_chunks:
            yield chunk

    model.async_client = MagicMock()

    async def _create(*_: Any, **__: Any) -> Any:
        return _aiter()

    model.async_client.create = _create
    return "".join([chunk.text async for chunk in model.astream("hi")])


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"base_url": "http://localhost:8000/v1"}, True),
        ({"require_finish_signal": False}, False),
    ],
)
def test_default_is_on(kwargs: dict[str, Any], *, expected: bool) -> None:
    assert _model(**kwargs)._requires_finish_signal() is expected


def test_stream_without_finish_reason_raises() -> None:
    with pytest.raises(IncompleteStreamError) as exc_info:
        _stream(_model(), _TRUNCATED)
    assert exc_info.value.raw_message is not None
    assert exc_info.value.raw_message.text == "Hello"


async def test_astream_without_finish_reason_raises() -> None:
    with pytest.raises(IncompleteStreamError):
        await _astream(_model(), _TRUNCATED)


def test_stream_with_finish_reason_passes() -> None:
    assert _stream(_model(), _FINISHED) == "Hello"


async def test_astream_with_finish_reason_passes() -> None:
    assert await _astream(_model(), _FINISHED) == "Hello"


def test_opt_out_returns_partial_stream() -> None:
    assert _stream(_model(require_finish_signal=False), _TRUNCATED) == "Hello"
