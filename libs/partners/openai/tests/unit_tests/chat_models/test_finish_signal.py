"""Tests for the `require_finish_signal` default in `ChatOpenAI`."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.exceptions import IncompleteStreamError
from pydantic import SecretStr

from langchain_openai import AzureChatOpenAI, ChatOpenAI
from tests.unit_tests.chat_models.test_base import MockSyncContextManager
from tests.unit_tests.chat_models.test_responses_stream import responses_stream


def _chunk(content: str, finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-5.4",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": None,
    }


_TRUNCATED = [_chunk("Hel"), _chunk("lo")]
_FINISHED = [*_TRUNCATED, _chunk("", finish_reason="stop")]


def _stream_chat(llm: ChatOpenAI, raw_chunks: list[dict[str, Any]]) -> str:
    client = MagicMock()
    client.create = lambda *_, **__: MockSyncContextManager(raw_chunks)
    with patch.object(llm, "client", client):
        return "".join(chunk.text for chunk in llm.stream("hi"))


def _stream_responses(llm: ChatOpenAI, events: list[Any]) -> str:
    client = MagicMock()
    client.responses.create = lambda *_, **__: MockSyncContextManager(events)
    with patch.object(llm, "root_client", client):
        return "".join(chunk.text for chunk in llm.stream("hi"))


@pytest.fixture(autouse=True)
def _no_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_PROXY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"base_url": "http://localhost:8000/v1"}, False),
        ({"openai_proxy": "http://proxy.example:8080"}, False),
        ({"require_finish_signal": False}, False),
        ({"base_url": "http://localhost:8000/v1", "require_finish_signal": True}, True),
    ],
)
def test_default_is_on_only_for_openai_api(
    kwargs: dict[str, Any], *, expected: bool
) -> None:
    llm = ChatOpenAI(model="gpt-5.4", **kwargs)
    assert llm._requires_finish_signal() is expected


def test_default_is_off_with_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    assert ChatOpenAI(model="gpt-5.4")._requires_finish_signal() is False


def test_default_is_off_for_azure() -> None:
    llm = AzureChatOpenAI(
        azure_endpoint="https://example.openai.azure.com",
        api_version="2024-10-21",
        api_key=SecretStr("test"),
        azure_deployment="gpt-5.4",
    )
    assert llm._requires_finish_signal() is False


def test_chat_completions_stream_without_finish_reason_raises() -> None:
    llm = ChatOpenAI(model="gpt-5.4")
    with pytest.raises(IncompleteStreamError) as exc_info:
        _stream_chat(llm, _TRUNCATED)
    assert exc_info.value.raw_message is not None
    assert exc_info.value.raw_message.text == "Hello"


def test_chat_completions_stream_with_finish_reason_passes() -> None:
    assert _stream_chat(ChatOpenAI(model="gpt-5.4"), _FINISHED) == "Hello"


def test_custom_base_url_stream_without_finish_reason_passes() -> None:
    llm = ChatOpenAI(model="gpt-5.4", base_url="http://localhost:8000/v1")
    assert _stream_chat(llm, _TRUNCATED) == "Hello"


def test_responses_stream_without_completed_event_raises() -> None:
    llm = ChatOpenAI(model="gpt-5.4", use_responses_api=True)
    assert getattr(responses_stream[-1], "type", None) == "response.completed"
    with pytest.raises(IncompleteStreamError):
        _stream_responses(llm, responses_stream[:-1])


def test_responses_stream_with_completed_event_passes() -> None:
    llm = ChatOpenAI(model="gpt-5.4", use_responses_api=True)
    assert _stream_responses(llm, responses_stream)
