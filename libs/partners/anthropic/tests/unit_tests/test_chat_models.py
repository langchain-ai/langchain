"""Test chat model integration."""

from __future__ import annotations

import copy
import json
import os
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import MagicMock, patch

import anthropic
import pytest
from anthropic.types import Message, TextBlock, Usage
from blockbuster import blockbuster_ctx
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelRefusalError,
    ModelTimeoutError,
    OutputParserException,
)
from langchain_core.load import dumpd, load
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.content import create_text_block
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableBinding
from langchain_core.tools import BaseTool, tool
from langchain_core.tracers._streaming import _V2StreamingCallbackHandler
from langchain_core.tracers.base import BaseTracer
from langchain_core.tracers.schemas import Run
from langchain_core.utils._gateway import (
    GATEWAY_METADATA_RESPONSE_KEY,
    langsmith_gateway,
)
from pydantic import BaseModel, Field, RootModel, SecretStr, ValidationError
from pytest import CaptureFixture, MonkeyPatch

from langchain_anthropic import ChatAnthropic
from langchain_anthropic._sdk_compat import _unsupported_sampling_params
from langchain_anthropic._version import __version__
from langchain_anthropic.chat_models import (
    _TOOL_CALL_ID_PATTERN,
    _create_usage_metadata,
    _drop_unsupported_root_composition_tools,
    _finish_reason_fields,
    _format_image,
    _format_messages,
    _is_builtin_tool,
    _merge_messages,
    _normalize_tool_call_id,
    _thinking_in_params,
    convert_to_anthropic_tool,
)
from tests.unit_tests._httpx_compat import httpx

os.environ["ANTHROPIC_API_KEY"] = "foo"

MODEL_NAME = "claude-sonnet-4-5-20250929"

MID_CONVERSATION_SYSTEM_MODEL = "claude-opus-5"


class _GatewayMetadataTracer(BaseTracer):
    """Captures gateway metadata promoted onto completed LLM runs."""

    def __init__(self) -> None:
        super().__init__()
        self.gateway_metadata: dict[str, Any] | None = None

    def _persist_run(self, run: Run) -> None:
        """No-op; runs are inspected as they complete."""

    def _on_llm_end(self, run: Run) -> None:
        metadata = run.extra.get("metadata", {})
        gateway_metadata = metadata.get("ls_gateway_info")
        if isinstance(gateway_metadata, dict):
            self.gateway_metadata = gateway_metadata


class _TokenEventTracer(BaseTracer, _V2StreamingCallbackHandler):
    """Records LLM run events with a v2 handler attached, as LangGraph does."""

    def __init__(self) -> None:
        super().__init__()
        self.token_events: list[dict[str, Any]] = []

    def _persist_run(self, run: Run) -> None:
        """No-op; runs are inspected as they complete."""

    def _on_llm_end(self, run: Run) -> None:
        self.token_events = [
            event["kwargs"] for event in run.events if event["name"] == "new_token"
        ]


_GATEWAY_METADATA = {"provider": "anthropic"}
_MESSAGE_RESPONSE = {
    "id": "msg_123",
    "content": [{"type": "text", "text": "Bar Baz", "citations": None}],
    "model": MODEL_NAME,
    "role": "assistant",
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 2, "output_tokens": 1},
    "type": "message",
}
_STREAM_EVENTS: list[dict[str, Any]] = [
    {
        "type": "message_start",
        "message": {
            **_MESSAGE_RESPONSE,
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 2, "output_tokens": 0},
        },
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Bar Baz"},
    },
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"input_tokens": 2, "output_tokens": 1},
    },
    {"type": "message_stop"},
]


def _gateway_handler(
    expected_beta: str | None,
) -> Callable[[Any], Any]:
    # Annotated `Any`: the concrete request/response classes come from `httpx`
    # or `httpx2` depending on the installed anthropic SDK.
    def handler(request: Any) -> Any:
        assert request.headers.get("anthropic-beta") == expected_beta
        headers = {"x-langsmith-gateway-metadata": json.dumps(_GATEWAY_METADATA)}
        if json.loads(request.content).get("stream"):
            stream = "".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                for event in _STREAM_EVENTS
            )
            return httpx.Response(
                200,
                text=stream,
                headers={**headers, "content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_MESSAGE_RESPONSE, headers=headers)

    return handler


def _sync_gateway_client(betas: list[str] | None) -> anthropic.Client:
    return anthropic.Client(
        api_key="lsv2_pt_example",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                _gateway_handler(",".join(betas) if betas else None)
            )
        ),
    )


def _async_gateway_client(betas: list[str] | None) -> anthropic.AsyncClient:
    return anthropic.AsyncClient(
        api_key="lsv2_pt_example",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                _gateway_handler(",".join(betas) if betas else None)
            )
        ),
    )


@pytest.mark.parametrize("betas", [None, ["test-beta"]])
def test_anthropic_invoke_surfaces_gateway_metadata(
    betas: list[str] | None,
) -> None:
    """Gateway metadata header is surfaced on `generation_info`, not the message."""
    llm = ChatAnthropic(
        model=MODEL_NAME,
        api_key="lsv2_pt_example",
        betas=betas,
        max_tokens=10,
    )
    client = _sync_gateway_client(betas)
    tracer = _GatewayMetadataTracer()
    try:
        with patch.object(llm, "_client", client):
            result = llm.invoke("bar", config={"callbacks": [tracer]})
    finally:
        client.close()

    assert tracer.gateway_metadata == _GATEWAY_METADATA
    assert GATEWAY_METADATA_RESPONSE_KEY not in result.response_metadata


@pytest.mark.parametrize("betas", [None, ["test-beta"]])
async def test_anthropic_ainvoke_surfaces_gateway_metadata(
    betas: list[str] | None,
) -> None:
    """Async gateway responses surface metadata on `generation_info`."""
    llm = ChatAnthropic(
        model=MODEL_NAME,
        api_key="lsv2_pt_example",
        betas=betas,
        max_tokens=10,
    )
    client = _async_gateway_client(betas)
    tracer = _GatewayMetadataTracer()
    try:
        with patch.object(llm, "_async_client", client):
            result = await llm.ainvoke("bar", config={"callbacks": [tracer]})
    finally:
        await client.close()

    assert tracer.gateway_metadata == _GATEWAY_METADATA
    assert GATEWAY_METADATA_RESPONSE_KEY not in result.response_metadata


@pytest.mark.parametrize("betas", [None, ["test-beta"]])
def test_anthropic_stream_surfaces_gateway_metadata(
    betas: list[str] | None,
) -> None:
    """Gateway metadata is attached to the first streaming generation chunk."""
    llm = ChatAnthropic(
        model=MODEL_NAME,
        api_key="lsv2_pt_example",
        betas=betas,
        max_tokens=10,
    )
    client = _sync_gateway_client(betas)
    try:
        with patch.object(llm, "_client", client):
            chunks = list(llm._stream([HumanMessage("bar")]))
    finally:
        client.close()

    assert [chunk.generation_info for chunk in chunks] == [
        {GATEWAY_METADATA_RESPONSE_KEY: _GATEWAY_METADATA},
        None,
        None,
    ]


@pytest.mark.parametrize("betas", [None, ["test-beta"]])
async def test_anthropic_astream_surfaces_gateway_metadata(
    betas: list[str] | None,
) -> None:
    """Async gateway metadata is attached to the first streaming chunk."""
    llm = ChatAnthropic(
        model=MODEL_NAME,
        api_key="lsv2_pt_example",
        betas=betas,
        max_tokens=10,
    )
    client = _async_gateway_client(betas)
    try:
        with patch.object(llm, "_async_client", client):
            chunks = [chunk async for chunk in llm._astream([HumanMessage("bar")])]
    finally:
        await client.close()

    assert [chunk.generation_info for chunk in chunks] == [
        {GATEWAY_METADATA_RESPONSE_KEY: _GATEWAY_METADATA},
        None,
        None,
    ]


def test_stream_with_tools_reports_tokens_to_v2_handlers(dummy_tool: BaseTool) -> None:
    """Block-list chunks still fire `on_llm_new_token`, so tracers see TTFT."""
    llm = ChatAnthropic(model=MODEL_NAME, max_tokens=10)
    tracer = _TokenEventTracer()
    with _sync_gateway_client(None) as client, patch.object(llm, "_client", client):
        llm.bind_tools([dummy_tool]).invoke("bar", config={"callbacks": [tracer]})

    assert [event["token"] for event in tracer.token_events] == ["", "Bar Baz", ""]
    assert tracer.token_events[1]["chunk"].message.content == [
        {"type": "text", "text": "Bar Baz", "index": 0}
    ]


async def test_astream_with_tools_reports_tokens_to_v2_handlers(
    dummy_tool: BaseTool,
) -> None:
    """Async block-list chunks still fire `on_llm_new_token`."""
    llm = ChatAnthropic(model=MODEL_NAME, max_tokens=10)
    tracer = _TokenEventTracer()
    async with _async_gateway_client(None) as client:
        with patch.object(llm, "_async_client", client):
            await llm.bind_tools([dummy_tool]).ainvoke(
                "bar", config={"callbacks": [tracer]}
            )

    assert [event["token"] for event in tracer.token_events] == ["", "Bar Baz", ""]
    assert tracer.token_events[1]["chunk"].message.content == [
        {"type": "text", "text": "Bar Baz", "index": 0}
    ]


def test_initialization() -> None:
    """Test chat model initialization."""
    with patch.dict(os.environ, {"ANTHROPIC_API_URL": "https://api.anthropic.com"}):
        for model in [
            ChatAnthropic(model_name=MODEL_NAME, api_key="xyz", timeout=2),  # type: ignore[arg-type, call-arg]
            ChatAnthropic(  # type: ignore[call-arg]
                model=MODEL_NAME,
                anthropic_api_key="xyz",
                default_request_timeout=2,
                base_url="https://api.anthropic.com",
            ),
        ]:
            assert model.model == MODEL_NAME
            assert (
                cast("SecretStr", model.anthropic_api_key).get_secret_value() == "xyz"
            )
            assert model.default_request_timeout == 2.0
            assert model.anthropic_api_url == "https://api.anthropic.com"


def test_user_agent_header_in_client_params() -> None:
    """Test that _client_params includes a User-Agent header."""
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test-key")  # type: ignore[arg-type]
    params = llm._client_params
    assert "default_headers" in params
    assert "User-Agent" in params["default_headers"]
    assert params["default_headers"]["User-Agent"].startswith("langchain-anthropic/")


def test_unset_api_key_is_omitted_from_client_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset key defers to the anthropic SDK's own credential resolution.

    Passing ``api_key=""`` counts as an explicit credential to the SDK, which
    disables its resolution chain (environment variables, profiles, workload
    identity federation) and shadows a ``credentials`` provider.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME)
    params = llm._client_params
    assert "api_key" not in params
    assert "auth_token" not in params
    assert "credentials" not in params


def test_explicit_and_env_api_keys_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="explicit-key")  # type: ignore[arg-type]
    assert llm._client_params["api_key"] == "explicit-key"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    llm = ChatAnthropic(model=MODEL_NAME)
    assert llm._client_params["api_key"] == "env-key"


def test_auth_token_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME, auth_token="bearer-token")  # type: ignore[call-arg]  # noqa: S106
    params = llm._client_params
    assert params["auth_token"] == "bearer-token"  # noqa: S105
    assert "api_key" not in params
    assert isinstance(llm.anthropic_auth_token, SecretStr)


def test_credentials_provider_reaches_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    captured: dict[str, Any] = {}

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    provider = object()
    llm = ChatAnthropic(model=MODEL_NAME, credentials=provider)
    monkeypatch.setattr(anthropic, "Client", FakeClient)
    _ = llm._client
    assert captured["credentials"] is provider
    assert "api_key" not in captured
    assert "auth_token" not in captured


def test_explicit_empty_api_key_is_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME, api_key="")  # type: ignore[arg-type]
    assert "api_key" not in llm._client_params


def test_gateway_key_is_forwarded_without_a_provider_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gateway validator still hands its own key through to the client."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "lsv2_gateway-key")
    llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.anthropic_api_url == "https://gateway.smith.langchain.com/anthropic"
    assert llm._client_params["api_key"] == "lsv2_gateway-key"


def test_auth_token_round_trips_through_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """auth_token serializes as a secret reference; credentials are dropped."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    llm = ChatAnthropic(
        model=MODEL_NAME,
        auth_token="bearer-token",  # type: ignore[call-arg]  # noqa: S106
        credentials=object(),
    )

    serialized = dumpd(llm)
    assert serialized["kwargs"]["anthropic_auth_token"] == {
        "lc": 1,
        "type": "secret",
        "id": ["ANTHROPIC_AUTH_TOKEN"],
    }
    assert "credentials" not in serialized["kwargs"]
    assert "bearer-token" not in json.dumps(serialized)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = load(
            serialized,
            allowed_objects=[ChatAnthropic],
            secrets_map={"ANTHROPIC_AUTH_TOKEN": "bearer-token"},
        )
    assert isinstance(loaded, ChatAnthropic)
    assert loaded.credentials is None
    assert loaded._client_params["auth_token"] == "bearer-token"  # noqa: S105


@pytest.mark.parametrize("async_api", [True, False])
def test_streaming_attribute_should_stream(async_api: bool) -> None:  # noqa: FBT001
    llm = ChatAnthropic(model=MODEL_NAME, streaming=True)
    assert llm._should_stream(async_api=async_api)


def test_anthropic_client_caching() -> None:
    """Test that the OpenAI client is cached."""
    llm1 = ChatAnthropic(model=MODEL_NAME)
    llm2 = ChatAnthropic(model=MODEL_NAME)
    assert llm1._client._client is llm2._client._client

    llm3 = ChatAnthropic(model=MODEL_NAME, base_url="foo")
    assert llm1._client._client is not llm3._client._client

    llm4 = ChatAnthropic(model=MODEL_NAME, timeout=None)
    assert llm1._client._client is llm4._client._client

    llm5 = ChatAnthropic(model=MODEL_NAME, timeout=3)
    assert llm1._client._client is not llm5._client._client

    llm6 = ChatAnthropic(model=MODEL_NAME, timeout=anthropic.Timeout(30, read=5))
    llm7 = ChatAnthropic(model=MODEL_NAME, timeout=anthropic.Timeout(30, read=5))
    assert llm6._client._client is llm7._client._client
    assert llm1._client._client is not llm6._client._client


def test_timeout_unset_means_no_timeout() -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")  # type: ignore[arg-type]
    assert llm._client.timeout is None
    assert llm._async_client.timeout is None


def test_timeout_unset_uses_custom_http_client_timeout() -> None:
    timeout = httpx.Timeout(600, connect=5, read=60)
    llm = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        api_key="test",  # type: ignore[arg-type]
        http_client=httpx.Client(timeout=timeout),
        http_async_client=httpx.AsyncClient(timeout=timeout),
    )
    assert llm._client.timeout == timeout
    assert llm._async_client.timeout == timeout


@pytest.mark.parametrize(
    "client_timeout", [httpx.Timeout(5.0), anthropic.DEFAULT_TIMEOUT]
)
def test_timeout_unset_with_default_custom_http_client_timeout(
    client_timeout: Any,
) -> None:
    """Default client timeouts keep today's `None`, so the SDK guard stays off."""
    llm = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        api_key="test",  # type: ignore[arg-type]
        http_client=httpx.Client(timeout=client_timeout),
        http_async_client=httpx.AsyncClient(timeout=client_timeout),
    )
    assert llm._client.timeout is None
    assert llm._async_client.timeout is None


def test_timeout_custom_http_client_overridden_when_set() -> None:
    llm = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        api_key="test",  # type: ignore[arg-type]
        timeout=30,
        http_client=httpx.Client(timeout=httpx.Timeout(60)),
        http_async_client=httpx.AsyncClient(timeout=httpx.Timeout(60)),
    )
    assert llm._client.timeout == 30
    assert llm._async_client.timeout == 30


@pytest.mark.parametrize(
    ("timeout", "expected"),
    [
        (None, None),
        (30, 30.0),
        (anthropic.Timeout(30, read=5), anthropic.Timeout(30, read=5)),
    ],
)
def test_timeout_explicit(timeout: Any, expected: Any) -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test", timeout=timeout)  # type: ignore[arg-type]
    assert llm._client.timeout == expected
    assert llm._async_client.timeout == expected


def test_timeout_non_positive_is_ignored() -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test", timeout=0)  # type: ignore[arg-type]
    assert "timeout" not in llm._client_params
    assert llm._client.timeout == anthropic.DEFAULT_TIMEOUT
    assert llm._async_client.timeout == anthropic.DEFAULT_TIMEOUT


@pytest.mark.parametrize("client_timeout", [None, httpx.Timeout(5.0)])
def test_default_max_tokens_skips_sdk_streaming_guard(client_timeout: Any) -> None:
    """Large default `max_tokens` must not trip the SDK's non-streaming guard."""
    kwargs: dict[str, Any] = {}
    if client_timeout is not None:
        kwargs["http_client"] = httpx.Client(timeout=client_timeout)
    llm = ChatAnthropic(  # type: ignore[call-arg]
        model="claude-sonnet-5-5",
        api_key="test",  # type: ignore[arg-type]
        base_url="http://127.0.0.1:9",
        max_retries=0,
        **kwargs,
    )
    assert llm.max_tokens is not None
    assert llm.max_tokens > 21_333
    with pytest.raises(anthropic.APIConnectionError):
        llm._client.messages.create(
            model=llm.model,
            max_tokens=llm.max_tokens,
            messages=[{"role": "user", "content": "hi"}],
        )


def test_timeout_object_in_identifying_params() -> None:
    timeout = anthropic.Timeout(30, read=5)
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test", timeout=timeout)  # type: ignore[arg-type]
    assert llm._identifying_params["default_request_timeout"] == timeout.as_dict()
    json.dumps(llm._identifying_params)
    dumpd(llm)


def test_anthropic_proxy_support() -> None:
    """Test that both sync and async clients support proxy configuration."""
    proxy_url = "http://proxy.example.com:8080"

    # Test sync client with proxy
    llm_sync = ChatAnthropic(model=MODEL_NAME, anthropic_proxy=proxy_url)
    sync_client = llm_sync._client
    assert sync_client is not None

    # Test async client with proxy - this should not raise TypeError
    async_client = llm_sync._async_client
    assert async_client is not None

    # Test that clients with different proxy settings are not cached together
    llm_no_proxy = ChatAnthropic(model=MODEL_NAME)
    llm_with_proxy = ChatAnthropic(model=MODEL_NAME, anthropic_proxy=proxy_url)

    # Different proxy settings should result in different cached clients
    assert llm_no_proxy._client._client is not llm_with_proxy._client._client


def test_anthropic_proxy_from_environment() -> None:
    """Test that proxy can be set from ANTHROPIC_PROXY environment variable."""
    proxy_url = "http://env-proxy.example.com:8080"

    # Test with environment variable set
    with patch.dict(os.environ, {"ANTHROPIC_PROXY": proxy_url}):
        llm = ChatAnthropic(model=MODEL_NAME)
        assert llm.anthropic_proxy == proxy_url

        # Should be able to create clients successfully
        sync_client = llm._client
        async_client = llm._async_client
        assert sync_client is not None
        assert async_client is not None

    # Test that explicit parameter overrides environment variable
    with patch.dict(os.environ, {"ANTHROPIC_PROXY": "http://env-proxy.com"}):
        explicit_proxy = "http://explicit-proxy.com"
        llm = ChatAnthropic(model=MODEL_NAME, anthropic_proxy=explicit_proxy)
        assert llm.anthropic_proxy == explicit_proxy


def test_set_default_max_tokens() -> None:
    """Test the set_default_max_tokens function."""
    llm = ChatAnthropic(model="claude-sonnet-5-5", anthropic_api_key="test")
    assert llm.max_tokens == 128000

    # Test claude-haiku-4-5 models
    llm = ChatAnthropic(model="claude-haiku-4-5-20251001", anthropic_api_key="test")
    assert llm.max_tokens == 64000

    # Test claude-3-5-haiku models (profile removed, should fall back to 4096)
    llm = ChatAnthropic(model="claude-3-5-haiku-20241022", anthropic_api_key="test")
    assert llm.max_tokens == 4096

    # Test claude-3-haiku models (should default to 4096)
    llm = ChatAnthropic(model="claude-3-haiku-20240307", anthropic_api_key="test")
    assert llm.max_tokens == 4096

    # Test that existing max_tokens values are preserved
    llm = ChatAnthropic(model=MODEL_NAME, max_tokens=2048, anthropic_api_key="test")
    assert llm.max_tokens == 2048

    # Test that explicitly set max_tokens values are preserved
    llm = ChatAnthropic(model=MODEL_NAME, max_tokens=4096, anthropic_api_key="test")
    assert llm.max_tokens == 4096


@pytest.mark.requires("anthropic")
def test_anthropic_model_name_param() -> None:
    llm = ChatAnthropic(model_name=MODEL_NAME)  # type: ignore[call-arg]
    assert llm.model == MODEL_NAME


@pytest.mark.requires("anthropic")
def test_anthropic_model_param() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    assert llm.model == MODEL_NAME


@pytest.mark.requires("anthropic")
def test_anthropic_model_kwargs() -> None:
    llm = ChatAnthropic(model_name=MODEL_NAME, model_kwargs={"foo": "bar"})  # type: ignore[call-arg]
    assert llm.model_kwargs == {"foo": "bar"}


@pytest.mark.requires("anthropic")
def test_anthropic_fields_in_model_kwargs() -> None:
    """Test that for backwards compatibility fields can be passed in as model_kwargs."""
    with pytest.warns(
        UserWarning,
        match=(
            "Parameters {'max_tokens_to_sample'} should be specified explicitly. "
            "Instead they were passed in as part of `model_kwargs` parameter."
        ),
    ):
        llm = ChatAnthropic(model=MODEL_NAME, model_kwargs={"max_tokens_to_sample": 5})  # type: ignore[call-arg]
    assert llm.max_tokens == 5
    with pytest.warns(
        UserWarning,
        match=(
            "Parameters {'max_tokens'} should be specified explicitly. Instead they "
            "were passed in as part of `model_kwargs` parameter."
        ),
    ):
        llm = ChatAnthropic(model=MODEL_NAME, model_kwargs={"max_tokens": 5})  # type: ignore[call-arg]
    assert llm.max_tokens == 5


@pytest.mark.requires("anthropic")
def test_anthropic_incorrect_field() -> None:
    with pytest.warns(match="not default parameter"):
        llm = ChatAnthropic(model=MODEL_NAME, foo="bar")  # type: ignore[call-arg]
    assert llm.model_kwargs == {"foo": "bar"}


@pytest.mark.requires("anthropic")
def test_anthropic_initialization() -> None:
    """Test anthropic initialization."""
    # Verify that chat anthropic can be initialized using a secret key provided
    # as a parameter rather than an environment variable.
    ChatAnthropic(model=MODEL_NAME, anthropic_api_key="test")  # type: ignore[call-arg]


def test__format_output() -> None:
    anthropic_msg = Message(
        id="foo",
        content=[TextBlock(type="text", text="bar")],
        model="baz",
        role="assistant",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=2, output_tokens=1),
        type="message",
    )
    expected = AIMessage(  # type: ignore[misc]
        "bar",
        usage_metadata={
            "input_tokens": 2,
            "output_tokens": 1,
            "total_tokens": 3,
            "input_token_details": {},
        },
        response_metadata={"model_provider": "anthropic"},
    )
    llm = ChatAnthropic(model=MODEL_NAME, anthropic_api_key="test")  # type: ignore[call-arg]
    actual = llm._format_output(anthropic_msg)
    assert actual.generations[0].message == expected


def test__format_output_cached() -> None:
    anthropic_msg = Message(
        id="foo",
        content=[TextBlock(type="text", text="bar")],
        model="baz",
        role="assistant",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(
            input_tokens=2,
            output_tokens=1,
            cache_creation_input_tokens=3,
            cache_read_input_tokens=4,
        ),
        type="message",
    )
    expected = AIMessage(  # type: ignore[misc]
        "bar",
        usage_metadata={
            "input_tokens": 9,
            "output_tokens": 1,
            "total_tokens": 10,
            "input_token_details": {"cache_creation": 3, "cache_read": 4},
        },
        response_metadata={"model_provider": "anthropic"},
    )

    llm = ChatAnthropic(model=MODEL_NAME, anthropic_api_key="test")  # type: ignore[call-arg]
    actual = llm._format_output(anthropic_msg)
    assert actual.generations[0].message == expected


def test__merge_messages() -> None:
    messages = [
        SystemMessage("foo"),  # type: ignore[misc]
        HumanMessage("bar"),  # type: ignore[misc]
        AIMessage(  # type: ignore[misc]
            [
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "b"},
                    "type": "tool_use",
                    "id": "1",
                    "text": None,
                    "name": "buz",
                },
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "c"},
                    "type": "tool_use",
                    "id": "2",
                    "text": None,
                    "name": "blah",
                },
                {
                    "tool_input": {"a": "c"},
                    "type": "tool_use",
                    "id": "3",
                    "text": None,
                    "name": "blah",
                },
            ],
        ),
        ToolMessage("buz output", tool_call_id="1", status="error"),  # type: ignore[misc]
        ToolMessage(
            content=[
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "fake_image_data",
                    },
                },
            ],
            tool_call_id="2",
        ),  # type: ignore[misc]
        ToolMessage([], tool_call_id="3"),  # type: ignore[misc]
        HumanMessage("next thing"),  # type: ignore[misc]
    ]
    expected = [
        SystemMessage("foo"),  # type: ignore[misc]
        HumanMessage("bar"),  # type: ignore[misc]
        AIMessage(  # type: ignore[misc]
            [
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "b"},
                    "type": "tool_use",
                    "id": "1",
                    "text": None,
                    "name": "buz",
                },
                {"text": "baz", "type": "text"},
                {
                    "tool_input": {"a": "c"},
                    "type": "tool_use",
                    "id": "2",
                    "text": None,
                    "name": "blah",
                },
                {
                    "tool_input": {"a": "c"},
                    "type": "tool_use",
                    "id": "3",
                    "text": None,
                    "name": "blah",
                },
            ],
        ),
        HumanMessage(  # type: ignore[misc]
            [
                {
                    "type": "tool_result",
                    "content": "buz output",
                    "tool_use_id": "1",
                    "is_error": True,
                },
                {
                    "type": "tool_result",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": "fake_image_data",
                            },
                        },
                    ],
                    "tool_use_id": "2",
                    "is_error": False,
                },
                {
                    "type": "tool_result",
                    "content": [],
                    "tool_use_id": "3",
                    "is_error": False,
                },
                {"type": "text", "text": "next thing"},
            ],
        ),
    ]
    actual = _merge_messages(messages)
    assert expected == actual

    # Test tool message case
    messages = [
        ToolMessage("buz output", tool_call_id="1"),  # type: ignore[misc]
        ToolMessage(  # type: ignore[misc]
            content=[
                {"type": "tool_result", "content": "blah output", "tool_use_id": "2"},
            ],
            tool_call_id="2",
        ),
    ]
    expected = [
        HumanMessage(  # type: ignore[misc]
            [
                {
                    "type": "tool_result",
                    "content": "buz output",
                    "tool_use_id": "1",
                    "is_error": False,
                },
                {"type": "tool_result", "content": "blah output", "tool_use_id": "2"},
            ],
        ),
    ]
    actual = _merge_messages(messages)
    assert expected == actual


def test__merge_messages_coalesces_adjacent_system_messages() -> None:
    """Test adjacent system messages are merged."""
    messages = [
        SystemMessage("bar"),  # type: ignore[misc]
        SystemMessage("baz"),  # type: ignore[misc]
        SystemMessage(  # type: ignore[misc]
            [
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
            ],
        ),
        HumanMessage("hi"),  # type: ignore[misc]
    ]
    expected = [
        SystemMessage(  # type: ignore[misc]
            [
                {"type": "text", "text": "bar"},
                {"type": "text", "text": "baz"},
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
            ],
        ),
        HumanMessage("hi"),  # type: ignore[misc]
    ]
    assert _merge_messages(messages) == expected


def test__merge_messages_mutation() -> None:
    original_messages = [
        HumanMessage([{"type": "text", "text": "bar"}]),  # type: ignore[misc]
        HumanMessage("next thing"),  # type: ignore[misc]
    ]
    messages = [
        HumanMessage([{"type": "text", "text": "bar"}]),  # type: ignore[misc]
        HumanMessage("next thing"),  # type: ignore[misc]
    ]
    expected = [
        HumanMessage(  # type: ignore[misc]
            [{"type": "text", "text": "bar"}, {"type": "text", "text": "next thing"}],
        ),
    ]
    actual = _merge_messages(messages)
    assert expected == actual
    assert messages == original_messages


def test__merge_messages_tool_message_cache_control() -> None:
    """Test that cache_control is hoisted from content blocks to tool_result level."""
    # Test with cache_control in content block
    messages = [
        ToolMessage(
            content=[
                {
                    "type": "text",
                    "text": "tool output",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tool_call_id="1",
        )
    ]
    original_messages = [copy.deepcopy(m) for m in messages]
    expected = [
        HumanMessage(
            [
                {
                    "type": "tool_result",
                    "content": [{"type": "text", "text": "tool output"}],
                    "tool_use_id": "1",
                    "is_error": False,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        )
    ]
    actual = _merge_messages(messages)
    assert expected == actual
    # Verify no mutation
    assert messages == original_messages

    # Test with multiple content blocks, cache_control on last one
    messages = [
        ToolMessage(
            content=[
                {"type": "text", "text": "first output"},
                {
                    "type": "text",
                    "text": "second output",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            tool_call_id="2",
        )
    ]
    expected = [
        HumanMessage(
            [
                {
                    "type": "tool_result",
                    "content": [
                        {"type": "text", "text": "first output"},
                        {"type": "text", "text": "second output"},
                    ],
                    "tool_use_id": "2",
                    "is_error": False,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        )
    ]
    actual = _merge_messages(messages)
    assert expected == actual

    # Test without cache_control
    messages = [ToolMessage(content="simple output", tool_call_id="3")]
    expected = [
        HumanMessage(
            [
                {
                    "type": "tool_result",
                    "content": "simple output",
                    "tool_use_id": "3",
                    "is_error": False,
                }
            ]
        )
    ]
    actual = _merge_messages(messages)
    assert expected == actual


def test__format_image() -> None:
    url = "dummyimage.com/600x400/000/fff"
    with pytest.raises(ValueError):
        _format_image(url)


@pytest.fixture
def pydantic() -> type[BaseModel]:
    class dummy_function(BaseModel):  # noqa: N801
        """Dummy function."""

        arg1: int = Field(..., description="foo")
        arg2: Literal["bar", "baz"] = Field(..., description="one of 'bar', 'baz'")

    return dummy_function


@pytest.fixture
def function() -> Callable:
    def dummy_function(arg1: int, arg2: Literal["bar", "baz"]) -> None:
        """Dummy function.

        Args:
            arg1: foo
            arg2: one of 'bar', 'baz'

        """

    return dummy_function


@pytest.fixture
def dummy_tool() -> BaseTool:
    class Schema(BaseModel):
        arg1: int = Field(..., description="foo")
        arg2: Literal["bar", "baz"] = Field(..., description="one of 'bar', 'baz'")

    class DummyFunction(BaseTool):  # type: ignore[override]
        args_schema: type[BaseModel] = Schema
        name: str = "dummy_function"
        description: str = "Dummy function."

        def _run(self, *args: Any, **kwargs: Any) -> Any:
            pass

    return DummyFunction()


@pytest.fixture
def json_schema() -> dict:
    return {
        "title": "dummy_function",
        "description": "Dummy function.",
        "type": "object",
        "properties": {
            "arg1": {"description": "foo", "type": "integer"},
            "arg2": {
                "description": "one of 'bar', 'baz'",
                "enum": ["bar", "baz"],
                "type": "string",
            },
        },
        "required": ["arg1", "arg2"],
    }


@pytest.fixture
def openai_function() -> dict:
    return {
        "name": "dummy_function",
        "description": "Dummy function.",
        "parameters": {
            "type": "object",
            "properties": {
                "arg1": {"description": "foo", "type": "integer"},
                "arg2": {
                    "description": "one of 'bar', 'baz'",
                    "enum": ["bar", "baz"],
                    "type": "string",
                },
            },
            "required": ["arg1", "arg2"],
        },
    }


def test_convert_to_anthropic_tool(
    pydantic: type[BaseModel],
    function: Callable,
    dummy_tool: BaseTool,
    json_schema: dict,
    openai_function: dict,
) -> None:
    expected = {
        "name": "dummy_function",
        "description": "Dummy function.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arg1": {"description": "foo", "type": "integer"},
                "arg2": {
                    "description": "one of 'bar', 'baz'",
                    "enum": ["bar", "baz"],
                    "type": "string",
                },
            },
            "required": ["arg1", "arg2"],
        },
    }

    for fn in (pydantic, function, dummy_tool, json_schema, expected, openai_function):
        actual = convert_to_anthropic_tool(fn)
        assert actual == expected


def test__format_messages_with_tool_calls() -> None:
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    ai = AIMessage(
        "",  # with empty string
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "buzz"}}],
    )
    ai2 = AIMessage(
        [],  # with empty list
        tool_calls=[{"name": "bar", "id": "2", "args": {"baz": "buzz"}}],
    )
    tool = ToolMessage(
        "blurb",
        tool_call_id="1",
    )
    tool_image_url = ToolMessage(
        [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,...."}}],
        tool_call_id="2",
    )
    tool_image = ToolMessage(
        [
            {
                "type": "image",
                "source": {
                    "data": "....",
                    "type": "base64",
                    "media_type": "image/jpeg",
                },
            },
        ],
        tool_call_id="3",
    )
    messages = [system, human, ai, tool, ai2, tool_image_url, tool_image]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "buzz"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": "blurb",
                        "tool_use_id": "1",
                        "is_error": False,
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "2",
                        "input": {"baz": "buzz"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "data": "....",
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                },
                            },
                        ],
                        "tool_use_id": "2",
                        "is_error": False,
                    },
                    {
                        "type": "tool_result",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "data": "....",
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                },
                            },
                        ],
                        "tool_use_id": "3",
                        "is_error": False,
                    },
                ],
            },
        ],
    )
    actual = _format_messages(messages, model=MODEL_NAME)
    assert expected == actual

    # Check handling of empty AIMessage
    empty_contents: list[str | list[str | dict[str, Any]]] = ["", []]
    for empty_content in empty_contents:
        ## Permit message in final position
        _, anthropic_messages = _format_messages(
            [human, AIMessage(empty_content)], model=MODEL_NAME
        )
        expected_messages = [
            {"role": "user", "content": "foo"},
            {"role": "assistant", "content": empty_content},
        ]
        assert expected_messages == anthropic_messages

        ## Remove message otherwise
        _, anthropic_messages = _format_messages(
            [human, AIMessage(empty_content), human], model=MODEL_NAME
        )
        expected_messages = [
            {"role": "user", "content": "foo"},
            {"role": "user", "content": "foo"},
        ]
        assert expected_messages == anthropic_messages

        actual = _format_messages(
            [system, human, ai, tool, AIMessage(empty_content), human], model=MODEL_NAME
        )
        assert actual[0] == "fuzz"
        assert [message["role"] for message in actual[1]] == [
            "user",
            "assistant",
            "user",
            "user",
        ]


def test__normalize_tool_call_id() -> None:
    # Already-valid IDs (including native Anthropic and OpenAI styles) pass
    # through unchanged.
    for valid in ("1", "toolu_01abcDEF-_", "call_Ao02pnFYXD6GN1yzc0uXPsvF"):
        assert _normalize_tool_call_id(valid) == valid

    # Empty and None IDs pass through so a malformed request surfaces a clear
    # error from Anthropic rather than a synthesized ID.
    assert _normalize_tool_call_id("") == ""
    assert _normalize_tool_call_id(None) is None

    # Foreign IDs with characters Anthropic rejects (e.g. Fireworks/Kimi's
    # `functions.write_todos:0`) are rewritten to a compatible form.
    invalid = "functions.write_todos:0"
    normalized = _normalize_tool_call_id(invalid)
    assert normalized is not None
    assert normalized != invalid
    assert _TOOL_CALL_ID_PATTERN.match(normalized)

    # Deterministic + idempotent: same input always maps to the same output.
    assert _normalize_tool_call_id(invalid) == normalized
    assert _normalize_tool_call_id(normalized) == normalized

    # Distinct invalid IDs map to distinct replacements (no collision that
    # would break multi-tool turns).
    other = _normalize_tool_call_id("functions.read_file:1")
    assert other != normalized


def test__format_messages_normalizes_cross_provider_tool_call_ids() -> None:
    """A `tool_use.id` and its paired `tool_use_id` must normalize identically.

    Reproduces the Fireworks/Kimi -> Anthropic 400 from replaying a thread whose
    tool-call IDs were minted by another provider.
    """
    bad_id = "functions.write_todos:0"
    ai = AIMessage(
        "",
        tool_calls=[{"name": "write_todos", "id": bad_id, "args": {"todos": []}}],
    )
    tool = ToolMessage("done", tool_call_id=bad_id)

    _, formatted = _format_messages([HumanMessage("hi"), ai, tool], model=MODEL_NAME)

    tool_use = formatted[1]["content"][0]
    tool_result = formatted[2]["content"][0]
    assert tool_use["type"] == "tool_use"
    assert tool_result["type"] == "tool_result"

    # The rewritten IDs are valid and still reference each other.
    assert _TOOL_CALL_ID_PATTERN.match(tool_use["id"])
    assert tool_use["id"] == tool_result["tool_use_id"]
    assert tool_use["id"] == _normalize_tool_call_id(bad_id)


def test__format_messages_normalizes_prestructured_tool_result_id() -> None:
    """A `ToolMessage` whose content is already `tool_result` blocks is covered.

    This shape bypasses the `tool_call_id` normalization in `_merge_messages` and
    flows through the `tool_result` content branch, so its `tool_use_id` must
    still be normalized to match the paired `tool_use.id`.
    """
    bad_id = "functions.write_todos:0"
    ai = AIMessage(
        "",
        tool_calls=[{"name": "write_todos", "id": bad_id, "args": {"todos": []}}],
    )
    tool = ToolMessage(
        [{"type": "tool_result", "tool_use_id": bad_id, "content": "done"}],
        tool_call_id=bad_id,
    )

    _, formatted = _format_messages([HumanMessage("hi"), ai, tool], model=MODEL_NAME)

    tool_use = formatted[1]["content"][0]
    tool_result = formatted[2]["content"][0]
    assert tool_use["id"] == tool_result["tool_use_id"]
    assert tool_use["id"] == _normalize_tool_call_id(bad_id)


def test__format_messages_normalizes_inline_tool_use_block() -> None:
    """An invalid ID on an inline `tool_use` content block is normalized.

    Covers the v1-compat destination where tool calls are stored as content
    blocks rather than the `tool_calls` attribute, paired with a `ToolMessage`.
    """
    bad_id = "functions.search:2"
    ai = AIMessage(
        [{"type": "tool_use", "name": "search", "id": bad_id, "input": {"q": "x"}}],
    )
    tool = ToolMessage("result", tool_call_id=bad_id)

    _, formatted = _format_messages([HumanMessage("hi"), ai, tool], model=MODEL_NAME)

    tool_use = formatted[1]["content"][0]
    tool_result = formatted[2]["content"][0]
    assert _TOOL_CALL_ID_PATTERN.match(tool_use["id"])
    assert tool_use["id"] == tool_result["tool_use_id"]


def test__format_messages_dedupes_overlapping_normalized_tool_use() -> None:
    """An invalid ID shared by a `tool_use` block and `tool_calls` yields one block.

    Guards the dedup branch: `tool_use_ids` are normalized, so the comparison
    against the (also normalized) tool-call ID must not re-emit a duplicate block.
    """
    bad_id = "functions.write_todos:0"
    ai = AIMessage(
        [{"type": "tool_use", "name": "write_todos", "id": bad_id, "input": {"a": 1}}],
        tool_calls=[{"name": "write_todos", "id": bad_id, "args": {"a": 1}}],
    )

    _, formatted = _format_messages([HumanMessage("hi"), ai], model=MODEL_NAME)

    tool_use_blocks = [b for b in formatted[1]["content"] if b["type"] == "tool_use"]
    assert len(tool_use_blocks) == 1
    assert _TOOL_CALL_ID_PATTERN.match(tool_use_blocks[0]["id"])


def test__format_messages_normalizes_distinct_ids_independently() -> None:
    """Multiple distinct invalid IDs in one turn stay distinct and correctly paired."""
    id_a = "functions.write_todos:0"
    id_b = "functions.read_file:1"
    ai = AIMessage(
        "",
        tool_calls=[
            {"name": "write_todos", "id": id_a, "args": {}},
            {"name": "read_file", "id": id_b, "args": {}},
        ],
    )
    tool_a = ToolMessage("a", tool_call_id=id_a)
    tool_b = ToolMessage("b", tool_call_id=id_b)

    _, formatted = _format_messages(
        [HumanMessage("hi"), ai, tool_a, tool_b], model=MODEL_NAME
    )

    tool_uses = formatted[1]["content"]
    results = formatted[2]["content"]
    assert tool_uses[0]["id"] == _normalize_tool_call_id(id_a)
    assert tool_uses[1]["id"] == _normalize_tool_call_id(id_b)
    assert tool_uses[0]["id"] != tool_uses[1]["id"]
    # Each result still pairs with its own tool_use.
    assert {r["tool_use_id"] for r in results} == {
        tool_uses[0]["id"],
        tool_uses[1]["id"],
    }


def test__format_tool_use_block() -> None:
    # Test we correctly format tool_use blocks when there is no corresponding tool_call.
    message = AIMessage(
        [
            {
                "type": "tool_use",
                "name": "foo_1",
                "id": "1",
                "input": {"bar_1": "baz_1"},
            },
            {
                "type": "tool_use",
                "name": "foo_2",
                "id": "2",
                "input": {},
                "partial_json": '{"bar_2": "baz_2"}',
                "index": 1,
            },
        ]
    )
    result = _format_messages([message], model=MODEL_NAME)
    expected = {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "name": "foo_1",
                "id": "1",
                "input": {"bar_1": "baz_1"},
            },
            {
                "type": "tool_use",
                "name": "foo_2",
                "id": "2",
                "input": {"bar_2": "baz_2"},
            },
        ],
    }
    assert result == (None, [expected])


def test__format_messages_with_str_content_and_tool_calls() -> None:
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    # If content and tool_calls are specified and content is a string, then both are
    # included with content first.
    ai = AIMessage(  # type: ignore[misc]
        "thought",
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "buzz"}}],
    )
    tool = ToolMessage("blurb", tool_call_id="1")  # type: ignore[misc]
    messages = [system, human, ai, tool]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "thought"},
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "buzz"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": "blurb",
                        "tool_use_id": "1",
                        "is_error": False,
                    },
                ],
            },
        ],
    )
    actual = _format_messages(messages, model=MODEL_NAME)
    assert expected == actual


def test__format_messages_with_list_content_and_tool_calls() -> None:
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    ai = AIMessage(  # type: ignore[misc]
        [{"type": "text", "text": "thought"}],
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "buzz"}}],
    )
    tool = ToolMessage(  # type: ignore[misc]
        "blurb",
        tool_call_id="1",
    )
    messages = [system, human, ai, tool]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "thought"},
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "buzz"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": "blurb",
                        "tool_use_id": "1",
                        "is_error": False,
                    },
                ],
            },
        ],
    )
    actual = _format_messages(messages, model=MODEL_NAME)
    assert expected == actual


def test__format_messages_with_tool_use_blocks_and_tool_calls() -> None:
    """Show that tool_calls are preferred to tool_use blocks when both have same id."""
    system = SystemMessage("fuzz")  # type: ignore[misc]
    human = HumanMessage("foo")  # type: ignore[misc]
    # NOTE: tool_use block in contents and tool_calls have different arguments.
    ai = AIMessage(  # type: ignore[misc]
        [
            {"type": "text", "text": "thought"},
            {
                "type": "tool_use",
                "name": "bar",
                "id": "1",
                "input": {"baz": "NOT_BUZZ"},
            },
        ],
        tool_calls=[{"name": "bar", "id": "1", "args": {"baz": "BUZZ"}}],
    )
    tool = ToolMessage("blurb", tool_call_id="1")  # type: ignore[misc]
    messages = [system, human, ai, tool]
    expected = (
        "fuzz",
        [
            {"role": "user", "content": "foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "thought"},
                    {
                        "type": "tool_use",
                        "name": "bar",
                        "id": "1",
                        "input": {"baz": "BUZZ"},  # tool_calls value preferred.
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": "blurb",
                        "tool_use_id": "1",
                        "is_error": False,
                    },
                ],
            },
        ],
    )
    actual = _format_messages(messages, model=MODEL_NAME)
    assert expected == actual


def test__format_messages_with_cache_control() -> None:
    messages = [
        SystemMessage(
            [
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
            ],
        ),
        HumanMessage(
            [
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
                {
                    "type": "text",
                    "text": "foo",
                },
            ],
        ),
    ]
    expected_system = [
        {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
    ]
    expected_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "foo"},
            ],
        },
    ]
    actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    assert expected_system == actual_system
    assert expected_messages == actual_messages

    # Test standard multi-modal format (v0)
    messages = [
        HumanMessage(
            [
                {
                    "type": "text",
                    "text": "Summarize this document:",
                },
                {
                    "type": "file",
                    "source_type": "base64",
                    "mime_type": "application/pdf",
                    "data": "<base64 data>",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        ),
    ]
    actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    assert actual_system is None
    expected_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Summarize this document:",
                },
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "<base64 data>",
                    },
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        },
    ]
    assert actual_messages == expected_messages

    # Test standard multi-modal format (v1)
    messages = [
        HumanMessage(
            [
                {
                    "type": "text",
                    "text": "Summarize this document:",
                },
                {
                    "type": "file",
                    "mime_type": "application/pdf",
                    "base64": "<base64 data>",
                    "extras": {"cache_control": {"type": "ephemeral"}},
                },
            ],
        ),
    ]
    actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    assert actual_system is None
    expected_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Summarize this document:",
                },
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "<base64 data>",
                    },
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        },
    ]
    assert actual_messages == expected_messages

    # Test standard multi-modal format (v1, unpacked extras)
    messages = [
        HumanMessage(
            [
                {
                    "type": "text",
                    "text": "Summarize this document:",
                },
                {
                    "type": "file",
                    "mime_type": "application/pdf",
                    "base64": "<base64 data>",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        ),
    ]
    actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    assert actual_system is None
    expected_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Summarize this document:",
                },
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "<base64 data>",
                    },
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        },
    ]
    assert actual_messages == expected_messages

    # Also test file inputs
    ## Images
    for block in [
        # v1
        {
            "type": "image",
            "file_id": "abc123",
        },
        # v0
        {
            "type": "image",
            "source_type": "id",
            "id": "abc123",
        },
    ]:
        messages = [
            HumanMessage(
                [
                    {
                        "type": "text",
                        "text": "Summarize this image:",
                    },
                    block,
                ],
            ),
        ]
        actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
        assert actual_system is None
        expected_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Summarize this image:",
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "file",
                            "file_id": "abc123",
                        },
                    },
                ],
            },
        ]
        assert actual_messages == expected_messages

    ## Documents
    for block in [
        # v1
        {
            "type": "file",
            "file_id": "abc123",
        },
        # v0
        {
            "type": "file",
            "source_type": "id",
            "id": "abc123",
        },
    ]:
        messages = [
            HumanMessage(
                [
                    {
                        "type": "text",
                        "text": "Summarize this document:",
                    },
                    block,
                ],
            ),
        ]
        actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
        assert actual_system is None
        expected_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Summarize this document:",
                    },
                    {
                        "type": "document",
                        "source": {
                            "type": "file",
                            "file_id": "abc123",
                        },
                    },
                ],
            },
        ]
        assert actual_messages == expected_messages


def test__format_messages_with_citations() -> None:
    input_messages = [
        HumanMessage(
            content=[
                {
                    "type": "file",
                    "source_type": "text",
                    "text": "The grass is green. The sky is blue.",
                    "mime_type": "text/plain",
                    "citations": {"enabled": True},
                },
                {"type": "text", "text": "What color is the grass and sky?"},
            ],
        ),
    ]
    expected_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "text",
                        "media_type": "text/plain",
                        "data": "The grass is green. The sky is blue.",
                    },
                    "citations": {"enabled": True},
                },
                {"type": "text", "text": "What color is the grass and sky?"},
            ],
        },
    ]
    actual_system, actual_messages = _format_messages(input_messages, model=MODEL_NAME)
    assert actual_system is None
    assert actual_messages == expected_messages


def test__format_messages_openai_image_format() -> None:
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "Can you highlight the differences between these two images?",
            },
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,<base64 data>"},
            },
            {
                "type": "image_url",
                "image_url": {"url": "https://<image url>"},
            },
        ],
    )
    actual_system, actual_messages = _format_messages([message], model=MODEL_NAME)
    assert actual_system is None
    expected_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Can you highlight the differences between these two images?"
                    ),
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "<base64 data>",
                    },
                },
                {
                    "type": "image",
                    "source": {
                        "type": "url",
                        "url": "https://<image url>",
                    },
                },
            ],
        },
    ]
    assert actual_messages == expected_messages


def test__format_messages_with_multiple_system() -> None:
    """Test a trailing run of system messages is sent in place."""
    messages = [
        HumanMessage("baz"),
        SystemMessage("bar"),
        SystemMessage("baz"),
        SystemMessage(
            [
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
            ],
        ),
    ]
    expected_messages = [
        {"role": "user", "content": "baz"},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "bar"},
                {"type": "text", "text": "baz"},
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
            ],
        },
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert expected_messages == actual_messages


def test__format_messages_with_multiple_leading_system() -> None:
    """A leading run of system messages is hoisted as one block array."""
    messages = [
        SystemMessage("bar"),
        SystemMessage("baz"),
        SystemMessage(
            [
                {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
            ],
        ),
        HumanMessage("baz"),
    ]
    expected_system = [
        {"type": "text", "text": "bar"},
        {"type": "text", "text": "baz"},
        {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
    ]
    expected_messages = [{"role": "user", "content": "baz"}]
    actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    assert expected_system == actual_system
    assert expected_messages == actual_messages


def test__format_messages_system_v1_content_blocks_drop_id() -> None:
    """System text blocks from `create_text_block` must not leak the `id` field.

    See https://github.com/langchain-ai/langchain/issues/39100
    """
    messages = [
        SystemMessage(content_blocks=[create_text_block("You are helpful.")]),
        HumanMessage("hi"),
    ]
    actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    assert actual_system == [{"type": "text", "text": "You are helpful."}]
    assert actual_messages == [{"role": "user", "content": "hi"}]


def test__format_messages_system_text_block_preserves_supported_fields() -> None:
    """Sanitizing system text blocks keeps Anthropic-supported fields."""
    messages = [
        SystemMessage(
            [
                {
                    "type": "text",
                    "text": "foo",
                    "id": "lc_abc123",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        ),
        HumanMessage("hi"),
    ]
    actual_system, _ = _format_messages(messages, model=MODEL_NAME)
    assert actual_system == [
        {"type": "text", "text": "foo", "cache_control": {"type": "ephemeral"}},
    ]


_HOIST_WARNING = "A non-leading `SystemMessage` was moved"


def test__format_messages_leading_system_string_content_unchanged() -> None:
    """Test leading string system content stays a string."""
    messages = [
        SystemMessage("You are a code reviewer."),
        HumanMessage("Review foo()"),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system == "You are a code reviewer."
    assert actual_messages == [{"role": "user", "content": "Review foo()"}]


def test__format_messages_trailing_system_sent_in_place() -> None:
    """A trailing system message on a supporting model is sent at its position."""
    messages = [
        SystemMessage("You are a code reviewer."),
        HumanMessage("Review foo()"),
        AIMessage("Looks fine."),
        HumanMessage("Review bar()"),
        SystemMessage("Every suggestion must include type annotations."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system == "You are a code reviewer."
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "assistant", "content": "Looks fine."},
        {"role": "user", "content": "Review bar()"},
        {
            "role": "system",
            "content": "Every suggestion must include type annotations.",
        },
    ]


def test__format_messages_non_leading_system_only_run_sent_in_place() -> None:
    """With nothing hoisted, a legal non-leading run still goes in place."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "system", "content": "Be concise."},
    ]


def test__format_messages_system_between_user_and_ai_sent_in_place() -> None:
    """A system message followed by an assistant turn is a legal position."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        AIMessage("Looks fine."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "system", "content": "Be concise."},
        {"role": "assistant", "content": "Looks fine."},
    ]


def test__format_messages_system_after_tool_message_sent_in_place() -> None:
    """Test a system message follows the folded tool-result turn."""
    ai = AIMessage(
        "",
        tool_calls=[{"name": "search", "args": {"q": "foo"}, "id": "toolu_1"}],
    )
    messages = [
        HumanMessage("Review foo()"),
        ai,
        ToolMessage("results", tool_call_id="toolu_1"),
        SystemMessage("Be concise."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert [message["role"] for message in actual_messages] == [
        "user",
        "assistant",
        "user",
        "system",
    ]
    assert actual_messages[-1]["content"] == "Be concise."


@pytest.mark.parametrize(
    "block_type",
    [
        "web_search_tool_result",
        "code_execution_tool_result",
        "mcp_tool_result",
        "future_server_tool_result",
    ],
)
def test__format_messages_system_after_server_tool_result_sent_in_place(
    block_type: str,
) -> None:
    """An assistant turn ending in a server tool result is a legal predecessor."""
    block = {
        "type": block_type,
        "tool_use_id": "srvtoolu_1",
        "content": [{"type": "text", "text": "results"}],
    }
    ai = AIMessage([block], response_metadata={"model_provider": "anthropic"})
    messages = [
        HumanMessage("Review foo()"),
        ai,
        SystemMessage("Be concise."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert [message["role"] for message in actual_messages] == [
        "user",
        "assistant",
        "system",
    ]
    # Forward compatibility: an unrecognized server tool result block reaches the
    # wire untouched, which is what makes it a legal predecessor in the first place.
    assert actual_messages[1]["content"] == [block]


@pytest.mark.parametrize("output_version", ["v0", "v1"])
def test__format_messages_server_tool_use_preserves_caller(output_version: str) -> None:
    """Nested server tool calls keep `caller` so the API can link them to parents."""
    caller = {"type": "code_execution_20260120", "tool_id": "srvtoolu_ce"}
    blocks: list[Any] = [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_ce",
            "name": "code_execution",
            "input": {"code": "..."},
            "caller": {"type": "direct"},
        },
        {
            "type": "server_tool_use",
            "id": "srvtoolu_ws",
            "name": "web_search",
            "input": {"query": "q"},
            "caller": caller,
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_ws",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com",
                    "title": "Example",
                    "encrypted_content": "abc",
                }
            ],
            "caller": caller,
        },
        {
            "type": "code_execution_tool_result",
            "tool_use_id": "srvtoolu_ce",
            "content": {
                "type": "encrypted_code_execution_result",
                "encrypted_stdout": "abc",
                "stderr": "",
                "return_code": 0,
                "content": [],
            },
        },
    ]
    ai = AIMessage(blocks, response_metadata={"model_provider": "anthropic"})
    if output_version == "v1":
        ai = AIMessage(
            [dict(block) for block in ai.content_blocks],
            response_metadata={"model_provider": "anthropic", "output_version": "v1"},
        )
    original_content = copy.deepcopy(ai.content)
    model = ChatAnthropic(model="claude-sonnet-4-5", api_key="placeholder")
    payload = model._get_request_payload([HumanMessage("hi"), ai, HumanMessage("next")])
    expected = copy.deepcopy(blocks)
    del expected[0]["caller"]
    assert payload["messages"][1]["content"] == expected
    assert ai.content == original_content


@pytest.mark.parametrize(
    "block_type",
    ["web_search_tool_result", "web_fetch_tool_result", "tool_search_tool_result"],
)
@pytest.mark.parametrize(
    "caller",
    [
        None,
        {"type": "direct"},
        {"type": "code_execution_20260120", "tool_id": "srvtoolu_ce"},
    ],
)
def test__format_messages_server_tool_result_caller(
    block_type: str, caller: dict[str, str] | None
) -> None:
    block: dict[str, Any] = {
        "type": block_type,
        "tool_use_id": "srvtoolu_ws",
        "content": [],
    }
    if caller is not None:
        block["caller"] = caller
    expected = copy.deepcopy(block)
    if caller == {"type": "direct"}:
        del expected["caller"]
    _, formatted = _format_messages(
        [HumanMessage("hi"), AIMessage([block])], model=None
    )
    assert formatted[1]["content"] == [expected]
    assert block.get("caller") == caller


def test__format_messages_system_after_client_tool_result_hoisted() -> None:
    """Test client-side tool results are not server tool results."""
    messages = [
        HumanMessage("Review foo()"),
        AIMessage(
            [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "results"}],
        ),
        SystemMessage("Be concise."),
    ]
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        actual_system, actual_messages = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_system == "Be concise."
    assert [message["role"] for message in actual_messages] == ["user", "assistant"]


def test__format_messages_system_after_plain_ai_turn_hoisted() -> None:
    """An assistant turn that is not a server tool result is an illegal predecessor."""
    messages = [
        HumanMessage("Review foo()"),
        AIMessage("Looks fine."),
        SystemMessage("Be concise."),
    ]
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        actual_system, actual_messages = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_system == "Be concise."
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "assistant", "content": "Looks fine."},
    ]


def test__format_messages_system_followed_by_user_turn_hoisted() -> None:
    """A system message followed by a user turn is an illegal position."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        HumanMessage("Review bar()"),
    ]
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        actual_system, actual_messages = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_system == "Be concise."
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "user", "content": "Review bar()"},
    ]


def test__format_messages_leading_run_hoisted_and_later_run_in_place() -> None:
    """A leading run is hoisted while a later legal run goes in place."""
    messages = [
        SystemMessage("You are a code reviewer."),
        SystemMessage("Be concise."),
        HumanMessage("Review foo()"),
        SystemMessage("Every suggestion must include type annotations."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system == [
        {"type": "text", "text": "You are a code reviewer."},
        {"type": "text", "text": "Be concise."},
    ]
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {
            "role": "system",
            "content": "Every suggestion must include type annotations.",
        },
    ]


def test__format_messages_several_non_contiguous_system_runs_in_place() -> None:
    """Instructions can be layered at several points in a long session."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        AIMessage("Looks fine."),
        HumanMessage("Review bar()"),
        SystemMessage("Include type annotations."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "system", "content": "Be concise."},
        {"role": "assistant", "content": "Looks fine."},
        {"role": "user", "content": "Review bar()"},
        {"role": "system", "content": "Include type annotations."},
    ]


def test__format_messages_keeps_both_runs_when_turn_between_is_dropped() -> None:
    """Test both system runs survive a dropped intermediate turn."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        AIMessage(""),
        SystemMessage("Include type annotations."),
        AIMessage("Looks fine."),
        HumanMessage("Review bar()"),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "system", "content": "Be concise."},
        {"role": "system", "content": "Include type annotations."},
        {"role": "assistant", "content": "Looks fine."},
        {"role": "user", "content": "Review bar()"},
    ]


def test__format_messages_two_held_back_runs_before_a_user_turn_raise() -> None:
    """Test two unplaceable pending system runs raise."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        AIMessage(""),
        SystemMessage("Include type annotations."),
        HumanMessage("Review bar()"),
    ]
    with pytest.raises(
        ValueError, match=r"Received multiple non-consecutive system messages\."
    ):
        _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )


def test__format_messages_non_leading_system_hoisted_by_default() -> None:
    """Without the capability, it is hoisted, and the warning omits its text."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
    ]
    with pytest.warns(UserWarning, match=_HOIST_WARNING) as warnings:
        actual_system, actual_messages = _format_messages(
            messages, model="claude-3-5-haiku-20241022"
        )
    assert "Be concise" not in str(warnings[0].message)
    assert actual_system == "Be concise."
    assert actual_messages == [{"role": "user", "content": "Review foo()"}]


def test_non_leading_system_in_place_when_profile_declares_it() -> None:
    """The profile decides, so a Bedrock model ID sends it in place too."""
    model = ChatAnthropic(
        model="global.anthropic.claude-opus-5-5",
        profile={"mid_conversation_system_messages": True},
    )
    payload = model._get_request_payload(
        [HumanMessage("Review foo()"), SystemMessage("Be concise.")]
    )
    assert "system" not in payload
    assert payload["messages"][-1] == {"role": "system", "content": "Be concise."}


@pytest.mark.parametrize("profile", [{}, {"mid_conversation_system_messages": False}])
def test_non_leading_system_hoisted_when_profile_does_not_declare_it(
    profile: dict,
) -> None:
    """Absent or `False` both hoist, even for a model that supports it."""
    model = ChatAnthropic(model="claude-opus-5-5", profile=profile)
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        payload = model._get_request_payload(
            [HumanMessage("Review foo()"), SystemMessage("Be concise.")]
        )
    assert payload["system"] == "Be concise."
    assert payload["messages"] == [{"role": "user", "content": "Review foo()"}]


@pytest.mark.parametrize(
    ("model", "system_messages", "tools"),
    [
        ("claude-opus-5-5", True, True),
        ("claude-haiku-5-5", True, True),
        # Sonnet 5 accepts a mid-conversation system message but rejects tools in it.
        ("claude-sonnet-5", True, False),
        # Mythos isn't in models.dev, so its profile comes from augmentations alone.
        ("claude-mythos-5", True, True),
        ("claude-mythos-5-1", True, True),
        ("claude-mythos-preview", None, None),
        ("claude-opus-4-5", None, None),
    ],
)
def test_profile_declares_mid_conversation_capabilities(
    model: str, *, system_messages: bool | None, tools: bool | None
) -> None:
    """Profiles carry the capabilities live probes show each model accepts."""
    profile = ChatAnthropic(model=model).profile or {}
    assert profile.get("mid_conversation_system_messages") is system_messages
    assert profile.get("mid_conversation_tools") is tools


def test__format_messages_second_unplaceable_system_run_raises() -> None:
    """Test a second unplaceable system run raises."""
    messages = [
        SystemMessage("You are a code reviewer."),
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        HumanMessage("Review bar()"),
    ]
    with pytest.raises(
        ValueError, match=r"Received multiple non-consecutive system messages\."
    ):
        _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )


def test__format_messages_system_cache_control_preserved_in_both_paths() -> None:
    """`cache_control` on a system text block survives either placement."""
    block = {
        "type": "text",
        "text": "Be concise.",
        "cache_control": {"type": "ephemeral"},
    }
    in_place_messages = [HumanMessage("Review foo()"), SystemMessage([block])]
    actual_system, actual_messages = _format_messages(
        in_place_messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages[-1] == {"role": "system", "content": [block]}

    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        actual_system, _ = _format_messages(in_place_messages, model=MODEL_NAME)
    assert actual_system == [block]


def test__format_messages_system_v1_content_blocks_drop_id_in_place() -> None:
    """Framework-internal block fields are stripped on the in-place path too."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage(content_blocks=[create_text_block("Be concise.")]),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages[-1] == {
        "role": "system",
        "content": [{"type": "text", "text": "Be concise."}],
    }


def test__format_messages_final_assistant_turn_trimmed_past_system() -> None:
    """Test a later system message does not disable assistant trimming."""
    human = HumanMessage("Review foo()")
    system = SystemMessage("Be concise.")

    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        _, actual_messages = _format_messages(
            [human, AIMessage("thought "), system],
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_messages[-1]["content"] == "thought"

    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        _, actual_messages = _format_messages(
            [human, AIMessage([{"type": "text", "text": "thought "}]), system],
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_messages[-1]["content"][0]["text"] == "thought"  # type: ignore[index]


def test__format_messages_empty_final_assistant_turn_kept_past_system() -> None:
    """Test an empty final assistant turn is kept before a hoisted system."""
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        _, actual_messages = _format_messages(
            [HumanMessage("Review foo()"), AIMessage(""), SystemMessage("Be concise.")],
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "assistant", "content": ""},
    ]


def test__format_messages_system_position_judged_against_wire_sequence() -> None:
    """Test placement against the formatted wire sequence."""
    messages = [
        HumanMessage("Review foo()"),
        AIMessage(""),
        SystemMessage("Be concise."),
        AIMessage("Looks fine."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "system", "content": "Be concise."},
        {"role": "assistant", "content": "Looks fine."},
    ]


def test__format_messages_system_hoisted_when_next_ai_turn_is_dropped() -> None:
    """Test a dropped assistant successor makes system placement illegal."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
        AIMessage(""),
        HumanMessage("Review bar()"),
    ]
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        actual_system, actual_messages = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_system == "Be concise."
    assert actual_messages == [
        {"role": "user", "content": "Review foo()"},
        {"role": "user", "content": "Review bar()"},
    ]


def test__format_messages_non_string_model_hoists() -> None:
    """A misbehaving subclass with a non-string model falls back to hoisting."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage("Be concise."),
    ]
    with pytest.warns(UserWarning, match=_HOIST_WARNING):
        actual_system, _ = _format_messages(
            messages,
            model=object(),  # type: ignore[arg-type]
        )
    assert actual_system == "Be concise."


def test__format_messages_system_citations_preserved_in_place() -> None:
    """Supported system text block fields survive the in-place path."""
    block = {
        "type": "text",
        "text": "Be concise.",
        "id": "lc_abc123",
        "citations": [{"type": "char_location", "cited_text": "foo", "file_id": None}],
    }
    _, actual_messages = _format_messages(
        [HumanMessage("Review foo()"), SystemMessage([block])],
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_messages[-1] == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "Be concise.",
                "citations": [{"type": "char_location", "cited_text": "foo"}],
            },
        ],
    }


_TOOL_REMOVAL_BLOCK = {
    "type": "tool_removal",
    "tool": {"type": "tool_reference", "name": "get_weather"},
}
_TOOL_ADDITION_BLOCK = {
    "type": "tool_addition",
    "tool": {"type": "tool_reference", "name": "get_weather"},
}
_TOOL_CHANGE_UNSUPPORTED_WARNING = "Tool-change block"
_UNRECOGNIZED_SYSTEM_BLOCK_WARNING = "Unrecognized system content block"


@pytest.mark.parametrize("block", [_TOOL_REMOVAL_BLOCK, _TOOL_ADDITION_BLOCK])
def test__format_messages_system_tool_change_block_sent_in_place(
    block: dict,
) -> None:
    """Tool-change blocks reach the wire verbatim from an in-place system message."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage([block]),
        AIMessage("Looks fine."),
    ]
    actual_system, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system is None
    assert actual_messages[1] == {"role": "system", "content": [block]}


@pytest.mark.parametrize("block", [_TOOL_REMOVAL_BLOCK, _TOOL_ADDITION_BLOCK])
def test__format_messages_system_tool_change_block_spellings_match(
    block: dict,
) -> None:
    """A bare dict and a `non_standard` wrapper produce identical wire output."""
    bare = [
        HumanMessage("Review foo()"),
        SystemMessage([block]),
        AIMessage("Looks fine."),
    ]
    wrapped = [
        HumanMessage("Review foo()"),
        SystemMessage([{"type": "non_standard", "value": block}]),
        AIMessage("Looks fine."),
    ]
    assert _format_messages(
        bare, model=MID_CONVERSATION_SYSTEM_MODEL, mid_conversation_system_messages=True
    ) == (
        _format_messages(
            wrapped,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    )


@pytest.mark.parametrize("block", [_TOOL_REMOVAL_BLOCK, _TOOL_ADDITION_BLOCK])
def test__format_messages_tool_change_block_survives_content_blocks(
    block: dict,
) -> None:
    """The payload reaches the converter untranslated via either accessor.

    A bare provider-native dict wraps into `non_standard` when read through
    `content_blocks`, and an already-wrapped one stays put; neither is rewritten.
    The converter unwraps both, so the accessor a caller uses cannot change the
    wire output.
    """
    bare = SystemMessage([block])
    wrapped = SystemMessage(content_blocks=[{"type": "non_standard", "value": block}])
    expected = [{"type": "non_standard", "value": block}]
    assert bare.content_blocks == expected
    assert wrapped.content_blocks == expected

    conversation = [HumanMessage("Review foo()"), AIMessage("Looks fine.")]
    assert _format_messages(
        [conversation[0], bare, conversation[1]],
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    ) == _format_messages(
        [conversation[0], wrapped, conversation[1]],
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )


def test__format_messages_system_tool_change_block_beside_text() -> None:
    """Siblings of a tool-change block survive alongside it."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage([{"type": "text", "text": "Be concise."}, _TOOL_REMOVAL_BLOCK]),
        AIMessage("Looks fine."),
    ]
    _, actual_messages = _format_messages(
        messages,
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_messages[1] == {
        "role": "system",
        "content": [{"type": "text", "text": "Be concise."}, _TOOL_REMOVAL_BLOCK],
    }


def test__format_messages_system_unrecognized_block_dropped_with_warning() -> None:
    """An unrecognized system content block is dropped with a warning."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage(
            [
                {"type": "text", "text": "Be concise."},
                {"type": "made_up_block", "foo": "bar"},
            ],
        ),
        AIMessage("Looks fine."),
    ]
    with pytest.warns(UserWarning, match=_UNRECOGNIZED_SYSTEM_BLOCK_WARNING):
        _, actual_messages = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_messages[1] == {
        "role": "system",
        "content": [{"type": "text", "text": "Be concise."}],
    }


def test__format_messages_leading_system_unrecognized_block_dropped() -> None:
    """The hoisted leading system path drops unrecognized blocks too."""
    messages = [
        SystemMessage(
            [
                {"type": "text", "text": "Be concise."},
                {"type": "made_up_block", "foo": "bar"},
            ],
        ),
        HumanMessage("Review foo()"),
    ]
    with pytest.warns(UserWarning, match=_UNRECOGNIZED_SYSTEM_BLOCK_WARNING):
        actual_system, _ = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    assert actual_system == [{"type": "text", "text": "Be concise."}]


@pytest.mark.parametrize("block", [_TOOL_REMOVAL_BLOCK, _TOOL_ADDITION_BLOCK])
@pytest.mark.parametrize("spelling", ["bare", "non_standard"])
def test__format_messages_leading_system_tool_change_block_forwarded(
    block: dict,
    spelling: str,
) -> None:
    """Anthropic validates tool-change blocks on the top-level system field."""
    content: list[str | dict] = (
        [block] if spelling == "bare" else [{"type": "non_standard", "value": block}]
    )
    actual_system, actual_messages = _format_messages(
        [SystemMessage(content), HumanMessage("Review foo()")],
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_system == [block]
    assert actual_messages == [{"role": "user", "content": "Review foo()"}]


def test__format_messages_system_tool_change_block_stripped_on_unsupported_model() -> (
    None
):
    """An unsupported model strips the tool-change block and hoists the text."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage([{"type": "text", "text": "Be concise."}, _TOOL_REMOVAL_BLOCK]),
        AIMessage("Looks fine."),
    ]
    with pytest.warns(UserWarning, match=_TOOL_CHANGE_UNSUPPORTED_WARNING) as record:
        actual_system, actual_messages = _format_messages(messages, model=MODEL_NAME)
    messages_warned = [str(warning.message) for warning in record]
    assert any(_TOOL_CHANGE_UNSUPPORTED_WARNING in m for m in messages_warned)
    assert any(_HOIST_WARNING in m for m in messages_warned)
    assert actual_system == [{"type": "text", "text": "Be concise."}]
    assert [message["role"] for message in actual_messages] == ["user", "assistant"]


def test__format_messages_system_tool_change_block_stripped_on_illegal_position() -> (
    None
):
    """A hoisted system message on a supported model also strips tool changes."""
    messages = [
        HumanMessage("Review foo()"),
        AIMessage("Looks fine."),
        SystemMessage([{"type": "text", "text": "Be concise."}, _TOOL_REMOVAL_BLOCK]),
    ]
    with pytest.warns(UserWarning, match=_TOOL_CHANGE_UNSUPPORTED_WARNING) as record:
        actual_system, _ = _format_messages(
            messages,
            model=MID_CONVERSATION_SYSTEM_MODEL,
            mid_conversation_system_messages=True,
        )
    messages_warned = [str(warning.message) for warning in record]
    assert any(_TOOL_CHANGE_UNSUPPORTED_WARNING in m for m in messages_warned)
    assert actual_system == [{"type": "text", "text": "Be concise."}]


def test__format_messages_system_stripped_to_empty_hoists_empty_list() -> None:
    """Stripping every block leaves an empty system array, not `None`."""
    messages = [
        HumanMessage("Review foo()"),
        SystemMessage([_TOOL_REMOVAL_BLOCK]),
        AIMessage("Looks fine."),
    ]
    with pytest.warns(UserWarning, match=_TOOL_CHANGE_UNSUPPORTED_WARNING):
        actual_system, _ = _format_messages(messages, model=MODEL_NAME)
    assert actual_system == []


def test__format_messages_does_not_mutate_input_content() -> None:
    """Formatting must leave the caller's own message content untouched."""
    text_block = {"type": "text", "text": "Be concise.", "id": "lc_abc123"}
    tool_change_block = {
        "type": "tool_removal",
        "tool": {"type": "tool_reference", "name": "get_weather"},
    }
    content: list[str | dict] = [text_block, tool_change_block]
    before = copy.deepcopy(content)
    _format_messages(
        [
            HumanMessage("Review foo()"),
            SystemMessage(content),
            AIMessage("Looks fine."),
        ],
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert content == before


def test__format_messages_human_native_image_block_preserved() -> None:
    """Regression guard: native Anthropic image blocks still reach the wire."""
    block = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
    }
    _, actual_messages = _format_messages(
        [HumanMessage([block])],
        model=MID_CONVERSATION_SYSTEM_MODEL,
        mid_conversation_system_messages=True,
    )
    assert actual_messages == [{"role": "user", "content": [block]}]


def test__format_messages_requires_model() -> None:
    """Test the model argument is required."""
    with pytest.raises(TypeError):
        _format_messages([HumanMessage("hi")])  # type: ignore[call-arg]


def test_anthropic_api_key_is_secret_string() -> None:
    """Test that the API key is stored as a SecretStr."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    assert isinstance(chat_model.anthropic_api_key, SecretStr)


def test_anthropic_api_key_masked_when_passed_from_env(
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture,
) -> None:
    """Test that the API key is masked when passed from an environment variable."""
    monkeypatch.setenv("ANTHROPIC_API_KEY ", "secret-api-key")
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
    )
    print(chat_model.anthropic_api_key, end="")  # noqa: T201
    captured = capsys.readouterr()

    assert captured.out == "**********"


def test_anthropic_api_key_masked_when_passed_via_constructor(
    capsys: CaptureFixture,
) -> None:
    """Test that the API key is masked when passed via the constructor."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    print(chat_model.anthropic_api_key, end="")  # noqa: T201
    captured = capsys.readouterr()

    assert captured.out == "**********"


def test_anthropic_uses_actual_secret_value_from_secretstr() -> None:
    """Test that the actual secret value is correctly retrieved."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    assert (
        cast("SecretStr", chat_model.anthropic_api_key).get_secret_value()
        == "secret-api-key"
    )


class GetWeather(BaseModel):
    """Get the current weather in a given location."""

    location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


def test_anthropic_bind_tools_tool_choice() -> None:
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather],
        tool_choice={"type": "tool", "name": "GetWeather"},
    )
    assert cast("RunnableBinding", chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "tool",
        "name": "GetWeather",
    }
    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather],
        tool_choice="GetWeather",
    )
    assert cast("RunnableBinding", chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "tool",
        "name": "GetWeather",
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast("RunnableBinding", chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "auto",
    }
    chat_model_with_tools = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast("RunnableBinding", chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "any",
    }


def test_anthropic_bind_tools_does_not_mutate_tool_choice() -> None:
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    tool_choice = {"type": "tool", "name": "GetWeather"}

    chat_model_with_tools = chat_model.bind_tools(
        [GetWeather], tool_choice=tool_choice, parallel_tool_calls=False
    )

    assert tool_choice == {"type": "tool", "name": "GetWeather"}
    assert cast("RunnableBinding", chat_model_with_tools).kwargs["tool_choice"] == {
        "type": "tool",
        "name": "GetWeather",
        "disable_parallel_tool_use": True,
    }


def test_bind_tools_drops_top_level_composition() -> None:
    """Tools with a root `oneOf`/`anyOf` are dropped with a warning.

    The Anthropic API rejects tool schemas carrying these keywords at the top
    level, failing the whole request. MCP servers can emit them. See
    https://github.com/langchain-ai/langchain/issues/39271.
    """
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    valid_tool = {
        "name": "search",
        "description": "Search",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
    invalid_tool = {
        "name": "notion_create_attachment",
        "description": "Create an attachment",
        "input_schema": {
            "type": "object",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                    "required": ["content"],
                },
                {
                    "type": "object",
                    "properties": {"source_url": {"type": "string"}},
                    "required": ["source_url"],
                },
            ],
        },
    }
    with pytest.warns(UserWarning, match="notion_create_attachment"):
        chat_model_with_tools = chat_model.bind_tools([valid_tool, invalid_tool])

    bound = cast("RunnableBinding", chat_model_with_tools).kwargs["tools"]
    assert [t["name"] for t in bound] == ["search"]


def test_bind_tools_keeps_nested_composition_without_warning() -> None:
    """Combinators nested under `properties` are valid and left untouched."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    tool = {
        "name": "search",
        "description": "Search",
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            },
            "required": ["value"],
        },
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning expected
        chat_model_with_tools = chat_model.bind_tools([tool])

    bound = cast("RunnableBinding", chat_model_with_tools).kwargs["tools"]
    assert [t["name"] for t in bound] == ["search"]
    assert bound[0]["input_schema"] == tool["input_schema"]


def _composition_tool(name: str, keyword: str = "anyOf") -> dict:
    """A tool whose root `input_schema` uses a top-level combinator."""
    return {
        "name": name,
        "description": "Root schema composition.",
        "input_schema": {
            "type": "object",
            keyword: [
                {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                    "required": ["content"],
                }
            ],
        },
    }


def _plain_tool(name: str) -> dict:
    """A tool with a supported root `input_schema`."""
    return {
        "name": name,
        "description": "Supported.",
        "input_schema": {"type": "object", "properties": {}},
    }


@pytest.mark.parametrize("keyword", ["oneOf", "anyOf"])
def test_bind_tools_drops_each_root_combinator(keyword: str) -> None:
    """Every combinator in the unsupported set is filtered and named in the warning."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    with pytest.warns(UserWarning, match=f"top-level {keyword}") as record:
        bound = chat_model.bind_tools(
            [_plain_tool("search"), _composition_tool("attach", keyword)]
        )

    assert [t["name"] for t in cast("RunnableBinding", bound).kwargs["tools"]] == [
        "search"
    ]
    assert "attach" in str(record[0].message)


def test_bind_tools_keeps_root_all_of_without_warning() -> None:
    """A root `allOf` schema is supported and remains available to the model."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    tool = _composition_tool("attach", "allOf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bound = chat_model.bind_tools([tool])

    bound_tools = cast("RunnableBinding", bound).kwargs["tools"]
    assert [tool["name"] for tool in bound_tools] == ["attach"]
    assert bound_tools[0]["input_schema"] == tool["input_schema"]


def test_bind_tools_warning_names_every_offending_combinator() -> None:
    """A schema with several root combinators reports all of them."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    tool = _composition_tool("attach")
    tool["input_schema"]["oneOf"] = [{"type": "object", "properties": {}}]
    with pytest.warns(UserWarning, match="top-level oneOf/anyOf"):
        chat_model.bind_tools([_plain_tool("search"), tool])


def test_bind_tools_passes_builtin_tools_through_unfiltered() -> None:
    """Built-in server-side tools have no `input_schema` and are never dropped."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    builtin = {"type": "mcp_toolset", "mcp_server_name": "notion"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning expected
        bound = chat_model.bind_tools([builtin])

    assert cast("RunnableBinding", bound).kwargs["tools"] == [builtin]


def test_drop_unsupported_tools_describes_unnamed_tool() -> None:
    """A dropped tool with no `name` is described, not rendered as `None`.

    Exercised on the helper directly: `convert_to_anthropic_tool` rejects a
    nameless tool before `bind_tools` could ever reach this branch.
    """
    unnamed = _composition_tool("attach")
    del unnamed["name"]
    with pytest.warns(UserWarning, match="Dropping tool with no name") as record:
        kept, dropped_names = _drop_unsupported_root_composition_tools([unnamed])

    assert kept == []
    assert dropped_names == set()
    assert "None" not in str(record[0].message)


def test_bind_tools_all_tools_dropped_raises() -> None:
    """No usable tool remains, so there is nothing to salvage by dropping."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    with (
        pytest.warns(UserWarning, match="Dropping tool"),
        pytest.raises(ValueError, match="All 1 bound tool"),
    ):
        chat_model.bind_tools([_composition_tool("attach")])


def test_bind_tools_no_tools_does_not_claim_tools_were_dropped() -> None:
    """An empty tool list is not a dropped tool list, and must not say so."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    bound = chat_model.bind_tools([], tool_choice="any")
    assert cast("RunnableBinding", bound).kwargs["tools"] == []


@pytest.mark.parametrize("tool_choice", ["attach", {"type": "tool", "name": "attach"}])
def test_bind_tools_dropped_tool_forced_by_tool_choice_raises(
    tool_choice: str | dict,
) -> None:
    """A dropped forced tool raises locally even when valid tools remain."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    with (
        pytest.warns(UserWarning, match="Dropping tool"),
        pytest.raises(ValueError, match="tool_choice forces 'attach'"),
    ):
        chat_model.bind_tools(
            [_plain_tool("search"), _composition_tool("attach")],
            tool_choice=tool_choice,
        )


@pytest.mark.parametrize("tool_choice", ["any", {"type": "any"}])
def test_bind_tools_partial_drop_under_forced_any_raises(
    tool_choice: str | dict,
) -> None:
    """Forcing tool use depends on the whole tool set, so losing any member is fatal.

    Under `create_agent`'s `ToolStrategy`, `tool_choice='any'` plus a dropped
    structured-output tool would otherwise loop until `GraphRecursionError`.
    """
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    with (
        pytest.warns(UserWarning, match="Dropping tool"),
        pytest.raises(ValueError, match="tool_choice='any' forces the model"),
    ):
        chat_model.bind_tools(
            [_plain_tool("search"), _composition_tool("attach")],
            tool_choice=tool_choice,
        )


def test_bind_tools_unknown_forced_tool_choice_is_left_to_the_api() -> None:
    """Names the client can't see are not rejected locally.

    `mcp_toolset` tools expose no per-tool `name` -- the names live on the MCP
    server -- so a forced choice naming one is only resolvable server-side.
    """
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    bound = chat_model.bind_tools(
        [{"type": "mcp_toolset", "mcp_server_name": "notion"}],
        tool_choice="notion_create_attachment",
    )
    assert cast("RunnableBinding", bound).kwargs["tool_choice"] == {
        "type": "tool",
        "name": "notion_create_attachment",
    }


def test_with_structured_output_root_combinator_raises_actionable_error() -> None:
    """A root-combinator schema fails at bind time, naming the real remedy."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )

    class _Left(BaseModel):
        a: int

    class _Right(BaseModel):
        b: str

    class _Either(RootModel):
        root: _Left | _Right

    with (
        pytest.warns(UserWarning, match="Dropping tool"),
        pytest.raises(ValueError, match="method='json_schema'"),
    ):
        chat_model.with_structured_output(_Either, method="function_calling")


def test_with_structured_output_root_combinator_raises_when_thinking_enabled() -> None:
    """The thinking path must not degrade to a toolless request and a wrong error.

    Without the bind-time raise, this spends an API call and then reports the
    failure as a `thinking` limitation rather than a schema problem.
    """
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
        thinking={"type": "enabled", "budget_tokens": 1024},
    )

    class _Left(BaseModel):
        a: int

    class _Right(BaseModel):
        b: str

    class _Either(RootModel):
        root: _Left | _Right

    with (
        pytest.warns(UserWarning, match="Dropping tool"),
        pytest.raises(ValueError, match="All 1 bound tool"),
    ):
        chat_model.with_structured_output(_Either, method="function_calling")


class _Person(BaseModel):
    name: str


_ANTHROPIC_TOOL_SCHEMA = {
    "name": "_Person",
    "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
}


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-2",
    ],
)
@pytest.mark.parametrize("schema", [_Person, _ANTHROPIC_TOOL_SCHEMA])
@pytest.mark.parametrize("thinking", [None, {"type": "adaptive"}])
def test_with_structured_output_skips_forced_tool_choice_when_unsupported(
    model: str,
    schema: type[BaseModel] | dict[str, Any],
    thinking: dict[str, Any] | None,
) -> None:
    """Models that reject forced `tool_choice` bind the tool without forcing it."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=model,
        anthropic_api_key="secret-api-key",
        thinking=thinking,
    )

    with pytest.warns(UserWarning, match="method='json_schema'"):
        structured = chat_model.with_structured_output(schema)

    bound = cast("RunnableBinding", structured.first)  # type: ignore[attr-defined]
    assert [t["name"] for t in bound.kwargs["tools"]] == ["_Person"]
    assert "tool_choice" not in bound.kwargs
    assert "output_config" not in bound.kwargs


def test_with_structured_output_forces_tool_choice_when_supported() -> None:
    """Models that accept forced `tool_choice` keep `function_calling`."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model="claude-opus-5",
        anthropic_api_key="secret-api-key",
    )

    class Person(BaseModel):
        name: str

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structured = chat_model.with_structured_output(Person)

    bound = cast("RunnableBinding", structured.first)  # type: ignore[attr-defined]
    assert bound.kwargs["tool_choice"] == {"type": "tool", "name": "Person"}
    assert "output_config" not in bound.kwargs


def test_get_num_tokens_from_messages_filters_unsupported_tools() -> None:
    """Token counting and sending agree on which tools the API will accept."""
    chat_model = ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )
    counted: dict[str, Any] = {}

    def _count_tokens(**kwargs: Any) -> Any:
        counted.update(kwargs)
        return SimpleNamespace(input_tokens=42)

    with (
        patch.object(chat_model._client.messages, "count_tokens", _count_tokens),
        pytest.warns(UserWarning, match="Dropping tool"),
    ):
        chat_model.get_num_tokens_from_messages(
            [HumanMessage("hi")],
            tools=[_plain_tool("search"), _composition_tool("attach")],
        )

    assert [t["name"] for t in counted["tools"]] == ["search"]


def test_fine_grained_tool_streaming_beta() -> None:
    """Test that fine-grained tool streaming beta can be enabled."""
    # Test with betas parameter at initialization
    model = ChatAnthropic(
        model=MODEL_NAME, betas=["fine-grained-tool-streaming-2025-05-14"]
    )

    # Create a simple tool
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"Weather in {city}"

    model_with_tools = model.bind_tools([get_weather])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "What's the weather in SF?",
        stream=True,
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    # Verify beta header is in payload
    assert "fine-grained-tool-streaming-2025-05-14" in payload["betas"]
    assert payload["stream"] is True

    # Test combining with other betas
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["context-1m-2025-08-07", "fine-grained-tool-streaming-2025-05-14"],
    )
    model_with_tools = model.bind_tools([get_weather])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "What's the weather?",
        stream=True,
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert set(payload["betas"]) == {
        "context-1m-2025-08-07",
        "fine-grained-tool-streaming-2025-05-14",
    }

    # Test that _create routes to the beta raw-response client when betas are present
    model = ChatAnthropic(
        model=MODEL_NAME, betas=["fine-grained-tool-streaming-2025-05-14"]
    )
    payload = {"betas": ["fine-grained-tool-streaming-2025-05-14"], "stream": True}

    with patch.object(
        model._client.beta.messages.with_raw_response, "create"
    ) as mock_beta_create:
        model._create(payload)
        mock_beta_create.assert_called_once_with(**payload)


def test_optional_description() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)

    class SampleModel(BaseModel):
        sample_field: str

    _ = llm.with_structured_output(SampleModel.model_json_schema())


def test_get_num_tokens_from_messages_passes_kwargs() -> None:
    """Test that get_num_tokens_from_messages passes kwargs to the model."""
    llm = ChatAnthropic(model=MODEL_NAME)

    with patch.object(anthropic, "Client") as _client:
        llm.get_num_tokens_from_messages([HumanMessage("foo")], foo="bar")

    assert _client.return_value.messages.count_tokens.call_args.kwargs["foo"] == "bar"

    llm = ChatAnthropic(
        model=MODEL_NAME,
        betas=["context-management-2025-06-27"],
        context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
    )
    with patch.object(anthropic, "Client") as _client:
        llm.get_num_tokens_from_messages([HumanMessage("foo")])

    call_args = _client.return_value.beta.messages.count_tokens.call_args.kwargs
    assert call_args["betas"] == ["context-management-2025-06-27"]
    assert call_args["context_management"] == {
        "edits": [{"type": "clear_tool_uses_20250919"}]
    }


def test_get_num_tokens_from_messages_forwards_block_system_prompt() -> None:
    """A block-array system prompt must reach the counting API, not be dropped."""
    llm = ChatAnthropic(model=MODEL_NAME)
    messages = [
        SystemMessage([{"type": "text", "text": "You are a scientist"}]),
        HumanMessage("Hello, Claude"),
    ]

    with patch.object(anthropic, "Client") as _client:
        llm.get_num_tokens_from_messages(messages)

    call_args = _client.return_value.messages.count_tokens.call_args.kwargs
    assert call_args["system"] == [{"type": "text", "text": "You are a scientist"}]


def test_get_num_tokens_from_messages_keeps_mid_conversation_system_in_place() -> None:
    """Counting reads the profile like a request does, so the turn stays in place."""
    llm = ChatAnthropic(
        model=MODEL_NAME, profile={"mid_conversation_system_messages": True}
    )
    messages = [HumanMessage("Review foo()"), SystemMessage("Be concise.")]

    with patch.object(anthropic, "Client") as _client:
        llm.get_num_tokens_from_messages(messages)

    call_args = _client.return_value.messages.count_tokens.call_args.kwargs
    assert "system" not in call_args
    assert call_args["messages"][-1] == {"role": "system", "content": "Be concise."}


def test_usage_metadata_standardization() -> None:
    class UsageModel(BaseModel):
        input_tokens: int = 10
        output_tokens: int = 5
        cache_read_input_tokens: int = 3
        cache_creation_input_tokens: int = 2

    # Happy path
    usage = UsageModel()
    result = _create_usage_metadata(usage)
    assert result["input_tokens"] == 15  # 10 + 3 + 2
    assert result["output_tokens"] == 5
    assert result["total_tokens"] == 20
    assert result.get("input_token_details") == {"cache_read": 3, "cache_creation": 2}

    # Null input and output tokens
    class UsageModelNulls(BaseModel):
        input_tokens: int | None = None
        output_tokens: int | None = None
        cache_read_input_tokens: int | None = None
        cache_creation_input_tokens: int | None = None

    usage_nulls = UsageModelNulls()
    result = _create_usage_metadata(usage_nulls)
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["total_tokens"] == 0

    # Test missing fields
    class UsageModelMissing(BaseModel):
        pass

    usage_missing = UsageModelMissing()
    result = _create_usage_metadata(usage_missing)
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["total_tokens"] == 0


def test_usage_metadata_reasoning_tokens() -> None:
    """Reasoning tokens should be surfaced via `output_token_details.reasoning`.

    Anthropic reports these through `output_tokens_details.thinking_tokens` as a
    decomposition of `output_tokens` (not additive).
    """

    class OutputTokensDetails(BaseModel):
        thinking_tokens: int = 20

    class UsageWithReasoning(BaseModel):
        input_tokens: int = 100
        output_tokens: int = 50
        output_tokens_details: OutputTokensDetails | None = OutputTokensDetails()

    # Case 1: reasoning tokens present
    result = _create_usage_metadata(UsageWithReasoning())
    assert result["input_tokens"] == 100
    assert result["output_tokens"] == 50
    assert result["total_tokens"] == 150
    assert result.get("output_token_details") == {"reasoning": 20}

    # Case 2: output_tokens_details explicitly None
    result = _create_usage_metadata(UsageWithReasoning(output_tokens_details=None))
    assert result["output_tokens"] == 50
    assert "output_token_details" not in result

    # Case 3: output_tokens_details field absent (older models)
    class UsageNoDetails(BaseModel):
        input_tokens: int = 100
        output_tokens: int = 50

    result = _create_usage_metadata(UsageNoDetails())
    assert "output_token_details" not in result


def test_usage_metadata_cache_creation_ttl() -> None:
    """Test _create_usage_metadata with granular cache_creation TTL fields."""

    # Case 1: cache_creation with specific ephemeral TTL tokens (BaseModel)
    class CacheCreation(BaseModel):
        ephemeral_5m_input_tokens: int = 100
        ephemeral_1h_input_tokens: int = 50

    class UsageWithCacheCreation(BaseModel):
        input_tokens: int = 200
        output_tokens: int = 30
        cache_read_input_tokens: int = 10
        cache_creation_input_tokens: int = 150
        cache_creation: CacheCreation = CacheCreation()

    result = _create_usage_metadata(UsageWithCacheCreation())
    # input_tokens = 200 (base) + 10 (cache_read) + 150 (specific: 100+50)
    assert result["input_tokens"] == 360
    assert result["output_tokens"] == 30
    assert result["total_tokens"] == 390
    details = dict(result.get("input_token_details") or {})
    assert details["cache_read"] == 10
    # cache_creation should be suppressed to avoid double counting
    assert details["cache_creation"] == 0
    assert details["ephemeral_5m_input_tokens"] == 100
    assert details["ephemeral_1h_input_tokens"] == 50

    # Case 2: cache_creation as a dict
    class UsageWithCacheCreationDict(BaseModel):
        input_tokens: int = 200
        output_tokens: int = 30
        cache_read_input_tokens: int = 10
        cache_creation_input_tokens: int = 150
        cache_creation: dict = {
            "ephemeral_5m_input_tokens": 80,
            "ephemeral_1h_input_tokens": 70,
        }

    result = _create_usage_metadata(UsageWithCacheCreationDict())
    assert result["input_tokens"] == 200 + 10 + 80 + 70
    details = dict(result.get("input_token_details") or {})
    assert details["cache_creation"] == 0
    assert details["ephemeral_5m_input_tokens"] == 80
    assert details["ephemeral_1h_input_tokens"] == 70

    # Case 3: cache_creation exists but specific keys are zero — falls back to
    # generic cache_creation_input_tokens
    class CacheCreationZero(BaseModel):
        ephemeral_5m_input_tokens: int = 0
        ephemeral_1h_input_tokens: int = 0

    class UsageWithCacheCreationZero(BaseModel):
        input_tokens: int = 200
        output_tokens: int = 30
        cache_read_input_tokens: int = 10
        cache_creation_input_tokens: int = 50
        cache_creation: CacheCreationZero = CacheCreationZero()

    result = _create_usage_metadata(UsageWithCacheCreationZero())
    # specific_cache_creation_tokens = 0, so falls back to cache_creation_input_tokens
    # input_tokens = 200 + 10 + 50 = 260
    assert result["input_tokens"] == 260
    assert result["output_tokens"] == 30
    assert result["total_tokens"] == 290
    details = dict(result.get("input_token_details") or {})
    assert details["cache_read"] == 10
    assert details["cache_creation"] == 50

    # Case 4: cache_creation exists but specific keys are missing from the dict
    class CacheCreationEmpty(BaseModel):
        pass

    class UsageWithCacheCreationEmpty(BaseModel):
        input_tokens: int = 100
        output_tokens: int = 20
        cache_read_input_tokens: int = 5
        cache_creation_input_tokens: int = 15
        cache_creation: CacheCreationEmpty = CacheCreationEmpty()

    result = _create_usage_metadata(UsageWithCacheCreationEmpty())
    # specific_cache_creation_tokens = 0, falls back to cache_creation_input_tokens
    assert result["input_tokens"] == 100 + 5 + 15
    assert result["output_tokens"] == 20
    assert result["total_tokens"] == 140
    details = dict(result.get("input_token_details") or {})
    assert details["cache_creation"] == 15

    # Case 5: only one ephemeral key is non-zero
    class CacheCreationPartial(BaseModel):
        ephemeral_5m_input_tokens: int = 0
        ephemeral_1h_input_tokens: int = 75

    class UsageWithPartialCache(BaseModel):
        input_tokens: int = 100
        output_tokens: int = 10
        cache_read_input_tokens: int = 0
        cache_creation_input_tokens: int = 75
        cache_creation: CacheCreationPartial = CacheCreationPartial()

    result = _create_usage_metadata(UsageWithPartialCache())
    # specific_cache_creation_tokens = 75 > 0, so generic cache_creation is suppressed
    assert result["input_tokens"] == 100 + 0 + 75
    assert result["output_tokens"] == 10
    assert result["total_tokens"] == 185
    details = dict(result.get("input_token_details") or {})
    assert details["cache_creation"] == 0
    assert details["ephemeral_1h_input_tokens"] == 75
    # ephemeral_5m_input_tokens is 0 — still included since 0 is not None
    assert details["ephemeral_5m_input_tokens"] == 0

    # Case 6: no cache_creation field at all (the pre-existing path)
    class UsageNoCacheCreation(BaseModel):
        input_tokens: int = 50
        output_tokens: int = 25
        cache_read_input_tokens: int = 5
        cache_creation_input_tokens: int = 10

    result = _create_usage_metadata(UsageNoCacheCreation())
    assert result["input_tokens"] == 50 + 5 + 10
    assert result["output_tokens"] == 25
    assert result["total_tokens"] == 90
    details = dict(result.get("input_token_details") or {})
    assert details["cache_read"] == 5
    assert details["cache_creation"] == 10

    # Case 7: cache_creation containing explicit None values (e.g. Bedrock)
    class UsageWithCacheCreationNulls(BaseModel):
        input_tokens: int = 200
        output_tokens: int = 30
        cache_read_input_tokens: int = 10
        cache_creation_input_tokens: int = 150
        cache_creation: dict = {
            "ephemeral_5m_input_tokens": 100,
            "ephemeral_1h_input_tokens": None,
        }

    result = _create_usage_metadata(UsageWithCacheCreationNulls())
    assert result["input_tokens"] == 200 + 10 + 100
    details = dict(result.get("input_token_details") or {})
    assert details["cache_creation"] == 0
    assert details["ephemeral_5m_input_tokens"] == 100
    assert "ephemeral_1h_input_tokens" not in details


class FakeTracer(BaseTracer):
    """Fake tracer to capture inputs to `chat_model_start`."""

    def __init__(self) -> None:
        super().__init__()
        self.chat_model_start_inputs: list = []

    def _persist_run(self, run: Run) -> None:
        """Persist a run."""

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> Run:
        self.chat_model_start_inputs.append({"args": args, "kwargs": kwargs})
        return super().on_chat_model_start(*args, **kwargs)


def test_mcp_tracing() -> None:
    # Test we exclude sensitive information from traces
    mcp_servers = [
        {
            "type": "url",
            "url": "https://mcp.deepwiki.com/mcp",
            "name": "deepwiki",
            "authorization_token": "PLACEHOLDER",
        },
    ]

    llm = ChatAnthropic(
        model=MODEL_NAME,
        betas=["mcp-client-2025-04-04"],
        mcp_servers=mcp_servers,
    )

    tracer = FakeTracer()
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> Message:
        return Message(
            id="foo",
            content=[TextBlock(type="text", text="bar")],
            model="baz",
            role="assistant",
            stop_reason=None,
            stop_sequence=None,
            usage=Usage(input_tokens=2, output_tokens=1),
            type="message",
        )

    mock_client.messages.create = mock_create
    input_message = HumanMessage("Test query")
    with patch.object(llm, "_client", mock_client):
        _ = llm.invoke([input_message], config={"callbacks": [tracer]})

    # Test headers are not traced
    assert len(tracer.chat_model_start_inputs) == 1
    assert "PLACEHOLDER" not in str(tracer.chat_model_start_inputs)

    # Test headers are correctly propagated to request
    payload = llm._get_request_payload([input_message])
    assert payload["mcp_servers"][0]["authorization_token"] == "PLACEHOLDER"  # noqa: S105


def test_sampling_params_reach_the_request_payload() -> None:
    """`temperature`/`top_p`/`top_k` land wherever the installed SDK accepts them.

    `anthropic>=1` dropped them as named arguments, so they are relocated to
    `extra_body`; the resulting wire payload is the same on both majors.
    """
    llm = ChatAnthropic(model=MODEL_NAME, temperature=0, top_p=0.9, top_k=5)
    payload = llm._get_request_payload([HumanMessage("foo")])

    sampling = {"temperature": 0, "top_p": 0.9, "top_k": 5}
    if _unsupported_sampling_params():
        assert payload["extra_body"] == sampling
        assert not sampling.keys() & payload.keys()
    else:
        assert {k: payload[k] for k in sampling} == sampling
        assert "extra_body" not in payload


def test_cache_control_kwarg() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)

    messages = [HumanMessage("foo"), AIMessage("bar"), HumanMessage("baz")]
    payload = llm._get_request_payload(messages)
    assert "cache_control" not in payload

    payload = llm._get_request_payload(messages, cache_control={"type": "ephemeral"})
    assert payload["cache_control"] == {"type": "ephemeral"}
    assert payload["messages"] == [
        {"role": "user", "content": "foo"},
        {"role": "assistant", "content": "bar"},
        {"role": "user", "content": "baz"},
    ]


class _BedrockLikeAnthropic(ChatAnthropic):
    """Stand-in for `ChatAnthropicBedrock` for `_llm_type`-based gating tests.

    Vertex is not modeled here: `langchain-google-vertexai`'s
    `ChatAnthropicVertex` does not subclass `ChatAnthropic` and ships its own
    `_get_request_payload`, so it never reaches the gate under test.
    """

    @property
    def _llm_type(self) -> str:
        return "anthropic-bedrock-chat"


def test_cache_control_breakpoint_lands_on_trailing_system_turn() -> None:
    """A trailing in-place system turn is the true end of the stable prefix.

    Anthropic documents mid-conversation system messages as cacheable, so the
    breakpoint must be allowed to land there rather than being placed early and
    re-processing the system message on every later turn. Also shows that the
    feature is not gated on the transport: Anthropic supports mid-conversation
    system messages on Bedrock and Google Cloud too.
    """
    llm = _BedrockLikeAnthropic(model=MID_CONVERSATION_SYSTEM_MODEL)

    payload = llm._get_request_payload(
        [HumanMessage("Review foo()"), SystemMessage("Be concise.")],
        cache_control={"type": "ephemeral"},
    )

    assert payload.get("system") is None
    assert payload["messages"][-1] == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "Be concise.",
                "cache_control": {"type": "ephemeral"},
            },
        ],
    }


def test_cache_control_kwarg_bedrock_injects_into_blocks() -> None:
    """Non-direct subclasses must place `cache_control` inside the last block.

    Transports like Bedrock reject the top-level `cache_control` field, so
    the kwarg has to be expanded into a nested breakpoint to remain effective.
    """
    llm = _BedrockLikeAnthropic(model=MODEL_NAME)

    messages = [HumanMessage("foo"), AIMessage("bar"), HumanMessage("baz")]
    payload = llm._get_request_payload(messages, cache_control={"type": "ephemeral"})

    assert "cache_control" not in payload
    last_message = payload["messages"][-1]
    assert last_message["content"] == [
        {"type": "text", "text": "baz", "cache_control": {"type": "ephemeral"}}
    ]


def test_cache_control_kwarg_bedrock_with_list_content() -> None:
    """`cache_control` lands on the last block when content is already a list."""
    llm = _BedrockLikeAnthropic(model=MODEL_NAME)

    messages = [HumanMessage([{"type": "text", "text": "foo"}])]
    payload = llm._get_request_payload(
        messages, cache_control={"type": "ephemeral", "ttl": "1h"}
    )

    assert "cache_control" not in payload
    last_block = payload["messages"][-1]["content"][-1]
    assert last_block["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_cache_control_kwarg_bedrock_skips_code_execution_blocks() -> None:
    """`cache_control` must skip `code_execution`-related blocks.

    Anthropic rejects breakpoints applied to those blocks, so the injector
    walks backwards until it finds an eligible block.
    """
    llm = _BedrockLikeAnthropic(model=MODEL_NAME)

    ai_message = AIMessage(
        content=[
            {"type": "text", "text": "earlier text"},
            {
                "type": "tool_use",
                "id": "toolu_code_exec_1",
                "name": "get_weather",
                "input": {"location": "NYC"},
                "caller": {
                    "type": "code_execution_20250825",
                    "tool_id": "srvtoolu_abc",
                },
            },
        ]
    )

    payload = llm._get_request_payload(
        [HumanMessage("hi"), ai_message],
        cache_control={"type": "ephemeral"},
    )

    last_content = payload["messages"][-1]["content"]
    assert last_content[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in last_content[1]


def test_cache_control_kwarg_bedrock_walks_back_to_earlier_message() -> None:
    """When the last message has no eligible blocks, walk back to a prior one.

    Pins the contract that `reversed(formatted_messages)` is intentional: a
    refactor that only inspects the last message would silently regress.
    """
    llm = _BedrockLikeAnthropic(model=MODEL_NAME)

    ai_message = AIMessage(
        content=[
            {
                "type": "tool_use",
                "id": "toolu_code_exec_1",
                "name": "noop",
                "input": {},
                "caller": {
                    "type": "code_execution_20250825",
                    "tool_id": "srvtoolu_abc",
                },
            }
        ]
    )

    payload = llm._get_request_payload(
        [HumanMessage("earlier"), ai_message],
        cache_control={"type": "ephemeral"},
    )

    first_message_content = payload["messages"][0]["content"]
    assert first_message_content == [
        {"type": "text", "text": "earlier", "cache_control": {"type": "ephemeral"}}
    ]
    last_message_content = payload["messages"][-1]["content"]
    assert all("cache_control" not in block for block in last_message_content)


def test_cache_control_kwarg_bedrock_no_eligible_block_warns() -> None:
    """When every candidate is `code_execution`-related, warn and drop the kwarg.

    Pins the silent-drop contract: payload remains valid for Anthropic, but
    the caller is told their cache request was skipped.
    """
    llm = _BedrockLikeAnthropic(model=MODEL_NAME)

    ai_message = AIMessage(
        content=[
            {
                "type": "tool_use",
                "id": "toolu_code_exec_1",
                "name": "noop",
                "input": {},
                "caller": {
                    "type": "code_execution_20250825",
                    "tool_id": "srvtoolu_abc",
                },
            }
        ]
    )

    with pytest.warns(UserWarning, match="cache_control.*dropped"):
        payload = llm._get_request_payload(
            [ai_message],
            cache_control={"type": "ephemeral"},
        )

    assert "cache_control" not in payload
    only_block = payload["messages"][-1]["content"][0]
    assert "cache_control" not in only_block


def test_cache_control_absent_kwarg_bedrock_is_noop() -> None:
    """Without a `cache_control` kwarg, the Bedrock branch must not mutate."""
    llm = _BedrockLikeAnthropic(model=MODEL_NAME)

    messages = [HumanMessage("foo"), AIMessage("bar"), HumanMessage("baz")]
    payload = llm._get_request_payload(messages)

    assert "cache_control" not in payload
    for message in payload["messages"]:
        content = message["content"]
        if isinstance(content, list):
            for block in content:
                assert "cache_control" not in block


def test_cache_control_kwarg_unknown_subclass_injects_into_blocks() -> None:
    """Any subclass that overrides `_llm_type` is treated as non-direct.

    The gate is allowlist-shaped on `"anthropic-chat"`, so a future subclass
    routing through a new transport is safe by default rather than silently
    sending an unsupported top-level field.
    """

    class _FutureTransportAnthropic(ChatAnthropic):
        @property
        def _llm_type(self) -> str:
            return "anthropic-some-future-transport"

    llm = _FutureTransportAnthropic(model=MODEL_NAME)
    payload = llm._get_request_payload(
        [HumanMessage("hello")],
        cache_control={"type": "ephemeral"},
    )

    assert "cache_control" not in payload
    assert payload["messages"][-1]["content"] == [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
    ]


@pytest.mark.parametrize(
    ("llm_type", "expected"),
    [
        ("anthropic-chat", True),
        ("anthropic-bedrock-chat", False),
        ("anthropic-chat-vertexai", False),
        ("", False),
        ("ANTHROPIC-CHAT", False),
        (None, False),
        (object(), False),
    ],
)
def test_is_direct_anthropic_llm_type(llm_type: object, expected: bool) -> None:  # noqa: FBT001
    """Predicate is exact-match and tolerates non-string inputs."""
    from langchain_anthropic.chat_models import _is_direct_anthropic_llm_type

    assert _is_direct_anthropic_llm_type(llm_type) is expected


def test_context_management_in_payload() -> None:
    llm = ChatAnthropic(
        model=MODEL_NAME,  # type: ignore[call-arg]
        betas=["context-management-2025-06-27"],
        context_management={"edits": [{"type": "clear_tool_uses_20250919"}]},
    )
    llm_with_tools = llm.bind_tools(
        [{"type": "web_search_20250305", "name": "web_search"}]
    )
    input_message = HumanMessage("Search for recent developments in AI")
    payload = llm_with_tools._get_request_payload([input_message])  # type: ignore[attr-defined]
    assert payload["context_management"] == {
        "edits": [{"type": "clear_tool_uses_20250919"}]
    }


def test_inference_geo_in_payload() -> None:
    llm = ChatAnthropic(model=MODEL_NAME, inference_geo="us")
    input_message = HumanMessage("Hello, world!")
    payload = llm._get_request_payload([input_message])
    assert payload["inference_geo"] == "us"


def test_user_profile_id_init_param() -> None:
    """`user_profile_id` set at construction is included in the payload."""
    llm = ChatAnthropic(model=MODEL_NAME, user_profile_id="uprof_init")
    input_message = HumanMessage("Hello, world!")
    payload = llm._get_request_payload([input_message])
    assert payload["user_profile_id"] == "uprof_init"
    # Setting it auto-enables the required beta, routing through beta.messages.create.
    assert "user-profiles-2026-03-24" in payload["betas"]


def test_user_profile_id_runtime_param() -> None:
    """`user_profile_id` passed at call time is included in the payload."""
    llm = ChatAnthropic(model=MODEL_NAME)
    input_message = HumanMessage("Hello, world!")
    payload = llm._get_request_payload([input_message], user_profile_id="uprof_runtime")
    assert payload["user_profile_id"] == "uprof_runtime"
    assert "user-profiles-2026-03-24" in payload["betas"]


def test_user_profile_id_runtime_overrides_init() -> None:
    """A call-time `user_profile_id` takes precedence over the init value."""
    llm = ChatAnthropic(model=MODEL_NAME, user_profile_id="uprof_init")
    input_message = HumanMessage("Hello, world!")
    payload = llm._get_request_payload([input_message], user_profile_id="uprof_runtime")
    assert payload["user_profile_id"] == "uprof_runtime"


def test_user_profile_id_absent_by_default() -> None:
    """When unset, `user_profile_id` is stripped from the payload."""
    llm = ChatAnthropic(model=MODEL_NAME)
    input_message = HumanMessage("Hello, world!")
    payload = llm._get_request_payload([input_message])
    assert "user_profile_id" not in payload


def test_anthropic_model_params() -> None:
    model_name = "claude-sonnet-5-5"
    llm = ChatAnthropic(model=model_name)

    ls_params = llm._get_ls_params()
    assert ls_params == {
        "ls_provider": "anthropic",
        "ls_model_type": "chat",
        "ls_model_name": model_name,
        "ls_max_tokens": 128000,
        "ls_temperature": None,
    }
    assert llm.metadata is not None
    assert llm.metadata["lc_versions"]["langchain-anthropic"] == __version__

    ls_params = llm._get_ls_params(model=model_name)
    assert ls_params.get("ls_model_name") == model_name


def test_streaming_cache_token_reporting() -> None:
    """Test that cache tokens are properly reported in streaming events."""
    from unittest.mock import MagicMock

    from anthropic.types import MessageDeltaUsage

    # Create a mock message_start event
    mock_message = MagicMock()
    mock_message.model = MODEL_NAME
    mock_message.usage.input_tokens = 100
    mock_message.usage.output_tokens = 0
    mock_message.usage.cache_read_input_tokens = 25
    mock_message.usage.cache_creation_input_tokens = 10

    message_start_event = MagicMock()
    message_start_event.type = "message_start"
    message_start_event.message = mock_message

    # Create a mock message_delta event with complete usage info
    mock_delta_usage = MessageDeltaUsage(
        output_tokens=50,
        input_tokens=100,
        cache_read_input_tokens=25,
        cache_creation_input_tokens=10,
    )

    mock_delta = MagicMock()
    mock_delta.stop_reason = "end_turn"
    mock_delta.stop_sequence = None

    message_delta_event = MagicMock()
    message_delta_event.type = "message_delta"
    message_delta_event.usage = mock_delta_usage
    message_delta_event.delta = mock_delta

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    # Test message_start event
    start_chunk, _ = llm._make_message_chunk_from_anthropic_event(
        message_start_event,
        stream_usage=True,
        coerce_content_to_string=True,
        block_start_event=None,
    )

    # Test message_delta event - should contain complete usage metadata (w/ cache)
    delta_chunk, _ = llm._make_message_chunk_from_anthropic_event(
        message_delta_event,
        stream_usage=True,
        coerce_content_to_string=True,
        block_start_event=None,
    )

    # Verify message_delta has complete usage_metadata including cache tokens
    assert start_chunk is not None, "message_start should produce a chunk"
    assert getattr(start_chunk, "usage_metadata", None) is None, (
        "message_start should not have usage_metadata"
    )
    assert delta_chunk is not None, "message_delta should produce a chunk"
    assert delta_chunk.usage_metadata is not None, (
        "message_delta should have usage_metadata"
    )
    assert "input_token_details" in delta_chunk.usage_metadata
    input_details = delta_chunk.usage_metadata["input_token_details"]
    assert input_details.get("cache_read") == 25
    assert input_details.get("cache_creation") == 10

    # Verify totals are correct: 100 base + 25 cache_read + 10 cache_creation = 135
    assert delta_chunk.usage_metadata["input_tokens"] == 135
    assert delta_chunk.usage_metadata["output_tokens"] == 50
    assert delta_chunk.usage_metadata["total_tokens"] == 185


_CACHE_WRITE_USAGE = {
    "input_tokens": 12,
    "cache_creation_input_tokens": 50_000,
    "cache_read_input_tokens": 40_000,
    "output_tokens": 5,
}
_ONE_HOUR_CACHE_WRITE = {
    "ephemeral_5m_input_tokens": 0,
    "ephemeral_1h_input_tokens": 50_000,
}


def _cache_write_transport(message_start_usage: dict[str, Any]) -> Any:
    """Answer with `_CACHE_WRITE_USAGE`, as a stream or as one message.

    As in the Claude API, only `message_start` usage carries the
    `cache_creation` TTL split; `message_delta` usage carries the totals.
    """

    def handler(request: Any) -> Any:
        if not json.loads(request.content).get("stream"):
            usage = {**_CACHE_WRITE_USAGE, "cache_creation": _ONE_HOUR_CACHE_WRITE}
            return httpx.Response(200, json={**_MESSAGE_RESPONSE, "usage": usage})
        message_start, content_delta, message_delta, message_stop = _STREAM_EVENTS
        events = [
            {
                **message_start,
                "message": {**message_start["message"], "usage": message_start_usage},
            },
            content_delta,
            {**message_delta, "usage": _CACHE_WRITE_USAGE},
            message_stop,
        ]
        body = "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        )
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    return httpx.MockTransport(handler)


_MATCHING_START_USAGE = {
    **_CACHE_WRITE_USAGE,
    "output_tokens": 1,
    "cache_creation": _ONE_HOUR_CACHE_WRITE,
}


def test_stream_usage_reports_cache_creation_ttl_like_invoke() -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")  # type: ignore[call-arg]
    client = anthropic.Client(
        api_key="test",
        http_client=httpx.Client(
            transport=_cache_write_transport(_MATCHING_START_USAGE)
        ),
    )
    streamed: AIMessageChunk | None = None
    with patch.object(llm, "_client", client):
        invoked = llm.invoke("hi").usage_metadata
        for chunk in llm.stream("hi"):
            streamed = chunk if streamed is None else streamed + chunk

    assert invoked is not None
    assert invoked["input_token_details"].get("ephemeral_1h_input_tokens") == 50_000
    assert streamed is not None
    assert streamed.usage_metadata == invoked


async def test_astream_usage_reports_cache_creation_ttl_like_ainvoke() -> None:
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")  # type: ignore[call-arg]
    client = anthropic.AsyncClient(
        api_key="test",
        http_client=httpx.AsyncClient(
            transport=_cache_write_transport(_MATCHING_START_USAGE)
        ),
    )
    streamed: AIMessageChunk | None = None
    with patch.object(llm, "_async_client", client):
        invoked = (await llm.ainvoke("hi")).usage_metadata
        async for chunk in llm.astream("hi"):
            streamed = chunk if streamed is None else streamed + chunk

    assert invoked is not None
    assert invoked["input_token_details"].get("ephemeral_1h_input_tokens") == 50_000
    assert streamed is not None
    assert streamed.usage_metadata == invoked


def test_stream_keeps_cache_creation_ttl_with_event_converter_override() -> None:
    """Subclasses (e.g. langchain-aws's `ChatAnthropicBedrock`) override the converter.

    The stream loop must keep calling it with the arguments they accept.
    """

    class _Subclass(ChatAnthropic):
        def _make_message_chunk_from_anthropic_event(
            self,
            event: Any,
            *,
            stream_usage: bool = True,
            coerce_content_to_string: bool,
            block_start_event: Any = None,
        ) -> Any:
            return super()._make_message_chunk_from_anthropic_event(
                event,
                stream_usage=stream_usage,
                coerce_content_to_string=coerce_content_to_string,
                block_start_event=block_start_event,
            )

    llm = _Subclass(model=MODEL_NAME, api_key="test")  # type: ignore[call-arg]
    client = anthropic.Client(
        api_key="test",
        http_client=httpx.Client(
            transport=_cache_write_transport(_MATCHING_START_USAGE)
        ),
    )
    streamed: AIMessageChunk | None = None
    with patch.object(llm, "_client", client):
        for chunk in llm.stream("hi"):
            streamed = chunk if streamed is None else streamed + chunk

    assert streamed is not None
    assert streamed.usage_metadata is not None
    details = streamed.usage_metadata["input_token_details"]
    assert details.get("ephemeral_1h_input_tokens") == 50_000


def test_stream_usage_drops_ttl_split_that_no_longer_matches_cache_writes() -> None:
    """Server-tool turns can write more cache after `message_start`.

    Totals still come from `message_delta`, and a split that covers only part
    of the final cache write is not reported.
    """
    stale_start_usage = {
        **_CACHE_WRITE_USAGE,
        "output_tokens": 1,
        "cache_creation_input_tokens": 20_000,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 0,
            "ephemeral_1h_input_tokens": 20_000,
        },
    }
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")  # type: ignore[call-arg]
    client = anthropic.Client(
        api_key="test",
        http_client=httpx.Client(transport=_cache_write_transport(stale_start_usage)),
    )
    streamed: AIMessageChunk | None = None
    with patch.object(llm, "_client", client):
        for chunk in llm.stream("hi"):
            streamed = chunk if streamed is None else streamed + chunk

    assert streamed is not None
    assert streamed.usage_metadata is not None
    assert streamed.usage_metadata["input_tokens"] == 12 + 40_000 + 50_000
    assert streamed.usage_metadata["input_token_details"] == {
        "cache_read": 40_000,
        "cache_creation": 50_000,
    }


def _aggregate_anthropic_events(
    llm: ChatAnthropic,
    events: list[Any],
    *,
    coerce_content_to_string: bool,
) -> AIMessageChunk | None:
    """Drive the handler over `events` and sum chunks like `_stream` does."""
    block_start_event = None
    aggregate: AIMessageChunk | None = None
    for event in events:
        chunk, block_start_event = llm._make_message_chunk_from_anthropic_event(
            event,
            stream_usage=True,
            coerce_content_to_string=coerce_content_to_string,
            block_start_event=block_start_event,
        )
        if chunk is not None:
            aggregate = chunk if aggregate is None else aggregate + chunk
    return aggregate


def test_text_content_block_start_carries_initial_text() -> None:
    """Regression test: text on `content_block_start` must not be dropped.

    Anthropic sometimes places the opening text of a text block directly on the
    `content_block_start` event (rather than in a following `text_delta`),
    most often on the assistant turn that follows a tool result. The handler
    previously only built a chunk on `content_block_start` for tool / document
    / redacted_thinking blocks, so the leading text was silently dropped from the
    aggregated message that gets persisted.
    """
    from anthropic.types import (
        RawContentBlockDeltaEvent,
        RawContentBlockStartEvent,
        RawContentBlockStopEvent,
        RawMessageStartEvent,
        TextDelta,
    )

    msg = Message(
        id="msg_repro",
        content=[],
        model=MODEL_NAME,
        role="assistant",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=0),
        type="message",
    )
    events = [
        RawMessageStartEvent(message=msg, type="message_start"),
        # The first text rides the START event; the rest arrives as a delta.
        RawContentBlockStartEvent(
            content_block=TextBlock(text="Here", type="text"),
            index=0,
            type="content_block_start",
        ),
        RawContentBlockDeltaEvent(
            delta=TextDelta(text="'s the answer.", type="text_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockStopEvent(index=0, type="content_block_stop"),
    ]

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    # String content path (no tools / thinking).
    aggregate = _aggregate_anthropic_events(llm, events, coerce_content_to_string=True)
    assert aggregate is not None
    assert aggregate.text == "Here's the answer."

    # Structured content path (e.g. tools / thinking enabled elsewhere).
    aggregate = _aggregate_anthropic_events(llm, events, coerce_content_to_string=False)
    assert aggregate is not None
    assert aggregate.text == "Here's the answer."
    # The start-event block and the following delta must coalesce into a single
    # text block that carries the block `index` and no spurious `citations`.
    assert isinstance(aggregate.content, list)
    text_blocks = [
        block
        for block in aggregate.content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    assert len(text_blocks) == 1
    assert text_blocks[0]["index"] == 0
    assert "citations" not in text_blocks[0]


def test_empty_text_content_block_start_emits_no_chunk() -> None:
    """An empty `TextBlock` start must not change behavior (no spurious chunk)."""
    from anthropic.types import RawContentBlockStartEvent

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    chunk, block_start_event = llm._make_message_chunk_from_anthropic_event(
        RawContentBlockStartEvent(
            content_block=TextBlock(text="", type="text"),
            index=0,
            type="content_block_start",
        ),
        stream_usage=True,
        coerce_content_to_string=True,
        block_start_event=None,
    )
    assert chunk is None
    # The block is still tracked so subsequent deltas resolve against it.
    assert block_start_event is not None


def test_thinking_content_block_start_carries_initial_thinking() -> None:
    """Regression test: thinking/signature on `content_block_start` must survive.

    As with text blocks, Anthropic can place a thinking block's opening
    `thinking` content (and its `signature`) directly on the
    `content_block_start` event rather than in a following `thinking_delta` /
    `signature_delta`. The handler previously only built a chunk on
    `content_block_start` for tool / document / redacted_thinking blocks, so the
    leading thinking content was silently dropped from the aggregated message.
    """
    from anthropic.types import (
        RawContentBlockDeltaEvent,
        RawContentBlockStartEvent,
        RawContentBlockStopEvent,
        RawMessageStartEvent,
        ThinkingBlock,
        ThinkingDelta,
    )

    msg = Message(
        id="msg_repro",
        content=[],
        model=MODEL_NAME,
        role="assistant",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=0),
        type="message",
    )
    events = [
        RawMessageStartEvent(message=msg, type="message_start"),
        # The opening thinking + signature ride the START event.
        RawContentBlockStartEvent(
            content_block=ThinkingBlock(
                thinking="Let me ", signature="sig123", type="thinking"
            ),
            index=0,
            type="content_block_start",
        ),
        RawContentBlockDeltaEvent(
            delta=ThinkingDelta(thinking="think about it.", type="thinking_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockStopEvent(index=0, type="content_block_stop"),
    ]

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    # Thinking is only represented in the structured-content path.
    aggregate = _aggregate_anthropic_events(llm, events, coerce_content_to_string=False)
    assert aggregate is not None
    assert isinstance(aggregate.content, list)
    thinking_blocks = [
        block
        for block in aggregate.content
        if isinstance(block, dict) and block.get("type") == "thinking"
    ]
    assert len(thinking_blocks) == 1
    # The leading thinking from the start event merges with the following delta,
    # and the signature carried on the start event is preserved.
    assert thinking_blocks[0]["thinking"] == "Let me think about it."
    assert thinking_blocks[0]["signature"] == "sig123"


def test_empty_thinking_content_block_start_emits_thinking_block() -> None:
    """The start of an omitted thinking block emits a chunk, merged block unchanged."""
    from anthropic.types import (
        RawContentBlockDeltaEvent,
        RawContentBlockStartEvent,
        RawContentBlockStopEvent,
        SignatureDelta,
        ThinkingBlock,
    )

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    start = RawContentBlockStartEvent(
        content_block=ThinkingBlock(thinking="", signature="", type="thinking"),
        index=0,
        type="content_block_start",
    )
    chunk, _ = llm._make_message_chunk_from_anthropic_event(
        start,
        stream_usage=True,
        coerce_content_to_string=False,
        block_start_event=None,
    )
    assert chunk is not None
    assert chunk.content == [{"type": "thinking", "thinking": "", "index": 0}]

    aggregate = _aggregate_anthropic_events(
        llm,
        [
            start,
            RawContentBlockDeltaEvent(
                delta=SignatureDelta(signature="sig_abc", type="signature_delta"),
                index=0,
                type="content_block_delta",
            ),
            RawContentBlockStopEvent(index=0, type="content_block_stop"),
        ],
        coerce_content_to_string=False,
    )
    assert aggregate is not None
    assert aggregate.content == [
        {"type": "thinking", "thinking": "", "signature": "sig_abc", "index": 0}
    ]


def test_signature_delta_preserves_empty_thinking_field() -> None:
    """A `signature_delta` chunk must include `thinking` even when empty.

    When an empty adaptive-thinking block streams only a signature_delta
    (no thinking_delta), the aggregated block must still carry the required
    `thinking` key so the message round-trips to the API without a 400 error.
    """
    from anthropic.types import (
        RawContentBlockDeltaEvent,
        RawContentBlockStartEvent,
        SignatureDelta,
        ThinkingBlock,
    )

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    # Step 1: process the empty content_block_start.
    _, block_start_event = llm._make_message_chunk_from_anthropic_event(
        RawContentBlockStartEvent(
            content_block=ThinkingBlock(thinking="", signature="", type="thinking"),
            index=0,
            type="content_block_start",
        ),
        stream_usage=True,
        coerce_content_to_string=False,
        block_start_event=None,
    )
    assert block_start_event is not None

    # Step 2: process the signature_delta with the tracked start event.
    chunk, _ = llm._make_message_chunk_from_anthropic_event(
        RawContentBlockDeltaEvent(
            delta=SignatureDelta(signature="sig_abc", type="signature_delta"),
            index=0,
            type="content_block_delta",
        ),
        stream_usage=True,
        coerce_content_to_string=False,
        block_start_event=block_start_event,
    )
    assert chunk is not None
    assert isinstance(chunk.content, list)
    assert len(chunk.content) == 1
    block = chunk.content[0]
    assert isinstance(block, dict)
    assert block.get("type") == "thinking"
    assert block.get("thinking") == ""
    assert block.get("signature") == "sig_abc"


def test_thinking_delta_preserves_thinking_field() -> None:
    """A `thinking_delta` with text is unaffected by the empty-thinking fix.

    The trailing empty string from a signature_delta must not clobber
    thinking text already accumulated from earlier thinking_delta chunks.
    """
    from anthropic.types import (
        RawContentBlockDeltaEvent,
        RawContentBlockStartEvent,
        RawContentBlockStopEvent,
        RawMessageStartEvent,
        SignatureDelta,
        ThinkingBlock,
        ThinkingDelta,
    )

    msg = Message(
        id="msg_thinking",
        content=[],
        model=MODEL_NAME,
        role="assistant",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=0),
        type="message",
    )
    events: list = [
        RawMessageStartEvent(message=msg, type="message_start"),
        RawContentBlockStartEvent(
            content_block=ThinkingBlock(thinking="", signature="", type="thinking"),
            index=0,
            type="content_block_start",
        ),
        RawContentBlockDeltaEvent(
            delta=ThinkingDelta(thinking="Let me ", type="thinking_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockDeltaEvent(
            delta=ThinkingDelta(thinking="think.", type="thinking_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockDeltaEvent(
            delta=SignatureDelta(signature="sig_xyz", type="signature_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockStopEvent(index=0, type="content_block_stop"),
    ]

    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    aggregate = _aggregate_anthropic_events(llm, events, coerce_content_to_string=False)
    assert aggregate is not None
    assert isinstance(aggregate.content, list)
    thinking_blocks = [
        b
        for b in aggregate.content
        if isinstance(b, dict) and b.get("type") == "thinking"
    ]
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0]["thinking"] == "Let me think."
    assert thinking_blocks[0]["signature"] == "sig_xyz"


def test_format_messages_backfills_missing_thinking_field() -> None:
    """Replaying a thinking block missing `thinking` must not 400.

    Thinking blocks persisted before the streaming fix can carry a signature
    but no `thinking` key. `_format_messages` must restore the canonical empty
    string so the block round-trips to the API instead of failing with
    ``400 thinking.thinking: Field required``.
    """
    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    # A corrupted block as produced by the pre-fix streaming path: signature
    # present, required `thinking` key absent.
    corrupted = AIMessage(
        content=[{"type": "thinking", "signature": "sig_abc", "index": 0}]
    )
    payload = llm._get_request_payload(
        [HumanMessage("hi"), corrupted, HumanMessage("continue")]
    )
    block = payload["messages"][1]["content"][0]
    assert block["type"] == "thinking"
    assert block["thinking"] == ""
    assert block["signature"] == "sig_abc"


def test_format_messages_preserves_nonempty_thinking_field() -> None:
    """The backfill must not clobber real thinking text on replay."""
    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    msg = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Let me think.", "signature": "sig_xyz"}
        ]
    )
    payload = llm._get_request_payload([HumanMessage("hi"), msg])
    block = payload["messages"][1]["content"][0]
    assert block["thinking"] == "Let me think."
    assert block["signature"] == "sig_xyz"


def test_format_messages_strips_index_from_compaction_block() -> None:
    """Streamed compaction blocks carry `index`, which the API rejects on replay."""
    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    compaction = {"type": "compaction", "content": "Summary.", "index": 0}
    msg = AIMessage(content=[compaction, {"type": "text", "text": "Hi", "index": 1}])
    payload = llm._get_request_payload(
        [HumanMessage("hi"), msg, HumanMessage("continue")]
    )
    assert payload["messages"][1]["content"] == [
        {"type": "compaction", "content": "Summary."},
        {"type": "text", "text": "Hi"},
    ]
    assert compaction["index"] == 0


@pytest.mark.parametrize(
    ("args", "expected_input"),
    [('{"city":', {}), ('{"city":"Paris"}', {"city": "Paris"}), ("[1]", {})],
)
def test_invalid_tool_call_retains_tool_use_for_error_result(
    args: str, expected_input: dict[str, Any]
) -> None:
    tool_call_id = "toolu_invalid"
    ai_message = AIMessage(
        content=[{"type": "text", "text": "Calling tool"}],
        invalid_tool_calls=[{"name": "get_weather", "args": args, "id": tool_call_id}],
    )
    tool_message = ToolMessage(
        "Tool call arguments were malformed.",
        tool_call_id=tool_call_id,
        status="error",
    )

    _, messages = _format_messages(
        [HumanMessage("Check the weather"), ai_message, tool_message],
        model=MODEL_NAME,
    )

    assert messages[1]["content"] == [
        {"type": "text", "text": "Calling tool"},
        {
            "type": "tool_use",
            "name": "get_weather",
            "input": expected_input,
            "id": tool_call_id,
        },
    ]
    assert messages[2]["content"][0]["tool_use_id"] == tool_call_id
    assert messages[2]["content"][0]["is_error"] is True


def test_invalid_tool_call_does_not_duplicate_existing_tool_use() -> None:
    ai_message = AIMessage(
        content=[
            {"type": "tool_use", "name": "get_weather", "input": {}, "id": "toolu_1"}
        ],
        tool_calls=[{"name": "get_weather", "args": {}, "id": "toolu_2"}],
        invalid_tool_calls=[
            {"name": "get_weather", "args": "bad", "id": "toolu_1"},
            {"name": "get_weather", "args": "bad", "id": "toolu_2"},
            {"name": "get_weather", "args": "bad", "id": None},
        ],
    )

    _, messages = _format_messages([ai_message], model=MODEL_NAME)

    assert [block["id"] for block in messages[0]["content"]] == ["toolu_1", "toolu_2"]


def test_v1_invalid_tool_call_retains_tool_use_for_error_result() -> None:
    """An error result must retain its Anthropic tool-use block on replay."""
    tool_call_id = "toolu_invalid"
    invalid_tool_call = {
        "type": "invalid_tool_call",
        "id": tool_call_id,
        "name": "get_weather",
        "args": '{"location":',
        "error": "Failed to parse tool call arguments as JSON",
    }
    ai_message = AIMessage(
        content=[invalid_tool_call],
        invalid_tool_calls=[invalid_tool_call],
        response_metadata={"model_provider": "anthropic", "output_version": "v1"},
    )
    tool_message = ToolMessage(
        "Tool call arguments were malformed.",
        tool_call_id=tool_call_id,
        status="error",
    )
    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]

    payload = llm._get_request_payload(
        [HumanMessage("Check the weather"), ai_message, tool_message]
    )

    assert payload["messages"][1] == {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tool_call_id,
                "name": "get_weather",
                "input": {},
            }
        ],
    }
    assert payload["messages"][2]["content"][0]["tool_use_id"] == tool_call_id
    assert payload["messages"][2]["content"][0]["is_error"] is True


def test_strict_tool_use() -> None:
    model = ChatAnthropic(
        model=MODEL_NAME,  # type: ignore[call-arg]
    )

    def get_weather(location: str, unit: Literal["C", "F"]) -> str:
        """Get the weather at a location."""
        return "75 degrees Fahrenheit."

    model_with_tools = model.bind_tools([get_weather], strict=True)

    tool_definition = model_with_tools.kwargs["tools"][0]  # type: ignore[attr-defined]
    assert tool_definition["strict"] is True


def test_response_format_with_output_config() -> None:
    """Test that response_format is converted to output_config.format."""

    class Person(BaseModel):
        """Person data."""

        name: str
        age: int

    # Test that response_format converts to output_config.format
    model = ChatAnthropic(model=MODEL_NAME)
    payload = model._get_request_payload(
        "Test query",
        response_format=Person.model_json_schema(),
    )
    assert "output_config" in payload
    assert "format" in payload["output_config"]
    assert payload["output_config"]["format"]["type"] == "json_schema"
    assert "schema" in payload["output_config"]["format"]

    # No response_format - output_config should not have format
    model = ChatAnthropic(model=MODEL_NAME)
    payload = model._get_request_payload("Test query")
    if "output_config" in payload:
        assert "format" not in payload["output_config"]


def test_strict_tool_use_payload() -> None:
    """Test that strict tool use property is correctly passed through to payload."""

    def get_weather(location: str) -> str:
        """Get the weather at a location."""
        return "Sunny"

    # Test that strict=True is correctly passed to payload
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    model_with_tools = model.bind_tools([get_weather], strict=True)
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "What's the weather?",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["tools"][0]["strict"] is True

    # Test that strict=False is correctly passed to payload
    model_without_strict = model.bind_tools([get_weather], strict=False)
    payload = model_without_strict._get_request_payload(  # type: ignore[attr-defined]
        "What's the weather?",
        **model_without_strict.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["tools"][0].get("strict") is False


def test_auto_append_betas_for_tool_types() -> None:
    """Test that betas are automatically appended based on tool types."""
    # Test web_fetch_20250910 auto-appends web-fetch-2025-09-10
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    tool = {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 3}
    model_with_tools = model.bind_tools([tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["web-fetch-2025-09-10"]

    # Test code_execution_20250522 auto-appends code-execution-2025-05-22
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    tool = {"type": "code_execution_20250522", "name": "code_execution"}
    model_with_tools = model.bind_tools([tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["code-execution-2025-05-22"]

    # Test memory_20250818 auto-appends context-management-2025-06-27
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    tool = {"type": "memory_20250818", "name": "memory"}
    model_with_tools = model.bind_tools([tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["context-management-2025-06-27"]

    # Test merging with existing betas
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["mcp-client-2025-04-04"],  # type: ignore[call-arg]
    )
    tool = {"type": "web_fetch_20250910", "name": "web_fetch"}
    model_with_tools = model.bind_tools([tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["mcp-client-2025-04-04", "web-fetch-2025-09-10"]

    # Test that it doesn't duplicate existing betas
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["web-fetch-2025-09-10"],  # type: ignore[call-arg]
    )
    tool = {"type": "web_fetch_20250910", "name": "web_fetch"}
    model_with_tools = model.bind_tools([tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["web-fetch-2025-09-10"]

    # Test multiple tools with different beta requirements
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    tools = [
        {"type": "web_fetch_20250910", "name": "web_fetch"},
        {"type": "code_execution_20250522", "name": "code_execution"},
    ]
    model_with_tools = model.bind_tools(tools)
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert set(payload["betas"]) == {
        "web-fetch-2025-09-10",
        "code-execution-2025-05-22",
    }


def test_tool_search_is_builtin_tool() -> None:
    """Test that tool search tools are recognized as built-in tools."""
    # Test regex variant
    regex_tool = {
        "type": "tool_search_tool_regex_20251119",
        "name": "tool_search_tool_regex",
    }
    assert _is_builtin_tool(regex_tool)

    # Test BM25 variant
    bm25_tool = {
        "type": "tool_search_tool_bm25_20251119",
        "name": "tool_search_tool_bm25",
    }
    assert _is_builtin_tool(bm25_tool)

    # Test non-builtin tool
    regular_tool = {
        "name": "get_weather",
        "description": "Get weather",
        "input_schema": {"type": "object", "properties": {}},
    }
    assert not _is_builtin_tool(regular_tool)


def test_advisor_is_builtin_tool() -> None:
    """Test that advisor_ tools are recognized as built-in and pass through bind_tools.

    Regression test for https://github.com/langchain-ai/langchain/issues/38644.
    advisor_20260301 (Anthropic Advisor native tool) was missing from
    _BUILTIN_TOOL_PREFIXES, causing bind_tools() to route it through
    convert_to_anthropic_tool() which crashed with KeyError: 'parameters'.
    """
    advisor_tool = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": MODEL_NAME,
        "max_uses": 3,
        "max_tokens": 1024,
    }
    assert _is_builtin_tool(advisor_tool)

    # bind_tools() must pass the advisor tool through unchanged, not raise KeyError
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    bound = model.bind_tools([advisor_tool])
    payload = bound._get_request_payload(  # type: ignore[attr-defined]
        [HumanMessage("hello")],
        **bound.kwargs,  # type: ignore[attr-defined]
    )
    assert advisor_tool in payload["tools"]
    assert "advisor-tool-2026-03-01" in payload["betas"]


def test_tool_search_beta_headers() -> None:
    """Test that tool search tools auto-append the correct beta headers."""
    # Test regex variant
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    regex_tool = {
        "type": "tool_search_tool_regex_20251119",
        "name": "tool_search_tool_regex",
    }
    model_with_tools = model.bind_tools([regex_tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["advanced-tool-use-2025-11-20"]

    # Test BM25 variant
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    bm25_tool = {
        "type": "tool_search_tool_bm25_20251119",
        "name": "tool_search_tool_bm25",
    }
    model_with_tools = model.bind_tools([bm25_tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == ["advanced-tool-use-2025-11-20"]

    # Test merging with existing betas
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["mcp-client-2025-04-04"],  # type: ignore[call-arg]
    )
    model_with_tools = model.bind_tools([regex_tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert payload["betas"] == [
        "mcp-client-2025-04-04",
        "advanced-tool-use-2025-11-20",
    ]


def test_tool_search_with_deferred_tools() -> None:
    """Test that `defer_loading` works correctly with tool search."""
    llm = ChatAnthropic(
        model="claude-opus-4-5-20251101",  # type: ignore[call-arg]
    )

    # Create tools with defer_loading
    tools = [
        {
            "type": "tool_search_tool_bm25_20251119",
            "name": "tool_search_tool_bm25",
        },
        {
            "name": "calculator",
            "description": "Perform mathematical calculations",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression",
                    },
                },
                "required": ["expression"],
            },
            "defer_loading": True,
        },
    ]

    llm_with_tools = llm.bind_tools(tools)  # type: ignore[arg-type]

    # Verify the payload includes tools with defer_loading
    payload = llm_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **llm_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    # Find the calculator tool in the payload
    calculator_tool = None
    for tool_ in payload["tools"]:
        if isinstance(tool_, dict) and tool_.get("name") == "calculator":
            calculator_tool = tool_
            break

    assert calculator_tool is not None
    assert calculator_tool.get("defer_loading") is True


def test_tool_search_result_formatting() -> None:
    """Test that `tool_result` blocks with `tool_reference` are handled correctly."""
    # Tool search result with tool_reference blocks
    messages = [
        HumanMessage("What tools can help with weather?"),  # type: ignore[misc]
        AIMessage(  # type: ignore[misc]
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_123",
                    "name": "tool_search_tool_regex",
                    "input": {"query": "weather"},
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "srvtoolu_123",
                    "content": [
                        {"type": "tool_reference", "tool_name": "get_weather"},
                        {"type": "tool_reference", "tool_name": "weather_forecast"},
                    ],
                },
            ],
        ),
    ]

    _, formatted = _format_messages(messages, model=MODEL_NAME)

    # Verify the tool_result block is preserved correctly
    assistant_msg = formatted[1]
    assert assistant_msg["role"] == "assistant"

    # Find the tool_result block
    tool_result_block = None
    for block in assistant_msg["content"]:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            tool_result_block = block
            break

    assert tool_result_block is not None
    assert tool_result_block["tool_use_id"] == "srvtoolu_123"
    assert isinstance(tool_result_block["content"], list)
    assert len(tool_result_block["content"]) == 2
    assert tool_result_block["content"][0]["type"] == "tool_reference"
    assert tool_result_block["content"][0]["tool_name"] == "get_weather"
    assert tool_result_block["content"][1]["type"] == "tool_reference"
    assert tool_result_block["content"][1]["tool_name"] == "weather_forecast"


# Regression test for https://github.com/langchain-ai/langchain/issues/37584
def test__format_messages_tool_search_result_drops_streaming_index() -> None:
    """Test that streaming-only indexes are not sent to Anthropic."""
    messages = [
        AIMessage(  # type: ignore[misc]
            [
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "srvtoolu_123",
                    "content": [
                        {"type": "tool_reference", "tool_name": "get_weather"},
                    ],
                    "index": 1,
                },
            ],
        ),
    ]

    _, formatted = _format_messages(messages, model=MODEL_NAME)

    assert formatted[0]["content"][0] == {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_123",
        "content": [
            {"type": "tool_reference", "tool_name": "get_weather"},
        ],
    }


def test_auto_append_betas_for_mcp_servers() -> None:
    """Test that `mcp-client-2025-11-20` beta is automatically appended
    for `mcp_servers`."""
    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    mcp_servers = [
        {
            "type": "url",
            "url": "https://mcp.example.com/mcp",
            "name": "example",
        }
    ]
    payload = model._get_request_payload(
        "Test query",
        mcp_servers=mcp_servers,  # type: ignore[arg-type]
    )
    assert payload["betas"] == ["mcp-client-2025-11-20"]
    assert payload["mcp_servers"] == mcp_servers

    # Test merging with existing betas
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["context-management-2025-06-27"],
    )
    payload = model._get_request_payload(
        "Test query",
        mcp_servers=mcp_servers,  # type: ignore[arg-type]
    )
    assert payload["betas"] == [
        "context-management-2025-06-27",
        "mcp-client-2025-11-20",
    ]

    # Test that it doesn't duplicate if beta already present
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["mcp-client-2025-11-20"],
    )
    payload = model._get_request_payload(
        "Test query",
        mcp_servers=mcp_servers,  # type: ignore[arg-type]
    )
    assert payload["betas"] == ["mcp-client-2025-11-20"]

    # Test with mcp_servers set on model initialization
    model = ChatAnthropic(
        model=MODEL_NAME,
        mcp_servers=mcp_servers,  # type: ignore[arg-type]
    )
    payload = model._get_request_payload("Test query")
    assert payload["betas"] == ["mcp-client-2025-11-20"]
    assert payload["mcp_servers"] == mcp_servers

    # Test with existing betas and mcp_servers on model initialization
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["context-management-2025-06-27"],
        mcp_servers=mcp_servers,  # type: ignore[arg-type]
    )
    payload = model._get_request_payload("Test query")
    assert payload["betas"] == [
        "context-management-2025-06-27",
        "mcp-client-2025-11-20",
    ]

    # Test that beta is not appended when mcp_servers is None
    model = ChatAnthropic(model=MODEL_NAME)
    payload = model._get_request_payload("Test query")
    assert "betas" not in payload or payload["betas"] is None

    # Test combining mcp_servers with tool types that require betas
    model = ChatAnthropic(model=MODEL_NAME)
    tool = {"type": "web_fetch_20250910", "name": "web_fetch"}
    model_with_tools = model.bind_tools([tool])
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "Test query",
        mcp_servers=mcp_servers,
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )
    assert set(payload["betas"]) == {
        "web-fetch-2025-09-10",
        "mcp-client-2025-11-20",
    }


def test_claude_opus_5_profile_supports_structured_output() -> None:
    model = ChatAnthropic(model="claude-opus-5")
    assert model.profile
    assert model.profile["structured_output"] is True
    assert model.profile["max_input_tokens"] == 1_000_000
    assert model.profile["reasoning_effort_levels"] == [
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]


def test_profile() -> None:
    model = ChatAnthropic(model="claude-haiku-4-5-20251001")
    assert model.profile
    assert not model.profile["structured_output"]

    model = ChatAnthropic(model="claude-haiku-4-5")
    assert model.profile
    assert model.profile["structured_output"]
    assert model.profile["tool_calling"]

    # Test overwriting a field
    model.profile["tool_calling"] = False
    assert not model.profile["tool_calling"]

    # Test we didn't mutate
    model = ChatAnthropic(model="claude-haiku-4-5")
    assert model.profile
    assert model.profile["tool_calling"]

    # Test passing in profile
    model = ChatAnthropic(model="claude-haiku-4-5", profile={"tool_calling": False})
    assert model.profile == {"tool_calling": False}


@pytest.mark.parametrize(
    "model_name", ["claude-sonnet-4-5", "claude-sonnet-4-5-20250929"]
)
def test_retired_sonnet_45_has_no_profile(model_name: str) -> None:
    model = ChatAnthropic(model=model_name)
    assert model.profile is None
    assert model.max_tokens == 4096


def test_retired_context_beta_does_not_change_profile() -> None:
    model = ChatAnthropic(model="claude-haiku-4-5", betas=["context-1m-2025-08-07"])
    assert model.profile
    assert model.profile["max_input_tokens"] == 200_000


async def test_model_profile_not_blocking() -> None:
    with blockbuster_ctx():
        model = ChatAnthropic(model="claude-sonnet-5-5")
        _ = model.profile


def test_effort_parameter_validation() -> None:
    """Test that effort parameter is validated correctly.

    The effort parameter is generally available on Claude Opus 4.6 and Opus 4.5.
    """
    # Valid effort values should work
    model = ChatAnthropic(model="claude-opus-4-5-20251101", effort="high")
    assert model.effort == "high"

    model = ChatAnthropic(model="claude-opus-4-5-20251101", effort="medium")
    assert model.effort == "medium"

    model = ChatAnthropic(model="claude-opus-4-5-20251101", effort="low")
    assert model.effort == "low"

    model = ChatAnthropic(model="claude-opus-4-6", effort="max")
    assert model.effort == "max"

    # Invalid effort values should raise ValidationError
    with pytest.raises(ValidationError, match="Input should be"):
        ChatAnthropic(model="claude-opus-4-5-20251101", effort="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "model_kwargs",
    [
        {},
        {"output_config": {}},
        {"effort": "medium"},
        {"reasoning_effort": "low"},
        {"output_config": {"effort": "low"}},
        {"output_config": {"effort": "low"}, "effort": "high"},
        {
            "output_config": {"task_budget": {"type": "tokens", "total": 50000}},
            "reasoning_effort": "high",
        },
    ],
)
def test_effort_in_identifying_params(model_kwargs: dict[str, Any]) -> None:
    """Resolved instance defaults flow into tracing without mutating configuration."""
    model = ChatAnthropic(model=MODEL_NAME, **copy.deepcopy(model_kwargs))
    original_output_config = copy.deepcopy(model.output_config)
    expected = model._get_request_payload("Test query").get("output_config")

    assert (model._identifying_params["output_config"] or None) == expected
    assert (model._get_invocation_params()["output_config"] or None) == expected
    assert model.output_config == original_output_config

    override = {"effort": "low"}
    params = model._get_invocation_params(stop=["stop"], output_config=override)
    assert params["output_config"] == override
    assert params["stop"] == ["stop"]
    assert model.output_config == original_output_config


def test_effort_in_output_config_payload() -> None:
    """Test that effort parameter is properly added to output_config in payload."""
    model = ChatAnthropic(model="claude-opus-4-5-20251101", effort="medium")
    assert model.effort == "medium"

    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "medium"


def test_effort_call_time_kwarg_does_not_warn() -> None:
    """Test that a call-time `effort` kwarg never warns.

    `effort` is a permanent alias for `reasoning_effort`, not a deprecated one --
    it's not being removed, so no warning is expected at construction or call
    time.
    """
    model = ChatAnthropic(model="claude-opus-4-5-20251101")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        payload = model._get_request_payload("Test query", effort="high")

    assert payload["output_config"]["effort"] == "high"


def test_reasoning_effort_does_not_warn() -> None:
    """Test that the non-deprecated `reasoning_effort` field never warns."""
    model = ChatAnthropic(model="claude-opus-4-5-20251101", reasoning_effort="high")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        payload = model._get_request_payload("Test query")

    assert payload["output_config"]["effort"] == "high"


def test_effort_in_output_config() -> None:
    """Test that effort can be specified in `output_config`."""
    # Test valid effort in output_config
    model = ChatAnthropic(
        model="claude-opus-4-5-20251101",
        output_config={"effort": "low"},
    )
    assert model.output_config == {"effort": "low"}
    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "low"


def test_effort_priority() -> None:
    """Test that top-level effort takes precedence over `output_config`."""
    model = ChatAnthropic(
        model="claude-opus-4-5-20251101",
        effort="high",
        output_config={"effort": "low"},
    )

    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "high"


def test_output_config_without_effort() -> None:
    """Test that output_config can be used without effort."""
    # output_config might have other fields in the future
    model = ChatAnthropic(
        model=MODEL_NAME,
        output_config={"some_future_param": "value"},
    )
    payload = model._get_request_payload("Test query")
    assert payload["output_config"] == {"some_future_param": "value"}


def test_reasoning_effort_parameter_validation() -> None:
    """Test that `reasoning_effort` is validated the same as `effort`."""
    model = ChatAnthropic(model="claude-opus-4-5-20251101", reasoning_effort="high")
    assert model.reasoning_effort == "high"

    with pytest.raises(ValidationError, match="Input should be"):
        ChatAnthropic(model="claude-opus-4-5-20251101", reasoning_effort="invalid")  # type: ignore[arg-type]


def test_reasoning_effort_in_output_config_payload() -> None:
    """Test that a construction-time `reasoning_effort` reaches `output_config`."""
    model = ChatAnthropic(model="claude-opus-4-5-20251101", reasoning_effort="medium")

    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "medium"


def test_reasoning_effort_as_call_time_kwarg() -> None:
    """Test that `reasoning_effort` also works as a call-time keyword argument.

    This is the standard `reasoning_effort` param shared across chat model
    integrations, so it must work via `model.invoke(..., reasoning_effort=...)`
    without requiring it to be set on the model instance.
    """
    model = ChatAnthropic(model="claude-opus-4-5-20251101")

    payload = model._get_request_payload("Test query", reasoning_effort="low")

    assert payload["output_config"]["effort"] == "low"
    # Never leaks through as a stray top-level key -- not a real Anthropic field.
    assert "reasoning_effort" not in payload


def test_reasoning_effort_call_time_kwarg_overrides_construction_time() -> None:
    """Test that a call-time `reasoning_effort` overrides the instance default."""
    model = ChatAnthropic(model="claude-opus-4-5-20251101", reasoning_effort="low")

    payload = model._get_request_payload("Test query", reasoning_effort="high")

    assert payload["output_config"]["effort"] == "high"


def test_reasoning_effort_yields_to_effort() -> None:
    """Test that `effort` still takes precedence over `reasoning_effort`.

    `effort` is a `Field(alias="effort")` on `reasoning_effort`, and Pydantic's
    alias-resolution precedence has the alias win when both are supplied.
    """
    model = ChatAnthropic(
        model="claude-opus-4-5-20251101",
        effort="high",
        reasoning_effort="low",
    )

    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "high"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"thinking": {"type": "disabled"}}, r"not supported for claude-fable-5-1"),
        ({"top_k": 1}, r"`top_k` is not supported"),
        ({"top_p": 0.9}, r"`top_p` is not supported"),
        ({"temperature": 0.1}, r"`temperature` is not supported"),
    ],
)
def test_fable_5_1_rejects_unsupported_parameters(
    kwargs: dict[str, object], match: str
) -> None:
    """Fable 5.1 only supports adaptive thinking and default sampling."""
    model = ChatAnthropic(model="claude-fable-5-1", **kwargs)

    with pytest.raises(ValueError, match=match):
        model._get_request_payload("Test query")


def test_fable_5_1_rejects_manual_thinking() -> None:
    """Fable 5.1 does not support manual thinking budgets."""
    model = ChatAnthropic(
        model="claude-fable-5-1",
        thinking={"type": "enabled", "budget_tokens": 1_024},
    )

    with pytest.raises(ValueError, match=r"use adaptive thinking"):
        model._get_request_payload("Test query")


def test_reasoning_effort_defaults_adaptive_thinking() -> None:
    """Test that `reasoning_effort` also defaults `thinking` to adaptive.

    Mirrors the reasoning-effort behavior previously implemented client-side
    (pairing the effort level with adaptive thinking), so the model actually
    reasons harder instead of being told a preference with no active
    reasoning mode to apply it to. Only models whose profile advertises
    `xhigh` (Opus 4.7+, Sonnet 5) accept this `thinking` shape.
    """
    model = ChatAnthropic(model="claude-opus-5", reasoning_effort="low")

    payload = model._get_request_payload("Test query")

    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert payload["output_config"]["effort"] == "low"


def test_reasoning_effort_as_call_time_kwarg_defaults_adaptive_thinking() -> None:
    """Test that a call-time `reasoning_effort` also defaults `thinking`."""
    model = ChatAnthropic(model="claude-opus-4-7")

    payload = model._get_request_payload("Test query", reasoning_effort="high")

    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_reasoning_effort_older_model_does_not_default_thinking() -> None:
    """Older models must not get an adaptive `thinking` default.

    Regression test: Opus 4.5/4.6 support `reasoning_effort` but reject the
    adaptive+summarized `thinking` shape with a 400 from the real API
    ("adaptive thinking is not supported on this model"). Only models whose
    profile declares `xhigh` support should get the `thinking` default.
    """
    model = ChatAnthropic(model="claude-opus-4-5-20251101", reasoning_effort="high")

    payload = model._get_request_payload("Test query")

    assert "thinking" not in payload
    assert payload["output_config"]["effort"] == "high"


def test_reasoning_effort_preserves_explicit_construction_time_thinking() -> None:
    """Test that an explicit `thinking` field is not clobbered by `reasoning_effort`."""
    model = ChatAnthropic(
        model="claude-opus-4-5-20251101",
        reasoning_effort="high",
        thinking={"type": "enabled", "budget_tokens": 10_000},
    )

    payload = model._get_request_payload("Test query")

    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 10_000}


def test_reasoning_effort_preserves_explicit_call_time_thinking() -> None:
    """Test that a call-time `thinking` kwarg is not clobbered by `reasoning_effort`."""
    model = ChatAnthropic(model="claude-opus-4-5-20251101")

    payload = model._get_request_payload(
        "Test query",
        reasoning_effort="high",
        thinking={"type": "disabled"},
    )

    assert payload["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_opus_5_rejects_disabled_thinking_at_high_effort(effort: str) -> None:
    """Opus 5 permits disabled thinking only through `high` effort."""
    model = ChatAnthropic(
        model="claude-opus-5",
        thinking={"type": "disabled"},
        output_config={"effort": effort},
    )

    with pytest.raises(
        ValueError,
        match=r"not supported for claude-opus-5.*set effort to `high` or below",
    ):
        model._get_request_payload("Test query")


def test_opus_5_allows_disabled_thinking_at_high_effort() -> None:
    """Opus 5 accepts disabled thinking at `high` effort."""
    model = ChatAnthropic(
        model="claude-opus-5",
        thinking={"type": "disabled"},
        output_config={"effort": "max"},
    )

    payload = model._get_request_payload("Test query", output_config={"effort": "high"})

    assert payload["thinking"] == {"type": "disabled"}
    assert payload["output_config"]["effort"] == "high"


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_opus_5_rejects_call_time_disabled_thinking_at_high_effort(
    effort: str,
) -> None:
    """Preflight validates call-time effort overrides before message conversion."""
    model = ChatAnthropic(
        model="claude-opus-5",
        thinking={"type": "disabled"},
    )

    with pytest.raises(ValueError, match=r"not supported for claude-opus-5"):
        model._get_request_payload("Test query", output_config={"effort": effort})


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_opus_5_rejects_manual_thinking_at_all_effort_levels(effort: str) -> None:
    """Opus 5 does not support manual extended thinking."""
    model = ChatAnthropic(
        model="claude-opus-5",
        thinking={"type": "enabled", "budget_tokens": 1_024},
        output_config={"effort": effort},
    )

    with pytest.raises(ValueError, match=r"use adaptive thinking"):
        model._get_request_payload("Test query")


_CLAUDE_5_6_MODELS = ["claude-opus-5-6", "claude-sonnet-5-6"]


@pytest.mark.parametrize("model", _CLAUDE_5_6_MODELS)
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_claude_5_6_rejects_disabled_thinking_at_all_effort_levels(
    model: str, effort: str
) -> None:
    """Opus 5.6 and Sonnet 5.6 can't turn thinking off at any effort level."""
    llm = ChatAnthropic(
        model=model,
        thinking={"type": "disabled"},
        output_config={"effort": effort},
    )

    with pytest.raises(ValueError, match=rf"not supported for {model}"):
        llm._get_request_payload("Test query")


@pytest.mark.parametrize("model", _CLAUDE_5_6_MODELS)
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"thinking": {"type": "enabled", "budget_tokens": 1_024}}, "adaptive"),
        ({"top_k": 1}, r"`top_k` is not supported"),
        ({"top_p": 0.9}, r"`top_p` is not supported"),
        ({"temperature": 0.1}, r"`temperature` is not supported"),
    ],
)
def test_claude_5_6_rejects_unsupported_parameters(
    model: str, kwargs: dict[str, object], match: str
) -> None:
    """Opus 5.6 and Sonnet 5.6 take adaptive thinking and default sampling only."""
    llm = ChatAnthropic(model=model, **kwargs)

    with pytest.raises(ValueError, match=match):
        llm._get_request_payload("Test query")


@pytest.mark.parametrize("model", _CLAUDE_5_6_MODELS)
def test_claude_5_6_strips_default_sampling_params(model: str) -> None:
    """Default sampling values are dropped, since the API rejects the fields."""
    llm = ChatAnthropic(model=model, temperature=1, top_p=1)

    payload = llm._get_request_payload("Test query")

    assert "temperature" not in payload
    assert "top_p" not in payload
    assert "thinking" not in payload


@pytest.mark.parametrize("model", _CLAUDE_5_6_MODELS)
def test_claude_5_6_profile(model: str) -> None:
    """Profiles give the 128K output default and the `medium` effort default."""
    llm = ChatAnthropic(model=model)

    assert llm.max_tokens == 128_000
    assert llm.profile
    assert llm.profile["max_input_tokens"] == 1_000_000
    assert llm.profile["structured_output"] is True
    assert llm.profile["tool_choice"] is False
    assert llm.profile["reasoning_effort_default"] == "medium"


def test_effort_also_defaults_adaptive_thinking() -> None:
    """Test that `effort` composes with the adaptive-thinking default too.

    `effort` is a pure alias for `reasoning_effort` (`Field(alias="effort")`),
    so they behave identically -- including triggering the adaptive `thinking`
    default on `xhigh`-capable models. There's no separate "narrower" behavior
    for `effort` anymore, since it's not a separate value.
    """
    model = ChatAnthropic(model="claude-opus-4-7", effort="high")

    payload = model._get_request_payload("Test query")

    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_effort_older_model_does_not_default_thinking() -> None:
    """Test that `effort` on a non-`xhigh` model still doesn't default `thinking`.

    Gated on model support (via the model's profile), not on which field name
    was used to set the effort level.
    """
    model = ChatAnthropic(model="claude-opus-4-5-20251101", effort="high")

    payload = model._get_request_payload("Test query")

    assert "thinking" not in payload


def test_extras_with_defer_loading() -> None:
    """Test that extras with `defer_loading` are merged into tool definitions."""

    @tool(extras={"defer_loading": True})
    def get_weather(location: str) -> str:
        """Get weather for a location."""
        return f"Weather in {location}"

    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    model_with_tools = model.bind_tools([get_weather])

    # Get the payload to check if defer_loading was merged
    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    # Find the get_weather tool in the payload
    weather_tool = None
    for tool_def in payload["tools"]:
        if isinstance(tool_def, dict) and tool_def.get("name") == "get_weather":
            weather_tool = tool_def
            break

    assert weather_tool is not None
    assert weather_tool.get("defer_loading") is True


def test_extras_with_cache_control() -> None:
    """Test that extras with `cache_control` are merged into tool definitions."""

    @tool(extras={"cache_control": {"type": "ephemeral"}})
    def search_files(query: str) -> str:
        """Search files."""
        return f"Results for {query}"

    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    model_with_tools = model.bind_tools([search_files])

    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    search_tool = None
    for tool_def in payload["tools"]:
        if isinstance(tool_def, dict) and tool_def.get("name") == "search_files":
            search_tool = tool_def
            break

    assert search_tool is not None
    assert search_tool.get("cache_control") == {"type": "ephemeral"}


def test_extras_with_fine_grained_streaming() -> None:
    @tool(extras={"eager_input_streaming": True})
    def tell_story(story: str) -> None:
        """Tell a story."""

    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    model_with_tools = model.bind_tools([tell_story])

    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    tell_story_tool = None
    for tool_def in payload["tools"]:
        if isinstance(tool_def, dict) and tool_def.get("name") == "tell_story":
            tell_story_tool = tool_def
            break

    assert tell_story_tool is not None
    assert tell_story_tool.get("eager_input_streaming") is True


def test_extras_with_input_examples() -> None:
    """Test that extras with `input_examples` are merged into tool definitions."""

    @tool(
        extras={
            "input_examples": [
                {"location": "San Francisco, CA", "unit": "fahrenheit"},
                {"location": "Tokyo, Japan", "unit": "celsius"},
            ]
        }
    )
    def get_weather(location: str, unit: str = "fahrenheit") -> str:
        """Get weather for a location."""
        return f"Weather in {location}"

    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    model_with_tools = model.bind_tools([get_weather])

    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    weather_tool = None
    for tool_def in payload["tools"]:
        if isinstance(tool_def, dict) and tool_def.get("name") == "get_weather":
            weather_tool = tool_def
            break

    assert weather_tool is not None
    assert "input_examples" in weather_tool
    assert len(weather_tool["input_examples"]) == 2
    assert weather_tool["input_examples"][0] == {
        "location": "San Francisco, CA",
        "unit": "fahrenheit",
    }

    # Beta header is required
    assert "betas" in payload
    assert "advanced-tool-use-2025-11-20" in payload["betas"]


def test_extras_with_multiple_fields() -> None:
    """Test that multiple extra fields can be specified together."""

    @tool(
        extras={
            "defer_loading": True,
            "cache_control": {"type": "ephemeral"},
            "input_examples": [{"query": "python files"}],
        }
    )
    def search_code(query: str) -> str:
        """Search code."""
        return f"Code for {query}"

    model = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    model_with_tools = model.bind_tools([search_code])

    payload = model_with_tools._get_request_payload(  # type: ignore[attr-defined]
        "test",
        **model_with_tools.kwargs,  # type: ignore[attr-defined]
    )

    tool_def = None
    for t in payload["tools"]:
        if isinstance(t, dict) and t.get("name") == "search_code":
            tool_def = t
            break

    assert tool_def is not None
    assert tool_def.get("defer_loading") is True
    assert tool_def.get("cache_control") == {"type": "ephemeral"}
    assert "input_examples" in tool_def


@pytest.mark.parametrize("block_type", ["reasoning", "function_call"])
def test__format_messages_filters_non_anthropic_blocks(block_type: str) -> None:
    """Test that reasoning/function_call blocks are filtered for non-anthropic."""
    block = {"type": block_type, "other": "foo"}
    human = HumanMessage("hi")  # type: ignore[misc]
    ai = AIMessage(  # type: ignore[misc]
        content=[block, {"type": "text", "text": "hello"}],
        response_metadata={"model_provider": "openai"},
    )
    _, msgs = _format_messages([human, ai], model=MODEL_NAME)
    assert msgs[1]["content"] == [{"type": "text", "text": "hello"}]

    ai_anthropic = AIMessage(  # type: ignore[misc]
        content=[block, {"type": "text", "text": "hello"}],
        response_metadata={"model_provider": "anthropic"},
    )
    _, msgs = _format_messages([human, ai_anthropic], model=MODEL_NAME)
    assert any(b["type"] == block_type for b in msgs[1]["content"])


def test__format_messages_trailing_whitespace() -> None:
    """Test that trailing whitespace is trimmed from the final assistant message."""
    human = HumanMessage("foo")  # type: ignore[misc]

    # Test string content
    ai_string = AIMessage("thought ")  # type: ignore[misc]
    _, anthropic_messages = _format_messages([human, ai_string], model=MODEL_NAME)
    assert anthropic_messages[-1]["content"] == "thought"

    # Test list content
    ai_list = AIMessage([{"type": "text", "text": "thought "}])  # type: ignore[misc]
    _, anthropic_messages = _format_messages([human, ai_list], model=MODEL_NAME)
    assert anthropic_messages[-1]["content"][0]["text"] == "thought"  # type: ignore[index]

    # Test that intermediate messages are NOT trimmed
    ai_intermediate = AIMessage("thought ")  # type: ignore[misc]
    _, anthropic_messages = _format_messages(
        [human, ai_intermediate, human], model=MODEL_NAME
    )
    assert anthropic_messages[1]["content"] == "thought "


# Test fixtures for context overflow error tests
_CONTEXT_OVERFLOW_BAD_REQUEST_ERROR = anthropic.BadRequestError(
    message="prompt is too long: 209752 tokens > 200000 maximum",
    response=MagicMock(status_code=400),
    body={
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "prompt is too long: 209752 tokens > 200000 maximum",
        },
    },
)


@pytest.mark.parametrize(
    ("status_code", "sdk_error_type", "model_error_type", "is_retryable"),
    [
        (400, anthropic.BadRequestError, ModelInvalidRequestError, False),
        (401, anthropic.AuthenticationError, ModelAuthenticationError, False),
        (403, anthropic.PermissionDeniedError, ModelPermissionDeniedError, False),
        (404, anthropic.NotFoundError, ModelNotFoundError, False),
        (429, anthropic.RateLimitError, ModelRateLimitError, True),
        (500, anthropic.InternalServerError, ModelAPIError, True),
        (529, anthropic.OverloadedError, ModelAPIError, True),
    ],
)
def test_anthropic_error_classification(
    status_code: int,
    sdk_error_type: type[anthropic.APIStatusError],
    model_error_type: type[ModelError],
    *,
    is_retryable: bool,
) -> None:
    """Provider errors are raised as both the SDK type and the LangChain type."""
    llm = ChatAnthropic(model=MODEL_NAME)
    sdk_error = sdk_error_type(
        "model request failed",
        response=MagicMock(status_code=status_code),
        body=None,
    )

    with (  # noqa: PT012
        patch.object(llm._client.messages.with_raw_response, "create") as mock_create,
        pytest.raises(sdk_error_type) as exc_info,
    ):
        mock_create.side_effect = sdk_error
        llm.invoke([HumanMessage(content="test")])

    assert isinstance(exc_info.value, model_error_type)
    assert exc_info.value.is_retryable is is_retryable


def test_anthropic_transport_error_classification() -> None:
    """Timeout and connection failures are classified without a status code."""
    llm = ChatAnthropic(model=MODEL_NAME)
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    for sdk_error, model_error_type in (
        (anthropic.APITimeoutError(request), ModelTimeoutError),
        (anthropic.APIConnectionError(request=request), ModelConnectionError),
    ):
        with (  # noqa: PT012
            patch.object(
                llm._client.messages.with_raw_response, "create"
            ) as mock_create,
            pytest.raises(type(sdk_error)) as exc_info,
        ):
            mock_create.side_effect = sdk_error
            llm.invoke([HumanMessage(content="test")])

        assert isinstance(exc_info.value, model_error_type)
        assert exc_info.value.is_retryable is True


def test_context_overflow_error_invoke_sync() -> None:
    """Test context overflow error on invoke (sync)."""
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(llm._client.messages.with_raw_response, "create") as mock_create,
        pytest.raises(ContextOverflowError) as exc_info,
    ):
        mock_create.side_effect = _CONTEXT_OVERFLOW_BAD_REQUEST_ERROR
        llm.invoke([HumanMessage(content="test")])

    assert "prompt is too long" in str(exc_info.value)


async def test_context_overflow_error_invoke_async() -> None:
    """Test context overflow error on invoke (async)."""
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(
            llm._async_client.messages.with_raw_response, "create"
        ) as mock_create,
        pytest.raises(ContextOverflowError) as exc_info,
    ):
        mock_create.side_effect = _CONTEXT_OVERFLOW_BAD_REQUEST_ERROR
        await llm.ainvoke([HumanMessage(content="test")])

    assert "prompt is too long" in str(exc_info.value)


def test_context_overflow_error_stream_sync() -> None:
    """Test context overflow error on stream (sync)."""
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(llm._client.messages.with_raw_response, "create") as mock_create,
        pytest.raises(ContextOverflowError) as exc_info,
    ):
        mock_create.side_effect = _CONTEXT_OVERFLOW_BAD_REQUEST_ERROR
        list(llm.stream([HumanMessage(content="test")]))

    assert "prompt is too long" in str(exc_info.value)


async def test_context_overflow_error_stream_async() -> None:
    """Test context overflow error on stream (async)."""
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(
            llm._async_client.messages.with_raw_response, "create"
        ) as mock_create,
        pytest.raises(ContextOverflowError) as exc_info,
    ):
        mock_create.side_effect = _CONTEXT_OVERFLOW_BAD_REQUEST_ERROR
        async for _ in llm.astream([HumanMessage(content="test")]):
            pass

    assert "prompt is too long" in str(exc_info.value)


def test_context_overflow_error_backwards_compatibility() -> None:
    """Test that ContextOverflowError can be caught as BadRequestError."""
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(llm._client.messages.with_raw_response, "create") as mock_create,
        pytest.raises(anthropic.BadRequestError) as exc_info,
    ):
        mock_create.side_effect = _CONTEXT_OVERFLOW_BAD_REQUEST_ERROR
        llm.invoke([HumanMessage(content="test")])

    # Verify it's both types (multiple inheritance)
    assert isinstance(exc_info.value, anthropic.BadRequestError)
    assert isinstance(exc_info.value, ContextOverflowError)


def test_bind_tools_drops_forced_tool_choice_when_thinking_enabled() -> None:
    """Regression test for https://github.com/langchain-ai/langchain/issues/35539.

    Anthropic API rejects forced tool_choice when thinking is enabled:
    "Thinking may not be enabled when tool_choice forces tool use."
    bind_tools should drop forced tool_choice and warn.
    """
    chat_model = ChatAnthropic(
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
        thinking={"type": "enabled", "budget_tokens": 5000},
    )

    # tool_choice="any" should be dropped with warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1
    assert "thinking is enabled" in str(w[0].message)

    # tool_choice="auto" should NOT be dropped (auto is allowed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast("RunnableBinding", result).kwargs["tool_choice"] == {"type": "auto"}
    assert len(w) == 0

    # tool_choice=specific tool name should be dropped with warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools([GetWeather], tool_choice="GetWeather")
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1

    # tool_choice=dict with type "tool" should be dropped with warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools(
            [GetWeather],
            tool_choice={"type": "tool", "name": "GetWeather"},
        )
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1

    # tool_choice=dict with type "any" should also be dropped
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools(
            [GetWeather],
            tool_choice={"type": "any"},
        )
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1


@pytest.mark.parametrize(
    "thinking",
    [
        pytest.param({"type": "enabled", "budget_tokens": 5000}, id="enabled"),
        pytest.param({"type": "adaptive"}, id="adaptive"),
    ],
)
def test_bind_tools_drops_forced_choice_for_filtered_tool_when_thinking_enabled(
    thinking: dict[str, Any],
) -> None:
    """Thinking takes precedence over forced-choice validation.

    Thinking discards a forced `tool_choice` before the request is sent, so the
    choice need not survive filtering. A usable tool must remain, though --
    otherwise the all-tools-dropped guard applies regardless of thinking.
    """
    chat_model = ChatAnthropic(
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
        thinking=thinking,
    )
    unsupported_tool = {
        "name": "unsupported_tool",
        "description": "A tool with an unsupported root schema composition.",
        "input_schema": {"oneOf": [{"type": "string"}, {"type": "number"}]},
    }

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools(
            [_plain_tool("search"), unsupported_tool],
            tool_choice="unsupported_tool",
        )

    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert [t["name"] for t in cast("RunnableBinding", result).kwargs["tools"]] == [
        "search"
    ]
    assert len(w) == 2
    assert "unsupported_tool" in str(w[0].message)
    assert "thinking is enabled" in str(w[1].message)


def test_bind_tools_drops_forced_tool_choice_when_adaptive_thinking() -> None:
    """Adaptive thinking has the same forced tool_choice restriction as enabled."""
    chat_model = ChatAnthropic(
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
        thinking={"type": "adaptive"},
    )

    # tool_choice="any" should be dropped with warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1
    assert "thinking is enabled" in str(w[0].message)

    # tool_choice="auto" should NOT be dropped (auto is allowed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools([GetWeather], tool_choice="auto")
    assert cast("RunnableBinding", result).kwargs["tool_choice"] == {"type": "auto"}
    assert len(w) == 0

    # tool_choice=specific tool name should be dropped with warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools([GetWeather], tool_choice="GetWeather")
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1

    # tool_choice=dict with type "tool" should be dropped with warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools(
            [GetWeather],
            tool_choice={"type": "tool", "name": "GetWeather"},
        )
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1

    # tool_choice=dict with type "any" should also be dropped
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = chat_model.bind_tools(
            [GetWeather],
            tool_choice={"type": "any"},
        )
    assert "tool_choice" not in cast("RunnableBinding", result).kwargs
    assert len(w) == 1


def test_bind_tools_keeps_forced_tool_choice_when_thinking_disabled() -> None:
    """When thinking is not enabled, forced tool_choice should pass through."""
    chat_model = ChatAnthropic(
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
    )

    # No thinking — tool_choice="any" should pass through
    result = chat_model.bind_tools([GetWeather], tool_choice="any")
    assert cast("RunnableBinding", result).kwargs["tool_choice"] == {"type": "any"}

    # Thinking explicitly None
    chat_model_none = ChatAnthropic(
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
        thinking=None,
    )
    result = chat_model_none.bind_tools([GetWeather], tool_choice="any")
    assert cast("RunnableBinding", result).kwargs["tool_choice"] == {"type": "any"}

    # Thinking explicitly disabled — should NOT drop tool_choice
    chat_model_disabled = ChatAnthropic(
        model=MODEL_NAME,
        anthropic_api_key="secret-api-key",
        thinking={"type": "disabled"},
    )
    result = chat_model_disabled.bind_tools([GetWeather], tool_choice="any")
    assert cast("RunnableBinding", result).kwargs["tool_choice"] == {"type": "any"}


def test_thinking_in_params_recognizes_adaptive() -> None:
    """_thinking_in_params should recognize both enabled and adaptive types."""
    assert _thinking_in_params({"thinking": {"type": "enabled", "budget_tokens": 5000}})
    assert _thinking_in_params({"thinking": {"type": "adaptive"}})
    assert not _thinking_in_params({"thinking": {"type": "disabled"}})
    assert not _thinking_in_params({"thinking": {}})
    assert not _thinking_in_params({})


def test_effort_xhigh() -> None:
    """Test that xhigh effort level is accepted and lands in output_config."""
    model = ChatAnthropic(model="claude-opus-4-6", effort="xhigh")
    assert model.effort == "xhigh"
    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "xhigh"


def test_output_config_top_level_field() -> None:
    """Test that output_config is a top-level field, not model_kwargs."""
    model = ChatAnthropic(
        model=MODEL_NAME,
        output_config={
            "effort": "low",
            "task_budget": {"type": "tokens", "total": 50000},
        },
    )
    assert model.output_config == {
        "effort": "low",
        "task_budget": {"type": "tokens", "total": 50000},
    }
    assert "output_config" not in model.model_kwargs

    payload = model._get_request_payload("Test query")
    assert payload["output_config"]["effort"] == "low"
    assert payload["output_config"]["task_budget"] == {"type": "tokens", "total": 50000}


def test_output_config_merged_with_kwargs() -> None:
    """Test that call-time output_config overrides field-level output_config."""
    model = ChatAnthropic(
        model=MODEL_NAME,
        output_config={"effort": "low"},
    )
    payload = model._get_request_payload(
        "Test query",
        output_config={
            "effort": "high",
            "task_budget": {"type": "tokens", "total": 50000},
        },
    )
    # Call-time kwargs override field-level
    assert payload["output_config"]["effort"] == "high"
    assert payload["output_config"]["task_budget"] == {"type": "tokens", "total": 50000}


def test_task_budget_auto_appends_beta() -> None:
    """Test that task_budget in output_config triggers beta header."""
    model = ChatAnthropic(
        model=MODEL_NAME,
        output_config={"task_budget": {"type": "tokens", "total": 128000}},
    )
    payload = model._get_request_payload("Test query")
    assert "betas" in payload
    assert "task-budgets-2026-03-13" in payload["betas"]


def test_task_budget_beta_not_duplicated() -> None:
    """Test that task_budget beta is not duplicated if already present."""
    model = ChatAnthropic(
        model=MODEL_NAME,
        betas=["task-budgets-2026-03-13"],
        output_config={"task_budget": {"type": "tokens", "total": 128000}},
    )
    payload = model._get_request_payload("Test query")
    assert payload["betas"].count("task-budgets-2026-03-13") == 1


def test_no_task_budget_no_beta() -> None:
    """Test that task_budget beta is not added when no task_budget is set."""
    model = ChatAnthropic(model=MODEL_NAME, output_config={"effort": "high"})
    payload = model._get_request_payload("Test query")
    betas = payload.get("betas")
    if betas:
        assert "task-budgets-2026-03-13" not in betas


_MID_CONVERSATION_TOOL_CHANGES_BETA = "mid-conversation-tool-changes-2026-07-01"
_INLINE_TOOLS_BETA = "inline-tools-2026-09-15"
_INLINE_TOOL_ADDITION_BLOCK = {
    "type": "tool_addition",
    "tool": {
        "type": "tool_definition",
        "definition": {
            "name": "db_query",
            "description": "Run a read-only query.",
            "input_schema": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
}


def _tool_change_conversation() -> list[BaseMessage]:
    return [
        HumanMessage("Review foo()"),
        SystemMessage([_TOOL_REMOVAL_BLOCK]),
        AIMessage("Looks fine."),
    ]


def test_tool_change_block_auto_appends_beta() -> None:
    """A tool-change block that reaches the wire enables the beta."""
    model = ChatAnthropic(model=MID_CONVERSATION_SYSTEM_MODEL)
    payload = model._get_request_payload(_tool_change_conversation())
    assert payload["betas"] == [_MID_CONVERSATION_TOOL_CHANGES_BETA]


def test_tool_change_block_beta_not_duplicated() -> None:
    """The tool-change beta is appended at most once."""
    model = ChatAnthropic(
        model=MID_CONVERSATION_SYSTEM_MODEL,
        betas=[_MID_CONVERSATION_TOOL_CHANGES_BETA],
    )
    payload = model._get_request_payload(_tool_change_conversation())
    assert payload["betas"].count(_MID_CONVERSATION_TOOL_CHANGES_BETA) == 1


@pytest.mark.parametrize("spelling", ["bare", "non_standard"])
def test_inline_tool_definition_auto_appends_beta(spelling: str) -> None:
    """Inline definitions use their beta and preserve the native wire payload."""
    block = (
        _INLINE_TOOL_ADDITION_BLOCK
        if spelling == "bare"
        else {"type": "non_standard", "value": _INLINE_TOOL_ADDITION_BLOCK}
    )
    model = ChatAnthropic(model="claude-opus-5-5")
    payload = model._get_request_payload(
        [HumanMessage("Review data"), SystemMessage([block])]
    )
    assert payload["messages"][-1]["content"] == [_INLINE_TOOL_ADDITION_BLOCK]
    assert payload["betas"] == [_INLINE_TOOLS_BETA]


def test_inline_tool_definition_supersedes_reference_beta() -> None:
    """One inline beta covers mixed inline and reference-based changes."""
    model = ChatAnthropic(model="claude-opus-5-5")
    payload = model._get_request_payload(
        [
            HumanMessage("Review data"),
            SystemMessage([_TOOL_REMOVAL_BLOCK, _INLINE_TOOL_ADDITION_BLOCK]),
        ]
    )
    assert payload["betas"] == [_INLINE_TOOLS_BETA]


def test_explicit_inline_beta_covers_reference_tool_change() -> None:
    """An explicit inline beta prevents inference of the older reference beta."""
    model = ChatAnthropic(
        model="claude-opus-5-5",
        betas=[_INLINE_TOOLS_BETA],
    )
    payload = model._get_request_payload(_tool_change_conversation())
    assert payload["betas"] == [_INLINE_TOOLS_BETA]


@pytest.mark.parametrize(
    "betas",
    [
        [_INLINE_TOOLS_BETA],
        [_MID_CONVERSATION_TOOL_CHANGES_BETA, _INLINE_TOOLS_BETA],
    ],
)
def test_inline_tool_beta_preserved_without_duplication(betas: list[str]) -> None:
    """Explicit beta order is preserved and inline beta is not duplicated."""
    model = ChatAnthropic(model="claude-opus-5-5", betas=betas)
    payload = model._get_request_payload(
        [HumanMessage("Review data"), SystemMessage([_INLINE_TOOL_ADDITION_BLOCK])]
    )
    assert payload["betas"] == betas
    assert payload["betas"].count(_INLINE_TOOLS_BETA) == 1


def test_system_stripped_to_empty_omits_system_field() -> None:
    """An empty block array carries no instructions, so it is not sent."""
    model = ChatAnthropic(model=MODEL_NAME)
    with pytest.warns(UserWarning, match="Tool-change block"):
        payload = model._get_request_payload(_tool_change_conversation())
    assert "system" not in payload


def test_no_tool_change_block_no_beta() -> None:
    """A conversation without tool-change blocks does not enable the beta."""
    model = ChatAnthropic(model=MID_CONVERSATION_SYSTEM_MODEL)
    payload = model._get_request_payload(
        [
            HumanMessage("Review foo()"),
            SystemMessage("Be concise."),
            AIMessage("Looks fine."),
        ],
    )
    assert _MID_CONVERSATION_TOOL_CHANGES_BETA not in (payload.get("betas") or [])


def test_stripped_tool_change_block_no_beta() -> None:
    """A tool-change block narrowed away on an unsupported model enables nothing."""
    model = ChatAnthropic(model=MODEL_NAME)
    with pytest.warns(UserWarning, match="Tool-change block"):
        payload = model._get_request_payload(_tool_change_conversation())
    assert _MID_CONVERSATION_TOOL_CHANGES_BETA not in (payload.get("betas") or [])


def test_anthropic_stream_events_v3_lifecycle() -> None:
    """Validate lifecycle events across a thinking + text + tool_use stream.

    Anthropic emits raw `content_block_start` / `content_block_delta` /
    `content_block_stop` events with integer `index` fields, interleaved
    with `message_start` and `message_delta`. This test threads a
    realistic event sequence through `_stream` via a mocked raw client
    and asserts that `stream_events(version="v3")` produces a spec-conformant
    event stream: paired start/finish per block, no interleaving, sequential
    `uint` wire indices.
    """
    from unittest.mock import patch

    from anthropic.types import (
        InputJSONDelta,
        RawContentBlockDeltaEvent,
        RawContentBlockStartEvent,
        RawContentBlockStopEvent,
        RawMessageDeltaEvent,
        RawMessageStartEvent,
        RawMessageStopEvent,
        TextDelta,
        ThinkingBlock,
        ThinkingDelta,
        ToolUseBlock,
    )
    from anthropic.types.raw_message_delta_event import Delta as RawMessageDelta
    from anthropic.types.raw_message_delta_event import (
        MessageDeltaUsage as RawMessageDeltaUsage,
    )
    from langchain_tests.utils.stream_lifecycle import assert_valid_event_stream

    msg = Message(
        id="msg_1",
        content=[],
        model=MODEL_NAME,
        role="assistant",
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=0),
        type="message",
    )

    events = [
        RawMessageStartEvent(message=msg, type="message_start"),
        # thinking block (index=0)
        RawContentBlockStartEvent(
            content_block=ThinkingBlock(signature="", thinking="", type="thinking"),
            index=0,
            type="content_block_start",
        ),
        RawContentBlockDeltaEvent(
            delta=ThinkingDelta(thinking="Let me ", type="thinking_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockDeltaEvent(
            delta=ThinkingDelta(thinking="think.", type="thinking_delta"),
            index=0,
            type="content_block_delta",
        ),
        RawContentBlockStopEvent(index=0, type="content_block_stop"),
        # text block (index=1)
        RawContentBlockStartEvent(
            content_block=TextBlock(text="", type="text"),
            index=1,
            type="content_block_start",
        ),
        RawContentBlockDeltaEvent(
            delta=TextDelta(text="The answer ", type="text_delta"),
            index=1,
            type="content_block_delta",
        ),
        RawContentBlockDeltaEvent(
            delta=TextDelta(text="is 42.", type="text_delta"),
            index=1,
            type="content_block_delta",
        ),
        RawContentBlockStopEvent(index=1, type="content_block_stop"),
        # tool_use block (index=2)
        RawContentBlockStartEvent(
            content_block=ToolUseBlock(
                id="toolu_1",
                input={},
                name="search",
                type="tool_use",
            ),
            index=2,
            type="content_block_start",
        ),
        RawContentBlockDeltaEvent(
            delta=InputJSONDelta(partial_json='{"q":', type="input_json_delta"),
            index=2,
            type="content_block_delta",
        ),
        RawContentBlockDeltaEvent(
            delta=InputJSONDelta(partial_json=' "weather"}', type="input_json_delta"),
            index=2,
            type="content_block_delta",
        ),
        RawContentBlockStopEvent(index=2, type="content_block_stop"),
        # message_delta with final usage and stop_reason
        RawMessageDeltaEvent(
            delta=RawMessageDelta(stop_reason="tool_use", stop_sequence=None),
            type="message_delta",
            usage=RawMessageDeltaUsage(
                output_tokens=50,
                input_tokens=10,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        ),
        RawMessageStopEvent(type="message_stop"),
    ]

    # Enable thinking so `coerce_content_to_string=False` in `_stream`,
    # which gives every content block an integer `index` field — the
    # structured path the protocol bridge actually exercises.  Default
    # (no tools / thinking / documents) coerces text to a plain string,
    # which strips indices and is a separate code path not covered here.
    llm = ChatAnthropic(
        model=MODEL_NAME,
        thinking={"type": "enabled", "budget_tokens": 1024},
    )

    def mock_create(_payload: Any) -> Any:
        return SimpleNamespace(parse=lambda: events)

    with patch.object(llm, "_create", mock_create):
        stream_events = list(llm.stream_events("Test query", version="v3"))

    assert_valid_event_stream(stream_events)

    finishes = [e for e in stream_events if e["event"] == "content-block-finish"]
    types = [f["content"]["type"] for f in finishes]
    assert types == ["reasoning", "text", "tool_call"]

    wire_indices = [f["index"] for f in finishes]
    assert wire_indices == [0, 1, 2]

    # Content accumulation reaches content-block-finish intact.
    reasoning_block = cast("dict[str, Any]", finishes[0]["content"])
    text_block = cast("dict[str, Any]", finishes[1]["content"])
    tool_block = cast("dict[str, Any]", finishes[2]["content"])
    assert reasoning_block["reasoning"] == "Let me think."
    assert text_block["text"] == "The answer is 42."
    assert tool_block["args"] == {"q": "weather"}
    assert tool_block["name"] == "search"

    # message-finish carries the tool_use stop reason inside metadata
    # (protocol 0.0.9 moved the finish reason off the top-level event
    # and into `metadata`, where the bridge deposits the provider's raw
    # `stop_reason` alongside other response metadata).
    message_finish = cast("dict[str, Any]", stream_events[-1])
    assert message_finish["event"] == "message-finish"
    assert message_finish["metadata"]["stop_reason"] == "tool_use"


def test_langsmith_gateway_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")
    assert llm.anthropic_api_url == "https://gateway.smith.langchain.com/anthropic"


def test_langsmith_gateway_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "false")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")
    assert llm.anthropic_api_url == "https://api.anthropic.com"


def test_langsmith_gateway_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")
    assert llm.anthropic_api_url == "https://api.anthropic.com"


def test_langsmith_gateway_custom_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "https://my-gateway.example.com/")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")
    assert llm.anthropic_api_url == "https://my-gateway.example.com/anthropic"


def test_langsmith_gateway_provider_env_overrides_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    llm = ChatAnthropic(model=MODEL_NAME, api_key="test")
    assert llm.anthropic_api_url == "https://api.anthropic.com"


def test_langsmith_gateway_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.anthropic_api_key.get_secret_value() == "gateway-key"


def test_langsmith_gateway_api_key_not_used_without_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "provider-key")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.anthropic_api_key.get_secret_value() == "provider-key"


def test_langsmith_gateway_api_key_overrides_provider_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "provider-key")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.anthropic_api_key.get_secret_value() == "gateway-key"


def test_langsmith_gateway_provider_base_url_uses_provider_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Base URL overridden away from the gateway -> provider key wins over the
    # gateway key, even though the gateway is enabled.
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "provider-key")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    llm = ChatAnthropic(model=MODEL_NAME)
    assert llm.anthropic_api_url == "https://api.anthropic.com"
    assert llm.anthropic_api_key.get_secret_value() == "provider-key"


_MISSING_CREDENTIALS_TYPE_ERROR = TypeError(
    "Could not resolve authentication method. Expected one of api_key, "
    "auth_token, or credentials to be set. Or for one of the `X-Api-Key` or "
    "`Authorization` headers to be explicitly omitted"
)


def _clear_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY", raising=False)
    monkeypatch.delenv("LANGSMITH_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)


def test_missing_credentials_error_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing credentials raise a `TypeError` with LangChain guidance."""
    _clear_auth_env(monkeypatch)
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(llm._client.messages.with_raw_response, "create") as mock_create,
        pytest.raises(TypeError, match="ANTHROPIC_API_KEY") as exc_info,
    ):
        mock_create.side_effect = _MISSING_CREDENTIALS_TYPE_ERROR
        llm.invoke([HumanMessage(content="test")])

    assert exc_info.value.__cause__ is _MISSING_CREDENTIALS_TYPE_ERROR


async def test_missing_credentials_error_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing credentials raise a `TypeError` with LangChain guidance (async)."""
    _clear_auth_env(monkeypatch)
    llm = ChatAnthropic(model=MODEL_NAME)

    with (  # noqa: PT012
        patch.object(
            llm._async_client.messages.with_raw_response, "create"
        ) as mock_create,
        pytest.raises(TypeError, match="ANTHROPIC_API_KEY") as exc_info,
    ):
        mock_create.side_effect = _MISSING_CREDENTIALS_TYPE_ERROR
        await llm.ainvoke([HumanMessage(content="test")])

    assert exc_info.value.__cause__ is _MISSING_CREDENTIALS_TYPE_ERROR


def test_unrelated_type_error_propagates_unchanged() -> None:
    """A `TypeError` not about authentication is re-raised as-is."""
    llm = ChatAnthropic(model=MODEL_NAME)
    unrelated_error = TypeError("some unrelated client error")

    with (  # noqa: PT012
        patch.object(llm._client.messages.with_raw_response, "create") as mock_create,
        pytest.raises(TypeError) as exc_info,
    ):
        mock_create.side_effect = unrelated_error
        llm.invoke([HumanMessage(content="test")])

    assert exc_info.value is unrelated_error


_CODE_EXECUTION_TOOL = [{"type": "code_execution_20250825", "name": "code_execution"}]
_PPTX_SKILL = [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]


def test_container_init_param() -> None:
    """`container` set at construction is included in the payload."""
    llm = ChatAnthropic(model=MODEL_NAME, container={"skills": _PPTX_SKILL})
    payload = llm._get_request_payload(
        [HumanMessage("Hello, world!")], tools=_CODE_EXECUTION_TOOL
    )
    assert payload["container"] == {"skills": _PPTX_SKILL}


def test_container_runtime_overrides_init() -> None:
    """A call-time `container` takes precedence over the init value."""
    llm = ChatAnthropic(model=MODEL_NAME, container={"skills": _PPTX_SKILL})
    payload = llm._get_request_payload(
        [HumanMessage("Hello, world!")],
        tools=_CODE_EXECUTION_TOOL,
        container="container_runtime",
    )
    assert payload["container"] == "container_runtime"


def test_container_merged_with_reused_container() -> None:
    """`reuse_last_container` supplies an ID without dropping other keys."""
    llm = ChatAnthropic(
        model=MODEL_NAME, container={"skills": _PPTX_SKILL}, reuse_last_container=True
    )
    messages = [
        HumanMessage("Hello, world!"),
        AIMessage("Done.", response_metadata={"container": {"id": "container_123"}}),
        HumanMessage("Now edit it."),
    ]
    payload = llm._get_request_payload(messages, tools=_CODE_EXECUTION_TOOL)
    assert payload["container"] == {"id": "container_123", "skills": _PPTX_SKILL}


def test_reuse_last_container_without_container_param() -> None:
    """Without a `container`, a reused container is passed as a bare ID."""
    llm = ChatAnthropic(model=MODEL_NAME, reuse_last_container=True)
    messages = [
        HumanMessage("Hello, world!"),
        AIMessage("Done.", response_metadata={"container": {"id": "container_123"}}),
        HumanMessage("Again."),
    ]
    payload = llm._get_request_payload(messages, tools=_CODE_EXECUTION_TOOL)
    assert payload["container"] == "container_123"


def test_reuse_last_container_does_not_override_explicit_id() -> None:
    """An explicitly passed container ID wins over `reuse_last_container`."""
    llm = ChatAnthropic(model=MODEL_NAME, reuse_last_container=True)
    messages = [
        HumanMessage("Hello, world!"),
        AIMessage("Done.", response_metadata={"container": {"id": "container_123"}}),
        HumanMessage("Again."),
    ]
    payload = llm._get_request_payload(
        messages, tools=_CODE_EXECUTION_TOOL, container="container_explicit"
    )
    assert payload["container"] == "container_explicit"


def test_container_absent_by_default() -> None:
    """When unset, `container` is stripped from the payload."""
    llm = ChatAnthropic(model=MODEL_NAME)
    payload = llm._get_request_payload([HumanMessage("Hello, world!")])
    assert "container" not in payload


def test_skills_without_code_execution_tool_warns() -> None:
    """Skills are inert without a code execution tool, so warn."""
    llm = ChatAnthropic(model=MODEL_NAME, container={"skills": _PPTX_SKILL})
    with pytest.warns(UserWarning, match="code execution tool"):
        llm._get_request_payload([HumanMessage("Hello, world!")])


def test_thinking_display_updates_enables_beta() -> None:
    """`display="updates"` auto-enables its beta, routing through beta.messages."""
    llm = ChatAnthropic(
        model=MODEL_NAME, thinking={"type": "adaptive", "display": "updates"}
    )
    payload = llm._get_request_payload([HumanMessage("Hello, world!")])
    assert "thinking-display-updates-2026-08-18" in payload["betas"]


def test_thinking_display_summarized_does_not_enable_beta() -> None:
    """Other `display` values are generally available."""
    llm = ChatAnthropic(
        model=MODEL_NAME, thinking={"type": "adaptive", "display": "summarized"}
    )
    payload = llm._get_request_payload([HumanMessage("Hello, world!")])
    assert "betas" not in payload


class _RefusalSchema(BaseModel):
    answer: str


def _refusal_message() -> Message:
    return Message.model_validate(
        {
            "id": "msg_refusal",
            "content": [],
            "model": MODEL_NAME,
            "role": "assistant",
            "stop_reason": "refusal",
            "stop_sequence": None,
            "stop_details": {
                "type": "refusal",
                "category": "cyber",
                "explanation": "This request may enable malware development.",
            },
            "usage": {"input_tokens": 10, "output_tokens": 0},
            "type": "message",
        }
    )


def _patch_refusal_response() -> Any:
    raw_response = MagicMock()
    raw_response.parse.return_value = _refusal_message()
    return patch.object(ChatAnthropic, "_create", return_value=raw_response)


def _patch_refusal_response_async() -> Any:
    raw_response = MagicMock()
    raw_response.parse.return_value = _refusal_message()

    async def _acreate(*_: Any, **__: Any) -> Any:
        return raw_response

    return patch.object(ChatAnthropic, "_acreate", side_effect=_acreate)


@pytest.mark.parametrize("method", ["function_calling", "json_schema"])
@pytest.mark.parametrize("schema", [_RefusalSchema, _RefusalSchema.model_json_schema()])
def test_with_structured_output_raises_model_refusal_error(
    method: Literal["function_calling", "json_schema"], schema: Any
) -> None:
    llm = ChatAnthropic(model=MODEL_NAME)
    structured = llm.with_structured_output(schema, method=method)

    with _patch_refusal_response(), pytest.raises(ModelRefusalError) as exc_info:
        structured.invoke("Write a keylogger")

    err = exc_info.value
    assert str(err) == (
        "Model refused to produce the requested output (category='cyber'): "
        "This request may enable malware development."
    )
    assert isinstance(err.raw_message, AIMessage)
    assert err.is_retryable is False


@pytest.mark.parametrize("method", ["function_calling", "json_schema"])
def test_with_structured_output_include_raw_reports_refusal(
    method: Literal["function_calling", "json_schema"],
) -> None:
    llm = ChatAnthropic(model=MODEL_NAME)
    structured = llm.with_structured_output(
        _RefusalSchema, method=method, include_raw=True
    )

    with _patch_refusal_response():
        result = structured.invoke("Write a keylogger")

    assert isinstance(result, dict)
    assert result["parsed"] is None
    assert isinstance(result["parsing_error"], ModelRefusalError)
    assert "category='cyber'" in str(result["parsing_error"])
    assert result["raw"].response_metadata["stop_reason"] == "refusal"


async def test_with_structured_output_raises_model_refusal_error_async() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)
    structured = llm.with_structured_output(_RefusalSchema, method="json_schema")

    with _patch_refusal_response_async(), pytest.raises(ModelRefusalError):
        await structured.ainvoke("Write a keylogger")


def test_invoke_does_not_raise_on_refusal() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)

    with _patch_refusal_response():
        result = llm.invoke("Write a keylogger")

    assert result.response_metadata["stop_reason"] == "refusal"
    assert result.response_metadata["stop_details"]["category"] == "cyber"


def test_with_structured_output_parses_when_not_refused() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)
    structured = llm.with_structured_output(_RefusalSchema, method="json_schema")
    raw_response = MagicMock()
    raw_response.parse.return_value = Message.model_validate(
        {
            "id": "msg_ok",
            "content": [{"type": "text", "text": '{"answer": "42"}'}],
            "model": MODEL_NAME,
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "type": "message",
        }
    )

    with patch.object(ChatAnthropic, "_create", return_value=raw_response):
        assert structured.invoke("What is 6 x 7?") == _RefusalSchema(answer="42")


def _stream_chunks(*, refuse: bool) -> list[ChatGenerationChunk]:
    provider = {"model_provider": "anthropic"}
    if refuse:
        final_metadata: dict[str, Any] = {
            **provider,
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "bio"},
            **_finish_reason_fields("refusal"),
        }
        texts: list[str] = []
    else:
        final_metadata = {
            **provider,
            "stop_reason": "end_turn",
            **_finish_reason_fields("end_turn"),
        }
        texts = ['{"ans', 'wer": "4', '2"}']
    chunks = [
        ChatGenerationChunk(
            message=AIMessageChunk(content=t, response_metadata=dict(provider))
        )
        for t in texts
    ]
    chunks.append(
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="", response_metadata=final_metadata, chunk_position="last"
            )
        )
    )
    return chunks


def test_with_structured_output_stream_raises_model_refusal_error() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)
    structured = llm.with_structured_output(
        _RefusalSchema.model_json_schema(), method="json_schema"
    )

    with (
        patch.object(
            ChatAnthropic, "_stream", return_value=iter(_stream_chunks(refuse=True))
        ),
        pytest.raises(ModelRefusalError) as exc_info,
    ):
        list(structured.stream("Synthesize a pathogen"))

    assert "category='bio'" in str(exc_info.value)


def test_with_structured_output_still_streams_partial_json() -> None:
    llm = ChatAnthropic(model=MODEL_NAME)
    structured = llm.with_structured_output(
        _RefusalSchema.model_json_schema(), method="json_schema"
    )

    with patch.object(
        ChatAnthropic, "_stream", return_value=iter(_stream_chunks(refuse=False))
    ):
        outputs = list(structured.stream("What is 6 x 7?"))

    assert len(outputs) > 1
    assert outputs[-1] == {"answer": "42"}


def _schema_failure_message() -> Message:
    # The installed SDK's `Message` type predates this stop reason; the SDK
    # builds real responses without validation, so set it after validating.
    return Message.model_validate(
        {
            "id": "msg_schema_failure",
            "content": [{"type": "text", "text": '{"answer": "4'}],
            "model": "claude-opus-5-6",
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "type": "message",
        }
    ).model_copy(update={"stop_reason": "schema_enforcement_failed"})


def _schema_failure_tool_call_message() -> Message:
    """A response whose tool call parses but failed schema enforcement."""
    return Message.model_validate(
        {
            "id": "msg_schema_failure_tool",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "_RefusalSchema",
                    "input": {"answer": "42"},
                }
            ],
            "model": "claude-opus-5-6",
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "type": "message",
        }
    ).model_copy(update={"stop_reason": "schema_enforcement_failed"})


def _server_tool_json_message() -> Message:
    """Stale JSON before a server tool call, then the final JSON."""
    return Message.model_validate(
        {
            "id": "msg_server_tool_json",
            "content": [
                {"type": "text", "text": '{"answer": "stale"}'},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "6 x 7"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [],
                },
                {"type": "text", "text": '{"answer": "42"}'},
                {"type": "text", "text": ""},
            ],
            "model": "claude-sonnet-5-6",
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "type": "message",
        }
    )


@pytest.mark.parametrize("schema", [_RefusalSchema, _RefusalSchema.model_json_schema()])
def test_with_structured_output_json_schema_parses_last_text_block(
    schema: type[_RefusalSchema] | dict,
) -> None:
    """Text written before a server tool call isn't the structured output."""
    llm = ChatAnthropic(model="claude-sonnet-5-6")
    structured = llm.with_structured_output(schema, method="json_schema")
    raw_response = MagicMock()
    raw_response.parse.return_value = _server_tool_json_message()

    with patch.object(ChatAnthropic, "_create", return_value=raw_response):
        result = structured.invoke("What is 6 x 7?")

    if isinstance(result, _RefusalSchema):
        result = result.model_dump()
    assert result == {"answer": "42"}


def test_with_structured_output_json_schema_streams_last_text_block() -> None:
    llm = ChatAnthropic(model="claude-sonnet-5-6")
    structured = llm.with_structured_output(
        _RefusalSchema.model_json_schema(), method="json_schema"
    )
    provider = {"model_provider": "anthropic"}
    blocks = [
        {"type": "text", "text": '{"answer": "stale"}', "index": 0},
        {"type": "text", "text": '{"answer": "4', "index": 1},
        {"type": "text", "text": '2"}', "index": 1},
    ]
    chunks = [
        ChatGenerationChunk(
            message=AIMessageChunk(content=[block], response_metadata=dict(provider))
        )
        for block in blocks
    ]
    chunks.append(
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={
                    **provider,
                    "stop_reason": "end_turn",
                    **_finish_reason_fields("end_turn"),
                },
                chunk_position="last",
            )
        )
    )

    with patch.object(ChatAnthropic, "_stream", return_value=iter(chunks)):
        outputs = list(structured.stream("What is 6 x 7?"))

    assert outputs[-1] == {"answer": "42"}


@pytest.mark.parametrize(
    ("method", "message"),
    [
        ("json_schema", _schema_failure_message),
        ("function_calling", _schema_failure_tool_call_message),
    ],
)
def test_with_structured_output_raises_on_schema_enforcement_failure(
    method: Literal["function_calling", "json_schema"],
    message: Callable[[], Message],
) -> None:
    """A schema enforcement failure raises even when the output would parse."""
    llm = ChatAnthropic(model="claude-opus-5-6")
    raw_response = MagicMock()
    raw_response.parse.return_value = message()

    expect_warning = (
        pytest.warns(UserWarning, match="method='json_schema'")
        if method == "function_calling"
        else nullcontext()
    )
    with expect_warning:
        structured = llm.with_structured_output(_RefusalSchema, method=method)

    with (
        patch.object(ChatAnthropic, "_create", return_value=raw_response),
        pytest.raises(OutputParserException, match="schema_enforcement_failed"),
    ):
        structured.invoke("What is 6 x 7?")


@pytest.mark.parametrize("include_raw", [False, True])
def test_with_structured_output_schema_failure_without_tool_call(
    include_raw: bool,  # noqa: FBT001
) -> None:
    """A failed response with no tool call reports the schema failure.

    Without this, the missing tool call fails first with the thinking warning,
    and `include_raw` raises instead of returning the raw message.
    """
    llm = ChatAnthropic(model="claude-sonnet-5-6")
    raw_response = MagicMock()
    raw_response.parse.return_value = _schema_failure_message()
    with pytest.warns(UserWarning, match="method='json_schema'"):
        structured = llm.with_structured_output(
            _RefusalSchema, method="function_calling", include_raw=include_raw
        )

    with patch.object(ChatAnthropic, "_create", return_value=raw_response):
        if include_raw:
            result = structured.invoke("What is 6 x 7?")
            assert isinstance(result, dict)
            assert result["parsed"] is None
            assert "schema_enforcement_failed" in str(result["parsing_error"])
        else:
            with pytest.raises(
                OutputParserException, match="schema_enforcement_failed"
            ):
                structured.invoke("What is 6 x 7?")


def test_with_structured_output_include_raw_reports_schema_enforcement_failure() -> (
    None
):
    llm = ChatAnthropic(model="claude-opus-5-6")
    structured = llm.with_structured_output(
        _RefusalSchema, method="json_schema", include_raw=True
    )
    raw_response = MagicMock()
    raw_response.parse.return_value = _schema_failure_message()

    with patch.object(ChatAnthropic, "_create", return_value=raw_response):
        result = structured.invoke("What is 6 x 7?")

    assert isinstance(result, dict)
    assert result["parsed"] is None
    assert isinstance(result["parsing_error"], OutputParserException)
    assert result["raw"].response_metadata["finish_reason"] == (
        "schema_enforcement_failed"
    )


async def test_with_structured_output_raises_on_schema_enforcement_failure_async() -> (
    None
):
    llm = ChatAnthropic(model="claude-opus-5-6")
    structured = llm.with_structured_output(_RefusalSchema, method="json_schema")
    raw_response = MagicMock()
    raw_response.parse.return_value = _schema_failure_message()

    async def _acreate(*_: Any, **__: Any) -> Any:
        return raw_response

    with (
        patch.object(ChatAnthropic, "_acreate", side_effect=_acreate),
        pytest.raises(OutputParserException, match="schema_enforcement_failed"),
    ):
        await structured.ainvoke("What is 6 x 7?")


def test_with_structured_output_stream_raises_on_schema_enforcement_failure() -> None:
    llm = ChatAnthropic(model="claude-opus-5-6")
    structured = llm.with_structured_output(
        _RefusalSchema.model_json_schema(), method="json_schema"
    )
    provider = {"model_provider": "anthropic"}
    chunks = [
        ChatGenerationChunk(
            message=AIMessageChunk(content=t, response_metadata=dict(provider))
        )
        for t in ['{"ans', 'wer": "4', '2"}']
    ]
    chunks.append(
        ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={
                    **provider,
                    "stop_reason": "schema_enforcement_failed",
                    **_finish_reason_fields("schema_enforcement_failed"),
                },
                chunk_position="last",
            )
        )
    )

    yielded: list[Any] = []
    with (
        patch.object(ChatAnthropic, "_stream", return_value=iter(chunks)),
        pytest.raises(OutputParserException, match="schema_enforcement_failed"),
    ):
        # `extend` keeps the items it consumed before the stream raised.
        yielded.extend(structured.stream("What is 6 x 7?"))

    # Partial output streams before the final chunk carries the stop reason,
    # so streamed values are unverified until the stream ends.
    assert yielded
    assert yielded[-1] == {"answer": "42"}


def test_langsmith_gateway_context_headers() -> None:
    """Gateway headers reach the client but are never serialized."""
    with langsmith_gateway(api_key="placeholder", headers={"X-Service-Key": "svc-key"}):
        llm = ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key=SecretStr("user-key"),
            default_headers={"x-service-key": "forged", "X-Custom": "kept"},
            anthropic_proxy="http://proxy:8080",
        )
    sent = llm._client.default_headers
    assert sent["X-Service-Key"] == "svc-key"
    assert sent["X-Custom"] == "kept"
    assert "svc-key" not in json.dumps(dumpd(llm))
    assert llm.anthropic_proxy is None


@pytest.mark.parametrize(
    ("stop_reason", "normalized", "state"),
    [
        ("end_turn", "stop", "complete"),
        ("max_tokens", "length", "complete"),
        ("tool_use", "tool_call", "complete"),
        ("refusal", "refusal", "complete"),
        ("model_context_window_exceeded", "context_exceeded", "complete"),
        ("pause_turn", "other", "suspended"),
        ("something_new", "other", "complete"),
    ],
)
def test__format_output_finish_reason(
    stop_reason: str, normalized: str, state: str
) -> None:
    anthropic_msg = Message.model_construct(
        id="foo",
        content=[TextBlock(type="text", text="bar")],
        model="baz",
        role="assistant",
        stop_reason=cast("Any", stop_reason),
        stop_sequence=None,
        usage=Usage(input_tokens=2, output_tokens=1),
        type="message",
    )
    llm = ChatAnthropic(model=MODEL_NAME, anthropic_api_key="test")  # type: ignore[call-arg]
    metadata = (
        llm._format_output(anthropic_msg).generations[0].message.response_metadata
    )
    assert metadata["finish_reason"] == stop_reason
    assert metadata["normalized_finish_reason"] == normalized
    assert metadata["finish_state"] == state


def test_message_delta_finish_reason() -> None:
    from anthropic.types import MessageDeltaUsage

    delta = MagicMock()
    delta.stop_reason = "pause_turn"
    delta.stop_sequence = None
    delta.model_dump.return_value = {}
    event = MagicMock()
    event.type = "message_delta"
    event.usage = MessageDeltaUsage(output_tokens=1)
    event.delta = delta
    event.context_management = None
    delta.container = None
    llm = ChatAnthropic(model=MODEL_NAME)  # type: ignore[call-arg]
    chunk, _ = llm._make_message_chunk_from_anthropic_event(
        event,
        stream_usage=True,
        coerce_content_to_string=True,
        block_start_event=None,
    )
    assert chunk is not None
    assert chunk.response_metadata["finish_reason"] == "pause_turn"
    assert chunk.response_metadata["normalized_finish_reason"] == "other"
    assert chunk.response_metadata["finish_state"] == "suspended"


# Annotated `Any`: `httpx` here is whichever library the installed SDK is built on.
def _recording_handler(seen: list[Any]) -> Callable[[Any], Any]:
    def handler(request: Any) -> Any:
        seen.append(request)
        return httpx.Response(200, json=_MESSAGE_RESPONSE)

    return handler


def _per_request_bearer() -> Callable[[Any], Any]:
    """Auth that mints a new bearer token per request, like short-lived OAuth."""
    calls = 0

    def auth(request: Any) -> Any:
        nonlocal calls
        calls += 1
        request.headers["Authorization"] = f"Bearer token-{calls}"
        return request

    return auth


def test_http_client_is_used_for_sync_requests() -> None:
    seen: list[Any] = []
    llm = ChatAnthropic(
        model=MODEL_NAME,
        api_key="sk-placeholder",
        base_url="https://gateway.example.com",
        default_headers={"X-Custom": "1"},
        max_tokens=10,
        http_client=httpx.Client(
            transport=httpx.MockTransport(_recording_handler(seen)),
            auth=_per_request_bearer(),
        ),
    )

    llm.invoke("hi")
    llm.invoke("hi again")

    assert llm._client._client is llm.http_client
    assert [r.headers["Authorization"] for r in seen] == [
        "Bearer token-1",
        "Bearer token-2",
    ]
    # The model's base URL and headers still apply over a custom client.
    assert seen[0].url.host == "gateway.example.com"
    assert seen[0].headers["X-Custom"] == "1"


async def test_http_async_client_is_used_for_async_requests() -> None:
    seen: list[Any] = []
    llm = ChatAnthropic(
        model=MODEL_NAME,
        api_key="sk-placeholder",
        max_tokens=10,
        http_async_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_recording_handler(seen)),
            auth=_per_request_bearer(),
        ),
    )

    await llm.ainvoke("hi")
    await llm.ainvoke("hi again")

    assert llm._async_client._client is llm.http_async_client
    assert [r.headers["Authorization"] for r in seen] == [
        "Bearer token-1",
        "Bearer token-2",
    ]
    # The sync path keeps building its own client.
    assert llm._client._client is not llm.http_async_client


def test_http_client_with_anthropic_proxy_raises() -> None:
    with pytest.raises(ValueError, match="anthropic_proxy"):
        ChatAnthropic(
            model=MODEL_NAME,
            anthropic_proxy="http://proxy.example.com:8080",
            http_async_client=httpx.AsyncClient(),
        )


def test_custom_clients_are_not_serialized() -> None:
    llm = ChatAnthropic(
        model=MODEL_NAME,
        http_client=httpx.Client(),
        http_async_client=httpx.AsyncClient(),
    )
    dumped = llm.model_dump()
    assert "http_client" not in dumped
    assert "http_async_client" not in dumped

    llm = ChatAnthropic(
        model=MODEL_NAME,
        client=anthropic.Client(api_key="sk-placeholder"),
        async_client=anthropic.AsyncClient(api_key="sk-placeholder"),
    )
    dumped = llm.model_dump()
    assert "client" not in dumped
    assert "async_client" not in dumped


def test_sdk_client_is_used_as_is() -> None:
    seen: list[Any] = []
    client = anthropic.Client(
        api_key="sk-placeholder",
        base_url="https://bedrock-like.example.com",
        default_headers={"X-Client": "sdk"},
        http_client=httpx.Client(
            transport=httpx.MockTransport(_recording_handler(seen))
        ),
    )
    llm = ChatAnthropic(
        model=MODEL_NAME,
        base_url="https://ignored.example.com",
        default_headers={"X-Client": "model"},
        max_tokens=10,
        client=client,
    )

    llm.invoke("hi")

    assert llm._client is client
    # The client's own connection settings win; the model's are not applied.
    assert seen[0].url.host == "bedrock-like.example.com"
    assert seen[0].headers["X-Client"] == "sdk"


async def test_async_sdk_client_is_used_as_is() -> None:
    seen: list[Any] = []
    async_client = anthropic.AsyncClient(
        api_key="sk-placeholder",
        default_headers={"X-Client": "sdk"},
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_recording_handler(seen))
        ),
    )
    llm = ChatAnthropic(
        model=MODEL_NAME,
        default_headers={"X-Client": "model"},
        max_tokens=10,
        async_client=async_client,
    )

    await llm.ainvoke("hi")

    assert llm._async_client is async_client
    assert seen[0].headers["X-Client"] == "sdk"
    # The sync path keeps building its own client.
    assert llm._client is not async_client


@pytest.mark.parametrize(
    ("sdk_field", "http_field"),
    [("client", "http_client"), ("async_client", "http_async_client")],
)
def test_sdk_client_with_http_client_raises(sdk_field: str, http_field: str) -> None:
    http_client: Any = (
        httpx.Client() if http_field == "http_client" else httpx.AsyncClient()
    )
    sdk_client: Any = (
        anthropic.Client(api_key="sk-placeholder")
        if sdk_field == "client"
        else anthropic.AsyncClient(api_key="sk-placeholder")
    )
    with pytest.raises(ValueError, match=f"'{sdk_field}' and '{http_field}'"):
        ChatAnthropic(
            model=MODEL_NAME, **{sdk_field: sdk_client, http_field: http_client}
        )
