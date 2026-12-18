import json
import warnings
from contextlib import nullcontext
from typing import Any

import pytest  # type: ignore[import-not-found]
from langchain_core._api import LangChainDeprecationWarning
from langchain_core.load import dumpd
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.utils._gateway import langsmith_gateway
from langchain_openai.chat_models.base import (
    _convert_dict_to_message,
    _convert_message_to_dict,
)
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.completion_usage import (
    CompletionTokensDetails,
    CompletionUsage,
)
from pydantic import BaseModel, SecretStr

from langchain_xai import ChatGrok, ChatXAI

MODEL_NAME = "grok-4"


def _chat_completions_model(**kwargs: Any) -> ChatXAI:
    with pytest.warns(LangChainDeprecationWarning, match="use_responses_api=False"):
        return ChatXAI(use_responses_api=False, **kwargs)


def test_initialization() -> None:
    """Test chat model initialization."""
    ChatXAI(model=MODEL_NAME)


def test_chat_grok_is_chat_xai_alias() -> None:
    assert ChatGrok is ChatXAI
    llm = ChatGrok(model=MODEL_NAME)
    assert llm._llm_type == "xai-chat"
    assert dumpd(llm)["id"] == ["langchain_xai", "chat_models", "ChatXAI"]


def _api_key(llm: ChatXAI) -> str:
    assert llm.xai_api_key is not None
    return llm.xai_api_key.get_secret_value()


def test_explicit_api_key_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai_env_key")
    monkeypatch.setenv("GROK_API_KEY", "grok_env_key")
    llm = ChatXAI(model=MODEL_NAME, api_key=SecretStr("explicit"))
    assert _api_key(llm) == "explicit"
    llm = ChatXAI(model=MODEL_NAME, xai_api_key="explicit")  # type: ignore[call-arg]
    assert _api_key(llm) == "explicit"


def test_xai_api_key_env_wins_over_grok_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai_env_key")
    monkeypatch.setenv("GROK_API_KEY", "grok_env_key")
    assert _api_key(ChatXAI(model=MODEL_NAME)) == "xai_env_key"


def test_grok_api_key_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY")
    monkeypatch.setenv("GROK_API_KEY", "grok_env_key")
    llm = ChatGrok(model=MODEL_NAME)
    assert _api_key(llm) == "grok_env_key"
    assert llm.lc_secrets == {"xai_api_key": "XAI_API_KEY"}
    assert "grok_env_key" not in json.dumps(dumpd(llm))


@pytest.mark.parametrize("model_cls", [ChatXAI, ChatGrok], ids=["ChatXAI", "ChatGrok"])
def test_empty_xai_api_key_falls_back_to_grok_api_key(
    model_cls: type[ChatXAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "")
    monkeypatch.setenv("GROK_API_KEY", "test")
    field = model_cls.model_fields["xai_api_key"]
    assert field.get_default(call_default_factory=True) == SecretStr("test")
    assert _api_key(model_cls(model=MODEL_NAME)) == "test"


def test_empty_api_key_env_vars_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "")
    monkeypatch.setenv("GROK_API_KEY", "")
    field = ChatXAI.model_fields["xai_api_key"]
    assert field.get_default(call_default_factory=True) is None
    with pytest.raises(ValueError, match="xAI API key is not set"):
        ChatXAI(model=MODEL_NAME)


def test_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY")
    monkeypatch.delenv("GROK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="xAI API key is not set"):
        ChatXAI(model=MODEL_NAME)


def test_xai_model_param() -> None:
    llm = ChatXAI(model="foo")
    assert llm.model_name == "foo"
    llm = ChatXAI(model_name="foo")  # type: ignore[call-arg]
    assert llm.model_name == "foo"
    ls_params = llm._get_ls_params()
    assert ls_params.get("ls_provider") == "xai"


def test_chat_xai_invalid_streaming_params() -> None:
    """Test that streaming correctly invokes on_llm_new_token callback."""
    with pytest.raises(ValueError):
        ChatXAI(
            model=MODEL_NAME,
            max_tokens=10,
            streaming=True,
            temperature=0,
            n=5,
        )


def test_chat_xai_extra_kwargs() -> None:
    """Test extra kwargs to chat xai."""
    # Check that foo is saved in extra_kwargs.
    with pytest.warns(UserWarning, match="foo is not default parameter"):
        llm = ChatXAI(model=MODEL_NAME, foo=3, max_tokens=10)  # type: ignore[call-arg]
    assert llm.max_tokens == 10
    assert llm.model_kwargs == {"foo": 3}

    # Test that if extra_kwargs are provided, they are added to it.
    with pytest.warns(UserWarning, match="foo is not default parameter"):
        llm = ChatXAI(model=MODEL_NAME, foo=3, model_kwargs={"bar": 2})  # type: ignore[call-arg]
    assert llm.model_kwargs == {"foo": 3, "bar": 2}

    # Test that if provided twice it errors
    with pytest.raises(ValueError):
        ChatXAI(model=MODEL_NAME, foo=3, model_kwargs={"foo": 2})  # type: ignore[call-arg]


def test_responses_api_is_default() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        llm = ChatXAI(model=MODEL_NAME)
    assert llm.use_responses_api is True

    payload = llm._get_request_payload("hello")

    assert "input" in payload
    assert "messages" not in payload


def test_use_responses_api_none_uses_responses_api() -> None:
    llm = ChatXAI(model=MODEL_NAME, use_responses_api=None)
    assert llm.use_responses_api is True

    payload = llm._get_request_payload("hello")

    assert "input" in payload
    assert "messages" not in payload


def test_chat_completions_deprecation_warning() -> None:
    llm = _chat_completions_model(model=MODEL_NAME)
    assert llm.use_responses_api is False

    payload = llm._get_request_payload("hello")

    assert "messages" in payload
    assert "input" not in payload


def test_chat_xai_base_url_alias() -> None:
    llm = ChatXAI(
        model=MODEL_NAME,
        api_key=SecretStr("test-api-key"),
        base_url="http://example.test/v1",
    )
    assert llm.xai_api_base == "http://example.test/v1"
    assert llm.model_kwargs == {}


def test_chat_xai_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_BASE", "http://env.example.test/v1")

    llm = ChatXAI(
        model=MODEL_NAME,
        api_key=SecretStr("test-api-key"),
    )

    assert llm.xai_api_base == "http://env.example.test/v1"


@pytest.mark.parametrize(
    "model",
    [
        # Profiled reasoning models (`reasoning_output=True`).
        "grok-4.3",
        "grok-4.20-0309-reasoning",
        # Unprofiled families that the live API rejects `stop` on. `grok-4`
        # base and `grok-4-fast-non-reasoning` lack the substring "reasoning"
        # yet still reject `stop`; `grok-code-fast` is a separate family.
        "grok-3",
        "grok-3-mini",
        "grok-4",
        "grok-4-0709",
        "grok-4-fast-reasoning",
        "grok-4-fast-non-reasoning",
        "grok-code-fast-1",
    ],
)
def test_reasoning_model_payload_drops_stop(model: str) -> None:
    llm = _chat_completions_model(
        model=model,
        api_key=SecretStr("test-api-key"),
        stop_sequences=["END"],
    )

    payload = llm._get_request_payload("hello")

    assert "stop" not in payload


def test_non_reasoning_model_payload_keeps_stop() -> None:
    # `grok-4.20-0309-non-reasoning` is profiled with `reasoning_output=False`
    # and the live API accepts `stop` for it, even though its name contains
    # "non-reasoning" like the unprofiled `grok-4-fast-non-reasoning` that does
    # not. The profile must take precedence over the name-based fallback.
    llm = _chat_completions_model(
        model="grok-4.20-0309-non-reasoning",
        api_key=SecretStr("test-api-key"),
        stop_sequences=["END"],
    )

    payload = llm._get_request_payload("hello")

    assert payload["stop"] == ["END"]


def test_reasoning_effort_moved_to_extra_body() -> None:
    """`reasoning_effort` (inherited from `BaseChatOpenAI`) must reach xAI's
    Chat Completions API via `extra_body`, since xAI does not accept it as a
    top-level field.
    """
    llm = _chat_completions_model(
        model="grok-3-mini",
        api_key=SecretStr("test-api-key"),
        reasoning_effort="high",
    )

    payload = llm._get_request_payload("hello")

    assert "reasoning_effort" not in payload
    assert payload["extra_body"]["reasoning_effort"] == "high"


def test_reasoning_effort_as_call_time_kwarg() -> None:
    """`reasoning_effort` also works as a call-time keyword argument.

    This is the standard `reasoning_effort` param shared across chat model
    integrations, so it must work via `model.invoke(..., reasoning_effort=...)`
    without requiring it to be set on the model instance.
    """
    llm = _chat_completions_model(
        model="grok-3-mini", api_key=SecretStr("test-api-key")
    )

    payload = llm._get_request_payload("hello", reasoning_effort="low")

    assert "reasoning_effort" not in payload
    assert payload["extra_body"]["reasoning_effort"] == "low"


def test_reasoning_effort_preserves_existing_extra_body() -> None:
    """Moving `reasoning_effort` into `extra_body` must not drop sibling keys."""
    llm = _chat_completions_model(
        model="grok-3-mini",
        api_key=SecretStr("test-api-key"),
        reasoning_effort="high",
        extra_body={"some_other_field": "value"},
    )

    payload = llm._get_request_payload("hello")

    assert payload["extra_body"] == {
        "some_other_field": "value",
        "reasoning_effort": "high",
    }


def test_reasoning_effort_responses_api() -> None:
    """On the Responses API `reasoning_effort` is sent as `reasoning.effort`."""
    llm = ChatXAI(
        model="grok-4.3",
        api_key=SecretStr("test-api-key"),
        reasoning_effort="high",
    )

    payload = llm._get_request_payload("hello")

    assert payload["reasoning"] == {"effort": "high"}
    assert "reasoning_effort" not in payload
    assert "extra_body" not in payload

    llm = ChatXAI(model="grok-4.3", api_key=SecretStr("test-api-key"))

    payload = llm._get_request_payload("hello", reasoning_effort="low")

    assert payload["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in payload


def test_no_reasoning_effort_leaves_extra_body_untouched() -> None:
    llm = ChatXAI(
        model="grok-3-mini",
        api_key=SecretStr("test-api-key"),
        extra_body={"some_other_field": "value"},
    )

    payload = llm._get_request_payload("hello")

    assert payload["extra_body"] == {"some_other_field": "value"}
    assert "reasoning_effort" not in payload


def test_use_previous_response_id() -> None:
    """xAI response IDs are bare UUIDs, without OpenAI's `resp_` prefix."""
    response_id = "00000000-0000-4000-8000-000000000001"
    messages = [
        HumanMessage("Hello"),
        AIMessage(
            "Hi there!",
            response_metadata={"id": response_id, "object": "response"},
        ),
        HumanMessage("How are you?"),
    ]
    llm = ChatXAI(model=MODEL_NAME, use_previous_response_id=True)
    payload = llm._get_request_payload(messages)
    assert payload["previous_response_id"] == response_id
    assert len(payload["input"]) == 1

    messages[1] = AIMessage("Hi there!", response_metadata={"id": response_id})
    payload = llm._get_request_payload(messages)
    assert "previous_response_id" not in payload
    assert len(payload["input"]) == 3

    llm = ChatXAI(model=MODEL_NAME, use_responses_api=True)
    messages[1] = AIMessage(
        "Hi there!", response_metadata={"id": response_id, "object": "response"}
    )
    payload = llm._get_request_payload(messages)
    assert "previous_response_id" not in payload
    assert len(payload["input"]) == 3


def test_function_dict_to_message_function_message() -> None:
    content = json.dumps({"result": "Example #1"})
    name = "test_function"
    result = _convert_dict_to_message(
        {
            "role": "function",
            "name": name,
            "content": content,
        }
    )
    assert isinstance(result, FunctionMessage)
    assert result.name == name
    assert result.content == content


def test_convert_dict_to_message_human() -> None:
    message = {"role": "user", "content": "foo"}
    result = _convert_dict_to_message(message)
    expected_output = HumanMessage(content="foo")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test__convert_dict_to_message_human_with_name() -> None:
    message = {"role": "user", "content": "foo", "name": "test"}
    result = _convert_dict_to_message(message)
    expected_output = HumanMessage(content="foo", name="test")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test_convert_dict_to_message_ai() -> None:
    message = {"role": "assistant", "content": "foo"}
    result = _convert_dict_to_message(message)
    expected_output = AIMessage(content="foo")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test_convert_dict_to_message_ai_with_name() -> None:
    message = {"role": "assistant", "content": "foo", "name": "test"}
    result = _convert_dict_to_message(message)
    expected_output = AIMessage(content="foo", name="test")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test_convert_dict_to_message_system() -> None:
    message = {"role": "system", "content": "foo"}
    result = _convert_dict_to_message(message)
    expected_output = SystemMessage(content="foo")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test_convert_dict_to_message_system_with_name() -> None:
    message = {"role": "system", "content": "foo", "name": "test"}
    result = _convert_dict_to_message(message)
    expected_output = SystemMessage(content="foo", name="test")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test_convert_dict_to_message_tool() -> None:
    message = {"role": "tool", "content": "foo", "tool_call_id": "bar"}
    result = _convert_dict_to_message(message)
    expected_output = ToolMessage(content="foo", tool_call_id="bar")
    assert result == expected_output
    assert _convert_message_to_dict(expected_output) == message


def test_stream_usage_metadata() -> None:
    model = ChatXAI(model=MODEL_NAME)
    assert model.stream_usage is True

    model = ChatXAI(model=MODEL_NAME, stream_usage=False)
    assert model.stream_usage is False


def test_metadata_versions() -> None:
    """Test that metadata reports the correct version info."""
    llm = ChatXAI(model=MODEL_NAME)
    assert llm.metadata is not None
    versions = llm.metadata["lc_versions"]
    assert "langchain-core" in versions
    assert "langchain-xai" in versions
    assert "langchain-openai" in versions


def test_create_chat_result_recomputes_total_tokens_for_reasoning() -> None:
    """Adding reasoning tokens to output_tokens must keep total_tokens consistent.

    xAI reports reasoning tokens separately from completion tokens, so ChatXAI
    adds them into output_tokens. total_tokens must be recomputed afterwards to
    preserve the UsageMetadata invariant total_tokens == input + output
    (gh #39634).
    """
    llm = _chat_completions_model(model=MODEL_NAME)
    response = ChatCompletion(
        id="chatcmpl-1",
        object="chat.completion",
        created=0,
        model=MODEL_NAME,
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(
                    role="assistant",
                    content="Test response",
                ),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=32,
            completion_tokens=9,
            total_tokens=41,
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=5),
        ),
    )

    result = llm._create_chat_result(response)

    message = result.generations[0].message
    assert isinstance(message, AIMessage)
    usage_metadata = message.usage_metadata
    assert usage_metadata is not None
    assert usage_metadata["input_tokens"] == 32
    assert usage_metadata["output_tokens"] == 14  # 9 completion + 5 reasoning
    assert usage_metadata["total_tokens"] == 46  # 32 + 14, invariant holds
    assert usage_metadata["output_token_details"]["reasoning"] == 5


def test_convert_chunk_recomputes_total_tokens_for_reasoning() -> None:
    """Streaming chunks must keep the total_tokens invariant as well (gh #39634)."""
    llm = _chat_completions_model(model=MODEL_NAME)
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Test"},
                "finish_reason": None,
            }
        ],
        "usage": {
            "prompt_tokens": 32,
            "completion_tokens": 9,
            "total_tokens": 41,
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    }

    generation_chunk = llm._convert_chunk_to_generation_chunk(
        chunk, AIMessageChunk, None
    )
    assert generation_chunk is not None

    message = generation_chunk.message
    assert isinstance(message, AIMessageChunk)
    usage_metadata = message.usage_metadata
    assert usage_metadata is not None
    assert usage_metadata["input_tokens"] == 32
    assert usage_metadata["output_tokens"] == 14  # 9 completion + 5 reasoning
    assert usage_metadata["total_tokens"] == 46  # 32 + 14, invariant holds
    assert usage_metadata["output_token_details"]["reasoning"] == 5


# --- LangSmith gateway ---


@pytest.fixture
def _gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LANGSMITH_GATEWAY",
        "LANGSMITH_GATEWAY_API_KEY",
        "LANGSMITH_API_KEY",
        "XAI_API_BASE",
        "XAI_API_KEY",
        "GROK_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.mark.usefixtures("_gateway_env")
def test_langsmith_gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")
    llm = ChatXAI(model="grok-4")
    assert llm.xai_api_base == "https://gateway.smith.langchain.com/xai/v1"
    assert llm.xai_api_key is not None
    assert llm.xai_api_key.get_secret_value() == "gateway-key"


@pytest.mark.usefixtures("_gateway_env")
def test_langsmith_gateway_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("XAI_API_KEY", "provider-key")
    llm = ChatXAI(model="grok-4")
    assert llm.xai_api_base == "https://api.x.ai/v1/"
    assert llm.xai_api_key is not None
    assert llm.xai_api_key.get_secret_value() == "provider-key"


@pytest.mark.usefixtures("_gateway_env")
def test_langsmith_gateway_provider_env_base_url_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("XAI_API_BASE", "https://proxy.example.com/v1")
    monkeypatch.setenv("XAI_API_KEY", "provider-key")
    llm = ChatXAI(model="grok-4")
    assert llm.xai_api_base == "https://proxy.example.com/v1"
    assert llm.xai_api_key is not None
    assert llm.xai_api_key.get_secret_value() == "provider-key"


@pytest.mark.usefixtures("_gateway_env")
def test_langsmith_gateway_context_overrides_explicit_values() -> None:
    gateway = pytest.importorskip("langchain_core.utils._gateway")
    if not hasattr(gateway, "langsmith_gateway"):
        pytest.skip("Requires a langchain-core release with `langsmith_gateway`.")
    with gateway.langsmith_gateway(api_key="service-key"):
        llm = ChatXAI(
            model="grok-4",
            base_url="https://other.example.com/v1",
            api_key=SecretStr("user-key"),
        )
    assert llm.xai_api_base == "https://gateway.smith.langchain.com/xai/v1"
    assert llm.xai_api_key is not None
    assert llm.xai_api_key.get_secret_value() == "service-key"


def test_langsmith_gateway_context_headers() -> None:
    """Gateway headers reach the client but are never serialized."""
    with langsmith_gateway(api_key="placeholder", headers={"X-Service-Key": "svc-key"}):
        llm = ChatXAI(
            model="grok-4",
            api_key=SecretStr("user-key"),
            default_headers={"x-service-key": "forged", "X-Custom": "kept"},
        )
    sent = llm.root_client.default_headers
    assert sent["X-Service-Key"] == "svc-key"
    assert sent["X-Custom"] == "kept"
    assert "svc-key" not in json.dumps(dumpd(llm))


@pytest.mark.parametrize("initial_gateway", [False, True])
def test_langsmith_gateway_headers_survive_revalidation(
    *, initial_gateway: bool
) -> None:
    context = (
        langsmith_gateway(
            api_key="original-api-secret", headers={"X-Service-Key": "original-secret"}
        )
        if initial_gateway
        else nullcontext()
    )
    with context:
        llm = ChatXAI(model=MODEL_NAME, api_key=SecretStr("user-key"))
    original_clients = llm.root_client, llm.root_async_client
    headers = {"x-service-key": "forged", "X-Other-Key": "kept"}
    with langsmith_gateway(
        api_key="other-api-secret", headers={"X-Other-Key": "other-secret"}
    ):
        assert ChatXAI.model_validate(llm) is llm

        class Wrapper(BaseModel):
            model: ChatXAI

        assert Wrapper(model=llm).model is llm
    assert (llm.root_client, llm.root_async_client) == original_clients
    expected_headers = {"X-Other-Key": "kept"} if initial_gateway else headers
    payload = llm._get_request_payload("hello", extra_headers=headers)
    assert payload["extra_headers"] == expected_headers
    for client in original_clients:
        assert client.default_headers.get("X-Service-Key") == (
            "original-secret" if initial_gateway else None
        )
        assert "X-Other-Key" not in client.default_headers
