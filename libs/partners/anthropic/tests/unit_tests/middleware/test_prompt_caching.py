"""Tests for Anthropic prompt caching middleware."""

import warnings
from types import ModuleType
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.runtime import Runtime

from langchain_anthropic.chat_models import ChatAnthropic
from langchain_anthropic.middleware import (
    AnthropicPromptCachingMiddleware,
    prompt_caching,
)


class FakeToolCallingModel(BaseChatModel):
    """Fake model for testing middleware."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Top Level call"""
        messages_string = "-".join([str(m.content) for m in messages])
        message = AIMessage(content=messages_string, id="0")
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Async top level call"""
        messages_string = "-".join([str(m.content) for m in messages])
        message = AIMessage(content=messages_string, id="0")
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _llm_type(self) -> str:
        return "fake-tool-call-model"


def test_trace_inputs_are_omitted() -> None:
    policy = AnthropicPromptCachingMiddleware.trace_policy
    assert policy.process_inputs is not None
    assert policy.process_inputs({"messages": [HumanMessage("foo")]}) == {}


def test_trace_policy_unsupported_langchain() -> None:
    old_types = ModuleType("langchain.agents.middleware.types")
    with patch.dict("sys.modules", {"langchain.agents.middleware.types": old_types}):
        assert prompt_caching._get_trace_policy() is None


def test_anthropic_prompt_caching_middleware_initialization() -> None:
    """Test AnthropicPromptCachingMiddleware initialization."""
    # Test with custom values
    middleware = AnthropicPromptCachingMiddleware(
        type="ephemeral", ttl="1h", min_messages_to_cache=5
    )
    assert middleware.type == "ephemeral"
    assert middleware.ttl == "1h"
    assert middleware.min_messages_to_cache == 5

    # Test with default values
    middleware = AnthropicPromptCachingMiddleware()
    assert middleware.type == "ephemeral"
    assert middleware.ttl == "5m"
    assert middleware.min_messages_to_cache == 0

    # Create a mock ChatAnthropic instance
    mock_chat_anthropic = MagicMock(spec=ChatAnthropic)
    mock_chat_anthropic._llm_type = "anthropic-chat"

    fake_request = ModelRequest(
        model=mock_chat_anthropic,
        messages=[HumanMessage("Hello")],
        system_prompt=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello")]},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    modified_request: ModelRequest | None = None

    def mock_handler(req: ModelRequest) -> ModelResponse:
        nonlocal modified_request
        modified_request = req
        return ModelResponse(result=[AIMessage(content="mock response")])

    middleware.wrap_model_call(fake_request, mock_handler)
    # Check that model_settings were passed through via the request
    assert modified_request is not None
    assert modified_request.model_settings == {
        "cache_control": {"type": "ephemeral", "ttl": "5m"}
    }


def test_anthropic_prompt_caching_middleware_unsupported_model() -> None:
    """Test AnthropicPromptCachingMiddleware with unsupported model."""
    fake_request = ModelRequest(
        model=FakeToolCallingModel(),
        messages=[HumanMessage("Hello")],
        system_prompt=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello")]},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="raise")

    def mock_handler(req: ModelRequest) -> ModelResponse:
        return ModelResponse(result=[AIMessage(content="mock response")])

    # Since we're in the langchain-anthropic package, ChatAnthropic is always
    # available. Test that it raises an error for unsupported model instances
    with pytest.raises(
        ValueError,
        match=(
            "AnthropicPromptCachingMiddleware caching middleware only supports "
            "Anthropic models, not instances of"
        ),
    ):
        middleware.wrap_model_call(fake_request, mock_handler)

    middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="warn")

    # Test warn behavior for unsupported model instances
    with warnings.catch_warnings(record=True) as w:
        result = middleware.wrap_model_call(fake_request, mock_handler)
        assert isinstance(result, ModelResponse)
        assert len(w) == 1
        assert (
            "AnthropicPromptCachingMiddleware caching middleware only supports "
            "Anthropic models, not instances of"
        ) in str(w[-1].message)

    # Test ignore behavior
    middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")
    result = middleware.wrap_model_call(fake_request, mock_handler)
    assert isinstance(result, ModelResponse)


async def test_anthropic_prompt_caching_middleware_async() -> None:
    """Test AnthropicPromptCachingMiddleware async path."""
    # Test with custom values
    middleware = AnthropicPromptCachingMiddleware(
        type="ephemeral", ttl="1h", min_messages_to_cache=5
    )

    # Create a mock ChatAnthropic instance
    mock_chat_anthropic = MagicMock(spec=ChatAnthropic)
    mock_chat_anthropic._llm_type = "anthropic-chat"

    fake_request = ModelRequest(
        model=mock_chat_anthropic,
        messages=[HumanMessage("Hello")] * 6,
        system_prompt=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello")] * 6},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    modified_request: ModelRequest | None = None

    async def mock_handler(req: ModelRequest) -> ModelResponse:
        nonlocal modified_request
        modified_request = req
        return ModelResponse(result=[AIMessage(content="mock response")])

    result = await middleware.awrap_model_call(fake_request, mock_handler)
    assert isinstance(result, ModelResponse)
    # Check that model_settings were passed through via the request
    assert modified_request is not None
    assert modified_request.model_settings == {
        "cache_control": {"type": "ephemeral", "ttl": "1h"}
    }


async def test_anthropic_prompt_caching_middleware_async_unsupported_model() -> None:
    """Test AnthropicPromptCachingMiddleware async path with unsupported model."""
    fake_request = ModelRequest(
        model=FakeToolCallingModel(),
        messages=[HumanMessage("Hello")],
        system_prompt=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello")]},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="raise")

    async def mock_handler(req: ModelRequest) -> ModelResponse:
        return ModelResponse(result=[AIMessage(content="mock response")])

    # Test that it raises an error for unsupported model instances
    with pytest.raises(
        ValueError,
        match=(
            "AnthropicPromptCachingMiddleware caching middleware only supports "
            "Anthropic models, not instances of"
        ),
    ):
        await middleware.awrap_model_call(fake_request, mock_handler)

    middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="warn")

    # Test warn behavior for unsupported model instances
    with warnings.catch_warnings(record=True) as w:
        result = await middleware.awrap_model_call(fake_request, mock_handler)
        assert isinstance(result, ModelResponse)
        assert len(w) == 1
        assert (
            "AnthropicPromptCachingMiddleware caching middleware only supports "
            "Anthropic models, not instances of"
        ) in str(w[-1].message)

    # Test ignore behavior
    middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")
    result = await middleware.awrap_model_call(fake_request, mock_handler)
    assert isinstance(result, ModelResponse)


async def test_anthropic_prompt_caching_middleware_async_min_messages() -> None:
    """Test async path respects min_messages_to_cache."""
    middleware = AnthropicPromptCachingMiddleware(min_messages_to_cache=5)

    mock_chat_anthropic = MagicMock(spec=ChatAnthropic)
    mock_chat_anthropic._llm_type = "anthropic-chat"

    # Test with fewer messages than minimum
    fake_request = ModelRequest(
        model=mock_chat_anthropic,
        messages=[HumanMessage("Hello")] * 3,
        system_prompt=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello")] * 3},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    modified_request: ModelRequest | None = None

    async def mock_handler(req: ModelRequest) -> ModelResponse:
        nonlocal modified_request
        modified_request = req
        return ModelResponse(result=[AIMessage(content="mock response")])

    result = await middleware.awrap_model_call(fake_request, mock_handler)
    assert isinstance(result, ModelResponse)
    # Cache control should NOT be added when message count is below minimum
    assert modified_request is not None
    assert modified_request.model_settings == {}


async def test_anthropic_prompt_caching_middleware_async_with_system_prompt() -> None:
    """Test async path counts system prompt in message count."""
    middleware = AnthropicPromptCachingMiddleware(
        type="ephemeral", ttl="1h", min_messages_to_cache=3
    )

    # Create a mock ChatAnthropic instance
    mock_chat_anthropic = MagicMock(spec=ChatAnthropic)
    mock_chat_anthropic._llm_type = "anthropic-chat"

    # Test with system prompt: 2 messages + 1 system = 3 total (meets minimum)
    fake_request = ModelRequest(
        model=mock_chat_anthropic,
        messages=[HumanMessage("Hello"), HumanMessage("World")],
        system_prompt="You are a helpful assistant",
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello"), HumanMessage("World")]},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    modified_request: ModelRequest | None = None

    async def mock_handler(req: ModelRequest) -> ModelResponse:
        nonlocal modified_request
        modified_request = req
        return ModelResponse(result=[AIMessage(content="mock response")])

    result = await middleware.awrap_model_call(fake_request, mock_handler)
    assert isinstance(result, ModelResponse)
    # Cache control should be added when system prompt pushes count to minimum
    assert modified_request is not None
    assert modified_request.model_settings == {
        "cache_control": {"type": "ephemeral", "ttl": "1h"}
    }


async def test_anthropic_prompt_caching_middleware_async_default_values() -> None:
    """Test async path with default middleware initialization."""
    # Test with default values (min_messages_to_cache=0)
    middleware = AnthropicPromptCachingMiddleware()

    # Create a mock ChatAnthropic instance
    mock_chat_anthropic = MagicMock(spec=ChatAnthropic)
    mock_chat_anthropic._llm_type = "anthropic-chat"

    # Single message should trigger caching with default settings
    fake_request = ModelRequest(
        model=mock_chat_anthropic,
        messages=[HumanMessage("Hello")],
        system_prompt=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": [HumanMessage("Hello")]},
        runtime=cast(Runtime, object()),
        model_settings={},
    )

    modified_request: ModelRequest | None = None

    async def mock_handler(req: ModelRequest) -> ModelResponse:
        nonlocal modified_request
        modified_request = req
        return ModelResponse(result=[AIMessage(content="mock response")])

    result = await middleware.awrap_model_call(fake_request, mock_handler)
    assert isinstance(result, ModelResponse)
    # Check that model_settings were added with default values
    assert modified_request is not None
    assert modified_request.model_settings == {
        "cache_control": {"type": "ephemeral", "ttl": "5m"}
    }


class TestSystemMessageCaching:
    """Tests for system message cache_control tagging."""

    def _make_request(
        self,
        system_message: SystemMessage | None = None,
        **kwargs: Any,
    ) -> ModelRequest:
        mock_model = MagicMock(spec=ChatAnthropic)
        defaults: dict[str, Any] = {
            "model": mock_model,
            "messages": [HumanMessage("Hello")],
            "system_message": system_message,
            "tool_choice": None,
            "tools": [],
            "response_format": None,
            "state": {"messages": [HumanMessage("Hello")]},
            "runtime": cast(Runtime, object()),
            "model_settings": {},
        }
        defaults.update(kwargs)
        return ModelRequest(**defaults)

    def _run(self, request: ModelRequest) -> ModelRequest:
        middleware = AnthropicPromptCachingMiddleware()
        captured: ModelRequest | None = None

        def handler(req: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = req
            return ModelResponse(result=[AIMessage(content="ok")])

        middleware.wrap_model_call(request, handler)
        assert captured is not None
        return captured

    def _get_content_blocks(self, result: ModelRequest) -> list[dict[str, Any]]:
        assert result.system_message is not None
        content = result.system_message.content
        assert isinstance(content, list)
        return cast("list[dict[str, Any]]", content)

    def test_tags_last_block_of_string_system_message(self) -> None:
        result = self._run(self._make_request(SystemMessage("Base prompt")))
        blocks = self._get_content_blocks(result)
        assert len(blocks) == 1
        assert blocks[0]["text"] == "Base prompt"
        assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}

    def test_tags_only_last_block_of_multi_block_system_message(self) -> None:
        msg = SystemMessage(
            content=[
                {"type": "text", "text": "Block 1"},
                {"type": "text", "text": "Block 2"},
                {"type": "text", "text": "Block 3"},
            ]
        )
        blocks = self._get_content_blocks(self._run(self._make_request(msg)))
        assert len(blocks) == 3
        assert "cache_control" not in blocks[0]
        assert "cache_control" not in blocks[1]
        assert blocks[2]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}

    def test_does_not_mutate_original_system_message(self) -> None:
        original_content: list[str | dict[str, str]] = [
            {"type": "text", "text": "Block 1"},
            {"type": "text", "text": "Block 2"},
        ]
        msg = SystemMessage(content=original_content)
        self._run(self._make_request(msg))
        assert "cache_control" not in original_content[1]

    def test_passes_through_when_no_system_message(self) -> None:
        result = self._run(self._make_request(system_message=None))
        assert result.system_message is None

    def test_passes_through_when_system_message_has_empty_string(self) -> None:
        msg = SystemMessage(content="")
        result = self._run(self._make_request(msg))
        assert result.system_message is not None
        assert result.system_message.content == ""

    def test_passes_through_when_system_message_has_empty_list(self) -> None:
        msg = SystemMessage(content=[])
        result = self._run(self._make_request(msg))
        assert result.system_message is not None
        assert result.system_message.content == []

    def test_preserves_non_text_block_types(self) -> None:
        msg = SystemMessage(
            content=[
                {"type": "text", "text": "Prompt"},
                {"type": "custom_type", "data": "value"},
            ]
        )
        blocks = self._get_content_blocks(self._run(self._make_request(msg)))
        assert blocks[0] == {"type": "text", "text": "Prompt"}
        assert blocks[1]["type"] == "custom_type"
        assert blocks[1]["data"] == "value"
        assert blocks[1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}

    def test_respects_custom_ttl(self) -> None:
        middleware = AnthropicPromptCachingMiddleware(ttl="1h")
        request = self._make_request(SystemMessage("Prompt"))
        captured: ModelRequest | None = None

        def handler(req: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = req
            return ModelResponse(result=[AIMessage(content="ok")])

        middleware.wrap_model_call(request, handler)
        assert captured is not None
        blocks = self._get_content_blocks(captured)
        assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


class TestToolCaching:
    """Tests for tool definition cache_control tagging."""

    def _make_request(
        self,
        tools: list[Any] | None = None,
        **kwargs: Any,
    ) -> ModelRequest:
        mock_model = MagicMock(spec=ChatAnthropic)
        defaults: dict[str, Any] = {
            "model": mock_model,
            "messages": [HumanMessage("Hello")],
            "system_message": None,
            "tool_choice": None,
            "tools": tools or [],
            "response_format": None,
            "state": {"messages": [HumanMessage("Hello")]},
            "runtime": cast(Runtime, object()),
            "model_settings": {},
        }
        defaults.update(kwargs)
        return ModelRequest(**defaults)

    def _run(self, request: ModelRequest) -> ModelRequest:
        middleware = AnthropicPromptCachingMiddleware()
        captured: ModelRequest | None = None

        def handler(req: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = req
            return ModelResponse(result=[AIMessage(content="ok")])

        middleware.wrap_model_call(request, handler)
        assert captured is not None
        return captured

    def test_tags_only_last_tool_with_cache_control(self) -> None:
        @tool
        def get_weather(location: str) -> str:
            """Get weather for a location."""
            return "sunny"

        @tool
        def get_time(timezone: str) -> str:
            """Get time in a timezone."""
            return "12:00"

        result = self._run(self._make_request(tools=[get_weather, get_time]))
        assert result.tools is not None
        assert len(result.tools) == 2
        first = result.tools[0]
        assert isinstance(first, BaseTool)
        assert first.extras is None or "cache_control" not in first.extras
        last = result.tools[1]
        assert isinstance(last, BaseTool)
        assert last.extras is not None
        assert last.extras["cache_control"] == {"type": "ephemeral", "ttl": "5m"}

    def test_does_not_mutate_original_tools(self) -> None:
        @tool
        def my_tool(x: str) -> str:
            """A tool."""
            return x

        original_extras = my_tool.extras
        self._run(self._make_request(tools=[my_tool]))
        assert my_tool.extras is original_extras

    def test_preserves_existing_extras(self) -> None:
        @tool(extras={"defer_loading": True})
        def my_tool(x: str) -> str:
            """A tool."""
            return x

        result = self._run(self._make_request(tools=[my_tool]))
        assert result.tools is not None
        t = result.tools[0]
        assert isinstance(t, BaseTool)
        assert t.extras is not None
        assert t.extras["defer_loading"] is True
        assert t.extras["cache_control"] == {
            "type": "ephemeral",
            "ttl": "5m",
        }

    def test_passes_through_empty_tools(self) -> None:
        result = self._run(self._make_request(tools=[]))
        assert result.tools == []

    def test_passes_through_none_tools(self) -> None:
        result = self._run(self._make_request(tools=None))
        assert result.tools == []

    def test_respects_custom_ttl(self) -> None:
        @tool
        def my_tool(x: str) -> str:
            """A tool."""
            return x

        middleware = AnthropicPromptCachingMiddleware(ttl="1h")
        request = self._make_request(tools=[my_tool])
        captured: ModelRequest | None = None

        def handler(req: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = req
            return ModelResponse(result=[AIMessage(content="ok")])

        middleware.wrap_model_call(request, handler)
        assert captured is not None
        assert captured.tools is not None
        t = captured.tools[0]
        assert isinstance(t, BaseTool)
        assert t.extras is not None
        assert t.extras["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }


class TestBedrockCompatibility:
    """The middleware applies caching uniformly across transports.

    `model_settings["cache_control"]` is always set; the chat model layer
    (`ChatAnthropic._get_request_payload`) translates the kwarg to the wire
    format the active transport accepts — top-level for the direct API,
    block-level for Bedrock.
    """

    def _bedrock_model(self) -> Any:
        mock_model = MagicMock(spec=ChatAnthropic)
        mock_model._llm_type = "anthropic-bedrock-chat"
        return mock_model

    def _make_request(self, model: Any, **kwargs: Any) -> ModelRequest:
        defaults: dict[str, Any] = {
            "model": model,
            "messages": [HumanMessage("Hello")],
            "system_message": None,
            "tool_choice": None,
            "tools": [],
            "response_format": None,
            "state": {"messages": [HumanMessage("Hello")]},
            "runtime": cast(Runtime, object()),
            "model_settings": {},
        }
        defaults.update(kwargs)
        return ModelRequest(**defaults)

    def _capture(self, request: ModelRequest) -> ModelRequest:
        middleware = AnthropicPromptCachingMiddleware()
        captured: ModelRequest | None = None

        def handler(req: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = req
            return ModelResponse(result=[AIMessage(content="ok")])

        middleware.wrap_model_call(request, handler)
        assert captured is not None
        return captured

    def test_sets_model_settings_cache_control_for_bedrock(self) -> None:
        request = self._make_request(self._bedrock_model())
        captured = self._capture(request)
        assert captured.model_settings["cache_control"] == {
            "type": "ephemeral",
            "ttl": "5m",
        }

    def test_tags_system_message_for_bedrock(self) -> None:
        request = self._make_request(
            self._bedrock_model(),
            system_message=SystemMessage("Base prompt"),
        )
        captured = self._capture(request)
        assert captured.system_message is not None
        content = captured.system_message.content
        assert isinstance(content, list)
        assert content[-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}  # type: ignore[index]

    def test_tags_tools_for_bedrock(self) -> None:
        @tool
        def my_tool(x: str) -> str:
            """A tool."""
            return x

        request = self._make_request(self._bedrock_model(), tools=[my_tool])
        captured = self._capture(request)
        assert captured.tools is not None
        last = captured.tools[-1]
        assert isinstance(last, BaseTool)
        assert last.extras is not None
        assert last.extras["cache_control"] == {"type": "ephemeral", "ttl": "5m"}

    async def test_sets_model_settings_cache_control_for_bedrock_async(self) -> None:
        request = self._make_request(self._bedrock_model())
        middleware = AnthropicPromptCachingMiddleware()
        captured: ModelRequest | None = None

        async def handler(req: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = req
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(request, handler)
        assert captured is not None
        assert captured.model_settings["cache_control"] == {
            "type": "ephemeral",
            "ttl": "5m",
        }


class TestAutoTTL:
    """Tests for `ttl='auto'` resolution across top-level and nested runs."""

    def _make_request(
        self,
        *,
        runtime: Any = None,
        system_message: SystemMessage | None = None,
        tools: list[Any] | None = None,
    ) -> ModelRequest:
        mock_model = MagicMock(spec=ChatAnthropic)
        mock_model._llm_type = "anthropic-chat"
        return ModelRequest(
            model=mock_model,
            messages=[HumanMessage("Hello")],
            system_message=system_message,
            tool_choice=None,
            tools=tools or [],
            response_format=None,
            state={"messages": [HumanMessage("Hello")]},
            runtime=runtime if runtime is not None else cast("Runtime", object()),
            model_settings={},
        )

    def test_auto_ttl_initialization_keeps_default_5m(self) -> None:
        default_mw = AnthropicPromptCachingMiddleware()
        auto_mw = AnthropicPromptCachingMiddleware(ttl="auto")
        assert default_mw.ttl == "5m"
        assert auto_mw.ttl == "auto"

    async def test_auto_ttl_uses_1h_for_top_level_thread_sync_and_async(self) -> None:
        from types import SimpleNamespace

        @tool
        def ping(x: str) -> str:
            """Ping tool."""
            return x

        runtime = SimpleNamespace(
            execution_info=SimpleNamespace(
                thread_id="thread-1",
                checkpoint_ns="model:abc",
            )
        )
        req = self._make_request(
            runtime=runtime,
            system_message=SystemMessage("System"),
            tools=[ping],
        )
        middleware = AnthropicPromptCachingMiddleware(ttl="auto")

        captured_sync: ModelRequest | None = None

        def sync_handler(r: ModelRequest) -> ModelResponse:
            nonlocal captured_sync
            captured_sync = r
            return ModelResponse(result=[AIMessage(content="ok")])

        middleware.wrap_model_call(req, sync_handler)
        assert captured_sync is not None
        assert captured_sync.model_settings["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }
        assert captured_sync.system_message is not None
        sys_content = captured_sync.system_message.content
        assert isinstance(sys_content, list)
        assert sys_content[-1]["cache_control"] == {  # type: ignore[index]
            "type": "ephemeral",
            "ttl": "1h",
        }
        tool_obj = captured_sync.tools[0]
        assert isinstance(tool_obj, BaseTool)
        assert tool_obj.extras is not None
        assert tool_obj.extras["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }

        captured_async: ModelRequest | None = None

        async def async_handler(r: ModelRequest) -> ModelResponse:
            nonlocal captured_async
            captured_async = r
            return ModelResponse(result=[AIMessage(content="ok")])

        await middleware.awrap_model_call(req, async_handler)
        assert captured_async is not None
        assert captured_async.model_settings["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }

    @pytest.mark.parametrize(
        "configurable",
        [
            {},
            {"thread_id": ""},
            {"thread_id": "   "},
            {"thread_id": "thread-1", "checkpoint_ns": "tools:111|model:222"},
        ],
    )
    def test_auto_ttl_uses_5m_without_top_level_thread(
        self, configurable: dict[str, str]
    ) -> None:
        from langchain_core.runnables.config import var_child_runnable_config

        middleware = AnthropicPromptCachingMiddleware(ttl="auto")
        req = self._make_request()
        captured: ModelRequest | None = None

        def handler(r: ModelRequest) -> ModelResponse:
            nonlocal captured
            captured = r
            return ModelResponse(result=[AIMessage(content="ok")])

        token = var_child_runnable_config.set({"configurable": configurable})
        try:
            middleware.wrap_model_call(req, handler)
        finally:
            var_child_runnable_config.reset(token)

        assert captured is not None
        assert captured.model_settings["cache_control"] == {
            "type": "ephemeral",
            "ttl": "5m",
        }

    def test_auto_ttl_in_langgraph_top_level_vs_tool_subagent(self) -> None:
        from typing import Any as TypingAny

        from langchain.agents import create_agent
        from langchain.agents.middleware.types import AgentMiddleware
        from langchain_core.language_models.fake_chat_models import (
            GenericFakeChatModel,
        )
        from langgraph.checkpoint.memory import InMemorySaver

        class _FakeAnthropic(ChatAnthropic):
            _responses: list[AIMessage]

            def __init__(self, responses: list[AIMessage]) -> None:
                super().__init__(model="claude-sonnet-4-6", anthropic_api_key="test")
                object.__setattr__(self, "_responses", list(responses))

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None,
                **kwargs: TypingAny,
            ) -> ChatResult:
                msg = self._responses.pop(0)
                return ChatResult(generations=[ChatGeneration(message=msg)])

            def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
                return self

        seen_ttls: list[tuple[str, str]] = []

        class _ObserverMiddleware(AgentMiddleware):
            def __init__(self, label: str) -> None:
                self.label = label

            def wrap_model_call(self, request: ModelRequest, handler: Any) -> Any:
                cc = request.model_settings.get("cache_control", {})
                seen_ttls.append((self.label, cc.get("ttl", "")))
                return handler(request)

        @tool
        def delegate(query: str) -> str:
            """Run nested subagent."""
            sub_model = _FakeAnthropic([AIMessage(content="sub reply")])
            sub = create_agent(
                sub_model,
                tools=[],
                middleware=[
                    AnthropicPromptCachingMiddleware(ttl="auto"),
                    _ObserverMiddleware("subagent"),
                ],
            )
            sub.invoke({"messages": [{"role": "user", "content": query}]})
            return "delegated"

        top_model = _FakeAnthropic(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "delegate", "args": {"query": "hi"}, "id": "c1"}
                    ],
                ),
                AIMessage(content="done"),
            ]
        )
        parent = create_agent(
            top_model,
            tools=[delegate],
            middleware=[
                AnthropicPromptCachingMiddleware(ttl="auto"),
                _ObserverMiddleware("top"),
            ],
            checkpointer=InMemorySaver(),
        )
        parent.invoke(
            {"messages": [{"role": "user", "content": "start"}]},
            config={"configurable": {"thread_id": "main-thread"}},
        )

        # Scheduled / stateless run without thread_id should also use 5m.
        stateless_model = _FakeAnthropic([AIMessage(content="stateless")])
        stateless = create_agent(
            stateless_model,
            tools=[],
            middleware=[
                AnthropicPromptCachingMiddleware(ttl="auto"),
                _ObserverMiddleware("stateless"),
            ],
        )
        stateless.invoke({"messages": [{"role": "user", "content": "job"}]})

        # Keep FakeToolCallingModel import referenced cleanly in module.
        assert isinstance(GenericFakeChatModel(messages=iter([])), BaseChatModel)
        assert seen_ttls == [
            ("top", "1h"),
            ("subagent", "5m"),
            ("top", "1h"),
            ("stateless", "5m"),
        ]
