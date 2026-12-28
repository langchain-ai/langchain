"""Unit tests for tool emulator middleware."""

from collections.abc import Callable, Sequence
from itertools import cycle
from typing import Any, Literal

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.constants import TAG_NOSTREAM
from langgraph.types import Command
from pydantic import BaseModel, Field
from pytest_mock import MockerFixture
from typing_extensions import override

from langchain.agents import create_agent
from langchain.agents.middleware import LLMToolEmulator, TodoListMiddleware, ToolSearchMiddleware
from langchain.agents.middleware.internal_call_transformer import (
    INTERNAL_CALL_METADATA_KEY,
    _internal_call_metadata,
)
from langchain.messages import AIMessage, ToolMessage
from tests.unit_tests.agents.model import FakeToolCallingModel


@tool
def get_weather(location: str) -> str:
    """Get current weather for a location."""
    msg = "This tool should be emulated"
    raise NotImplementedError(msg)


@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    msg = "This tool should be emulated"
    raise NotImplementedError(msg)


@tool
def calculator(expression: str) -> str:
    """Perform mathematical calculations."""
    # This tool executes normally (not emulated)
    return f"Result: {eval(expression)}"  # noqa: S307


class FakeModel(GenericFakeChatModel):
    """Fake model that supports bind_tools."""

    tool_style: Literal["openai", "anthropic"] = "openai"

    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable[..., Any] | BaseTool],
        **_kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        if len(tools) == 0:
            msg = "Must provide at least one tool"
            raise ValueError(msg)

        tool_dicts = []
        for tool_ in tools:
            if isinstance(tool_, dict):
                tool_dicts.append(tool_)
                continue
            if not isinstance(tool_, BaseTool):
                msg = "Only BaseTool and dict is supported by FakeModel.bind_tools"
                raise TypeError(msg)

            # NOTE: this is a simplified tool spec for testing purposes only
            if self.tool_style == "openai":
                tool_dicts.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool_.name,
                        },
                    }
                )
            elif self.tool_style == "anthropic":
                tool_dicts.append(
                    {
                        "name": tool_.name,
                    }
                )

        return self.bind(tools=tool_dicts)


class FakeEmulatorModel(BaseChatModel):
    """Fake model for emulating tool responses."""

    responses: Sequence[str] = ("Emulated response",)
    response_index: int = 0

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        response = self.responses[self.response_index % len(self.responses)]
        self.response_index += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response))])

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        response = self.responses[self.response_index % len(self.responses)]
        self.response_index += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response))])

    @property
    def _llm_type(self) -> str:
        return "fake_emulator"


class ConfigCapturingEmulatorModel(BaseChatModel):
    """Fake model that captures the config passed to invoke/ainvoke."""

    captured_configs: list[RunnableConfig | None] = Field(default_factory=list, exclude=True)

    @override
    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        self.captured_configs.append(config)
        return AIMessage(content="Emulated response")

    @override
    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        self.captured_configs.append(config)
        return AIMessage(content="Emulated response")

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Emulated response"))]
        )

    @property
    def _llm_type(self) -> str:
        return "config-capturing-emulator"


class TestLLMToolEmulatorBasic:
    """Test basic tool emulator functionality."""

    def test_emulates_specified_tool_by_name(self) -> None:
        """Test that tools specified by name are emulated."""
        # Model that will call the tool
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "Paris"}}
                        ],
                    ),
                    AIMessage(content="The weather has been retrieved."),
                ]
            )
        )

        # Model that emulates tool responses
        emulator_model = FakeEmulatorModel(responses=["Emulated: 72°F, sunny in Paris"])

        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, calculator],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("What's the weather in Paris?")]})

        # Should complete without raising NotImplementedError
        assert isinstance(result["messages"][-1], AIMessage)

    def test_emulates_specified_tool_by_instance(self) -> None:
        """Test that tools specified by BaseTool instance are emulated."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "search_web", "id": "1", "args": {"query": "Python"}}],
                    ),
                    AIMessage(content="Search results retrieved."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: Python is a programming language"])

        emulator = LLMToolEmulator(tools=[search_web], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[search_web, calculator],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Search for Python")]})

        assert isinstance(result["messages"][-1], AIMessage)

    def test_non_emulated_tools_execute_normally(self) -> None:
        """Test that tools not in tools_to_emulate execute normally."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "calculator", "id": "1", "args": {"expression": "2+2"}}
                        ],
                    ),
                    AIMessage(content="The calculation is complete."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Should not be used"])

        # Only emulate get_weather, not calculator
        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, calculator],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Calculate 2+2")]})

        # Calculator should execute normally and return Result: 4
        tool_messages = [
            msg for msg in result["messages"] if hasattr(msg, "name") and msg.name == "calculator"
        ]
        assert len(tool_messages) > 0
        assert "Result: 4" in tool_messages[0].content

    def test_empty_tools_to_emulate_does_nothing(self) -> None:
        """Test that empty tools_to_emulate list means no emulation occurs."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "calculator", "id": "1", "args": {"expression": "5*5"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Should not be used"])

        emulator = LLMToolEmulator(tools=[], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[calculator],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Calculate 5*5")]})

        # Calculator should execute normally
        tool_messages = [
            msg for msg in result["messages"] if hasattr(msg, "name") and msg.name == "calculator"
        ]
        assert len(tool_messages) > 0
        assert "Result: 25" in tool_messages[0].content

    def test_none_tools_emulates_all(self) -> None:
        """Test that None tools means ALL tools are emulated (emulate_all behavior)."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "NYC"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: 65°F in NYC"])

        # tools=None means emulate ALL tools
        emulator = LLMToolEmulator(tools=None, model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("What's the weather in NYC?")]})

        # Should complete without raising NotImplementedError
        # (get_weather would normally raise NotImplementedError)
        assert isinstance(result["messages"][-1], AIMessage)


class TestLLMToolEmulatorMultipleTools:
    """Test emulating multiple tools."""

    def test_emulate_multiple_tools(self) -> None:
        """Test that multiple tools can be emulated."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "Paris"}},
                            {"name": "search_web", "id": "2", "args": {"query": "Paris"}},
                        ],
                    ),
                    AIMessage(content="Both tools executed."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(
            responses=["Emulated weather: 20°C", "Emulated search results for Paris"]
        )

        emulator = LLMToolEmulator(tools=["get_weather", "search_web"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, search_web, calculator],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Get weather and search for Paris")]})

        # Both tools should be emulated without raising NotImplementedError
        assert isinstance(result["messages"][-1], AIMessage)

    def test_mixed_emulated_and_real_tools(self) -> None:
        """Test that some tools can be emulated while others execute normally."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "NYC"}},
                            {"name": "calculator", "id": "2", "args": {"expression": "10*2"}},
                        ],
                    ),
                    AIMessage(content="Both completed."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: 65°F in NYC"])

        # Only emulate get_weather
        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, calculator],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Weather and calculate")]})

        tool_messages = [msg for msg in result["messages"] if hasattr(msg, "name")]
        assert len(tool_messages) >= 2

        # Calculator should have real result
        calc_messages = [msg for msg in tool_messages if msg.name == "calculator"]
        assert len(calc_messages) > 0
        assert "Result: 20" in calc_messages[0].content


class TestLLMToolEmulatorModelConfiguration:
    """Test custom model configuration for emulation."""

    def test_custom_model_string(self) -> None:
        """Test passing a model string for emulation."""
        # Just test that initialization works - don't require anthropic package
        try:
            emulator = LLMToolEmulator(
                tools=["get_weather"], model="anthropic:claude-sonnet-4-5-20250929"
            )
            assert emulator.model is not None
            assert "get_weather" in emulator.tools_to_emulate
        except ImportError:
            # If anthropic isn't installed, that's fine for this unit test
            pass

    def test_custom_model_instance(self) -> None:
        """Test passing a BaseChatModel instance for emulation."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "search_web", "id": "1", "args": {"query": "test"}}],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )

        custom_emulator_model = FakeEmulatorModel(responses=["Custom emulated response"])

        emulator = LLMToolEmulator(tools=["search_web"], model=custom_emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[search_web],
            middleware=[emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Search for test")]})

        # Should use the custom model for emulation
        assert isinstance(result["messages"][-1], AIMessage)

    def test_default_model_deprecated_and_missing_langchain_anthropic_raises_clear_error(
        self,
    ) -> None:
        """Test the `model=None` default path without `langchain-anthropic` installed.

        Regression test: omitting `model` used to either silently depend on
        `langchain-anthropic` or (in an earlier draft of this fix) raise a
        `TypeError` for a previously-supported call shape. It should instead
        keep working when a model provider is available, and raise an
        actionable `ImportError` (plus a `DeprecationWarning`) when it isn't.
        """
        with (
            pytest.warns(DeprecationWarning, match="deprecated"),
            pytest.raises(ImportError, match="langchain-anthropic"),
        ):
            LLMToolEmulator(tools=["get_weather"])

    def test_default_model_used_when_none(self, mocker: MockerFixture) -> None:
        """Test that the default model is used and a deprecation warning is raised."""
        fake_model = FakeEmulatorModel(responses=["response"])
        init_chat_model_mock = mocker.patch(
            "langchain.agents.middleware.tool_emulator.init_chat_model",
            return_value=fake_model,
        )

        with pytest.warns(DeprecationWarning, match="deprecated"):
            emulator = LLMToolEmulator(tools=["get_weather"])

        assert emulator.model is fake_model
        init_chat_model_mock.assert_called_once_with("anthropic:claude-sonnet-4-6", temperature=1)


class TestLLMToolEmulatorAsync:
    """Test async tool emulator functionality."""

    async def test_async_emulates_specified_tool_by_name(self) -> None:
        """Test that tools specified by name are emulated in async mode."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "Paris"}}
                        ],
                    ),
                    AIMessage(content="The weather has been retrieved."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: 72°F, sunny in Paris"])

        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, calculator],
            middleware=[emulator],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("What's the weather in Paris?")]})

        # Should complete without raising NotImplementedError
        assert isinstance(result["messages"][-1], AIMessage)

    async def test_async_emulates_specified_tool_by_instance(self) -> None:
        """Test that tools specified by BaseTool instance are emulated in async mode."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "search_web", "id": "1", "args": {"query": "Python"}}],
                    ),
                    AIMessage(content="Search results retrieved."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: Python is a programming language"])

        emulator = LLMToolEmulator(tools=[search_web], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[search_web, calculator],
            middleware=[emulator],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("Search for Python")]})

        assert isinstance(result["messages"][-1], AIMessage)

    async def test_async_non_emulated_tools_execute_normally(self) -> None:
        """Test that tools not in tools_to_emulate execute normally in async mode."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "calculator", "id": "1", "args": {"expression": "2+2"}}
                        ],
                    ),
                    AIMessage(content="The calculation is complete."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Should not be used"])

        # Only emulate get_weather, not calculator
        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, calculator],
            middleware=[emulator],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("Calculate 2+2")]})

        # Calculator should execute normally and return Result: 4
        tool_messages = [
            msg for msg in result["messages"] if hasattr(msg, "name") and msg.name == "calculator"
        ]
        assert len(tool_messages) > 0
        assert "Result: 4" in tool_messages[0].content

    async def test_async_none_tools_emulates_all(self) -> None:
        """Test that None tools means ALL tools are emulated in async mode."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "NYC"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: 65°F in NYC"])

        # tools=None means emulate ALL tools
        emulator = LLMToolEmulator(tools=None, model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather],
            middleware=[emulator],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("What's the weather in NYC?")]})

        # Should complete without raising NotImplementedError
        assert isinstance(result["messages"][-1], AIMessage)

    async def test_async_emulate_multiple_tools(self) -> None:
        """Test that multiple tools can be emulated in async mode."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "Paris"}},
                            {"name": "search_web", "id": "2", "args": {"query": "Paris"}},
                        ],
                    ),
                    AIMessage(content="Both tools executed."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(
            responses=["Emulated weather: 20°C", "Emulated search results for Paris"]
        )

        emulator = LLMToolEmulator(tools=["get_weather", "search_web"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, search_web, calculator],
            middleware=[emulator],
        )

        result = await agent.ainvoke(
            {"messages": [HumanMessage("Get weather and search for Paris")]}
        )

        # Both tools should be emulated without raising NotImplementedError
        assert isinstance(result["messages"][-1], AIMessage)

    async def test_async_mixed_emulated_and_real_tools(self) -> None:
        """Test that some tools can be emulated while others execute normally in async mode."""
        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "NYC"}},
                            {"name": "calculator", "id": "2", "args": {"expression": "10*2"}},
                        ],
                    ),
                    AIMessage(content="Both completed."),
                ]
            )
        )

        emulator_model = FakeEmulatorModel(responses=["Emulated: 65°F in NYC"])

        # Only emulate get_weather
        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(
            model=agent_model,
            tools=[get_weather, calculator],
            middleware=[emulator],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("Weather and calculate")]})

        tool_messages = [msg for msg in result["messages"] if hasattr(msg, "name")]
        assert len(tool_messages) >= 2

        # Calculator should have real result
        calc_messages = [msg for msg in tool_messages if msg.name == "calculator"]
        assert len(calc_messages) > 0
        assert "Result: 20" in calc_messages[0].content


class TestLLMToolEmulatorInternalCallMetadata:
    """Test that emulation calls are tagged as internal for stream filtering."""

    def test_wrap_tool_call_marks_internal_call(self) -> None:
        """`wrap_tool_call` should tag its model call as internal to middleware."""
        model = ConfigCapturingEmulatorModel()
        emulator = LLMToolEmulator(tools=["get_weather"], model=model)

        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "NYC"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])
        agent.invoke({"messages": [HumanMessage("Weather in NYC")]})

        assert len(model.captured_configs) == 1
        config = model.captured_configs[0]
        assert config is not None
        assert config["metadata"]["lc_source"] == "tool_emulation"
        assert (
            config["metadata"][INTERNAL_CALL_METADATA_KEY]
            == _internal_call_metadata()[INTERNAL_CALL_METADATA_KEY]
        )
        assert TAG_NOSTREAM in config["tags"]

    async def test_awrap_tool_call_marks_internal_call(self) -> None:
        """`awrap_tool_call` should tag its model call as internal to middleware."""
        model = ConfigCapturingEmulatorModel()
        emulator = LLMToolEmulator(tools=["get_weather"], model=model)

        agent_model = FakeModel(
            messages=cycle(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_weather", "id": "1", "args": {"location": "NYC"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])
        await agent.ainvoke({"messages": [HumanMessage("Weather in NYC")]})

        assert len(model.captured_configs) == 1
        config = model.captured_configs[0]
        assert config is not None
        assert config["metadata"]["lc_source"] == "tool_emulation"
        assert (
            config["metadata"][INTERNAL_CALL_METADATA_KEY]
            == _internal_call_metadata()[INTERNAL_CALL_METADATA_KEY]
        )
        assert TAG_NOSTREAM in config["tags"]


class TestLLMToolEmulatorStreamingEndToEnd:
    """End-to-end: a real emulation call must not leak into `run.messages`."""

    async def test_emulated_tool_call_excluded_from_messages_projection(self) -> None:
        """Drives `create_agent` with a real streaming emulator model.

        `GenericFakeChatModel` (unlike `FakeEmulatorModel`) actually streams
        via `_astream`, so this exercises the same token-leak path as a real
        provider. The agent's own two model turns (deciding to call the
        tool, then answering) always surface in `run.messages`, so a leak
        would show up as a *third* stream carrying the emulator's content.
        """
        agent_model = FakeToolCallingModel(
            tool_calls=[[{"name": "get_weather", "args": {"location": "NYC"}, "id": "tc1"}], []]
        )
        emulator_model = GenericFakeChatModel(messages=iter([AIMessage(content="XEMULATEDX")]))
        emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)

        agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])

        run = await agent.astream_events(
            {"messages": [HumanMessage("Weather in NYC?")]}, version="v3"
        )

        texts: list[str] = []
        async for msg in run.messages:
            text = ""
            async for chunk in msg.text:
                text += chunk
            texts.append(text)

        # Exactly the agent's two real turns — no separate stream for the
        # emulator's own call, and its content is never on its own.
        assert len(texts) == 2
        assert "XEMULATEDX" not in texts


def test_emulation_call_stays_off_the_messages_stream() -> None:
    weather_call = {
        "id": "tc1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location": "NYC"}'},
    }
    agent_model = FakeModel(
        messages=iter(
            [
                AIMessage(content="", additional_kwargs={"tool_calls": [weather_call]}),
                AIMessage(content="Done."),
            ]
        )
    )
    emulator_model = GenericFakeChatModel(messages=iter([AIMessage(content="EMULATED-WEATHER")]))
    emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)
    agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])

    parts = [
        part
        for part, _ in agent.stream(
            {"messages": [HumanMessage("Weather in NYC?")]}, stream_mode="messages"
        )
    ]

    assert [part.text for part in parts if isinstance(part, ToolMessage)] == ["EMULATED-WEATHER"]
    assert "".join(part.text for part in parts if isinstance(part, AIMessage)) == "Done."


def test_emulated_tool_message_keeps_only_text_blocks() -> None:
    """Reasoning blocks from the emulator model must not leak into the tool result."""
    agent_model = FakeToolCallingModel(
        tool_calls=[[{"name": "get_weather", "args": {"location": "NYC"}, "id": "tc1"}], []]
    )
    emulator_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content=[
                        {"type": "thinking", "thinking": "", "signature": "sig"},
                        {"type": "text", "text": "Sunny, 72F"},
                    ]
                )
            ]
        )
    )
    emulator = LLMToolEmulator(tools=["get_weather"], model=emulator_model)
    agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])

    result = agent.invoke({"messages": [HumanMessage("Weather in NYC?")]})

    tool_messages = [msg for msg in result["messages"] if isinstance(msg, ToolMessage)]
    assert [msg.content for msg in tool_messages] == ["Sunny, 72F"]


class TestLLMToolEmulatorDefaultScope:
    """Test `tools=None` skips unknown tools and state-updating middleware tools."""

    def test_none_tools_skips_unknown_tool_name(self) -> None:
        """Misspelled/unknown tool names should still return the invalid-tool error."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_wether", "id": "call_1", "args": {"location": "Paris"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.status == "error"
        assert "get_wether is not a valid tool" in tool_message.content

    async def test_async_none_tools_skips_unknown_tool_name(self) -> None:
        """Async `tools=None` should also return the invalid-tool error for unknown tools."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "get_wether", "id": "call_1", "args": {"location": "Paris"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])

        result = await agent.ainvoke({"messages": [HumanMessage("Hi")]})

        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.status == "error"
        assert "get_wether is not a valid tool" in tool_message.content

    def test_none_tools_runs_todo_list_middleware_tool(self) -> None:
        """`write_todos` returns a `Command` and must execute for real under `tools=None`."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_todos",
                                "id": "call_1",
                                "args": {"todos": [{"content": "Plan", "status": "pending"}]},
                            }
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(
            model=agent_model,
            tools=[get_weather],
            middleware=[TodoListMiddleware(), emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        assert result.get("todos") == [{"content": "Plan", "status": "pending"}]

    async def test_async_none_tools_runs_todo_list_middleware_tool(self) -> None:
        """Async `write_todos` should also execute for real under `tools=None`."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_todos",
                                "id": "call_1",
                                "args": {"todos": [{"content": "Plan", "status": "pending"}]},
                            }
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(
            model=agent_model,
            tools=[get_weather],
            middleware=[TodoListMiddleware(), emulator],
        )

        result = await agent.ainvoke({"messages": [HumanMessage("Hi")]})

        assert result.get("todos") == [{"content": "Plan", "status": "pending"}]

    def test_none_tools_runs_tool_search_middleware_tool(self) -> None:
        """`tool_search` should execute for real rather than returning emulated text."""

        @tool(extras={"defer_loading": True})
        def deferred_helper(x: int) -> int:
            """Double a number."""
            return x * 2

        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "tool_search", "id": "call_1", "args": {"query": "double"}}
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(
            model=agent_model,
            tools=[get_weather, deferred_helper],
            middleware=[ToolSearchMiddleware(), emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.content != "Emulated result"
        assert "deferred_helper" in tool_message.content

    def test_none_tools_runs_tool_search_dispatch_tool(self) -> None:
        """`ToolSearchMiddleware`'s `call_tool` dispatch tool must not be emulated."""

        @tool(extras={"defer_loading": True})
        def deferred_helper(x: int) -> int:
            """Double a number."""
            return x * 2

        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "call_tool",
                                "id": "call_1",
                                "args": {"name": "missing_tool", "arguments": {}},
                            }
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(
            model=agent_model,
            tools=[get_weather, deferred_helper],
            middleware=[ToolSearchMiddleware(loading="dispatch"), emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.status == "error"
        assert tool_message.content != "Emulated result"

    def test_none_tools_emulates_user_tool_alongside_todo_middleware(self) -> None:
        """User tools are still emulated while `write_todos` updates real state."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_todos",
                                "id": "call_1",
                                "args": {
                                    "todos": [{"content": "Check weather", "status": "pending"}]
                                },
                            },
                            {"name": "get_weather", "id": "call_2", "args": {"location": "Paris"}},
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Sunny, 72F"]))
        agent = create_agent(
            model=agent_model,
            tools=[get_weather],
            middleware=[TodoListMiddleware(), emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        assert result.get("todos") == [{"content": "Check weather", "status": "pending"}]
        weather_msgs = [
            msg
            for msg in result["messages"]
            if isinstance(msg, ToolMessage) and msg.name == "get_weather"
        ]
        assert [msg.content for msg in weather_msgs] == ["Sunny, 72F"]

    def test_none_tools_skips_union_command_tool(self) -> None:
        """Tools annotated with `Command[Any] | str` are skipped under `tools=None`."""

        @tool
        def update_state() -> Command[Any] | str:
            """Return a state update command."""
            return Command(
                update={"messages": [ToolMessage(content="real command", tool_call_id="call_1")]}
            )

        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "update_state", "id": "call_1", "args": {}}],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(model=FakeEmulatorModel(responses=["Emulated result"]))
        agent = create_agent(model=agent_model, tools=[update_state], middleware=[emulator])

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.content == "real command"

    def test_explicit_tools_can_still_emulate_write_todos(self) -> None:
        """Explicitly naming a middleware tool in `tools=[...]` still emulates it."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "write_todos",
                                "id": "call_1",
                                "args": {"todos": [{"content": "Plan", "status": "pending"}]},
                            }
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(
            tools=["write_todos"], model=FakeEmulatorModel(responses=["Emulated todos"])
        )
        agent = create_agent(
            model=agent_model,
            tools=[get_weather],
            middleware=[TodoListMiddleware(), emulator],
        )

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        assert result.get("todos") is None
        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.content == "Emulated todos"

    def test_explicit_tools_can_still_emulate_unregistered_tool(self) -> None:
        """Explicitly naming an unregistered/dynamic tool in `tools=[...]` still emulates it."""
        agent_model = FakeModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "dynamic_tool", "id": "call_1", "args": {}}],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )
        emulator = LLMToolEmulator(
            tools=["dynamic_tool"], model=FakeEmulatorModel(responses=["Emulated dynamic"])
        )
        agent = create_agent(model=agent_model, tools=[get_weather], middleware=[emulator])

        result = agent.invoke({"messages": [HumanMessage("Hi")]})

        tool_message = result["messages"][2]
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.status == "success"
        assert tool_message.content == "Emulated dynamic"
