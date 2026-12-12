"""Tests for middleware-registered stream transformers."""

# `run.tool_calls`/`run.subagents` are stream projections registered dynamically by
# `create_agent` (via langgraph-prebuilt's `ToolCallTransformer` and langchain's
# `SubagentTransformer`), not declared on langgraph's typed `GraphRunStream`
# (langgraph#8389). The `# type: ignore[attr-defined]` below self-remove once
# langgraph adds a `__getattr__` fallback (strict mode's `warn_unused_ignores`).

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from langchain_core._api import LangChainDeprecationWarning
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolCallTransformer
from langgraph.stream import StreamChannel, StreamTransformer

from langchain.agents.factory import create_agent
from langchain.agents.middleware import (
    LLMToolEmulator,
    LLMToolSelectorMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
)
from langchain.agents.middleware.internal_call_transformer import InternalCallTransformer
from langchain.agents.middleware.types import AgentMiddleware
from tests.unit_tests.agents.model import FakeToolCallingModel

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.stream._mux import TransformerFactory
    from langgraph.stream._types import ProtocolEvent

_MIGRATION_GUIDE = "https://docs.langchain.com/oss/python/migrate/event-streaming"


def _deprecation_messages(record: pytest.WarningsRecorder) -> list[str]:
    return [str(w.message) for w in record if issubclass(w.category, LangChainDeprecationWarning)]


def _deprecation_files(record: pytest.WarningsRecorder) -> list[str]:
    return [w.filename for w in record if issubclass(w.category, LangChainDeprecationWarning)]


class _MiddlewareMarker(StreamTransformer):
    """Marker transformer used to assert registration order."""

    required_stream_modes = ()

    def __init__(self, scope: tuple[str, ...] = ()) -> None:
        super().__init__(scope)
        self._log: StreamChannel[int] = StreamChannel()

    def init(self) -> dict[str, Any]:
        return {"middleware_marker": self._log}

    def process(self, event: ProtocolEvent) -> bool:
        del event
        return True


class _UserMarker(StreamTransformer):
    """Second marker to verify user-supplied transformers append last."""

    required_stream_modes = ()

    def __init__(self, scope: tuple[str, ...] = ()) -> None:
        super().__init__(scope)
        self._log: StreamChannel[int] = StreamChannel()

    def init(self) -> dict[str, Any]:
        return {"user_marker": self._log}

    def process(self, event: ProtocolEvent) -> bool:
        del event
        return True


def test_middleware_transformer_registered_on_compiled_graph() -> None:
    """A `transformers` factory declared on middleware is wired into the run mux."""

    class _Middleware(AgentMiddleware):
        transformers = (_MiddlewareMarker,)

    agent = create_agent(model=FakeToolCallingModel(), tools=[], middleware=[_Middleware()])

    run = agent.stream_events({"messages": [HumanMessage("hi")]}, version="v3")

    assert "middleware_marker" in run._mux.extensions
    # Drain to close the run cleanly.
    list(run.tool_calls)


def test_middleware_and_user_transformers_compose_in_order() -> None:
    """Order is: built-in `ToolCallTransformer` → middleware → user-supplied."""

    class _Middleware(AgentMiddleware):
        transformers = (_MiddlewareMarker,)

    agent = create_agent(
        model=FakeToolCallingModel(),
        tools=[],
        middleware=[_Middleware()],
        transformers=[_UserMarker],
    )

    run = agent.stream_events({"messages": [HumanMessage("hi")]}, version="v3")

    transformers = run._mux._transformers
    tool_call_idx = next(
        i for i, t in enumerate(transformers) if isinstance(t, ToolCallTransformer)
    )
    middleware_idx = next(i for i, t in enumerate(transformers) if isinstance(t, _MiddlewareMarker))
    user_idx = next(i for i, t in enumerate(transformers) if isinstance(t, _UserMarker))

    assert tool_call_idx < middleware_idx < user_idx, (
        "transformers must register as: built-in, then middleware, then user-supplied"
    )

    list(run.tool_calls)


def test_transformers_from_multiple_middleware_preserve_middleware_order() -> None:
    """Transformers across middleware register in middleware-list order."""

    class _MarkerA(_MiddlewareMarker):
        def init(self) -> dict[str, Any]:
            return {"marker_a": self._log}

    class _MarkerB(_MiddlewareMarker):
        def init(self) -> dict[str, Any]:
            return {"marker_b": self._log}

    class _MwA(AgentMiddleware):
        transformers = (_MarkerA,)

    class _MwB(AgentMiddleware):
        transformers = (_MarkerB,)

    agent = create_agent(
        model=FakeToolCallingModel(),
        tools=[],
        middleware=[_MwA(), _MwB()],
    )

    run = agent.stream_events({"messages": [HumanMessage("hi")]}, version="v3")

    transformers = run._mux._transformers
    idx_a = next(i for i, t in enumerate(transformers) if isinstance(t, _MarkerA))
    idx_b = next(i for i, t in enumerate(transformers) if isinstance(t, _MarkerB))
    assert idx_a < idx_b

    list(run.tool_calls)


def test_middleware_without_transformers_does_not_affect_registry() -> None:
    """Middleware that omits `transformers` leaves the default registry intact."""

    class _Middleware(AgentMiddleware):
        pass

    agent = create_agent(model=FakeToolCallingModel(), tools=[], middleware=[_Middleware()])
    run = agent.stream_events({"messages": [HumanMessage("hi")]}, version="v3")

    transformers = run._mux._transformers
    assert any(isinstance(t, ToolCallTransformer) for t in transformers)
    assert not any(isinstance(t, _MiddlewareMarker) for t in transformers)

    list(run.tool_calls)


@pytest.mark.parametrize("transformers", [[_UserMarker], []], ids=["factories", "empty"])
def test_caller_transformers_warn_deprecated(transformers: list[TransformerFactory]) -> None:
    with pytest.warns(LangChainDeprecationWarning) as record:
        create_agent(model=FakeToolCallingModel(), tools=[], transformers=transformers)

    messages = _deprecation_messages(record)
    assert len(messages) == 1, messages
    assert _deprecation_files(record) == [__file__]
    assert messages[0].startswith(
        "The `transformers` argument of `create_agent` was deprecated in langchain 1.7.0 "
        "and will be removed in 2.0.0."
    )
    assert _MIGRATION_GUIDE in messages[0]


@pytest.mark.parametrize(
    "factory",
    [_MiddlewareMarker, InternalCallTransformer],
    ids=["own_transformer", "internal_call_transformer"],
)
def test_middleware_transformers_from_outside_langchain_warn_deprecated(
    factory: TransformerFactory,
) -> None:
    class _Middleware(AgentMiddleware):
        transformers = (factory,)

    with pytest.warns(LangChainDeprecationWarning) as record:
        create_agent(model=FakeToolCallingModel(), tools=[], middleware=[_Middleware()])

    messages = _deprecation_messages(record)
    assert len(messages) == 1, messages
    assert _deprecation_files(record) == [__file__]
    assert messages[0].startswith(
        "`AgentMiddleware.transformers` (declared by `_Middleware`) was deprecated in "
        "langchain 1.7.0 and will be removed in 2.0.0."
    )
    assert _MIGRATION_GUIDE in messages[0]


def test_pii_middleware_subclass_does_not_warn(recwarn: pytest.WarningsRecorder) -> None:
    class _CustomPIIMiddleware(PIIMiddleware):
        pass

    middleware = _CustomPIIMiddleware("email", apply_to_output=True)
    assert middleware.transformers

    create_agent(model=FakeToolCallingModel(), tools=[], middleware=[middleware])

    assert _deprecation_messages(recwarn) == []


def _agent_with_builtin_middleware() -> tuple[
    CompiledStateGraph[Any, Any, Any, Any], dict[str, FakeToolCallingModel]
]:
    @tool
    def get_weather(location: str) -> str:
        """Get the weather for a location."""
        msg = f"{location} weather is emulated"
        raise NotImplementedError(msg)

    internal_models = {
        "summarization": FakeToolCallingModel(),
        "tool_selection": FakeToolCallingModel(
            tool_calls=[
                [
                    {
                        "name": "ToolSelectionResponse",
                        "args": {"tools": ["get_weather"]},
                        "id": "select",
                    }
                ]
            ]
        ),
        "tool_emulation": FakeToolCallingModel(),
    }
    agent = create_agent(
        model=FakeToolCallingModel(
            tool_calls=[[{"name": "get_weather", "args": {"location": "NYC"}, "id": "call"}], []]
        ),
        tools=[get_weather],
        middleware=[
            SummarizationMiddleware(
                model=internal_models["summarization"],
                trigger=("messages", 3),
                keep=("messages", 1),
            ),
            LLMToolSelectorMiddleware(model=internal_models["tool_selection"]),
            LLMToolEmulator(tools=["get_weather"], model=internal_models["tool_emulation"]),
            PIIMiddleware("email", apply_to_output=True),
        ],
    )
    return agent, internal_models


def test_builtin_middleware_without_transformers_argument_warns_nothing(
    recwarn: pytest.WarningsRecorder,
) -> None:
    agent, internal_models = _agent_with_builtin_middleware()

    agent.invoke({"messages": [HumanMessage("hi"), AIMessage("hello"), HumanMessage("NYC?")]})

    assert [name for name, model in internal_models.items() if not model.index] == []
    assert _deprecation_messages(recwarn) == []


async def test_builtin_middleware_without_transformers_argument_warns_nothing_async(
    recwarn: pytest.WarningsRecorder,
) -> None:
    agent, internal_models = _agent_with_builtin_middleware()

    await agent.ainvoke(
        {"messages": [HumanMessage("hi"), AIMessage("hello"), HumanMessage("NYC?")]}
    )

    assert [name for name, model in internal_models.items() if not model.index] == []
    assert _deprecation_messages(recwarn) == []
