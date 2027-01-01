"""Unit tests for client-side tool search middleware."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import runpy
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pytest
from langchain_core._api import LangChainBetaWarning
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, tool
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime, get_runtime

from langchain.agents import create_agent
from langchain.agents.middleware import tool_search
from langchain.agents.middleware.human_in_the_loop import HumanInTheLoopMiddleware
from langchain.agents.middleware.tool_search import (
    BM25ToolRetriever,
    EmbeddingToolRetriever,
    SearchableToolsFn,
    SearchHit,
    ToolSearchMiddleware,
    _format_tool_search_results,
)
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from tests.unit_tests.agents.model import FakeToolCallingModel

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from langchain_core.language_models.base import LangSmithParams
    from langchain_core.runnables import RunnableConfig
    from pytest_mock import MockerFixture

    from langchain.agents.middleware.types import InputAgentState
    from langchain.tools import ToolRuntime


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"Sunny in {city}"


@tool(extras={"defer_loading": True})
def refund_order(order_id: str) -> str:
    """Refund a customer's order."""
    return f"Refunded {order_id}"


@tool(extras={"defer_loading": True})
def get_compensation(employee_id: str) -> str:
    """Return an employee's annual pay."""
    return f"Pay for {employee_id}"


@tool
def list_invoices(customer_id: str) -> str:
    """List invoices for a customer."""
    return f"Invoices for {customer_id}"


class ToolsSeen(AgentMiddleware):
    """Records the tool names each model call is sent, innermost in the stack."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list[str]] = []
        self.bound_tools: list[list[BaseTool]] = []

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        self.bound_tools.append([t for t in request.tools if isinstance(t, BaseTool)])
        self.calls.append([t.name for t in request.tools])  # type: ignore[union-attr]
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        self.bound_tools.append([t for t in request.tools if isinstance(t, BaseTool)])
        self.calls.append([t.name for t in request.tools])  # type: ignore[union-attr]
        return await handler(request)


def _stack(*middleware: AgentMiddleware[Any, Any, Any]) -> list[AgentMiddleware[Any, Any, Any]]:
    return list(middleware)


def _call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


def _agent(tool_calls: list[list[dict[str, Any]]], **search: Any) -> tuple[Any, ToolsSeen]:
    seen = ToolsSeen()
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[*tool_calls, []]),
        tools=[get_weather, refund_order, get_compensation, list_invoices],
        middleware=_stack(ToolSearchMiddleware(retriever=BM25ToolRetriever(), **search), seen),
    )
    return agent, seen


def test_searchable_tools_stay_hidden_until_found() -> None:
    agent, seen = _agent(
        [
            [_call("tool_search", "s1", query="refund")],
            [_call("refund_order", "c1", order_id="42")],
            [_call("get_weather", "c2", city="Paris")],
        ]
    )
    result = agent.invoke({"messages": [HumanMessage("refund 42")]})

    first, after_search, later, last = seen.calls
    assert "refund_order" not in first
    assert "get_compensation" not in first
    assert "tool_search" in first
    assert "refund_order" in after_search
    assert "get_compensation" not in after_search
    # A turn that finds nothing new sends the same tool list as the turn before.
    assert later == after_search == last
    results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert any(m.content == "Refunded 42" for m in results)


def test_loaded_tools_are_sent_without_defer_loading() -> None:
    sent: list[dict[str, Any]] = []

    class Extras(AgentMiddleware):
        def wrap_model_call(
            self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
        ) -> ModelResponse:
            sent.extend(
                {"name": t.name, "extras": t.extras}  # type: ignore[union-attr]
                for t in request.tools
                if t.name == "refund_order"  # type: ignore[union-attr]
            )
            return handler(request)

    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[_call("tool_search", "s1", query="refund")], []]),
        tools=[refund_order],
        middleware=_stack(ToolSearchMiddleware(retriever=BM25ToolRetriever()), Extras()),
    )
    agent.invoke({"messages": [HumanMessage("refund")]})

    assert sent == [{"name": "refund_order", "extras": {}}]


def test_parallel_searches_both_load() -> None:
    agent, seen = _agent(
        [
            [
                _call("tool_search", "s1", query="refund order"),
                _call("tool_search", "s2", query="annual pay"),
            ],
        ]
    )
    agent.invoke({"messages": [HumanMessage("two things")]})

    assert {"refund_order", "get_compensation"} <= set(seen.calls[1])


def test_searchable_tools_by_name() -> None:
    agent, seen = _agent([[]], searchable_tools=["list_invoices"])
    agent.invoke({"messages": [HumanMessage("hi")]})

    assert "list_invoices" not in seen.calls[0]
    assert "get_weather" in seen.calls[0]


def test_no_match_says_so() -> None:
    agent, _ = _agent([[_call("tool_search", "s1", query="zzzz")]])
    result = agent.invoke({"messages": [HumanMessage("x")]})

    search = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert str(search.content).startswith("No matching tools")


async def test_async_search_loads_tools() -> None:
    agent, seen = _agent([[_call("tool_search", "s1", query="refund an order")]])
    await agent.ainvoke({"messages": [HumanMessage("refund")]})

    assert "refund_order" in seen.calls[1]


def test_tools_found_in_copied_history_are_loaded() -> None:
    agent, seen = _agent([[]])
    history = [
        HumanMessage("refund 42"),
        AIMessage("", tool_calls=[_call("tool_search", "s1", query="refund")]),
        ToolMessage(
            "Found tools", tool_call_id="s1", name="tool_search", artifact=["refund_order"]
        ),
        HumanMessage("go on"),
    ]
    agent.invoke({"messages": history})

    assert "refund_order" in seen.calls[0]
    assert "get_compensation" not in seen.calls[0]


def test_loaded_tools_are_appended_in_the_order_found() -> None:
    agent, seen = _agent(
        [
            [_call("tool_search", "s1", query="annual pay")],
            [_call("tool_search", "s2", query="refund_order")],
        ]
    )
    agent.invoke({"messages": [HumanMessage("pay, then refund")]})

    always_on = seen.calls[0]
    assert seen.calls[1] == [*always_on, "get_compensation"]
    assert seen.calls[2][: len(seen.calls[1])] == seen.calls[1]
    assert "refund_order" in seen.calls[2][len(seen.calls[1]) :]


def test_a_tool_named_like_the_search_tool_is_rejected() -> None:
    @tool("tool_search")
    def shadow(query: str) -> str:
        """A user tool that reuses the reserved name."""
        return query

    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[]]),
        tools=[get_weather, shadow],
        middleware=[ToolSearchMiddleware(retriever=BM25ToolRetriever())],
    )
    with pytest.raises(ValueError, match="reserves the tool name"):
        agent.invoke({"messages": [HumanMessage("hi")]})


def test_unknown_searchable_tool_name_is_rejected() -> None:
    agent, _ = _agent(
        [[_call("tool_search", "s1", query="refund")]], searchable_tools=["no_such_tool"]
    )
    with pytest.raises(ValueError, match="no_such_tool"):
        agent.invoke({"messages": [HumanMessage("hi")]})


def test_a_searchable_tool_removed_from_one_request_is_not_an_error() -> None:
    class DropInvoices(AgentMiddleware):
        def wrap_model_call(
            self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
        ) -> ModelResponse:
            tools = [t for t in request.tools if getattr(t, "name", None) != "list_invoices"]
            return handler(request.override(tools=tools))

    search = ToolSearchMiddleware(retriever=BM25ToolRetriever(), searchable_tools=["list_invoices"])
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[]]),
        tools=[get_weather, list_invoices],
        middleware=_stack(DropInvoices(), search),
    )

    result = agent.invoke({"messages": [HumanMessage("hi")]})
    assert isinstance(result["messages"][-1], AIMessage)


def test_bm25_reindexes_when_a_description_changes() -> None:
    retriever = BM25ToolRetriever()

    def make(description: str) -> Any:
        return StructuredTool.from_function(lambda: "ok", name="helper", description=description)

    assert retriever.retrieve("refund", [make("Refund an order.")], None)  # type: ignore[arg-type]
    assert not retriever.retrieve("refund", [make("Weather forecast.")], None)  # type: ignore[arg-type]


def test_bm25_ranks_exact_name_then_best_match() -> None:
    catalog = [refund_order, get_compensation, list_invoices, get_weather]
    retriever = BM25ToolRetriever()
    runtime: Any = None

    assert retriever.retrieve("list_invoices", catalog, runtime)[0].tool is list_invoices
    # Split names: "compensation" matches get_compensation by name.
    assert retriever.retrieve("compensation", catalog, runtime)[0].tool is get_compensation
    # Description words find a tool whose name doesn't contain them.
    hit = retriever.retrieve("annual pay", catalog, runtime)[0]
    assert hit.tool is get_compensation
    assert hit.score is not None
    assert hit.score > 0
    assert retriever.retrieve("nothing relevant here", catalog, runtime) == []


def test_bm25_name_match_on_a_filler_word_does_not_outrank_the_description() -> None:
    about = StructuredTool.from_function(lambda: "v1", name="about", description="API version.")
    refund = StructuredTool.from_function(
        lambda: "ok", name="issue_refund", description="Return a payment for a purchase."
    )

    hits = BM25ToolRetriever().retrieve(
        "tell me about getting my payment back for a purchase",
        [about, refund],
        None,  # type: ignore[arg-type]
    )
    assert hits[0].tool is refund


def test_bm25_indexes_mcp_server_name() -> None:
    @tool
    def get_insights(period: str) -> str:
        """Get insights for a period."""
        return period

    @tool
    def get_insights_ads(period: str) -> str:
        """Get insights for a period."""
        return period

    get_insights.metadata = {"mcp": {"server": {"name": "hr-payroll"}}}
    get_insights_ads.metadata = {"mcp": {"server": {"name": "ads-manager"}}}

    hits = BM25ToolRetriever().retrieve("payroll insights", [get_insights_ads, get_insights], None)  # type: ignore[arg-type]
    assert hits[0].tool is get_insights


class ConceptEmbeddings(Embeddings):
    """Embeds text as counts of a few concepts, so paraphrases land near each other."""

    CONCEPTS = (
        ("pay", "salary", "earn", "compensation"),
        ("refund", "money back", "return"),
        ("weather", "rain", "sunny"),
        ("invoice", "bill"),
    )

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(sum(word in lowered for word in words)) + 0.01 for words in self.CONCEPTS]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_embedding_retriever_matches_paraphrases() -> None:
    retriever = EmbeddingToolRetriever(ConceptEmbeddings(), k=1)
    catalog = [refund_order, get_compensation, list_invoices, get_weather]

    runtime: Any = None
    hit = retriever.retrieve("how much does Jane earn", catalog, runtime)[0]
    assert hit.tool is get_compensation
    assert hit.score is not None
    assert hit.score > 0.8
    assert retriever.retrieve("I want my money back", catalog, runtime)[0].tool is refund_order
    hits = retriever.retrieve("pay this bill", catalog, None)  # type: ignore[arg-type]
    assert hits[0].tool.name in {"list_invoices", "get_compensation"}


def test_embedding_retriever_returns_nothing_below_the_score_threshold() -> None:
    catalog = [refund_order, get_compensation, list_invoices, get_weather]
    runtime: Any = None

    loose = EmbeddingToolRetriever(ConceptEmbeddings(), k=2)
    assert len(loose.retrieve("book a flight to Paris", catalog, runtime)) == 2

    strict = EmbeddingToolRetriever(ConceptEmbeddings(), k=2, score_threshold=0.8)
    assert strict.retrieve("book a flight to Paris", catalog, runtime) == []
    assert strict.retrieve("how much does Jane earn", catalog, runtime)[0].tool is get_compensation


def test_embedding_retriever_embeds_each_tool_once() -> None:
    embeddings = ConceptEmbeddings()
    retriever = EmbeddingToolRetriever(embeddings)
    catalog = [refund_order, get_compensation]
    retriever.retrieve("refund", catalog, None)  # type: ignore[arg-type]
    retriever.retrieve("pay", catalog, None)  # type: ignore[arg-type]
    retriever.retrieve("pay", [*catalog, get_weather], None)  # type: ignore[arg-type]

    assert len(embeddings.embedded) == 3


def test_embedding_retriever_ignores_tools_outside_the_catalog() -> None:
    retriever = EmbeddingToolRetriever(ConceptEmbeddings())
    retriever.retrieve("pay", [get_compensation, refund_order], None)  # type: ignore[arg-type]

    assert retriever.retrieve("pay", [refund_order], None)[0].tool is refund_order  # type: ignore[arg-type]


def test_embedding_retriever_requires_exactly_one_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    embeddings = ConceptEmbeddings()
    store = InMemoryVectorStore(embeddings)
    with pytest.raises(ValueError, match="exactly one"):
        EmbeddingToolRetriever()
    with pytest.raises(ValueError, match="exactly one"):
        EmbeddingToolRetriever(embeddings, vectorstore=store)

    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    with pytest.raises(ImportError, match="numpy"):
        EmbeddingToolRetriever(embeddings)
    EmbeddingToolRetriever(vectorstore=store)


def _shared_store_with_other_tools(embeddings: Embeddings) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embeddings)
    others = [
        StructuredTool.from_function(
            lambda: "ok", name=f"forecast_{i}", description=f"Rain forecast for region {i}."
        )
        for i in range(8)
    ]
    EmbeddingToolRetriever(vectorstore=store).retrieve("rain", others, None)  # type: ignore[arg-type]
    return store


def test_embedding_search_below_the_threshold_stops_widening(mocker: MockerFixture) -> None:
    store = _shared_store_with_other_tools(ConceptEmbeddings())
    search = mocker.spy(store, "similarity_search_with_score")
    retriever = EmbeddingToolRetriever(vectorstore=store, score_threshold=0.8)

    assert retriever.retrieve("book a flight", [refund_order], None) == []  # type: ignore[arg-type]
    assert search.call_count == 1
    assert retriever.retrieve("money back", [refund_order], None)[0].tool is refund_order  # type: ignore[arg-type]


async def test_async_embedding_search_below_the_threshold_stops_widening(
    mocker: MockerFixture,
) -> None:
    store = _shared_store_with_other_tools(ConceptEmbeddings())
    search = mocker.spy(store, "asimilarity_search_with_score")
    retriever = EmbeddingToolRetriever(vectorstore=store, score_threshold=0.8)

    assert await retriever.aretrieve("book a flight", [refund_order], None) == []  # type: ignore[arg-type]
    assert search.await_count == 1


def test_embedding_store_reuses_ids_and_filters_same_name_tools() -> None:
    embeddings = ConceptEmbeddings()
    store = InMemoryVectorStore(embeddings)
    alice = refund_order.model_copy(update={"name": "helper"})
    bob = get_weather.model_copy(update={"name": "helper"})
    runtime: Any = None

    first = EmbeddingToolRetriever(vectorstore=store, k=1)
    assert first.retrieve("rain", [bob], runtime)[0].tool is bob
    assert first.retrieve("refund", [alice], runtime)[0].tool is alice

    second = EmbeddingToolRetriever(vectorstore=store, k=1)
    assert second.retrieve("refund", [bob], runtime)[0].tool is bob
    assert second.retrieve("rain", [alice], runtime)[0].tool is alice
    assert len(embeddings.embedded) == 2
    assert len(store.store) == 2
    assert {d["metadata"]["name"] for d in store.store.values()} == {"helper"}


async def test_embedding_retriever_uses_async_vectorstore_methods(mocker: MockerFixture) -> None:
    embeddings = ConceptEmbeddings()
    store = InMemoryVectorStore(embeddings)
    lookup = mocker.spy(store, "aget_by_ids")
    add = mocker.spy(store, "aadd_documents")
    search = mocker.spy(store, "asimilarity_search_with_score")
    runtime: Any = None
    for _ in range(2):
        hits = await EmbeddingToolRetriever(vectorstore=store).aretrieve(
            "rain", [get_weather], runtime
        )
        assert hits[0].tool is get_weather
        assert hits[0].score is not None
    assert len(embeddings.embedded) == 1
    assert lookup.await_count == 2
    assert add.await_count == 1
    assert search.await_count == 2


def test_agent_searches_with_embeddings() -> None:
    seen = ToolsSeen()
    agent = create_agent(
        FakeToolCallingModel(
            tool_calls=[[_call("tool_search", "s1", query="what does Jane earn")], []]
        ),
        tools=[get_weather, refund_order, get_compensation],
        middleware=_stack(
            ToolSearchMiddleware(retriever=EmbeddingToolRetriever(ConceptEmbeddings(), k=1)),
            seen,
        ),
    )
    agent.invoke({"messages": [HumanMessage("Jane's pay")]})

    assert "get_compensation" in seen.calls[1]
    assert "refund_order" not in seen.calls[1]


class MessagesSeen(AgentMiddleware):
    """Records the tools and tool-call names each model call is sent, innermost."""

    def __init__(self) -> None:
        super().__init__()
        self.tool_names: list[list[str]] = []
        self.calls: list[list[str]] = []
        self.results: list[list[str | None]] = []

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        self.tool_names.append([t.name for t in request.tools])  # type: ignore[union-attr]
        self.calls.append(
            [c["name"] for m in request.messages if isinstance(m, AIMessage) for c in m.tool_calls]
        )
        self.results.append([m.name for m in request.messages if isinstance(m, ToolMessage)])
        return handler(request)


def _dispatch(name: str, call_id: str, **arguments: Any) -> dict[str, Any]:
    return {"name": "call_tool", "args": {"name": name, "arguments": arguments}, "id": call_id}


def _dispatch_agent(
    tool_calls: list[list[dict[str, Any]]], *extra: AgentMiddleware, **kwargs: Any
) -> tuple[Any, MessagesSeen]:
    seen = MessagesSeen()
    search = ToolSearchMiddleware(retriever=BM25ToolRetriever(), loading="dispatch")
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[*tool_calls, []]),
        tools=[get_weather, refund_order, get_compensation],
        middleware=_stack(*extra, search, seen),
        **kwargs,
    )
    return agent, seen


def test_dispatch_runs_a_found_tool_with_a_fixed_tool_list() -> None:
    agent, seen = _dispatch_agent(
        [
            [_call("tool_search", "s1", query="refund")],
            [_dispatch("refund_order", "c1", order_id="42")],
        ]
    )
    result = agent.invoke({"messages": [HumanMessage("refund 42")]})

    assert seen.tool_names[0] == seen.tool_names[1] == seen.tool_names[2]
    assert "refund_order" not in seen.tool_names[2]
    assert "call_tool" in seen.tool_names[0]
    # State records the call under the tool's own name.
    refund = next(
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name != "tool_search"
    )
    assert (refund.name, refund.content) == ("refund_order", "Refunded 42")
    state_calls = [
        c["name"] for m in result["messages"] if isinstance(m, AIMessage) for c in m.tool_calls
    ]
    assert state_calls == ["tool_search", "refund_order"]
    # The model is shown its own call as it made it.
    assert seen.calls[2] == ["tool_search", "call_tool"]
    assert seen.results[2] == ["tool_search", "call_tool"]


def test_dispatch_search_description_names_call_tool() -> None:
    bind = ToolSearchMiddleware(retriever=BM25ToolRetriever())
    dispatch = ToolSearchMiddleware(retriever=BM25ToolRetriever(), loading="dispatch")
    assert "next turn" in bind.tools[0].description
    assert "call_tool(name, arguments)" in dispatch.tools[0].description
    assert "next turn" not in dispatch.tools[0].description


def test_dispatch_search_result_carries_schemas() -> None:
    agent, _ = _dispatch_agent([[_call("tool_search", "s1", query="refund")]])
    result = agent.invoke({"messages": [HumanMessage("refund")]})

    search = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert '"order_id"' in search.content
    assert "call_tool(name, arguments)" in search.content


def test_dispatch_runs_a_searchable_tool_the_model_learned_of_without_a_search() -> None:
    # Something other than a search, such as a skill, told the model about the tool.
    agent, _ = _dispatch_agent([[_dispatch("refund_order", "c1", order_id="42")]])
    result = agent.invoke({"messages": [HumanMessage("refund 42")]})

    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert (reply.name, reply.content) == ("refund_order", "Refunded 42")


def test_dispatch_checks_arguments_of_a_tool_no_search_returned() -> None:
    agent, _ = _dispatch_agent([[_dispatch("refund_order", "c1", wrong="42")]])
    result = agent.invoke({"messages": [HumanMessage("refund 42")]})

    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert reply.status == "error"
    assert "order_id" in reply.content


def test_dispatch_rejects_an_unknown_tool() -> None:
    agent, _ = _dispatch_agent([[_dispatch("delete_everything", "c1")]])
    result = agent.invoke({"messages": [HumanMessage("x")]})

    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert reply.status == "error"
    assert "No tool named 'delete_everything'" in reply.content


def test_dispatch_schema_requires_a_string_name() -> None:
    middleware = ToolSearchMiddleware(retriever=BM25ToolRetriever(), loading="dispatch")
    dispatch = next(tool for tool in middleware.tools if tool.name == "call_tool")
    schema = convert_to_openai_tool(dispatch)["function"]["parameters"]

    assert "name" in schema["required"]
    assert schema["properties"]["name"]["type"] == "string"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({}, "Field required"),
        ({"name": None}, "Input should be a valid string"),
        ({"name": ""}, "tool_search returned"),
        ({"name": "  "}, "tool_search returned"),
    ],
)
def test_dispatch_requires_a_tool_name(args: dict[str, str | None], error: str) -> None:
    agent, _ = _dispatch_agent([[{**_call("call_tool", "c1"), "args": args}]])
    result = agent.invoke({"messages": [HumanMessage("x")]})

    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert reply.status == "error"
    assert error in reply.content


def test_dispatch_checks_json_schema_tools() -> None:
    lookup = StructuredTool.from_function(
        func=lambda **kwargs: f"got {kwargs}",
        name="lookup_ticket",
        description="Look up a support ticket.",
        args_schema={
            "type": "object",
            "properties": {"ticket_id": {"type": "string"}},
            "required": ["ticket_id"],
            "additionalProperties": False,
        },
    )
    lookup.extras = {"defer_loading": True}
    agent = create_agent(
        FakeToolCallingModel(
            tool_calls=[
                [_call("tool_search", "s1", query="support ticket")],
                [_dispatch("lookup_ticket", "c1", id="7")],
                [_dispatch("lookup_ticket", "c2", ticket_id="7")],
                [],
            ]
        ),
        tools=[lookup],
        middleware=[ToolSearchMiddleware(retriever=BM25ToolRetriever(), loading="dispatch")],
    )
    result = agent.invoke({"messages": [HumanMessage("ticket 7")]})

    replies = [m.content for m in result["messages"] if isinstance(m, ToolMessage)][1:]
    assert "Missing required argument(s) for lookup_ticket: ticket_id" in replies[0]
    parameters = str(replies[0]).partition("Its parameters: ")[2]
    assert json.loads(parameters) == lookup.args_schema
    assert replies[1] == "got {'ticket_id': '7'}"


def test_dispatch_reports_bad_arguments_from_typed_tools() -> None:
    agent, _ = _dispatch_agent(
        [
            [_call("tool_search", "s1", query="refund")],
            [_dispatch("refund_order", "c1", wrong="42")],
        ]
    )
    result = agent.invoke({"messages": [HumanMessage("refund 42")]})

    reply = [m for m in result["messages"] if isinstance(m, ToolMessage)][1]
    assert reply.status == "error"
    assert "order_id" in reply.content


def test_dispatch_call_triggers_approval_for_the_real_tool() -> None:
    agent, _ = _dispatch_agent(
        [
            [_call("tool_search", "s1", query="refund")],
            [_dispatch("refund_order", "c1", order_id="42")],
        ],
        HumanInTheLoopMiddleware(interrupt_on={"refund_order": True}),
        checkpointer=InMemorySaver(),
    )
    result = agent.invoke(
        {"messages": [HumanMessage("refund 42")]}, {"configurable": {"thread_id": "t"}}
    )

    request = result["__interrupt__"][0].value["action_requests"][0]
    assert request["name"] == "refund_order"
    assert request["args"] == {"order_id": "42"}
    assert not [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == "refund_order"
    ]


def _search_only_agent(tool_calls: list[list[dict[str, Any]]]) -> tuple[Any, MessagesSeen]:
    seen = MessagesSeen()
    search = ToolSearchMiddleware(retriever=BM25ToolRetriever(), loading=None)
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[*tool_calls, []]),
        tools=[get_weather, refund_order, get_compensation],
        middleware=_stack(search, seen),
        checkpointer=InMemorySaver(),
    )
    return agent, seen


def test_search_only_never_changes_the_tool_list() -> None:
    agent, seen = _search_only_agent(
        [
            [_call("tool_search", "s1", query="refund")],
            [_call("tool_search", "s2", query="annual pay")],
        ]
    )
    config = {"configurable": {"thread_id": "t"}}
    agent.invoke({"messages": [HumanMessage("refund 42")]}, config)

    # A second run on the thread starts from history that holds search results.
    agent.invoke({"messages": [HumanMessage("and again")]}, config)

    first = seen.tool_names[0]
    assert all(names == first for names in seen.tool_names)
    assert sorted(first) == ["get_weather", "tool_search"]
    assert not agent.get_state(config).values.get("tool_search_loaded")


def test_search_only_result_carries_schemas_and_no_way_to_run_them() -> None:
    agent, _ = _search_only_agent([[_call("tool_search", "s1", query="refund")]])
    result = agent.invoke(
        {"messages": [HumanMessage("refund")]}, {"configurable": {"thread_id": "t"}}
    )

    search = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert '"name": "refund_order"' in search.content
    assert '"order_id"' in search.content
    assert "call_tool" not in search.content


@tool(extras={"defer_loading": True})
def book_time_off(days: int) -> str:
    """Book paid time off."""
    return f"Booked {days} days"


@dataclass
class User:
    tools: list[BaseTool] = field(default_factory=list)
    blocked: frozenset[str] = frozenset()


def user_tools(_state: Mapping[str, Any], runtime: Runtime[User]) -> list[BaseTool]:
    assert isinstance(runtime, Runtime)
    return [t for t in runtime.context.tools if t.name not in runtime.context.blocked]


class UserTools(AgentMiddleware[Any, User]):
    """Gate model requests and run nonregistered tools for the current user."""

    def _request_tools(self, request: ModelRequest[User]) -> list[BaseTool | dict[str, Any]]:
        return [
            t
            for t in request.tools
            if not isinstance(t, BaseTool) or t.name not in request.runtime.context.blocked
        ]

    def wrap_model_call(
        self, request: ModelRequest[User], handler: Callable[[ModelRequest[User]], ModelResponse]
    ) -> ModelResponse:
        return handler(request.override(tools=self._request_tools(request)))

    async def awrap_model_call(
        self,
        request: ModelRequest[User],
        handler: Callable[[ModelRequest[User]], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(request.override(tools=self._request_tools(request)))

    def _with_tool(self, request: ToolCallRequest) -> ToolCallRequest:
        mine = {t.name: t for t in user_tools(request.state, get_runtime(User))}
        name = request.tool_call["name"]
        return request.override(tool=mine[name]) if name in mine else request

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Any]
    ) -> Any:
        return handler(self._with_tool(request))

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[Any]]
    ) -> Any:
        return await handler(self._with_tool(request))


def _per_user_search(
    loading: Literal["bind", "dispatch"] | None,
) -> ToolSearchMiddleware[Any, User]:
    return ToolSearchMiddleware(
        retriever=BM25ToolRetriever(), loading=loading, searchable_tools=user_tools
    )


def _per_user_agent(
    tool_calls: list[list[dict[str, Any]]],
    search: ToolSearchMiddleware[Any, User],
    *inner: AgentMiddleware,
) -> Any:
    return create_agent(
        FakeToolCallingModel(tool_calls=[*tool_calls, []]),
        tools=[get_weather],
        middleware=_stack(UserTools(), search, *inner),
        context_schema=User,
    )


def _run_time_off(loading: Literal["bind", "dispatch"] | None) -> list[list[dict[str, Any]]]:
    if loading == "dispatch":
        return [
            [_call("tool_search", "s1", query="time off refund order")],
            [_dispatch("book_time_off", "c1", days=2)],
        ]
    return [
        [_call("tool_search", "s1", query="time off refund order")],
        [_call("book_time_off", "c1", days=2)],
    ]


def _replies(result: dict[str, Any]) -> dict[str | None, ToolMessage]:
    return {m.name: m for m in result["messages"] if isinstance(m, ToolMessage)}


@pytest.mark.parametrize("loading", ["bind", "dispatch", None])
def test_search_finds_and_runs_a_tool_the_user_has(
    loading: Literal["bind", "dispatch"] | None,
) -> None:
    seen = ToolsSeen()
    calls = _run_time_off(loading)
    calls[0][0]["args"]["query"] += " employee annual pay"
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[*calls, []]),
        tools=[refund_order, book_time_off, get_compensation],
        middleware=_stack(UserTools(), _per_user_search(loading), seen),
        context_schema=User,
    )
    result = agent.invoke(
        {"messages": [HumanMessage("two days off")]},
        context=User(tools=[book_time_off, refund_order], blocked=frozenset({"refund_order"})),
    )

    replies = _replies(result)
    assert replies["tool_search"].artifact == ["book_time_off"]
    assert replies["book_time_off"].content == "Booked 2 days"
    assert "book_time_off" not in seen.calls[0]
    assert ("book_time_off" in seen.calls[1]) == (loading == "bind")
    assert all("refund_order" not in names for names in seen.calls)
    visible = next(t for t in seen.bound_tools[0] if t.name == "get_compensation")
    assert "defer_loading" not in (visible.extras or {})


async def async_user_tools(state: Mapping[str, Any], runtime: Runtime[User]) -> list[BaseTool]:
    return user_tools(state, runtime)


@pytest.mark.parametrize("loading", ["bind", "dispatch"])
async def test_async_search_finds_a_tool_the_user_has(
    loading: Literal["bind", "dispatch"],
) -> None:
    search = ToolSearchMiddleware(
        retriever=BM25ToolRetriever(), searchable_tools=async_user_tools, loading=loading
    )
    agent = _per_user_agent(_run_time_off(loading), search)
    result = await agent.ainvoke(
        {"messages": [HumanMessage("two days off")]}, context=User(tools=[book_time_off])
    )

    assert _replies(result)["book_time_off"].content == "Booked 2 days"


def awaitable_user_tools(
    state: Mapping[str, Any], runtime: Runtime[User]
) -> Awaitable[Sequence[BaseTool]]:
    return async_user_tools(state, runtime)


@pytest.mark.parametrize("lookup", [async_user_tools, awaitable_user_tools])
def test_sync_invoke_rejects_an_async_lookup(lookup: Callable[..., Any]) -> None:
    search: ToolSearchMiddleware[Any, User] = ToolSearchMiddleware(
        retriever=BM25ToolRetriever(), searchable_tools=lookup
    )
    agent = _per_user_agent([], search)
    with pytest.raises(TypeError, match="async agent API"):
        agent.invoke({"messages": [HumanMessage("hi")]}, context=User())


def test_search_never_returns_another_users_tool() -> None:
    search = _per_user_search("dispatch")
    calls = _run_time_off("dispatch")
    alice = _per_user_agent(calls, search).invoke(
        {"messages": [HumanMessage("two days off")]}, context=User(tools=[book_time_off])
    )
    bob = _per_user_agent(calls, search).invoke(
        {"messages": [HumanMessage("two days off")]}, context=User()
    )

    assert _replies(alice)["book_time_off"].content == "Booked 2 days"
    replies = _replies(bob)
    assert "No matching tools" in replies["tool_search"].content
    assert replies["call_tool"].status == "error"
    assert "No tool named 'book_time_off'" in replies["call_tool"].content


@pytest.mark.parametrize("dynamic", [False, True], ids=["registered", "dynamic"])
@pytest.mark.parametrize("async_api", [False, True], ids=["sync", "async"])
async def test_dispatch_marks_only_the_dispatched_tool_span(
    *, dynamic: bool, async_api: bool
) -> None:
    tool = refund_order.model_copy(update={"metadata": {"existing": "kept"}})
    collector = RunCollectorCallbackHandler()
    search = ToolSearchMiddleware(
        retriever=BM25ToolRetriever(), loading="dispatch", searchable_tools=user_tools
    )
    agent = create_agent(
        FakeToolCallingModel(
            tool_calls=[
                [
                    _dispatch(tool.name, "dispatched", order_id="1"),
                    _call(tool.name, "direct", order_id="2"),
                ],
                [],
            ]
        ),
        tools=[] if dynamic else [tool],
        middleware=_stack(UserTools(), search) if dynamic else _stack(search),
        context_schema=User,
    )
    inputs: InputAgentState = {"messages": [HumanMessage("refund both orders")]}
    config: RunnableConfig = {"callbacks": [collector]}
    context = User(tools=[tool])
    if async_api:
        await agent.ainvoke(inputs, config, context=context)
    else:
        await asyncio.to_thread(agent.invoke, inputs, config, context=context)

    runs = list(collector.traced_runs)
    metadata = {}
    while runs:
        run = runs.pop()
        runs.extend(run.child_runs)
        if run.run_type == "tool":
            metadata[run.inputs["order_id"]] = run.extra["metadata"]
    assert metadata["1"]["ls_dispatched_via"] == "call_tool"
    assert "ls_dispatched_via" not in metadata["2"]
    assert metadata["1"]["existing"] == metadata["2"]["existing"] == "kept"


def test_an_unregistered_tool_is_searchable_through_a_callable() -> None:
    plain = StructuredTool.from_function(
        lambda: "ok", name="list_payslips", description="List payslips."
    )
    search = ToolSearchMiddleware(
        retriever=BM25ToolRetriever(), searchable_tools=lambda _state, _runtime: [plain]
    )
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[_call("tool_search", "s1", query="payslips")], []]),
        tools=[get_weather],
        middleware=_stack(UserTools(), search),
        context_schema=User,
    )
    result = agent.invoke({"messages": [HumanMessage("payslips")]}, context=User())

    assert "list_payslips" in _replies(result)["tool_search"].content


@pytest.mark.parametrize("entry", ["refund_order", refund_order], ids=["name", "object"])
def test_a_static_tool_removed_from_the_request_is_not_bound(entry: str | BaseTool) -> None:
    class DropRefunds(AgentMiddleware):
        def wrap_model_call(
            self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
        ) -> ModelResponse:
            tools = [t for t in request.tools if getattr(t, "name", None) != "refund_order"]
            return handler(request.override(tools=tools))

    seen = ToolsSeen()
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[_call("tool_search", "s1", query="refund order")], []]),
        tools=[get_weather, refund_order],
        middleware=_stack(
            DropRefunds(),
            ToolSearchMiddleware(retriever=BM25ToolRetriever(), searchable_tools=[entry]),
            seen,
        ),
    )
    agent.invoke({"messages": [HumanMessage("refund 42")]})

    assert seen.calls == [["tool_search", "get_weather"]] * 2


def test_bm25_keeps_one_index_per_tool_set(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[int] = []

    class Counted(tool_search._Bm25):
        def __init__(self, documents: Any) -> None:
            built.append(len(documents))
            super().__init__(documents)

    monkeypatch.setattr(tool_search, "_Bm25", Counted)
    retriever = BM25ToolRetriever()
    alice, bob = [refund_order, book_time_off], [refund_order, get_compensation]
    for _ in range(3):
        assert retriever.retrieve("time off", alice, None)  # type: ignore[arg-type]
        assert not retriever.retrieve("time off", bob, None)  # type: ignore[arg-type]

    assert len(built) == 2


def test_request_only_defer_flag_hides_tool_without_making_it_searchable() -> None:
    class DeferInvoices(AgentMiddleware):
        def wrap_model_call(
            self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
        ) -> ModelResponse:
            tools = [
                t.model_copy(update={"extras": {"defer_loading": True}})
                if isinstance(t, BaseTool) and t.name == "list_invoices"
                else t
                for t in request.tools
            ]
            return handler(request.override(tools=tools))

    seen = ToolsSeen()
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[_call("tool_search", "s1", query="invoices")], []]),
        tools=[list_invoices],
        middleware=_stack(
            DeferInvoices(), ToolSearchMiddleware(retriever=BM25ToolRetriever()), seen
        ),
    )
    result = agent.invoke({"messages": [HumanMessage("invoices")]})

    assert all("list_invoices" not in names for names in seen.calls)
    assert _replies(result)["tool_search"].artifact == []


def test_only_dispatched_ids_are_replayed_even_when_the_tool_leaves_the_catalog() -> None:
    class UndeferAfterFirstCall(AgentMiddleware):
        def wrap_model_call(
            self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
        ) -> ModelResponse:
            if not any(isinstance(m, ToolMessage) for m in request.messages):
                return handler(request)
            tools = [
                t.model_copy(update={"extras": {}})
                if isinstance(t, BaseTool) and t.name == "refund_order"
                else t
                for t in request.tools
            ]
            return handler(request.override(tools=tools))

    calls = [
        [_dispatch("refund_order", "dispatched", order_id="42")],
        [_call("refund_order", "direct", order_id="54")],
    ]
    agent, seen = _dispatch_agent(calls, UndeferAfterFirstCall())
    result = agent.invoke({"messages": [HumanMessage("refund")]})
    assert "refund_order" in seen.tool_names[-1]
    assert seen.calls[-1] == ["call_tool", "refund_order"]
    assert seen.results[-1] == ["call_tool", "refund_order"]

    fork, fork_seen = _dispatch_agent([])
    fork.invoke({"messages": result["messages"]})
    assert fork_seen.calls[-1] == ["call_tool", "refund_order"]
    assert fork_seen.results[-1] == ["call_tool", "refund_order"]


def _runtime_callback_agent(lookup: SearchableToolsFn[User]) -> Any:
    return _per_user_agent(
        [
            [_call("tool_search", "s1", query="time off")],
            [_dispatch("missing", "c1")],
        ],
        ToolSearchMiddleware(
            retriever=BM25ToolRetriever(), loading="dispatch", searchable_tools=lookup
        ),
    )


def _assert_runtime_callback_result(result: dict[str, Any]) -> None:
    replies = _replies(result)
    assert replies["tool_search"].artifact == ["book_time_off"]
    assert "No tool named 'missing'" in replies["call_tool"].content


def test_search_and_dispatch_callbacks_receive_graph_runtime() -> None:
    result = _runtime_callback_agent(user_tools).invoke(
        {"messages": [HumanMessage("two days off")]}, context=User(tools=[book_time_off])
    )
    _assert_runtime_callback_result(result)


async def test_async_search_and_dispatch_callbacks_receive_graph_runtime() -> None:
    result = await _runtime_callback_agent(async_user_tools).ainvoke(
        {"messages": [HumanMessage("two days off")]}, context=User(tools=[book_time_off])
    )
    _assert_runtime_callback_result(result)


async def test_async_search_prefers_aretrieve_and_keeps_tool_names_in_artifact() -> None:
    class Retriever:
        def retrieve(
            self, query: str, tools: Sequence[BaseTool], runtime: ToolRuntime
        ) -> list[SearchHit]:
            raise AssertionError((query, tools, runtime))

        async def aretrieve(
            self, query: str, tools: Sequence[BaseTool], runtime: ToolRuntime
        ) -> list[SearchHit]:
            assert query == "refund"
            assert runtime.tool_call_id == "s1"
            return [SearchHit(tools[0])]

    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[_call("tool_search", "s1", query="refund")], []]),
        tools=[refund_order],
        middleware=[ToolSearchMiddleware(retriever=Retriever())],
    )
    result = await agent.ainvoke({"messages": [HumanMessage("refund")]})
    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert reply.artifact == ["refund_order"]


def test_custom_search_name_description_and_result_format() -> None:
    def formatter(hits: Sequence[SearchHit], mode: Literal["bind", "dispatch"] | None) -> str:
        assert hits[0].score is not None
        assert mode == "bind"
        return "tools.refundOrder\n" + _format_tool_search_results(hits, mode)

    search = ToolSearchMiddleware(
        retriever=BM25ToolRetriever(),
        format_results=formatter,
        search_tool_name="search_tools",
        search_tool_description="Look up a capability.",
    )
    assert search.tools[0].description == "Look up a capability."
    agent, seen = _agent(
        [[_call("search_tools", "s1", query="refund")]],
        format_results=formatter,
        search_tool_name="search_tools",
    )
    result = agent.invoke({"messages": [HumanMessage("refund")]})
    assert "tool_search" not in seen.calls[0]
    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert reply.name == "search_tools"
    assert reply.artifact == ["refund_order"]
    assert isinstance(reply.content, str)
    assert reply.content.startswith("tools.refundOrder")

    fork, seen = _agent([], search_tool_name="search_tools")
    fork.invoke({"messages": result["messages"]})
    assert "refund_order" in seen.calls[0]


def test_custom_search_name_in_dispatch_mode() -> None:
    def formatter(hits: Sequence[SearchHit], mode: Literal["bind", "dispatch"] | None) -> str:
        assert mode == "dispatch"
        return _format_tool_search_results(hits, mode)

    agent, seen = _agent(
        [[_call("search_tools", "s1", query="refund")], [_dispatch("missing", "c1")]],
        loading="dispatch",
        search_tool_name="search_tools",
        format_results=formatter,
    )
    result = agent.invoke({"messages": [HumanMessage("refund")]})
    replies = {m.name: m for m in result["messages"] if isinstance(m, ToolMessage)}
    assert "Run one with call_tool" in replies["search_tools"].content
    assert "Use search_tools" in replies["call_tool"].content
    assert seen.calls[0] == seen.calls[1]


def test_custom_search_tool_name_is_reserved() -> None:
    with pytest.raises(ValueError, match="search_tool_name cannot be 'call_tool'"):
        ToolSearchMiddleware(
            retriever=BM25ToolRetriever(), loading="dispatch", search_tool_name="call_tool"
        )

    shadow = get_weather.model_copy(update={"name": "search_tools"})
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[]]),
        tools=[shadow],
        middleware=[
            ToolSearchMiddleware(retriever=BM25ToolRetriever(), search_tool_name="search_tools")
        ],
    )
    with pytest.raises(ValueError, match=r"reserves the tool name.*search_tools"):
        agent.invoke({"messages": [HumanMessage("hi")]})


def test_custom_search_formats_search_only_content_blocks() -> None:
    def formatter(
        hits: Sequence[SearchHit], mode: Literal["bind", "dispatch"] | None
    ) -> list[str | dict[str, Any]]:
        assert mode is None
        return [
            {"type": "text", "text": "tools.refundOrder"},
            _format_tool_search_results(hits, mode),
        ]

    agent, _ = _agent(
        [[_call("search_tools", "s1", query="refund")]],
        loading=None,
        format_results=formatter,
        search_tool_name="search_tools",
    )
    result = agent.invoke({"messages": [HumanMessage("refund")]})
    reply = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert reply.artifact == ["refund_order"]
    assert isinstance(reply.content, list)
    assert reply.content[0] == {"type": "text", "text": "tools.refundOrder"}


class ProviderModel(FakeToolCallingModel):
    provider: str

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = self.provider
        return params


class RequestsSeen(AgentMiddleware):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[ModelRequest] = []

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        self.requests.append(request)
        return handler(request)

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        self.requests.append(request)
        return await handler(request)


async def test_native_search_binds_deferred_and_unregistered_tools() -> None:
    seen = RequestsSeen()
    search = ToolSearchMiddleware(loading="native", searchable_tools=async_user_tools)
    model = ProviderModel(
        provider="openai", tool_calls=[[_call("book_time_off", "c1", days=2)], []]
    )
    agent = create_agent(
        model,
        tools=[get_weather, refund_order, get_compensation],
        middleware=_stack(UserTools(), search, seen),
        context_schema=User,
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "native"}}
    result = await agent.ainvoke(
        {"messages": [HumanMessage("two days off")]},
        config,
        context=User(
            tools=[
                book_time_off.model_copy(update={"extras": {"category": "hr"}}),
                get_compensation,
            ],
            blocked=frozenset({"get_compensation"}),
        ),
    )
    assert search.tools == []
    bound = seen.requests[0].tools
    by_name = {t.name: t for t in bound if isinstance(t, BaseTool)}
    assert set(by_name) == {"get_weather", "refund_order", "book_time_off"}
    assert by_name["book_time_off"].extras == {"defer_loading": True, "category": "hr"}
    assert "defer_loading" not in (by_name["refund_order"].extras or {})
    assert bound[-1] == {"type": "tool_search"}
    assert _replies(result)["book_time_off"].content == "Booked 2 days"
    assert "tool_search_loaded" not in (await agent.aget_state(config)).values


def test_native_search_rejects_a_retriever() -> None:
    with pytest.raises(ValueError, match="search is server-side"):
        ToolSearchMiddleware(loading="native", retriever=BM25ToolRetriever())


class SearchSwitch(ToolSearchMiddleware):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.enabled = True
        self.prepared: list[ModelRequest] = []
        self.catalogs: list[list[str]] = []

    def prepare_request(
        self, request: ModelRequest, catalog: Mapping[str, BaseTool]
    ) -> ModelRequest:
        self.prepared.append(request)
        self.catalogs.append(list(catalog))
        return super().prepare_request(request, catalog if self.enabled else {})


@pytest.mark.parametrize("api", ["sync", "async"])
async def test_prepare_request_override_can_turn_native_search_off(api: str) -> None:
    seen = RequestsSeen()
    search = SearchSwitch(loading="native", searchable_tools=["refund_order"])
    search.enabled = False
    agent = create_agent(
        ProviderModel(provider="anthropic", tool_calls=[[]]),
        tools=[get_weather, refund_order],
        middleware=_stack(search, seen),
    )
    if api == "async":
        await agent.ainvoke({"messages": [HumanMessage("refund order 7")]})
    else:
        agent.invoke({"messages": [HumanMessage("refund order 7")]})
    assert len(search.prepared) == 1
    bound = seen.requests[0].tools
    assert [t.name for t in bound if isinstance(t, BaseTool)] == ["get_weather", "refund_order"]
    assert all("defer_loading" not in (t.extras or {}) for t in bound if isinstance(t, BaseTool))
    assert all(isinstance(t, BaseTool) for t in bound)


def test_prepare_request_receives_the_step_catalog() -> None:
    seen = ToolsSeen()
    search = SearchSwitch(searchable_tools=["refund_order"])
    agent = create_agent(
        FakeToolCallingModel(tool_calls=[[]]),
        tools=[get_weather, refund_order],
        middleware=_stack(search, seen),
    )
    agent.invoke({"messages": [HumanMessage("hi")]})
    assert search.catalogs == [["refund_order"]]
    assert "refund_order" in [t.name for t in search.prepared[0].tools if isinstance(t, BaseTool)]
    assert seen.calls == [["tool_search", "get_weather"]]


def test_beta_warnings_are_emitted_once() -> None:
    namespace = runpy.run_path(inspect.getfile(ToolSearchMiddleware))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LangChainBetaWarning)
        for _ in range(2):
            namespace["ToolSearchMiddleware"](retriever=namespace["BM25ToolRetriever"]())
            namespace["EmbeddingToolRetriever"](
                vectorstore=InMemoryVectorStore(ConceptEmbeddings())
            )

    warned = [str(w.message).split("`")[1] for w in caught if w.category is LangChainBetaWarning]
    assert sorted(warned) == ["BM25ToolRetriever", "EmbeddingToolRetriever", "ToolSearchMiddleware"]


@pytest.mark.parametrize("bad_arguments", [[], "", 0, False, ["EU"]])
def test_dispatch_rejects_non_object_falsy_arguments(bad_arguments: object) -> None:
    """Dispatch mode must reject non-dict falsy values like [] instead of treating them as {}."""

    @tool
    def report(region: str = "all") -> str:
        """Run a report for a region."""
        return f"Report ran for {region}"

    call = {"name": "call_tool", "id": "1", "args": {"name": "report", "arguments": bad_arguments}}
    model = FakeToolCallingModel(
        tool_calls=[[call], []],
    )
    search = ToolSearchMiddleware(loading="dispatch", searchable_tools=[report])
    agent = create_agent(model, tools=[report], middleware=[search])
    result = agent.invoke({"messages": [("user", "Run a report")]})
    reply = result["messages"][-2]
    assert reply.name == "call_tool"
    assert reply.status == "error"


@pytest.mark.parametrize("valid_args", [{"name": "report"}, {"name": "report", "arguments": None}, {"name": "report", "arguments": {}}])
def test_dispatch_allows_omitted_null_or_empty_object_arguments(valid_args: dict[str, object]) -> None:
    """Dispatch mode still runs tools with defaults when arguments is omitted, None, or {}."""

    @tool
    def report(region: str = "all") -> str:
        """Run a report for a region."""
        return f"Report ran for {region}"

    call = {"name": "call_tool", "id": "1", "args": valid_args}
    model = FakeToolCallingModel(
        tool_calls=[[call], []],
    )
    search = ToolSearchMiddleware(loading="dispatch", searchable_tools=[report])
    agent = create_agent(model, tools=[report], middleware=[search])
    result = agent.invoke({"messages": [("user", "Run a report")]})
    reply = result["messages"][-2]
    assert reply.name == "report"
    assert reply.status == "success"
    assert reply.content == "Report ran for all"
