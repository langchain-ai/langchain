"""Unit tests for client-side tool search middleware."""

from __future__ import annotations

import inspect
import runpy
import warnings
from typing import TYPE_CHECKING, Any, Literal

import pytest
from langchain_core._api import LangChainBetaWarning
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, tool

from langchain.agents import create_agent
from langchain.agents.middleware.tool_search import (
    BM25ToolRetriever,
    SearchHit,
    ToolSearchMiddleware,
    _format_tool_search_results,
)
from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse
from tests.unit_tests.agents.model import FakeToolCallingModel

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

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

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        self.calls.append([t.name for t in request.tools])  # type: ignore[union-attr]
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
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
    def formatter(hits: Sequence[SearchHit], mode: Literal["bind"]) -> str:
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


def test_beta_warning_is_emitted_once() -> None:
    namespace = runpy.run_path(inspect.getfile(ToolSearchMiddleware))
    search_class = namespace["ToolSearchMiddleware"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LangChainBetaWarning)
        for _ in range(2):
            search_class(retriever=BM25ToolRetriever())

    beta_warnings = [warning for warning in caught if warning.category is LangChainBetaWarning]
    assert len(beta_warnings) == 1
    assert "ToolSearchMiddleware" in str(beta_warnings[0].message)
