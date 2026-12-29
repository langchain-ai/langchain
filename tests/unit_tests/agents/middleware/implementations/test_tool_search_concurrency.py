"""Regression tests for tool search when another request indexes during a search."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from langchain.agents import create_agent
from langchain.agents.middleware.tool_search import (
    EmbeddingToolRetriever,
    ToolSearchMiddleware,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


@tool
def search_docs(query: str) -> str:  # noqa: ARG001
    """Find documentation."""
    return "docs"


@tool
def search_tickets(query: str) -> str:  # noqa: ARG001
    """Find helpdesk tickets."""
    return "tickets"


class ControlledEmbeddings(Embeddings):
    """Block the first query embedding until the test releases it."""

    def __init__(self) -> None:
        self.a_waiting = asyncio.Event()
        self.a_resume = asyncio.Event()
        self.t_waiting = threading.Event()
        self.t_resume = threading.Event()
        self.delay = True

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "search_docs" in t else [0.8, 0.6] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if text == "A" and self.delay:
            self.t_waiting.set()
            self.t_resume.wait(10)
        return [0.8, 0.6]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        if text == "A" and self.delay:
            self.a_waiting.set()
            await self.a_resume.wait()
        return [0.8, 0.6]


class ScriptedModel(BaseChatModel):
    """Search once, then stop."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedModel:  # noqa: ARG002
        return self

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: Any = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> ChatResult:
        if any(isinstance(m, ToolMessage) for m in messages):
            msg = AIMessage(content="Done")
        else:
            query = next(m.content for m in messages if isinstance(m, HumanMessage))
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": "tool_search", "args": {"query": query}, "id": f"search-{query}"}
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@dataclass
class Context:
    team: str


def catalog(state: Any, runtime: Any) -> list[Any]:  # noqa: ARG001
    return [search_docs] if runtime.context.team == "docs" else [search_tickets]


def _agent(embeddings: ControlledEmbeddings, loading: str | None) -> Any:
    retriever = EmbeddingToolRetriever(embeddings, k=1)
    return create_agent(
        ScriptedModel(),
        middleware=[
            ToolSearchMiddleware(retriever=retriever, searchable_tools=catalog, loading=loading)
        ],
        context_schema=Context,
    )


def _artifact(result: dict[str, Any]) -> list[str]:
    message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    return message.artifact


@pytest.mark.parametrize("loading", [None, "bind", "dispatch"])
async def test_async_search_keeps_its_tool_when_another_request_indexes(
    loading: str | None,
) -> None:
    """A search must not lose its own tool to a concurrent catalog growth."""
    embeddings = ControlledEmbeddings()
    agent = _agent(embeddings, loading)

    async def invoke(query: str, team: str) -> dict[str, Any]:
        return await agent.ainvoke({"messages": [HumanMessage(query)]}, context=Context(team))

    first = asyncio.create_task(invoke("A", "docs"))
    await asyncio.wait_for(embeddings.a_waiting.wait(), 10)
    second = await invoke("B", "tickets")
    embeddings.a_resume.set()
    first_result = await asyncio.wait_for(first, 10)

    embeddings.delay = False
    sequential = await invoke("A", "docs")

    assert _artifact(second) == ["search_tickets"]
    assert _artifact(first_result) == ["search_docs"]
    assert _artifact(sequential) == ["search_docs"]


@pytest.mark.parametrize("loading", [None, "bind", "dispatch"])
def test_sync_search_keeps_its_tool_when_another_request_indexes(
    loading: str | None,
) -> None:
    """The synchronous path has the same guarantee."""
    embeddings = ControlledEmbeddings()
    agent = _agent(embeddings, loading)
    results: dict[str, dict[str, Any]] = {}

    def invoke(query: str, team: str, key: str) -> None:
        results[key] = agent.invoke({"messages": [HumanMessage(query)]}, context=Context(team))

    thread = threading.Thread(target=invoke, args=("A", "docs", "first"))
    thread.start()
    assert embeddings.t_waiting.wait(10)
    invoke("B", "tickets", "second")
    embeddings.t_resume.set()
    thread.join(15)
    assert not thread.is_alive()

    embeddings.delay = False
    invoke("A", "docs", "sequential")

    assert _artifact(results["second"]) == ["search_tickets"]
    assert _artifact(results["first"]) == ["search_docs"]
    assert _artifact(results["sequential"]) == ["search_docs"]
