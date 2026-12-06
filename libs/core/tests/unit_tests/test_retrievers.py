from typing import Any

import pytest
from pydantic import Field
from typing_extensions import override

from langchain_core.callbacks import (
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class KwargsRetriever(BaseRetriever):
    received_kwargs: list[dict[str, Any]] = Field(default_factory=list)

    @override
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        self.received_kwargs.append(kwargs)
        return []


class RetrieverWithoutKwargs(BaseRetriever):
    @override
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return []


def test_invoke_forwards_kwargs_to_retriever() -> None:
    retriever = KwargsRetriever()
    filter_value = {"tenant": "A"}

    retriever.invoke("query", filter=filter_value)

    assert retriever.received_kwargs == [{"filter": filter_value}]


async def test_ainvoke_forwards_kwargs_to_sync_retriever() -> None:
    retriever = KwargsRetriever()
    filter_value = {"tenant": "A"}

    await retriever.ainvoke("query", filter=filter_value)

    assert retriever.received_kwargs == [{"filter": filter_value}]


def test_invoke_rejects_kwargs_for_retriever_without_kwargs() -> None:
    retriever = RetrieverWithoutKwargs()

    with pytest.raises(TypeError, match="filter"):
        retriever.invoke("query", filter={"tenant": "A"})


async def test_ainvoke_rejects_kwargs_for_retriever_without_kwargs() -> None:
    retriever = RetrieverWithoutKwargs()

    with pytest.raises(TypeError, match="filter"):
        await retriever.ainvoke("query", filter={"tenant": "A"})
