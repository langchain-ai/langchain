"""Tests for the time-weighted retriever class."""

from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from typing_extensions import override

from langchain_classic.retrievers.time_weighted_retriever import (
    TimeWeightedVectorStoreRetriever,
    _get_hours_passed,
)


def _get_example_memories(k: int = 4) -> list[Document]:
    return [
        Document(
            page_content="foo",
            metadata={
                "buffer_idx": i,
                "last_accessed_at": datetime(2023, 4, 14, 12, 0),
            },
        )
        for i in range(k)
    ]


class MockVectorStore(VectorStore):
    """Mock invalid vector store."""

    @override
    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        return list(texts)

    @override
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        return []

    @classmethod
    @override
    def from_texts(
        cls: type["MockVectorStore"],
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> "MockVectorStore":
        return cls()

    @override
    def _similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        return [(doc, 0.5) for doc in _get_example_memories()]

    async def _asimilarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        return self._similarity_search_with_relevance_scores(query, k, **kwargs)


@pytest.fixture
def time_weighted_retriever() -> TimeWeightedVectorStoreRetriever:
    vectorstore = MockVectorStore()
    return TimeWeightedVectorStoreRetriever(
        vectorstore=vectorstore,
        memory_stream=_get_example_memories(),
    )


def test__get_hours_passed() -> None:
    time1 = datetime(2023, 4, 14, 14, 30)
    time2 = datetime(2023, 4, 14, 12, 0)
    expected_hours_passed = 2.5
    hours_passed = _get_hours_passed(time1, time2)
    assert hours_passed == expected_hours_passed


def test_get_combined_score(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    document = Document(
        page_content="Test document",
        metadata={"last_accessed_at": datetime(2023, 4, 14, 12, 0)},
    )
    vector_salience = 0.7
    expected_hours_passed = 2.5
    current_time = datetime(2023, 4, 14, 14, 30)
    combined_score = time_weighted_retriever._get_combined_score(
        document,
        vector_salience,
        current_time,
    )
    expected_score = (
        1.0 - time_weighted_retriever.decay_rate
    ) ** expected_hours_passed + vector_salience
    assert combined_score == pytest.approx(expected_score)


def test_get_salient_docs(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    query = "Test query"
    docs_and_scores = time_weighted_retriever.get_salient_docs(query)
    want = [(doc, 0.5) for doc in _get_example_memories()]
    assert isinstance(docs_and_scores, dict)
    assert len(docs_and_scores) == len(want)
    for doc in docs_and_scores.values():
        assert doc in want


async def test_aget_salient_docs(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    query = "Test query"
    docs_and_scores = await time_weighted_retriever.aget_salient_docs(query)
    want = [(doc, 0.5) for doc in _get_example_memories()]
    assert isinstance(docs_and_scores, dict)
    assert len(docs_and_scores) == len(want)
    for doc in docs_and_scores.values():
        assert doc in want


def test_invoke(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    query = "Test query"
    relevant_documents = time_weighted_retriever.invoke(query)
    want = [(doc, 0.5) for doc in _get_example_memories()]
    assert isinstance(relevant_documents, list)
    assert len(relevant_documents) == len(want)
    now = datetime.now()
    for doc in relevant_documents:
        # assert that the last_accessed_at is close to now.
        assert now - timedelta(hours=1) < doc.metadata["last_accessed_at"] <= now

    # assert that the last_accessed_at in the memory stream is updated.
    for d in time_weighted_retriever.memory_stream:
        assert now - timedelta(hours=1) < d.metadata["last_accessed_at"] <= now


async def test_ainvoke(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    query = "Test query"
    relevant_documents = await time_weighted_retriever.ainvoke(query)
    want = [(doc, 0.5) for doc in _get_example_memories()]
    assert isinstance(relevant_documents, list)
    assert len(relevant_documents) == len(want)
    now = datetime.now()
    for doc in relevant_documents:
        # assert that the last_accessed_at is close to now.
        assert now - timedelta(hours=1) < doc.metadata["last_accessed_at"] <= now

    # assert that the last_accessed_at in the memory stream is updated.
    for d in time_weighted_retriever.memory_stream:
        assert now - timedelta(hours=1) < d.metadata["last_accessed_at"] <= now


def test_add_documents(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    documents = [Document(page_content="test_add_documents document")]
    added_documents = time_weighted_retriever.add_documents(documents)
    assert isinstance(added_documents, list)
    assert len(added_documents) == 1
    assert (
        time_weighted_retriever.memory_stream[-1].page_content
        == documents[0].page_content
    )


async def test_aadd_documents(
    time_weighted_retriever: TimeWeightedVectorStoreRetriever,
) -> None:
    documents = [Document(page_content="test_add_documents document")]
    added_documents = await time_weighted_retriever.aadd_documents(documents)
    assert isinstance(added_documents, list)
    assert len(added_documents) == 1
    assert (
        time_weighted_retriever.memory_stream[-1].page_content
        == documents[0].page_content
    )


class FilteringMockVectorStore(MockVectorStore):
    """Mock vector store that stores documents and enforces metadata dict filters."""

    def __init__(self) -> None:
        self.docs: list[Document] = []
        self.last_search_kwargs: dict[str, Any] = {}

    @override
    def add_documents(self, documents: list[Document], **kwargs: Any) -> list[str]:
        self.docs.extend(documents)
        return [str(i) for i in range(len(documents))]

    @override
    async def aadd_documents(
        self, documents: list[Document], **kwargs: Any
    ) -> list[str]:
        return self.add_documents(documents, **kwargs)

    @override
    def _similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        self.last_search_kwargs = {"k": k, **kwargs}
        filter_dict = kwargs.get("filter")
        matched = [
            doc
            for doc in self.docs
            if filter_dict is None
            or all(doc.metadata.get(key) == val for key, val in filter_dict.items())
        ]
        return [(doc, 0.5) for doc in matched[:k]]


def _make_multi_tenant_retriever(
    search_kwargs: dict[str, Any],
) -> TimeWeightedVectorStoreRetriever:
    store = FilteringMockVectorStore()
    retriever = TimeWeightedVectorStoreRetriever(
        vectorstore=store,
        decay_rate=0.01,
        k=4,
        search_kwargs=search_kwargs,
    )
    t0 = datetime(2023, 4, 14, 12, 0)
    retriever.add_documents(
        [
            Document(
                page_content="tenant A guide", metadata={"id": "A0", "tenant": "A"}
            ),
            Document(
                page_content="tenant B memo", metadata={"id": "B0", "tenant": "B"}
            ),
            Document(
                page_content="tenant A note", metadata={"id": "A1", "tenant": "A"}
            ),
            Document(
                page_content="tenant B payroll", metadata={"id": "B1", "tenant": "B"}
            ),
        ],
        current_time=t0,
    )
    return retriever


def test_invoke_with_search_kwargs_filter_excludes_unmatched_memory_stream() -> None:
    retriever = _make_multi_tenant_retriever({"k": 4, "filter": {"tenant": "A"}})
    docs = retriever.invoke("guide")
    assert [d.metadata["id"] for d in docs] == ["A0", "A1"]
    assert retriever.memory_stream[1].metadata["last_accessed_at"] == datetime(
        2023, 4, 14, 12, 0
    )


async def test_ainvoke_with_search_kwargs_filter_excludes_unmatched_memory_stream() -> (
    None
):
    retriever = _make_multi_tenant_retriever({"k": 4, "filter": {"tenant": "A"}})
    docs = await retriever.ainvoke("guide")
    assert [d.metadata["id"] for d in docs] == ["A0", "A1"]
    assert retriever.memory_stream[1].metadata["last_accessed_at"] == datetime(
        2023, 4, 14, 12, 0
    )


def test_invoke_with_runtime_filter_kwarg() -> None:
    retriever = _make_multi_tenant_retriever({"k": 4})
    docs = retriever.invoke("guide", filter={"tenant": "A"})
    assert [d.metadata["id"] for d in docs] == ["A0", "A1"]
    assert retriever.memory_stream[1].metadata["last_accessed_at"] == datetime(
        2023, 4, 14, 12, 0
    )


async def test_ainvoke_with_runtime_filter_kwarg() -> None:
    retriever = _make_multi_tenant_retriever({"k": 4})
    docs = await retriever.ainvoke("guide", filter={"tenant": "A"})
    assert [d.metadata["id"] for d in docs] == ["A0", "A1"]
    assert retriever.memory_stream[1].metadata["last_accessed_at"] == datetime(
        2023, 4, 14, 12, 0
    )


def test_invoke_preserves_search_kwargs_filter_with_runtime_k_override() -> None:
    retriever = _make_multi_tenant_retriever({"k": 4, "filter": {"tenant": "A"}})
    docs = retriever.invoke("guide", k=1)
    assert [d.metadata["id"] for d in docs] == ["A0"]
    assert isinstance(retriever.vectorstore, FilteringMockVectorStore)
    assert retriever.vectorstore.last_search_kwargs == {
        "k": 1,
        "filter": {"tenant": "A"},
    }


async def test_get_and_aget_salient_docs_forward_runtime_filter() -> None:
    retriever = _make_multi_tenant_retriever({"k": 4})
    sync_salient = retriever.get_salient_docs("guide", filter={"tenant": "A"})
    async_salient = await retriever.aget_salient_docs("guide", filter={"tenant": "A"})
    assert [doc.metadata["id"] for doc, _ in sync_salient.values()] == ["A0", "A1"]
    assert [doc.metadata["id"] for doc, _ in async_salient.values()] == ["A0", "A1"]


async def test_filter_matching_no_documents_returns_empty_list() -> None:
    retriever = _make_multi_tenant_retriever({"k": 4, "filter": {"tenant": "C"}})
    assert retriever.invoke("guide") == []
    assert await retriever.ainvoke("guide") == []


async def test_without_filter_retains_memory_stream_fallback() -> None:
    store = FilteringMockVectorStore()
    retriever = TimeWeightedVectorStoreRetriever(
        vectorstore=store,
        decay_rate=0.01,
        k=4,
        search_kwargs={"k": 1},
    )
    retriever.add_documents(
        [
            Document(page_content="doc 0", metadata={"id": "D0"}),
            Document(page_content="doc 1", metadata={"id": "D1"}),
        ]
    )
    assert {d.metadata["id"] for d in retriever.invoke("query")} == {"D0", "D1"}
    assert {d.metadata["id"] for d in await retriever.ainvoke("query")} == {"D0", "D1"}


def test_subclass_without_kwargs_in_get_salient_docs_remains_compatible() -> None:
    class LegacySubclass(TimeWeightedVectorStoreRetriever):
        @override
        def get_salient_docs(self, query: str) -> dict[int, tuple[Document, float]]:  # type: ignore[override]
            return super().get_salient_docs(query)

    retriever = LegacySubclass(
        vectorstore=MockVectorStore(),
        memory_stream=_get_example_memories(),
    )
    docs = retriever.invoke("query")
    assert len(docs) == 4
