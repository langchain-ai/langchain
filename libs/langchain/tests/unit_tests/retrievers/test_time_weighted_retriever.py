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
    _document_matches_filter,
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


class FilterAwareVectorStore(VectorStore):
    """Vector store double that stores documents and honors dict filters."""

    def __init__(self) -> None:
        self._docs: list[Document] = []

    @override
    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        ids = []
        for i, text in enumerate(texts):
            metadata = dict(metadatas[i]) if metadatas else {}
            self._docs.append(Document(page_content=text, metadata=metadata))
            ids.append(str(len(self._docs)))
        return ids

    @override
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        return [
            doc
            for doc, _ in self.similarity_search_with_relevance_scores(
                query, k=k, **kwargs
            )
        ]

    @classmethod
    @override
    def from_texts(
        cls: type["FilterAwareVectorStore"],
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> "FilterAwareVectorStore":
        store = cls()
        store.add_texts(texts, metadatas)
        return store

    @override
    def _similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        docs = list(self._docs)
        filter_ = kwargs.get("filter")
        if isinstance(filter_, dict):
            docs = [
                doc
                for doc in docs
                if all(doc.metadata.get(key) == value for key, value in filter_.items())
            ]
        return [(doc, 1.0) for doc in docs[:k]]

    async def _asimilarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        return self._similarity_search_with_relevance_scores(query, k=k, **kwargs)


def _make_tenant_retriever(
    search_kwargs: dict[str, Any],
) -> TimeWeightedVectorStoreRetriever:
    retriever = TimeWeightedVectorStoreRetriever(
        vectorstore=FilterAwareVectorStore(),
        decay_rate=0.01,
        k=4,
        search_kwargs=search_kwargs,
    )
    retriever.add_documents(
        [
            Document(
                page_content="tenant A public guide",
                metadata={"id": "A0", "tenant": "A"},
            ),
            Document(
                page_content="tenant B secret memo",
                metadata={"id": "B0", "tenant": "B"},
            ),
            Document(
                page_content="tenant A team note",
                metadata={"id": "A1", "tenant": "A"},
            ),
            Document(
                page_content="tenant B payroll data",
                metadata={"id": "B1", "tenant": "B"},
            ),
        ]
    )
    return retriever


def test_search_kwargs_filter_applies_to_retrieved_docs() -> None:
    retriever = _make_tenant_retriever({"k": 4, "filter": {"tenant": "A"}})
    result = retriever.invoke("guide")
    assert {doc.metadata["id"] for doc in result} == {"A0", "A1"}


async def test_search_kwargs_filter_applies_to_retrieved_docs_async() -> None:
    retriever = _make_tenant_retriever({"k": 4, "filter": {"tenant": "A"}})
    result = await retriever.ainvoke("guide")
    assert {doc.metadata["id"] for doc in result} == {"A0", "A1"}


def test_runtime_filter_kwarg_applies() -> None:
    retriever = _make_tenant_retriever({"k": 4})
    result = retriever.invoke("guide", filter={"tenant": "A"})
    assert {doc.metadata["id"] for doc in result} == {"A0", "A1"}


async def test_runtime_filter_kwarg_applies_async() -> None:
    retriever = _make_tenant_retriever({"k": 4})
    result = await retriever.ainvoke("guide", filter={"tenant": "A"})
    assert {doc.metadata["id"] for doc in result} == {"A0", "A1"}


def test_document_matches_filter() -> None:
    document = Document(page_content="x", metadata={"tenant": "A"})
    assert _document_matches_filter(document, None)
    assert _document_matches_filter(document, {"tenant": "A"})
    assert not _document_matches_filter(document, {"tenant": "B"})
    assert _document_matches_filter(document, {"tenant": ["A", "C"]})
    assert not _document_matches_filter(document, {"tenant": ["B", "C"]})
    assert _document_matches_filter(document, lambda md: md.get("tenant") == "A")
    assert not _document_matches_filter(document, lambda md: md.get("tenant") == "B")

    def _raising_filter(metadata: dict) -> bool:
        raise ValueError(str(metadata))

    assert not _document_matches_filter(document, _raising_filter)
    assert not _document_matches_filter(document, {"tenant": {"$eq": "A"}})
    assert not _document_matches_filter(document, "tenant:A")
