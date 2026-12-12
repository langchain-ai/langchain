"""Unit tests for Qdrant vector store relevance scores."""

from collections.abc import Callable

import pytest
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from qdrant_client import QdrantClient, models

from langchain_qdrant import Qdrant, QdrantVectorStore


def _assert_manhattan_score_mapping(
    relevance_score_fn: Callable[[float], float],
) -> None:
    assert relevance_score_fn(0.0) == pytest.approx(1.0)
    assert relevance_score_fn(1.0) == pytest.approx(0.5)
    assert relevance_score_fn(3.0) == pytest.approx(0.25)


def test_qdrant_vector_store_manhattan_relevance_scores() -> None:
    """Test `QdrantVectorStore` with `Distance.MANHATTAN` relevance scores."""
    client = QdrantClient(":memory:")
    client.create_collection(
        "test",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.MANHATTAN),
    )
    store = QdrantVectorStore(
        client=client,
        collection_name="test",
        embedding=DeterministicFakeEmbedding(size=4),
        distance=models.Distance.MANHATTAN,
    )
    store.add_texts(["hello"])

    results = store.similarity_search_with_relevance_scores("hello", k=1)

    assert len(results) == 1
    assert results[0][0].page_content == "hello"
    assert results[0][1] == pytest.approx(1.0)
    _assert_manhattan_score_mapping(store._select_relevance_score_fn())


def test_qdrant_manhattan_relevance_score_fn_selection() -> None:
    """Test `Qdrant` selects a relevance score function for `MANHATTAN`."""
    store = Qdrant.from_texts(
        texts=["hello"],
        embedding=DeterministicFakeEmbedding(size=4),
        location=":memory:",
        collection_name="test_manhattan",
        distance_func="MANHATTAN",
    )

    _assert_manhattan_score_mapping(store._select_relevance_score_fn())
