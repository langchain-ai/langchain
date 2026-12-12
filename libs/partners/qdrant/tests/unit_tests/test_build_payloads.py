"""Regression tests for QdrantVectorStore._build_payloads metadata handling."""

from langchain_qdrant.qdrant import QdrantVectorStore


def test_build_payloads_with_short_metadata() -> None:
    """Missing metadata entries should default to None instead of raising IndexError."""
    payloads = QdrantVectorStore._build_payloads(
        ["a", "b"], [{"k": 1}], "page_content", "metadata"
    )
    assert payloads == [
        {"page_content": "a", "metadata": {"k": 1}},
        {"page_content": "b", "metadata": None},
    ]


def test_build_payloads_without_metadata() -> None:
    payloads = QdrantVectorStore._build_payloads(
        ["a", "b"], None, "page_content", "metadata"
    )
    assert payloads == [
        {"page_content": "a", "metadata": None},
        {"page_content": "b", "metadata": None},
    ]


def test_build_payloads_with_full_metadata() -> None:
    payloads = QdrantVectorStore._build_payloads(
        ["a", "b"], [{"k": 1}, {"k": 2}], "page_content", "metadata"
    )
    assert payloads == [
        {"page_content": "a", "metadata": {"k": 1}},
        {"page_content": "b", "metadata": {"k": 2}},
    ]
