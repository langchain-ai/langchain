from langchain_qdrant import RetrievalMode, __all__

EXPECTED_ALL = [
    "Qdrant",
    "QdrantVectorStore",
    "SparseEmbeddings",
    "SparseVector",
    "FastEmbedSparse",
    "RetrievalMode",
    "__version__",
]


def test_all_imports() -> None:
    assert sorted(EXPECTED_ALL) == sorted(__all__)


def test_retrieval_mode_display() -> None:
    assert str(RetrievalMode.DENSE) == "RetrievalMode.DENSE"
    assert f"{RetrievalMode.DENSE}" == "RetrievalMode.DENSE"
