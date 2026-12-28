import uuid

from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient, models

from langchain_qdrant import QdrantVectorStore

COLLECTION_NAME = "test_collection"


def _build_store() -> QdrantVectorStore:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=DeterministicFakeEmbedding(size=4),
    )


def _count(store: QdrantVectorStore) -> int:
    return store.client.count(COLLECTION_NAME).count


def test_delete_without_ids_deletes_all_documents() -> None:
    store = _build_store()
    store.add_texts(["one", "two", "three"])
    assert _count(store) == 3

    assert store.delete() is True

    assert _count(store) == 0


def test_delete_with_empty_ids_is_a_noop() -> None:
    store = _build_store()
    store.add_texts(["one", "two", "three"])

    assert store.delete(ids=[]) is True

    assert _count(store) == 3


def test_delete_with_ids_deletes_only_given_documents() -> None:
    store = _build_store()
    ids = [str(uuid.uuid4()) for _ in range(3)]
    store.add_texts(["one", "two", "three"], ids=ids)

    assert store.delete(ids=[ids[1]]) is True

    assert _count(store) == 2
    assert [doc.metadata["_id"] for doc in store.get_by_ids([ids[0], ids[2]])] == [
        ids[0],
        ids[2],
    ]
