import json

import pytest

from langchain_text_splitters.json import RecursiveJsonSplitter


@pytest.mark.parametrize("min_chunk_size", [0, 1, 2, 3])
def test_split_nested_json_without_empty_documents(min_chunk_size: int) -> None:
    """Preserve both leaves without emitting empty chunks at parent boundaries."""
    splitter = RecursiveJsonSplitter(max_chunk_size=50, min_chunk_size=min_chunk_size)
    data = {"section": {"details": {"first": "A" * 30, "second": "B" * 30}}}
    expected = [
        {"section": {"details": {"first": "A" * 30}}},
        {"section": {"details": {"second": "B" * 30}}},
    ]

    documents = splitter.create_documents([data])

    assert [json.loads(doc.page_content) for doc in documents] == expected
    assert splitter.split_json(data) == expected
