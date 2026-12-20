"""Tests for standard content block helpers."""

from typing import Any, get_args, get_type_hints
from unittest.mock import patch

from langchain_core.messages import content
from langchain_core.messages.content import is_data_content_block


def test_is_data_content_block_resolves_types_once() -> None:
    """Data block types are resolved on first use, then reused."""
    cases: list[tuple[dict[str, Any], bool]] = [
        # v1 data blocks
        ({"type": "image", "url": "https://example.com/image.png"}, True),
        ({"type": "file", "base64": "<base64 data>", "mime_type": "text/plain"}, True),
        ({"type": "text-plain", "text": "document content"}, True),
        # v0 data blocks
        ({"type": "image", "source_type": "url", "url": "https://example.com"}, True),
        ({"type": "audio", "source_type": "base64", "data": "<base64 data>"}, True),
        # Not data blocks
        ({"type": "text", "text": "foo"}, False),
        ({"type": "tool_call", "name": "func", "args": {}}, False),
        ({"type": "image"}, False),
        ({}, False),
    ]
    blocks = [block for block, _ in cases]
    expected = [is_data for _, is_data in cases]

    # Start cold so the test does not depend on what ran before it
    content._get_data_content_block_types.cache_clear()

    with patch.object(
        content, "get_type_hints", wraps=get_type_hints
    ) as mock_get_type_hints:
        for _ in range(2):
            assert [is_data_content_block(block) for block in blocks] == expected

    # One lookup per `DataContentBlock` member in total, not one per block checked
    assert mock_get_type_hints.call_count == len(get_args(content.DataContentBlock))
