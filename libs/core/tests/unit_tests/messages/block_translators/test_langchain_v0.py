from langchain_core.messages import HumanMessage
from langchain_core.messages import content as types
from langchain_core.messages.block_translators.langchain_v0 import (
    _convert_legacy_v0_content_block_to_v1,
)
from tests.unit_tests.language_models.chat_models.test_base import (
    _content_blocks_equal_ignore_id,
)


def test_convert_to_v1_from_openai_input() -> None:
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Hello"},
            {
                "type": "image",
                "source_type": "url",
                "url": "https://example.com/image.png",
            },
            {
                "type": "image",
                "source_type": "base64",
                "data": "<base64 data>",
                "mime_type": "image/png",
            },
            {
                "type": "file",
                "source_type": "url",
                "url": "<document url>",
            },
            {
                "type": "file",
                "source_type": "base64",
                "data": "<base64 data>",
                "mime_type": "application/pdf",
            },
            {
                "type": "audio",
                "source_type": "base64",
                "data": "<base64 data>",
                "mime_type": "audio/mpeg",
            },
            {
                "type": "file",
                "source_type": "id",
                "id": "<file id>",
            },
            {"type": "file", "source_type": "text", "text": "<plain text>"},
            {"type": "file", "source_type": "text", "url": "<plain text>"},
            {
                "type": "image",
                "source_type": "url",
                "url": "https://example.com/image.png",
                "id": "block-1",
            },
            {"type": "file", "source_type": "text", "text": "<notes>", "id": "block-2"},
        ]
    )

    expected: list[types.ContentBlock] = [
        {"type": "text", "text": "Hello"},
        {
            "type": "image",
            "url": "https://example.com/image.png",
        },
        {
            "type": "image",
            "base64": "<base64 data>",
            "mime_type": "image/png",
        },
        {
            "type": "file",
            "url": "<document url>",
        },
        {
            "type": "file",
            "base64": "<base64 data>",
            "mime_type": "application/pdf",
        },
        {
            "type": "audio",
            "base64": "<base64 data>",
            "mime_type": "audio/mpeg",
        },
        {
            "type": "file",
            "file_id": "<file id>",
        },
        {"type": "text-plain", "text": "<plain text>", "mime_type": "text/plain"},
        {"type": "text-plain", "text": "<plain text>", "mime_type": "text/plain"},
        {"type": "image", "url": "https://example.com/image.png"},
        {"type": "text-plain", "text": "<notes>", "mime_type": "text/plain"},
    ]

    assert _content_blocks_equal_ignore_id(message.content_blocks, expected)
    assert [block.get("id") for block in message.content_blocks[-2:]] == [
        "block-1",
        "block-2",
    ]


def test_incomplete_v0_blocks_stay_non_standard() -> None:
    incomplete = [
        {"type": "image", "source_type": "url"},
        {"type": "image", "source_type": "base64", "mime_type": "image/png"},
        {"type": "audio", "source_type": "id"},
        {"type": "file", "source_type": "text"},
        {"type": "image", "source_type": "text", "text": "<plain text>"},
    ]
    wrapped = {
        "type": "non_standard",
        "id": "kept",
        "value": {"type": "text", "text": "Hello"},
    }
    message = HumanMessage(content=[wrapped, *incomplete])

    assert message.content_blocks == [
        wrapped,
        *[{"type": "non_standard", "value": block} for block in incomplete],
    ]


def test_convert_with_extras_on_v0_block() -> None:
    """Test that extras on old-style blocks are preserved in conversion.

    Refer to `_extract_v0_extras` for details.
    """
    block = {
        "type": "image",
        "source_type": "url",
        "url": "https://example.com/image.png",
        # extras follow
        "alt_text": "An example image",
        "caption": "Example caption",
        "name": "example_image",
        "description": None,
        "attribution": None,
    }
    expected_output = {
        "type": "image",
        "url": "https://example.com/image.png",
        "extras": {
            "alt_text": "An example image",
            "caption": "Example caption",
            "name": "example_image",
            # "description": None,  # These are filtered out
            # "attribution": None,
        },
    }

    assert _convert_legacy_v0_content_block_to_v1(block) == expected_output
