from typing import Any

import pytest

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolCall
from langchain_core.messages import content as types
from langchain_core.messages.block_translators.openai import (
    convert_to_openai_data_block,
)
from tests.unit_tests.language_models.chat_models.test_base import (
    _content_blocks_equal_ignore_id,
)


def test_convert_to_v1_from_responses() -> None:
    message = AIMessage(
        [
            {"type": "reasoning", "id": "abc123", "summary": []},
            {
                "type": "reasoning",
                "id": "abc234",
                "summary": [
                    {"type": "summary_text", "text": "foo bar"},
                    {"type": "summary_text", "text": "baz"},
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_123",
                "name": "get_weather",
                "arguments": '{"location": "San Francisco"}',
            },
            {
                "type": "function_call",
                "call_id": "call_234",
                "name": "get_weather_2",
                "arguments": '{"location": "New York"}',
                "id": "fc_123",
            },
            {"type": "text", "text": "Hello "},
            {
                "type": "text",
                "text": "world",
                "annotations": [
                    {"type": "url_citation", "url": "https://example.com"},
                    {
                        "type": "file_citation",
                        "filename": "my doc",
                        "index": 1,
                        "file_id": "file_123",
                    },
                    {"bar": "baz"},
                ],
            },
            {"type": "image_generation_call", "id": "ig_123", "result": "..."},
            {
                "type": "file_search_call",
                "id": "fs_123",
                "queries": ["query for file search"],
                "results": [{"file_id": "file-123"}],
                "status": "completed",
            },
            {"type": "something_else", "foo": "bar"},
        ],
        tool_calls=[
            {
                "type": "tool_call",
                "id": "call_123",
                "name": "get_weather",
                "args": {"location": "San Francisco"},
            },
            {
                "type": "tool_call",
                "id": "call_234",
                "name": "get_weather_2",
                "args": {"location": "New York"},
            },
        ],
        response_metadata={"model_provider": "openai"},
    )
    expected_content: list[types.ContentBlock] = [
        {"type": "reasoning", "id": "abc123"},
        {"type": "reasoning", "id": "abc234", "reasoning": "foo bar"},
        {"type": "reasoning", "id": "abc234", "reasoning": "baz"},
        {
            "type": "tool_call",
            "id": "call_123",
            "name": "get_weather",
            "args": {"location": "San Francisco"},
        },
        {
            "type": "tool_call",
            "id": "call_234",
            "name": "get_weather_2",
            "args": {"location": "New York"},
            "extras": {"item_id": "fc_123"},
        },
        {"type": "text", "text": "Hello "},
        {
            "type": "text",
            "text": "world",
            "annotations": [
                {"type": "citation", "url": "https://example.com"},
                {
                    "type": "citation",
                    "title": "my doc",
                    "extras": {"file_id": "file_123", "index": 1},
                },
                {"type": "non_standard_annotation", "value": {"bar": "baz"}},
            ],
        },
        {"type": "image", "base64": "...", "id": "ig_123"},
        {
            "type": "server_tool_call",
            "name": "file_search",
            "id": "fs_123",
            "args": {"queries": ["query for file search"]},
        },
        {
            "type": "server_tool_result",
            "tool_call_id": "fs_123",
            "output": [{"file_id": "file-123"}],
            "status": "success",
        },
        {
            "type": "non_standard",
            "value": {"type": "something_else", "foo": "bar"},
        },
    ]
    assert message.content_blocks == expected_content

    # Check no mutation
    assert message.content != expected_content


def test_convert_to_v1_from_responses_chunk() -> None:
    chunks = [
        AIMessageChunk(
            content=[{"type": "reasoning", "id": "abc123", "summary": [], "index": 0}],
            response_metadata={"model_provider": "openai"},
        ),
        AIMessageChunk(
            content=[
                {
                    "type": "reasoning",
                    "id": "abc234",
                    "summary": [
                        {"type": "summary_text", "text": "foo ", "index": 0},
                    ],
                    "index": 1,
                }
            ],
            response_metadata={"model_provider": "openai"},
        ),
        AIMessageChunk(
            content=[
                {
                    "type": "reasoning",
                    "id": "abc234",
                    "summary": [
                        {"type": "summary_text", "text": "bar", "index": 0},
                    ],
                    "index": 1,
                }
            ],
            response_metadata={"model_provider": "openai"},
        ),
        AIMessageChunk(
            content=[
                {
                    "type": "reasoning",
                    "id": "abc234",
                    "summary": [
                        {"type": "summary_text", "text": "baz", "index": 1},
                    ],
                    "index": 1,
                }
            ],
            response_metadata={"model_provider": "openai"},
        ),
    ]
    expected_chunks = [
        AIMessageChunk(
            content=[{"type": "reasoning", "id": "abc123", "index": "lc_rs_305f30"}],
            response_metadata={"model_provider": "openai"},
        ),
        AIMessageChunk(
            content=[
                {
                    "type": "reasoning",
                    "id": "abc234",
                    "reasoning": "foo ",
                    "index": "lc_rs_315f30",
                }
            ],
            response_metadata={"model_provider": "openai"},
        ),
        AIMessageChunk(
            content=[
                {
                    "type": "reasoning",
                    "id": "abc234",
                    "reasoning": "bar",
                    "index": "lc_rs_315f30",
                }
            ],
            response_metadata={"model_provider": "openai"},
        ),
        AIMessageChunk(
            content=[
                {
                    "type": "reasoning",
                    "id": "abc234",
                    "reasoning": "baz",
                    "index": "lc_rs_315f31",
                }
            ],
            response_metadata={"model_provider": "openai"},
        ),
    ]
    for chunk, expected in zip(chunks, expected_chunks, strict=False):
        assert chunk.content_blocks == expected.content_blocks

    full: AIMessageChunk | None = None
    for chunk in chunks:
        full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)

    expected_content = [
        {"type": "reasoning", "id": "abc123", "summary": [], "index": 0},
        {
            "type": "reasoning",
            "id": "abc234",
            "summary": [
                {"type": "summary_text", "text": "foo bar", "index": 0},
                {"type": "summary_text", "text": "baz", "index": 1},
            ],
            "index": 1,
        },
    ]
    assert full.content == expected_content

    expected_content_blocks = [
        {"type": "reasoning", "id": "abc123", "index": "lc_rs_305f30"},
        {
            "type": "reasoning",
            "id": "abc234",
            "reasoning": "foo bar",
            "index": "lc_rs_315f30",
        },
        {
            "type": "reasoning",
            "id": "abc234",
            "reasoning": "baz",
            "index": "lc_rs_315f31",
        },
    ]
    assert full.content_blocks == expected_content_blocks


def test_convert_to_v1_from_openai_input() -> None:
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Hello"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png"},
            },
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."},
            },
            {
                "type": "input_audio",
                "input_audio": {
                    "format": "wav",
                    "data": "<base64 string>",
                },
            },
            {
                "type": "file",
                "file": {
                    "filename": "draconomicon.pdf",
                    "file_data": "data:application/pdf;base64,<base64 string>",
                },
            },
            {
                "type": "file",
                "file": {"file_id": "<file id>"},
            },
            {
                "type": "file",
                "file": {
                    "filename": "notes.csv",
                    "file_data": "data:text/csv;base64,<base64 string>",
                },
            },
            {"type": "image_url", "image_url": "https://example.com/image.png"},
            {"type": "image_url", "image_url": "data:image/png;base64,<base64 string>"},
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
            "base64": "/9j/4AAQSkZJRg...",
            "mime_type": "image/jpeg",
        },
        {
            "type": "audio",
            "base64": "<base64 string>",
            "mime_type": "audio/wav",
        },
        {
            "type": "file",
            "base64": "<base64 string>",
            "mime_type": "application/pdf",
            "extras": {"filename": "draconomicon.pdf"},
        },
        {"type": "file", "file_id": "<file id>"},
        {
            "type": "file",
            "base64": "<base64 string>",
            "mime_type": "text/csv",
            "extras": {"filename": "notes.csv"},
        },
        {"type": "image", "url": "https://example.com/image.png"},
        {"type": "image", "base64": "<base64 string>", "mime_type": "image/png"},
    ]

    assert _content_blocks_equal_ignore_id(message.content_blocks, expected)


def test_convert_to_v1_from_responses_input() -> None:
    message = HumanMessage(
        content=[
            {
                "type": "input_image",
                "image_url": "https://example.com/image.png",
                "detail": "high",
            },
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,<base64 string>",
            },
            {"type": "input_image", "file_id": "<image file id>"},
            {
                "type": "input_file",
                "filename": "draconomicon.pdf",
                "file_data": "data:application/pdf;base64,<base64 string>",
            },
            {"type": "input_file", "file_id": "<file id>"},
            {
                "type": "input_file",
                "filename": "report.pdf",
                "file_url": "https://example.com/report.pdf",
            },
            {
                "type": "input_image",
                "image_url": "https://example.com/both.png",
                "file_id": "<unused file id>",
            },
            {"type": "input_image", "detail": "auto"},
            {"type": "input_file", "filename": "missing.pdf"},
        ]
    )

    expected: list[types.ContentBlock] = [
        {
            "type": "image",
            "url": "https://example.com/image.png",
            "extras": {"detail": "high"},
        },
        {"type": "image", "base64": "<base64 string>", "mime_type": "image/jpeg"},
        {"type": "image", "file_id": "<image file id>"},
        {
            "type": "file",
            "base64": "<base64 string>",
            "mime_type": "application/pdf",
            "extras": {"filename": "draconomicon.pdf"},
        },
        {"type": "file", "file_id": "<file id>"},
        {
            "type": "file",
            "url": "https://example.com/report.pdf",
            "extras": {"filename": "report.pdf"},
        },
        {
            "type": "image",
            "url": "https://example.com/both.png",
            "extras": {"file_id": "<unused file id>"},
        },
        {"type": "non_standard", "value": {"type": "input_image", "detail": "auto"}},
        {
            "type": "non_standard",
            "value": {"type": "input_file", "filename": "missing.pdf"},
        },
    ]

    assert message.content_blocks == expected


def test_responses_reasoning_without_model_provider() -> None:
    content: list[str | dict[str, Any]] = [
        {"type": "reasoning", "id": "rs_empty", "summary": []},
        {
            "type": "reasoning",
            "id": "rs_abc",
            "summary": [
                {"type": "summary_text", "text": "First"},
                {"type": "summary_text", "text": "Second"},
            ],
            "encrypted_content": "<encrypted>",
        },
        {"type": "text", "text": "Answer"},
    ]
    expected: list[dict[str, Any]] = [
        {"type": "reasoning", "id": "rs_empty"},
        {
            "type": "reasoning",
            "id": "rs_abc",
            "reasoning": "First",
            "encrypted_content": "<encrypted>",
        },
        {"type": "reasoning", "id": "rs_abc", "reasoning": "Second"},
        {"type": "text", "text": "Answer"},
    ]

    assert AIMessage(content=content).content_blocks == expected
    assert AIMessageChunk(content=content).content_blocks == expected
    assert (
        AIMessage(
            content=content, response_metadata={"model_provider": "openai"}
        ).content_blocks
        == expected
    )


def test_standard_reasoning_with_summary_is_kept_without_model_provider() -> None:
    block = {
        "type": "reasoning",
        "reasoning": "Kept",
        "summary": [{"type": "summary_text", "text": "Ignored"}],
    }

    assert AIMessage(content=[block]).content_blocks == [block]


def test_compat_responses_v03() -> None:
    # Check compatibility with v0.3 legacy message format
    message_v03 = AIMessage(
        content=[
            {"type": "text", "text": "Hello, world!", "annotations": [{"type": "foo"}]}
        ],
        additional_kwargs={
            "reasoning": {
                "type": "reasoning",
                "id": "rs_123",
                "summary": [
                    {"type": "summary_text", "text": "summary 1"},
                    {"type": "summary_text", "text": "summary 2"},
                ],
            },
            "tool_outputs": [
                {
                    "type": "web_search_call",
                    "id": "websearch_123",
                    "status": "completed",
                }
            ],
            "refusal": "I cannot assist with that.",
            "__openai_function_call_ids__": {"call_abc": "fc_abc"},
        },
        tool_calls=[
            {"type": "tool_call", "name": "my_tool", "args": {"x": 3}, "id": "call_abc"}
        ],
        response_metadata={"id": "resp_123", "model_provider": "openai"},
        id="msg_123",
    )

    expected_content: list[types.ContentBlock] = [
        {"type": "reasoning", "id": "rs_123", "reasoning": "summary 1"},
        {"type": "reasoning", "id": "rs_123", "reasoning": "summary 2"},
        {
            "type": "text",
            "text": "Hello, world!",
            "annotations": [
                {"type": "non_standard_annotation", "value": {"type": "foo"}}
            ],
            "id": "msg_123",
        },
        {
            "type": "refusal",
            "refusal": "I cannot assist with that.",
        },
        {
            "type": "tool_call",
            "name": "my_tool",
            "args": {"x": 3},
            "id": "call_abc",
            "extras": {"item_id": "fc_abc"},
        },
        {
            "type": "server_tool_call",
            "name": "web_search",
            "args": {},
            "id": "websearch_123",
        },
        {
            "type": "server_tool_result",
            "tool_call_id": "websearch_123",
            "status": "success",
        },
    ]
    assert message_v03.content_blocks == expected_content

    # --- Test chunks --- #

    # Tool calls
    chunk_1 = AIMessageChunk(
        content=[],
        additional_kwargs={"__openai_function_call_ids__": {"call_abc": "fc_abc"}},
        tool_call_chunks=[
            {
                "type": "tool_call_chunk",
                "name": "my_tool",
                "args": "",
                "id": "call_abc",
                "index": 0,
            }
        ],
        response_metadata={"model_provider": "openai"},
    )
    expected_content = [
        {
            "type": "tool_call_chunk",
            "name": "my_tool",
            "args": "",
            "id": "call_abc",
            "index": 0,
            "extras": {"item_id": "fc_abc"},
        }
    ]
    assert chunk_1.content_blocks == expected_content

    chunk_2 = AIMessageChunk(
        content=[],
        additional_kwargs={"__openai_function_call_ids__": {}},
        tool_call_chunks=[
            {
                "type": "tool_call_chunk",
                "name": None,
                "args": "{",
                "id": None,
                "index": 0,
            }
        ],
    )
    expected_content = [
        {"type": "tool_call_chunk", "name": None, "args": "{", "id": None, "index": 0}
    ]

    chunk = chunk_1 + chunk_2
    expected_content = [
        {
            "type": "tool_call_chunk",
            "name": "my_tool",
            "args": "{",
            "id": "call_abc",
            "index": 0,
            "extras": {"item_id": "fc_abc"},
        }
    ]
    assert chunk.content_blocks == expected_content

    # Reasoning
    chunk_1 = AIMessageChunk(
        content=[],
        additional_kwargs={
            "reasoning": {"id": "rs_abc", "summary": [], "type": "reasoning"}
        },
        response_metadata={"model_provider": "openai"},
    )
    expected_content = [{"type": "reasoning", "id": "rs_abc"}]
    assert chunk_1.content_blocks == expected_content

    chunk_2 = AIMessageChunk(
        content=[],
        additional_kwargs={
            "reasoning": {
                "summary": [
                    {"index": 0, "type": "summary_text", "text": "reasoning text"}
                ]
            }
        },
        response_metadata={"model_provider": "openai"},
    )
    expected_content = [{"type": "reasoning", "reasoning": "reasoning text"}]
    assert chunk_2.content_blocks == expected_content

    chunk = chunk_1 + chunk_2
    expected_content = [
        {"type": "reasoning", "reasoning": "reasoning text", "id": "rs_abc"}
    ]
    assert chunk.content_blocks == expected_content


def test_convert_to_openai_data_block() -> None:
    # Chat completions
    # Image / url
    block = {
        "type": "image",
        "url": "https://example.com/test.png",
    }
    expected = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/test.png"},
    }
    result = convert_to_openai_data_block(block)
    assert result == expected

    # Image / base64
    block = {
        "type": "image",
        "base64": "<base64 string>",
        "mime_type": "image/png",
    }
    expected = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,<base64 string>"},
    }
    result = convert_to_openai_data_block(block)
    assert result == expected

    # File / url
    block = {
        "type": "file",
        "url": "https://example.com/test.pdf",
    }
    with pytest.raises(ValueError, match="does not support"):
        result = convert_to_openai_data_block(block)

    # File / base64
    block = {
        "type": "file",
        "base64": "<base64 string>",
        "mime_type": "application/pdf",
        "filename": "test.pdf",
    }
    expected = {
        "type": "file",
        "file": {
            "file_data": "data:application/pdf;base64,<base64 string>",
            "filename": "test.pdf",
        },
    }
    result = convert_to_openai_data_block(block)
    assert result == expected

    # File / file ID
    block = {
        "type": "file",
        "file_id": "file-abc123",
    }
    expected = {"type": "file", "file": {"file_id": "file-abc123"}}
    result = convert_to_openai_data_block(block)
    assert result == expected

    # Audio / base64
    block = {
        "type": "audio",
        "base64": "<base64 string>",
        "mime_type": "audio/wav",
    }
    expected = {
        "type": "input_audio",
        "input_audio": {"data": "<base64 string>", "format": "wav"},
    }
    result = convert_to_openai_data_block(block)
    assert result == expected

    # Responses
    # Image / url
    block = {
        "type": "image",
        "url": "https://example.com/test.png",
    }
    expected = {"type": "input_image", "image_url": "https://example.com/test.png"}
    result = convert_to_openai_data_block(block, api="responses")
    assert result == expected

    # Image / base64
    block = {
        "type": "image",
        "base64": "<base64 string>",
        "mime_type": "image/png",
    }
    expected = {
        "type": "input_image",
        "image_url": "data:image/png;base64,<base64 string>",
    }
    result = convert_to_openai_data_block(block, api="responses")
    assert result == expected

    # File / url
    block = {
        "type": "file",
        "url": "https://example.com/test.pdf",
    }
    expected = {"type": "input_file", "file_url": "https://example.com/test.pdf"}

    # File / base64
    block = {
        "type": "file",
        "base64": "<base64 string>",
        "mime_type": "application/pdf",
        "filename": "test.pdf",
    }
    expected = {
        "type": "input_file",
        "file_data": "data:application/pdf;base64,<base64 string>",
        "filename": "test.pdf",
    }
    result = convert_to_openai_data_block(block, api="responses")
    assert result == expected

    # File / file ID
    block = {
        "type": "file",
        "file_id": "file-abc123",
    }
    expected = {"type": "input_file", "file_id": "file-abc123"}
    result = convert_to_openai_data_block(block, api="responses")
    assert result == expected


@pytest.mark.parametrize(
    ("source", "url"),
    [
        ({"url": "https://example.com/test.png"}, "https://example.com/test.png"),
        (
            {"base64": "<base64 string>", "mime_type": "image/png"},
            "data:image/png;base64,<base64 string>",
        ),
    ],
)
def test_convert_to_openai_data_block_image_detail(
    source: dict[str, str], url: str
) -> None:
    block = {"type": "image", **source, "extras": {"detail": "low"}}

    assert convert_to_openai_data_block(block) == {
        "type": "image_url",
        "image_url": {"url": url, "detail": "low"},
    }
    assert convert_to_openai_data_block(block, api="responses") == {
        "type": "input_image",
        "image_url": url,
        "detail": "low",
    }


def test_image_detail_round_trips_through_content_blocks() -> None:
    image_url = {"url": "data:image/png;base64,<base64 string>", "detail": "low"}
    message = HumanMessage(content=[{"type": "image_url", "image_url": image_url}])

    assert convert_to_openai_data_block(dict(message.content_blocks[0])) == {
        "type": "image_url",
        "image_url": image_url,
    }


def test_convert_to_v1_from_responses_async_tool_call() -> None:
    """Test that the `async` flag on a function call reaches `tool_call` extras."""
    message = AIMessage(
        [
            {
                "type": "function_call",
                "call_id": "call_A",
                "id": "fc_1",
                "name": "lookup_price",
                "arguments": '{"sku": "WIDGET"}',
                "async": True,
            },
            {
                "type": "function_call",
                "call_id": "call_B",
                "id": "fc_2",
                "name": "get_time",
                "arguments": "{}",
            },
        ],
        tool_calls=[
            {
                "type": "tool_call",
                "id": "call_A",
                "name": "lookup_price",
                "args": {"sku": "WIDGET"},
            },
            {"type": "tool_call", "id": "call_B", "name": "get_time", "args": {}},
        ],
        response_metadata={"model_provider": "openai"},
    )
    expected_content: list[types.ContentBlock] = [
        {
            "type": "tool_call",
            "id": "call_A",
            "name": "lookup_price",
            "args": {"sku": "WIDGET"},
            "extras": {"item_id": "fc_1", "async": True},
        },
        {
            "type": "tool_call",
            "id": "call_B",
            "name": "get_time",
            "args": {},
            "extras": {"item_id": "fc_2"},
        },
    ]
    assert message.content_blocks == expected_content


@pytest.mark.parametrize(
    ("response_metadata", "tool_calls", "expected"),
    [
        # Chat Completions
        ({"finish_reason": "stop"}, [], "stop"),
        ({"finish_reason": "length"}, [], "length"),
        (
            {"finish_reason": "tool_calls"},
            [{"name": "f", "args": {}, "id": "call_1", "type": "tool_call"}],
            "tool_call",
        ),
        # A forced `tool_choice` ends with `stop`.
        (
            {"finish_reason": "stop"},
            [{"name": "f", "args": {}, "id": "call_1", "type": "tool_call"}],
            "tool_call",
        ),
        ({"finish_reason": "content_filter"}, [], "content_filter"),
        ({"finish_reason": "something_new"}, [], "other"),
        ({}, [], None),
        # Responses API, as stored before `finish_reason` was set from `status`
        ({"status": "completed"}, [], "stop"),
        (
            {"status": "completed"},
            [{"name": "f", "args": {}, "id": "call_1", "type": "tool_call"}],
            "tool_call",
        ),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            [],
            "length",
        ),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
            [],
            "content_filter",
        ),
        ({"status": "incomplete", "incomplete_details": None}, [], "other"),
        ({"status": "failed"}, [], "error"),
        ({"status": "cancelled"}, [], "other"),
        ({"status": "in_progress"}, [], None),
    ],
)
def test_normalized_finish_reason(
    response_metadata: dict[str, Any],
    tool_calls: list[ToolCall],
    expected: str | None,
) -> None:
    message = AIMessage(
        content="Hello",
        tool_calls=tool_calls,
        response_metadata={"model_provider": "openai", **response_metadata},
    )
    assert message.normalized_finish_reason == expected
