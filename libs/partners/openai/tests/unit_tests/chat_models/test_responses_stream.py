from __future__ import annotations

import copy
import json
import logging
from itertools import zip_longest
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.exceptions import ModelAPIError
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessageChunk, ToolMessage
from langchain_tests.utils.stream_lifecycle import assert_valid_event_stream
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseCustomToolCall,
    ResponseCustomToolCallInputDeltaEvent,
    ResponseCustomToolCallInputDoneEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCallItem,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseReasoningItem,
    ResponseReasoningSummaryPartAddedEvent,
    ResponseReasoningSummaryPartDoneEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningSummaryTextDoneEvent,
    ResponseTextConfig,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
)
from openai.types.responses.response import Response
from openai.types.responses.response_error import ResponseError
from openai.types.responses.response_output_text import ResponseOutputText
from openai.types.responses.response_reasoning_item import Summary
from openai.types.responses.response_reasoning_summary_part_added_event import (
    Part as PartAdded,
)
from openai.types.responses.response_reasoning_summary_part_done_event import (
    Part as PartDone,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)
from openai.types.shared.reasoning import Reasoning
from openai.types.shared.response_format_text import ResponseFormatText

from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import (
    OpenAIResponsesServerError,
    _convert_responses_chunk_to_generation_chunk,
)
from tests.unit_tests.chat_models.test_base import (
    MockAsyncContextManager,
    MockSyncContextManager,
)

MODEL = "gpt-5.4"

responses_stream = [
    ResponseCreatedEvent(
        response=Response(
            id="resp_123",
            created_at=1749734255.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model=MODEL,
            object="response",
            output=[],
            parallel_tool_calls=True,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            background=False,
            max_output_tokens=None,
            previous_response_id=None,
            reasoning=Reasoning(
                effort="medium", generate_summary=None, summary="detailed"
            ),
            service_tier="auto",
            status="in_progress",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
            truncation="disabled",
            usage=None,
            user=None,
        ),
        sequence_number=0,
        type="response.created",
    ),
    ResponseInProgressEvent(
        response=Response(
            id="resp_123",
            created_at=1749734255.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model=MODEL,
            object="response",
            output=[],
            parallel_tool_calls=True,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            background=False,
            max_output_tokens=None,
            previous_response_id=None,
            reasoning=Reasoning(
                effort="medium", generate_summary=None, summary="detailed"
            ),
            service_tier="auto",
            status="in_progress",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
            truncation="disabled",
            usage=None,
            user=None,
        ),
        sequence_number=1,
        type="response.in_progress",
    ),
    ResponseOutputItemAddedEvent(
        item=ResponseReasoningItem(
            id="rs_123",
            summary=[],
            type="reasoning",
            encrypted_content=None,
            status=None,
        ),
        output_index=0,
        sequence_number=2,
        type="response.output_item.added",
    ),
    ResponseReasoningSummaryPartAddedEvent(
        item_id="rs_123",
        output_index=0,
        part=PartAdded(text="", type="summary_text"),
        sequence_number=3,
        summary_index=0,
        type="response.reasoning_summary_part.added",
    ),
    ResponseReasoningSummaryTextDeltaEvent(
        delta="reasoning block",
        item_id="rs_123",
        output_index=0,
        sequence_number=4,
        summary_index=0,
        type="response.reasoning_summary_text.delta",
    ),
    ResponseReasoningSummaryTextDeltaEvent(
        delta=" one",
        item_id="rs_123",
        output_index=0,
        sequence_number=5,
        summary_index=0,
        type="response.reasoning_summary_text.delta",
    ),
    ResponseReasoningSummaryTextDoneEvent(
        item_id="rs_123",
        output_index=0,
        sequence_number=6,
        summary_index=0,
        text="reasoning block one",
        type="response.reasoning_summary_text.done",
    ),
    ResponseReasoningSummaryPartDoneEvent(
        item_id="rs_123",
        output_index=0,
        part=PartDone(text="reasoning block one", type="summary_text"),
        sequence_number=7,
        summary_index=0,
        type="response.reasoning_summary_part.done",
    ),
    ResponseReasoningSummaryPartAddedEvent(
        item_id="rs_123",
        output_index=0,
        part=PartAdded(text="", type="summary_text"),
        sequence_number=8,
        summary_index=1,
        type="response.reasoning_summary_part.added",
    ),
    ResponseReasoningSummaryTextDeltaEvent(
        delta="another reasoning",
        item_id="rs_123",
        output_index=0,
        sequence_number=9,
        summary_index=1,
        type="response.reasoning_summary_text.delta",
    ),
    ResponseReasoningSummaryTextDeltaEvent(
        delta=" block",
        item_id="rs_123",
        output_index=0,
        sequence_number=10,
        summary_index=1,
        type="response.reasoning_summary_text.delta",
    ),
    ResponseReasoningSummaryTextDoneEvent(
        item_id="rs_123",
        output_index=0,
        sequence_number=11,
        summary_index=1,
        text="another reasoning block",
        type="response.reasoning_summary_text.done",
    ),
    ResponseReasoningSummaryPartDoneEvent(
        item_id="rs_123",
        output_index=0,
        part=PartDone(text="another reasoning block", type="summary_text"),
        sequence_number=12,
        summary_index=1,
        type="response.reasoning_summary_part.done",
    ),
    ResponseOutputItemDoneEvent(
        item=ResponseReasoningItem(
            id="rs_123",
            summary=[
                Summary(text="reasoning block one", type="summary_text"),
                Summary(text="another reasoning block", type="summary_text"),
            ],
            type="reasoning",
            encrypted_content=None,
            status=None,
        ),
        output_index=0,
        sequence_number=13,
        type="response.output_item.done",
    ),
    ResponseOutputItemAddedEvent(
        item=ResponseOutputMessage(
            id="msg_123",
            content=[],
            role="assistant",
            status="in_progress",
            type="message",
        ),
        output_index=1,
        sequence_number=14,
        type="response.output_item.added",
    ),
    ResponseContentPartAddedEvent(
        content_index=0,
        item_id="msg_123",
        output_index=1,
        part=ResponseOutputText(annotations=[], text="", type="output_text"),
        sequence_number=15,
        type="response.content_part.added",
    ),
    ResponseTextDeltaEvent(
        content_index=0,
        delta="text block",
        item_id="msg_123",
        output_index=1,
        sequence_number=16,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDeltaEvent(
        content_index=0,
        delta=" one",
        item_id="msg_123",
        output_index=1,
        sequence_number=17,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDoneEvent(
        content_index=0,
        item_id="msg_123",
        output_index=1,
        sequence_number=18,
        text="text block one",
        logprobs=[],
        type="response.output_text.done",
    ),
    ResponseContentPartDoneEvent(
        content_index=0,
        item_id="msg_123",
        output_index=1,
        part=ResponseOutputText(
            annotations=[], text="text block one", type="output_text"
        ),
        sequence_number=19,
        type="response.content_part.done",
    ),
    ResponseContentPartAddedEvent(
        content_index=1,
        item_id="msg_123",
        output_index=1,
        part=ResponseOutputText(annotations=[], text="", type="output_text"),
        sequence_number=20,
        type="response.content_part.added",
    ),
    ResponseTextDeltaEvent(
        content_index=1,
        delta="another text",
        item_id="msg_123",
        output_index=1,
        sequence_number=21,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDeltaEvent(
        content_index=1,
        delta=" block",
        item_id="msg_123",
        output_index=1,
        sequence_number=22,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDoneEvent(
        content_index=1,
        item_id="msg_123",
        output_index=1,
        sequence_number=23,
        text="another text block",
        logprobs=[],
        type="response.output_text.done",
    ),
    ResponseContentPartDoneEvent(
        content_index=1,
        item_id="msg_123",
        output_index=1,
        part=ResponseOutputText(
            annotations=[], text="another text block", type="output_text"
        ),
        sequence_number=24,
        type="response.content_part.done",
    ),
    ResponseOutputItemDoneEvent(
        item=ResponseOutputMessage(
            id="msg_123",
            content=[
                ResponseOutputText(
                    annotations=[], text="text block one", type="output_text"
                ),
                ResponseOutputText(
                    annotations=[], text="another text block", type="output_text"
                ),
            ],
            role="assistant",
            status="completed",
            type="message",
        ),
        output_index=1,
        sequence_number=25,
        type="response.output_item.done",
    ),
    ResponseOutputItemAddedEvent(
        item=ResponseReasoningItem(
            id="rs_234",
            summary=[],
            type="reasoning",
            # Deliberately populated: pins that the `added` event's encrypted content
            # is dropped rather than merged with the `done` event's copy below.
            encrypted_content="encrypted-content",
            status=None,
        ),
        output_index=2,
        sequence_number=26,
        type="response.output_item.added",
    ),
    ResponseReasoningSummaryPartAddedEvent(
        item_id="rs_234",
        output_index=2,
        part=PartAdded(text="", type="summary_text"),
        sequence_number=27,
        summary_index=0,
        type="response.reasoning_summary_part.added",
    ),
    ResponseReasoningSummaryTextDeltaEvent(
        delta="more reasoning",
        item_id="rs_234",
        output_index=2,
        sequence_number=28,
        summary_index=0,
        type="response.reasoning_summary_text.delta",
    ),
    ResponseReasoningSummaryTextDoneEvent(
        item_id="rs_234",
        output_index=2,
        sequence_number=29,
        summary_index=0,
        text="more reasoning",
        type="response.reasoning_summary_text.done",
    ),
    ResponseReasoningSummaryPartDoneEvent(
        item_id="rs_234",
        output_index=2,
        part=PartDone(text="more reasoning", type="summary_text"),
        sequence_number=30,
        summary_index=0,
        type="response.reasoning_summary_part.done",
    ),
    ResponseReasoningSummaryPartAddedEvent(
        item_id="rs_234",
        output_index=2,
        part=PartAdded(text="", type="summary_text"),
        sequence_number=31,
        summary_index=1,
        type="response.reasoning_summary_part.added",
    ),
    ResponseReasoningSummaryTextDeltaEvent(
        delta="still more reasoning",
        item_id="rs_234",
        output_index=2,
        sequence_number=32,
        summary_index=1,
        type="response.reasoning_summary_text.delta",
    ),
    ResponseReasoningSummaryTextDoneEvent(
        item_id="rs_234",
        output_index=2,
        sequence_number=33,
        summary_index=1,
        text="still more reasoning",
        type="response.reasoning_summary_text.done",
    ),
    ResponseReasoningSummaryPartDoneEvent(
        item_id="rs_234",
        output_index=2,
        part=PartDone(text="still more reasoning", type="summary_text"),
        sequence_number=34,
        summary_index=1,
        type="response.reasoning_summary_part.done",
    ),
    ResponseOutputItemDoneEvent(
        item=ResponseReasoningItem(
            id="rs_234",
            summary=[
                Summary(text="more reasoning", type="summary_text"),
                Summary(text="still more reasoning", type="summary_text"),
            ],
            type="reasoning",
            encrypted_content="encrypted-content",
            status=None,
        ),
        output_index=2,
        sequence_number=35,
        type="response.output_item.done",
    ),
    ResponseOutputItemAddedEvent(
        item=ResponseOutputMessage(
            id="msg_234",
            content=[],
            role="assistant",
            status="in_progress",
            type="message",
        ),
        output_index=3,
        sequence_number=36,
        type="response.output_item.added",
    ),
    ResponseContentPartAddedEvent(
        content_index=0,
        item_id="msg_234",
        output_index=3,
        part=ResponseOutputText(annotations=[], text="", type="output_text"),
        sequence_number=37,
        type="response.content_part.added",
    ),
    ResponseTextDeltaEvent(
        content_index=0,
        delta="more",
        item_id="msg_234",
        output_index=3,
        sequence_number=38,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDoneEvent(
        content_index=0,
        item_id="msg_234",
        output_index=3,
        sequence_number=39,
        text="more",
        logprobs=[],
        type="response.output_text.done",
    ),
    ResponseContentPartDoneEvent(
        content_index=0,
        item_id="msg_234",
        output_index=3,
        part=ResponseOutputText(annotations=[], text="more", type="output_text"),
        sequence_number=40,
        type="response.content_part.done",
    ),
    ResponseContentPartAddedEvent(
        content_index=1,
        item_id="msg_234",
        output_index=3,
        part=ResponseOutputText(annotations=[], text="", type="output_text"),
        sequence_number=41,
        type="response.content_part.added",
    ),
    ResponseTextDeltaEvent(
        content_index=1,
        delta="text",
        item_id="msg_234",
        output_index=3,
        sequence_number=42,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDoneEvent(
        content_index=1,
        item_id="msg_234",
        output_index=3,
        sequence_number=43,
        text="text",
        logprobs=[],
        type="response.output_text.done",
    ),
    ResponseContentPartDoneEvent(
        content_index=1,
        item_id="msg_234",
        output_index=3,
        part=ResponseOutputText(annotations=[], text="text", type="output_text"),
        sequence_number=44,
        type="response.content_part.done",
    ),
    ResponseOutputItemDoneEvent(
        item=ResponseOutputMessage(
            id="msg_234",
            content=[
                ResponseOutputText(annotations=[], text="more", type="output_text"),
                ResponseOutputText(annotations=[], text="text", type="output_text"),
            ],
            role="assistant",
            status="completed",
            type="message",
        ),
        output_index=3,
        sequence_number=45,
        type="response.output_item.done",
    ),
    ResponseCompletedEvent(
        response=Response(
            id="resp_123",
            created_at=1749734255.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model=MODEL,
            object="response",
            output=[
                ResponseReasoningItem(
                    id="rs_123",
                    summary=[
                        Summary(text="reasoning block one", type="summary_text"),
                        Summary(text="another reasoning block", type="summary_text"),
                    ],
                    type="reasoning",
                    encrypted_content=None,
                    status=None,
                ),
                ResponseOutputMessage(
                    id="msg_123",
                    content=[
                        ResponseOutputText(
                            annotations=[], text="text block one", type="output_text"
                        ),
                        ResponseOutputText(
                            annotations=[],
                            text="another text block",
                            type="output_text",
                        ),
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                ),
                ResponseReasoningItem(
                    id="rs_234",
                    summary=[
                        Summary(text="more reasoning", type="summary_text"),
                        Summary(text="still more reasoning", type="summary_text"),
                    ],
                    type="reasoning",
                    encrypted_content="encrypted-content",
                    status=None,
                ),
                ResponseOutputMessage(
                    id="msg_234",
                    content=[
                        ResponseOutputText(
                            annotations=[], text="more", type="output_text"
                        ),
                        ResponseOutputText(
                            annotations=[], text="text", type="output_text"
                        ),
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                ),
            ],
            parallel_tool_calls=True,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            background=False,
            max_output_tokens=None,
            previous_response_id=None,
            reasoning=Reasoning(
                effort="medium", generate_summary=None, summary="detailed"
            ),
            service_tier="default",
            status="completed",
            text=ResponseTextConfig(format=ResponseFormatText(type="text")),
            truncation="disabled",
            usage=ResponseUsage(
                input_tokens=13,
                input_tokens_details=InputTokensDetails(
                    cache_write_tokens=0, cached_tokens=0
                ),
                output_tokens=71,
                output_tokens_details=OutputTokensDetails(reasoning_tokens=64),
                total_tokens=84,
            ),
            user=None,
        ),
        sequence_number=46,
        type="response.completed",
    ),
]


def _strip_none(obj: Any) -> Any:
    """Recursively strip None values from dictionaries and lists."""
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


@pytest.mark.parametrize(
    ("output_version", "expected_content"),
    [
        (
            "responses/v1",
            [
                {
                    "id": "rs_123",
                    "summary": [
                        {
                            "index": 0,
                            "type": "summary_text",
                            "text": "reasoning block one",
                        },
                        {
                            "index": 1,
                            "type": "summary_text",
                            "text": "another reasoning block",
                        },
                    ],
                    "type": "reasoning",
                    "index": 0,
                },
                {"type": "text", "text": "text block one", "index": 1, "id": "msg_123"},
                {
                    "type": "text",
                    "text": "another text block",
                    "index": 2,
                    "id": "msg_123",
                },
                {
                    "id": "rs_234",
                    "summary": [
                        {"index": 0, "type": "summary_text", "text": "more reasoning"},
                        {
                            "index": 1,
                            "type": "summary_text",
                            "text": "still more reasoning",
                        },
                    ],
                    "encrypted_content": "encrypted-content",
                    "type": "reasoning",
                    "index": 3,
                },
                {"type": "text", "text": "more", "index": 4, "id": "msg_234"},
                {"type": "text", "text": "text", "index": 5, "id": "msg_234"},
            ],
        ),
        (
            "v1",
            [
                {
                    "type": "reasoning",
                    "reasoning": "reasoning block one",
                    "id": "rs_123",
                    "index": "lc_rs_305f30",
                },
                {
                    "type": "reasoning",
                    "reasoning": "another reasoning block",
                    "id": "rs_123",
                    "index": "lc_rs_305f31",
                },
                {
                    "type": "text",
                    "text": "text block one",
                    "index": "lc_txt_1",
                    "id": "msg_123",
                },
                {
                    "type": "text",
                    "text": "another text block",
                    "index": "lc_txt_2",
                    "id": "msg_123",
                },
                {
                    "type": "reasoning",
                    "reasoning": "more reasoning",
                    "id": "rs_234",
                    "extras": {"encrypted_content": "encrypted-content"},
                    "index": "lc_rs_335f30",
                },
                {
                    "type": "reasoning",
                    "reasoning": "still more reasoning",
                    "id": "rs_234",
                    "index": "lc_rs_335f31",
                },
                {"type": "text", "text": "more", "index": "lc_txt_4", "id": "msg_234"},
                {"type": "text", "text": "text", "index": "lc_txt_5", "id": "msg_234"},
            ],
        ),
    ],
)
def test_responses_stream(output_version: str, expected_content: list[dict]) -> None:
    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version=output_version)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(responses_stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    chunks = []
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            assert isinstance(chunk, AIMessageChunk)
            full = chunk if full is None else full + chunk
            chunks.append(chunk)
    assert isinstance(full, AIMessageChunk)

    assert full.content == expected_content
    assert full.additional_kwargs == {}
    assert full.id == "resp_123"

    # Test reconstruction
    payload = llm._get_request_payload([full])
    completed = [
        item
        for item in responses_stream
        if item.type == "response.completed"  # type: ignore[attr-defined]
    ]
    assert len(completed) == 1
    response = completed[0].response  # type: ignore[attr-defined]

    assert len(response.output) == len(payload["input"])
    for idx, item in enumerate(response.output):
        dumped = _strip_none(item.model_dump())
        _ = dumped.pop("status", None)
        assert dumped == payload["input"][idx]


@pytest.mark.parametrize("output_version", ["responses/v1", "v1"])
def test_responses_stream_encrypted_reasoning_replays_with_store_false(
    output_version: str,
) -> None:
    """Streamed encrypted reasoning survives a stateless (`store=False`) replay.

    Regression test for the round trip users actually hit: with `store=False`,
    reasoning can only be replayed via its encrypted content, so a reasoning item
    that carried one must come back with it intact -- exactly once -- while an item
    that carried none is dropped rather than replayed as an unresolvable item ID.
    """
    llm = ChatOpenAI(
        model=MODEL, use_responses_api=True, output_version=output_version, store=False
    )
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(responses_stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)

    payload = llm._get_request_payload([full], store=False)
    reasoning_items = [
        item for item in payload["input"] if item.get("type") == "reasoning"
    ]

    # `rs_123` carried no encrypted content and is dropped; `rs_234` is replayed.
    assert [item["id"] for item in reasoning_items] == ["rs_234"]
    assert reasoning_items[0]["encrypted_content"] == "encrypted-content"


def test_responses_stateless_replay_skips_empty_text_tail_after_function_call() -> (
    None
):
    """Stateless (`store=False`) replay skips trailing empty text after function_call.

    Regression test for #42731: an empty text block emitted after a function_call in
    the same AIMessage must not produce a blank assistant `message` item between
    `function_call` and `function_call_output`.
    """
    model = ChatOpenAI(model="gpt-4.1", api_key="unused", use_responses_api=True)
    turn = AIMessage(
        content=[
            {
                "type": "function_call",
                "name": "lookup",
                "arguments": "{}",
                "call_id": "call_1",
                "index": 0,
            },
            {"type": "text", "text": "", "id": "msg_tail", "index": 1},
        ],
        tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
    )
    history = [turn, ToolMessage(content="done", tool_call_id="call_1")]

    stateless_items = model._get_request_payload(history, store=False)["input"]
    assert [i["type"] for i in stateless_items] == [
        "function_call",
        "function_call_output",
    ]

    # Stored replay (`store=True`) preserves the item with its ID.
    stored_items = model._get_request_payload(history, store=True)["input"]
    assert [i["type"] for i in stored_items] == [
        "function_call",
        "message",
        "function_call_output",
    ]


def test_responses_stateless_replay_preserves_meaningful_and_standalone_text() -> None:
    """Stateless replay keeps visible text, phase, annotations, and standalone turns."""
    model = ChatOpenAI(model="gpt-4.1", api_key="unused", use_responses_api=True)

    with_text = AIMessage(
        content=[
            {
                "type": "function_call",
                "name": "lookup",
                "arguments": "{}",
                "call_id": "call_1",
            },
            {"type": "text", "text": "Calling tool"},
        ],
        tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
    )
    assert [
        i["type"] for i in model._get_request_payload([with_text], store=False)["input"]
    ] == ["function_call", "message"]

    with_phase = AIMessage(
        content=[
            {
                "type": "function_call",
                "name": "lookup",
                "arguments": "{}",
                "call_id": "call_1",
            },
            {"type": "text", "text": "", "phase": "commentary"},
        ],
        tool_calls=[{"name": "lookup", "args": {}, "id": "call_1"}],
    )
    assert [
        i["type"]
        for i in model._get_request_payload([with_phase], store=False)["input"]
    ] == ["function_call", "message"]

    standalone_empty = AIMessage(content=[{"type": "text", "text": ""}])
    assert [
        i["type"]
        for i in model._get_request_payload([standalone_empty], store=False)["input"]
    ] == ["message"]


def test_responses_reasoning_done_without_encrypted_content_emits_no_chunk() -> None:
    """A reasoning `done` event with no encrypted content yields no chunk at all.

    The event carries nothing the `added` event has not already surfaced, so
    emitting a chunk for it would mean an extra empty `on_llm_new_token` callback
    for every reasoning item -- the common case, since encrypted content is only
    populated when the caller opts into it.
    """
    for encrypted_content in (None, ""):
        event = ResponseOutputItemDoneEvent(
            item=ResponseReasoningItem(
                id="rs_123",
                summary=[Summary(text="reasoning", type="summary_text")],
                type="reasoning",
                encrypted_content=encrypted_content,
                status=None,
            ),
            output_index=0,
            sequence_number=1,
            type="response.output_item.done",
        )

        _, _, _, generation_chunk = _convert_responses_chunk_to_generation_chunk(
            event, 0, 0, 0
        )

        assert generation_chunk is None, (
            f"expected no chunk for encrypted_content={encrypted_content!r}"
        )


_OUTPUT_INDEX_DRIFT_TEXT = '{"news_items": []}'

# `output_index` on the `done` events is one higher than on the `added` events.
_output_index_drift_stream = [
    ResponseOutputItemAddedEvent(
        item=ResponseReasoningItem(
            id="rs_123", summary=[], type="reasoning", status=None
        ),
        output_index=0,
        sequence_number=1,
        type="response.output_item.added",
    ),
    ResponseOutputItemDoneEvent(
        item=ResponseReasoningItem(
            id="rs_123",
            summary=[],
            type="reasoning",
            encrypted_content="encrypted-content",
            status=None,
        ),
        output_index=1,
        sequence_number=2,
        type="response.output_item.done",
    ),
    ResponseOutputItemAddedEvent(
        item=ResponseOutputMessage(
            id="msg_123",
            content=[],
            role="assistant",
            status="in_progress",
            type="message",
        ),
        output_index=1,
        sequence_number=3,
        type="response.output_item.added",
    ),
    ResponseTextDeltaEvent(
        content_index=0,
        delta=_OUTPUT_INDEX_DRIFT_TEXT,
        item_id="msg_123",
        output_index=1,
        sequence_number=4,
        logprobs=[],
        type="response.output_text.delta",
    ),
    ResponseTextDoneEvent(
        content_index=0,
        item_id="msg_123",
        output_index=2,
        sequence_number=5,
        text=_OUTPUT_INDEX_DRIFT_TEXT,
        logprobs=[],
        type="response.output_text.done",
    ),
]


def test_responses_stream_output_index_drift() -> None:
    llm = ChatOpenAI(
        model=MODEL,
        use_responses_api=True,
        output_version="responses/v1",
        # The stream fixture stops without `response.completed`.
        require_finish_signal=False,
    )
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(_output_index_drift_stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    assert full.text == _OUTPUT_INDEX_DRIFT_TEXT
    assert [(block["type"], block["index"]) for block in full.content] == [  # type: ignore[index]
        ("reasoning", 0),
        ("text", 1),
    ]


async def test_responses_astream_output_index_drift() -> None:
    llm = ChatOpenAI(
        model=MODEL,
        use_responses_api=True,
        output_version="responses/v1",
        # The stream fixture stops without `response.completed`.
        require_finish_signal=False,
    )
    mock_client = MagicMock()

    async def mock_create(*args: Any, **kwargs: Any) -> MockAsyncContextManager:
        return MockAsyncContextManager(_output_index_drift_stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_async_client", mock_client):
        async for chunk in llm.astream("test"):
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    assert full.text == _OUTPUT_INDEX_DRIFT_TEXT
    assert [(block["type"], block["index"]) for block in full.content] == [  # type: ignore[index]
        ("reasoning", 0),
        ("text", 1),
    ]


def test_responses_stream_events_v3_emits_reasoning_lifecycle() -> None:
    """v3 streaming emits `content-block-finish` events for reasoning blocks.

    Regression test: the protocol bridge should surface the full lifecycle
    (`content-block-start` / `content-block-delta` / `content-block-finish`)
    for every reasoning block observed on the wire, not just text blocks.
    """
    llm = ChatOpenAI(model="gpt-5-nano", use_responses_api=True, output_version="v1")
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(responses_stream)

    mock_client.responses.create = mock_create

    with patch.object(llm, "root_client", mock_client):
        events = list(llm.stream_events("test", version="v3"))

    assert_valid_event_stream(events)

    reasoning_starts = [
        e
        for e in events
        if e["event"] == "content-block-start" and e["content"]["type"] == "reasoning"
    ]
    reasoning_finishes = [
        e
        for e in events
        if e["event"] == "content-block-finish" and e["content"]["type"] == "reasoning"
    ]

    # The mock stream carries four reasoning summary parts (two per reasoning
    # item, across two reasoning items), which surface as four reasoning
    # content blocks in `output_version="v1"`.
    assert len(reasoning_starts) == 4, (
        f"expected 4 reasoning start events, got {len(reasoning_starts)}"
    )
    all_finish_types = [
        e["content"]["type"] for e in events if e["event"] == "content-block-finish"
    ]
    assert len(reasoning_finishes) == 4, (
        f"expected 4 reasoning finish events, got {len(reasoning_finishes)}: "
        f"all finish events = {all_finish_types}"
    )

    # Finish events must carry the accumulated reasoning text.
    reasoning_texts = [
        cast("dict[str, Any]", f["content"])["reasoning"] for f in reasoning_finishes
    ]
    assert reasoning_texts == [
        "reasoning block one",
        "another reasoning block",
        "more reasoning",
        "still more reasoning",
    ]


def test_responses_stream_with_image_generation_multiple_calls() -> None:
    """Test that streaming with image_generation tool works across multiple calls.

    Regression test: image_generation tool should not be mutated between calls,
    which would cause NotImplementedError on subsequent invocations.
    """
    tools: list[dict[str, Any]] = [
        {"type": "image_generation"},
        {"type": "function", "name": "my_tool", "parameters": {}},
    ]
    llm = ChatOpenAI(
        model=MODEL,
        use_responses_api=True,
        streaming=True,
    )
    llm_with_tools = llm.bind_tools(tools)

    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(responses_stream)

    mock_client.responses.create = mock_create

    # First call should work
    with patch.object(llm, "root_client", mock_client):
        chunks = list(llm_with_tools.stream("test"))
        assert len(chunks) > 0

    # Second call should also work (would fail before fix due to tool mutation)
    with patch.object(llm, "root_client", mock_client):
        chunks = list(llm_with_tools.stream("test again"))
        assert len(chunks) > 0


def test_responses_stream_function_call_preserves_namespace() -> None:
    """Test that namespace field is preserved in streaming function_call chunks."""
    function_call_stream = [
        ResponseCreatedEvent(
            response=Response(
                id="resp_ns",
                created_at=1749734255.0,
                error=None,
                incomplete_details=None,
                instructions=None,
                metadata={},
                model=MODEL,
                object="response",
                output=[],
                parallel_tool_calls=True,
                temperature=1.0,
                tool_choice="auto",
                tools=[],
                top_p=1.0,
                background=False,
                max_output_tokens=None,
                previous_response_id=None,
                reasoning=None,
                service_tier="auto",
                status="in_progress",
                text=ResponseTextConfig(format=ResponseFormatText(type="text")),
                truncation="disabled",
                usage=None,
                user=None,
            ),
            sequence_number=0,
            type="response.created",
        ),
        ResponseInProgressEvent(
            response=Response(
                id="resp_ns",
                created_at=1749734255.0,
                error=None,
                incomplete_details=None,
                instructions=None,
                metadata={},
                model=MODEL,
                object="response",
                output=[],
                parallel_tool_calls=True,
                temperature=1.0,
                tool_choice="auto",
                tools=[],
                top_p=1.0,
                background=False,
                max_output_tokens=None,
                previous_response_id=None,
                reasoning=None,
                service_tier="auto",
                status="in_progress",
                text=ResponseTextConfig(format=ResponseFormatText(type="text")),
                truncation="disabled",
                usage=None,
                user=None,
            ),
            sequence_number=1,
            type="response.in_progress",
        ),
        ResponseOutputItemAddedEvent(
            item=ResponseFunctionToolCallItem(
                id="fc_123",
                arguments="",
                call_id="call_123",
                name="search_tool",
                type="function_call",
                namespace="my_namespace",
                status="in_progress",
            ),
            output_index=0,
            sequence_number=2,
            type="response.output_item.added",
        ),
        ResponseFunctionCallArgumentsDeltaEvent(
            delta='{"query":',
            item_id="fc_123",
            output_index=0,
            sequence_number=3,
            type="response.function_call_arguments.delta",
        ),
        ResponseFunctionCallArgumentsDeltaEvent(
            delta='"test"}',
            item_id="fc_123",
            output_index=0,
            sequence_number=4,
            type="response.function_call_arguments.delta",
        ),
        ResponseFunctionCallArgumentsDoneEvent.model_construct(
            arguments='{"query":"test"}',
            item_id="fc_123",
            name="search_tool",
            output_index=0,
            sequence_number=5,
            type="response.function_call_arguments.done",
        ),
        ResponseOutputItemDoneEvent(
            item=ResponseFunctionToolCallItem(
                id="fc_123",
                arguments='{"query":"test"}',
                call_id="call_123",
                name="search_tool",
                type="function_call",
                namespace="my_namespace",
                status="completed",
            ),
            output_index=0,
            sequence_number=6,
            type="response.output_item.done",
        ),
        ResponseCompletedEvent(
            response=Response(
                id="resp_ns",
                created_at=1749734255.0,
                error=None,
                incomplete_details=None,
                instructions=None,
                metadata={},
                model=MODEL,
                object="response",
                output=[
                    ResponseFunctionToolCallItem(
                        id="fc_123",
                        arguments='{"query":"test"}',
                        call_id="call_123",
                        name="search_tool",
                        type="function_call",
                        namespace="my_namespace",
                        status="completed",
                    ),
                ],
                parallel_tool_calls=True,
                temperature=1.0,
                tool_choice="auto",
                tools=[],
                top_p=1.0,
                background=False,
                max_output_tokens=None,
                previous_response_id=None,
                reasoning=None,
                service_tier="default",
                status="completed",
                text=ResponseTextConfig(format=ResponseFormatText(type="text")),
                truncation="disabled",
                usage=ResponseUsage(
                    input_tokens=10,
                    input_tokens_details=InputTokensDetails(
                        cache_write_tokens=0, cached_tokens=0
                    ),
                    output_tokens=20,
                    output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
                    total_tokens=30,
                ),
                user=None,
            ),
            sequence_number=7,
            type="response.completed",
        ),
    ]

    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version="responses/v1")
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(function_call_stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            assert isinstance(chunk, AIMessageChunk)
            full = chunk if full is None else full + chunk

    assert isinstance(full, AIMessageChunk)

    function_call_blocks = [
        block
        for block in full.content
        if isinstance(block, dict) and block.get("type") == "function_call"
    ]
    assert len(function_call_blocks) > 0

    first_block = function_call_blocks[0]
    assert first_block.get("namespace") == "my_namespace", (
        f"Expected namespace 'my_namespace', got {first_block.get('namespace')}"
    )


def _function_call_response(status: str, output: list[Any]) -> Response:
    return Response(
        id="resp_fc",
        created_at=1749734255.0,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model=MODEL,
        object="response",
        output=output,
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        status=status,  # type: ignore[arg-type]
        text=ResponseTextConfig(format=ResponseFormatText(type="text")),
        truncation="disabled",
        usage=ResponseUsage(
            input_tokens=10,
            input_tokens_details=InputTokensDetails(
                cache_write_tokens=0, cached_tokens=0
            ),
            output_tokens=20,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=30,
        ),
        user=None,
    )


_FUNCTION_CALL_ARGUMENTS = {"fc_1": '{"symbol":"XLK"}', "fc_2": '{"symbol":"XLF"}'}


def _function_call_stream(
    deltas: dict[str, list[str]], *, final_event: str = "all", interleaved: bool = False
) -> list[Any]:
    """Build a stream of two function calls with the given argument deltas."""

    def _item(item_id: str, arguments: str, status: str) -> Any:
        return ResponseFunctionToolCallItem(
            id=item_id,
            arguments=arguments,
            call_id=f"call_{item_id}",
            name="get_price",
            type="function_call",
            status=status,  # type: ignore[arg-type]
        )

    events: list[Any] = [
        ResponseCreatedEvent(
            response=_function_call_response("in_progress", []),
            sequence_number=0,
            type="response.created",
        )
    ]
    for output_index, (item_id, arguments) in enumerate(
        _FUNCTION_CALL_ARGUMENTS.items()
    ):
        events.append(
            ResponseOutputItemAddedEvent(
                item=_item(item_id, "", "in_progress"),
                output_index=output_index,
                sequence_number=0,
                type="response.output_item.added",
            )
        )
        events.extend(
            ResponseFunctionCallArgumentsDeltaEvent(
                delta=delta,
                item_id=item_id,
                output_index=output_index,
                sequence_number=0,
                type="response.function_call_arguments.delta",
            )
            for delta in deltas[item_id]
        )
        events.extend(
            [
                ResponseFunctionCallArgumentsDoneEvent.model_construct(
                    arguments=arguments,
                    item_id=item_id,
                    name="get_price",
                    output_index=output_index,
                    sequence_number=0,
                    type="response.function_call_arguments.done",
                ),
                ResponseOutputItemDoneEvent(
                    item=_item(item_id, arguments, "completed"),
                    output_index=output_index,
                    sequence_number=0,
                    type="response.output_item.done",
                ),
            ]
        )
    events.append(
        ResponseCompletedEvent(
            response=_function_call_response(
                "completed",
                [
                    _item(item_id, arguments, "completed")
                    for item_id, arguments in _FUNCTION_CALL_ARGUMENTS.items()
                ],
            ),
            sequence_number=0,
            type="response.completed",
        )
    )
    if interleaved:
        added = [
            event for event in events if event.type == "response.output_item.added"
        ]
        argument_deltas = [
            [
                event
                for event in events
                if event.type == "response.function_call_arguments.delta"
                and event.item_id == item_id
            ]
            for item_id in deltas
        ]
        done = [event for event in events if event.type.endswith(".done")]
        events = [
            events[0],
            *added,
            *(
                event
                for group in zip_longest(*argument_deltas)
                for event in group
                if event
            ),
            *done,
            events[-1],
        ]
    if final_event != "all":
        omitted = {"response.function_call_arguments.done"}
        if final_event == "response.completed":
            omitted.add("response.output_item.done")
        else:
            omitted.add("response.completed")
        events = [event for event in events if event.type not in omitted]
    for sequence_number, event in enumerate(events):
        event.sequence_number = sequence_number
    return events


_FUNCTION_CALL_DELTAS: dict[str, dict[str, list[str]]] = {
    "no_deltas": {"fc_1": [], "fc_2": []},
    "partial_deltas": {"fc_1": ['{"symbol":'], "fc_2": []},
    "all_deltas": {"fc_1": ['{"symbol":', '"XLK"}'], "fc_2": ['{"symbol":"XLF"}']},
}


def _assert_function_call_arguments(full: AIMessageChunk, output_version: str) -> None:
    assert not full.invalid_tool_calls
    assert all(tc["name"] == "get_price" for tc in full.tool_calls)
    assert [(tc["id"], tc["args"]) for tc in full.tool_calls] == [
        ("call_fc_1", {"symbol": "XLK"}),
        ("call_fc_2", {"symbol": "XLF"}),
    ]
    if output_version == "responses/v1":
        assert [
            block["arguments"]  # type: ignore[index]
            for block in full.content
            if isinstance(block, dict) and block.get("type") == "function_call"
        ] == list(_FUNCTION_CALL_ARGUMENTS.values())


@pytest.mark.parametrize("output_version", ["responses/v1", "v1", "v0"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize(
    "final_event", ["all", "response.output_item.done", "response.completed"]
)
@pytest.mark.parametrize(
    "deltas", _FUNCTION_CALL_DELTAS.values(), ids=list(_FUNCTION_CALL_DELTAS)
)
def test_responses_stream_function_call_arguments_done(
    deltas: dict[str, list[str]],
    output_version: str,
    final_event: str,
    interleaved: bool,
) -> None:
    """Arguments missing from deltas are recovered from final events."""
    stream = _function_call_stream(
        deltas, final_event=final_event, interleaved=interleaved
    )
    llm = ChatOpenAI(
        model=MODEL,
        use_responses_api=True,
        output_version=output_version,
        # The stream fixture stops without `response.completed`.
        require_finish_signal=False,
    )
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    _assert_function_call_arguments(full, output_version)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize(
    "final_event", ["all", "response.output_item.done", "response.completed"]
)
@pytest.mark.parametrize(
    "deltas", _FUNCTION_CALL_DELTAS.values(), ids=list(_FUNCTION_CALL_DELTAS)
)
async def test_responses_astream_function_call_arguments_done(
    deltas: dict[str, list[str]],
    final_event: str,
    interleaved: bool,
) -> None:
    stream = _function_call_stream(
        deltas, final_event=final_event, interleaved=interleaved
    )
    llm = ChatOpenAI(
        model=MODEL,
        use_responses_api=True,
        output_version="responses/v1",
        # The stream fixture stops without `response.completed`.
        require_finish_signal=False,
    )
    mock_client = MagicMock()

    async def mock_create(*args: Any, **kwargs: Any) -> MockAsyncContextManager:
        return MockAsyncContextManager(stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_async_client", mock_client):
        async for chunk in llm.astream("test"):
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    _assert_function_call_arguments(full, "responses/v1")


@pytest.mark.parametrize("output_version", ["responses/v1", "v1", "v0"])
def test_responses_stream_function_call_done_events_without_new_arguments(
    output_version: str,
) -> None:
    """Final events that add no arguments do not yield chunks."""
    stream = _function_call_stream(_FUNCTION_CALL_DELTAS["all_deltas"])
    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version=output_version)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    with patch.object(llm, "root_client", mock_client):
        chunks = list(llm.stream("test"))
    # `response.created`, two `output_item.added`, three deltas, `response.completed`
    assert len(chunks) == 7


async def test_responses_astream_function_call_done_events_without_new_arguments() -> (
    None
):
    stream = _function_call_stream(_FUNCTION_CALL_DELTAS["all_deltas"])
    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version="responses/v1")
    mock_client = MagicMock()

    async def mock_create(*args: Any, **kwargs: Any) -> MockAsyncContextManager:
        return MockAsyncContextManager(stream)

    mock_client.responses.create = mock_create

    with patch.object(llm, "root_async_client", mock_client):
        chunks = [chunk async for chunk in llm.astream("test")]
    assert len(chunks) == 7


def test_responses_stream_tolerates_dict_response_field() -> None:
    """Regression test for `AttributeError: 'dict' object has no attribute 'id'`.

    The OpenAI SDK types `<event>.response` strictly as `Response`, but raw dicts
    have been observed in the wild.
    """
    stream = copy.deepcopy(responses_stream)
    first_event = stream[0]
    assert isinstance(first_event, ResponseCreatedEvent)
    first_event.response = first_event.response.model_dump(mode="json")  # type: ignore[assignment]
    assert isinstance(first_event.response, dict)

    llm = ChatOpenAI(model=MODEL, use_responses_api=True)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            assert isinstance(chunk, AIMessageChunk)
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    assert full.id == "resp_123"


@pytest.mark.parametrize(
    ("event_index", "event_type"),
    [(0, ResponseCreatedEvent), (46, ResponseCompletedEvent)],
)
def test_responses_stream_validates_in_memory_prompt_cache_retention(
    event_index: int, event_type: type, caplog: pytest.LogCaptureFixture
) -> None:
    """`prompt_cache_retention="in_memory"` from the API must not abort streams.

    The OpenAI SDK accepts the underscore form, so both the `response.created`
    and `response.completed` handlers should validate it via the strict
    `Response.model_validate` path -- not the non-validating `model_construct`
    fallback (which would also complete the stream, masking a regression).
    """
    stream = copy.deepcopy(responses_stream)
    target = stream[event_index]
    assert isinstance(target, event_type)
    assert isinstance(target, (ResponseCreatedEvent, ResponseCompletedEvent))
    dumped = target.response.model_dump(mode="json")
    dumped["prompt_cache_retention"] = "in_memory"
    target.response = dumped  # type: ignore[assignment]

    llm = ChatOpenAI(model=MODEL, use_responses_api=True)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with (
        caplog.at_level(logging.WARNING),
        patch.object(llm, "root_client", mock_client),
    ):
        for chunk in llm.stream("test"):
            assert isinstance(chunk, AIMessageChunk)
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    assert full.id == "resp_123"
    # `in_memory` must validate cleanly: no fallback to the non-validating
    # construct. Otherwise this test would pass even if the SDK rejected the
    # value, giving false confidence in the removed normalization workaround.
    assert "falling back to non-validating construct" not in caplog.text
    # The completed event drives usage/metadata aggregation, so assert it
    # survived coercion when that branch is exercised.
    if event_type is ResponseCompletedEvent:
        assert full.usage_metadata is not None


def test_responses_stream_tolerates_unknown_literal_drift() -> None:
    """API drift ahead of SDK Literal declarations must not abort streams.

    When the API returns a value the installed SDK's Literal does not know
    about, `_coerce_chunk_response` should fall back to a non-validating
    construct so streaming still completes.
    """
    stream = copy.deepcopy(responses_stream)
    first_event = stream[0]
    assert isinstance(first_event, ResponseCreatedEvent)
    dumped = first_event.response.model_dump(mode="json")
    dumped["status"] = "something_new"
    first_event.response = dumped  # type: ignore[assignment]

    llm = ChatOpenAI(model=MODEL, use_responses_api=True)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            assert isinstance(chunk, AIMessageChunk)
            full = chunk if full is None else full + chunk
    assert isinstance(full, AIMessageChunk)
    assert full.id == "resp_123"


def _failed_event(error: ResponseError | None) -> ResponseFailedEvent:
    created = responses_stream[0]
    assert isinstance(created, ResponseCreatedEvent)
    response = created.response.model_copy(update={"status": "failed", "error": error})
    return ResponseFailedEvent(
        response=response, sequence_number=1, type="response.failed"
    )


_FAILURE_CASES = [
    (
        _failed_event(ResponseError(code="server_error", message="Model failed.")),
        "server_error",
    ),
    (_failed_event(None), "Response resp_123 failed."),
    (
        ResponseErrorEvent(
            type="error",
            code="rate_limit_exceeded",
            message="Rate limit reached.",
            param=None,
            sequence_number=1,
        ),
        "rate_limit_exceeded: Rate limit reached.",
    ),
]


@pytest.mark.parametrize(("failure_event", "match"), _FAILURE_CASES)
def test_responses_stream_raises_on_failure(failure_event: Any, match: str) -> None:
    llm = ChatOpenAI(model=MODEL, use_responses_api=True)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager([responses_stream[0], failure_event])

    mock_client.responses.create = mock_create

    with (
        patch.object(llm, "root_client", mock_client),
        pytest.raises(ValueError, match=match),
    ):
        list(llm.stream("test"))


@pytest.mark.parametrize(("failure_event", "match"), _FAILURE_CASES)
async def test_responses_astream_raises_on_failure(
    failure_event: Any, match: str
) -> None:
    llm = ChatOpenAI(model=MODEL, use_responses_api=True)
    mock_client = MagicMock()

    async def mock_create(*args: Any, **kwargs: Any) -> MockAsyncContextManager:
        return MockAsyncContextManager([responses_stream[0], failure_event])

    mock_client.responses.create = mock_create

    with (
        patch.object(llm, "root_async_client", mock_client),
        pytest.raises(ValueError, match=match),
    ):
        async for _ in llm.astream("test"):
            pass


@pytest.mark.parametrize(
    "failure_event",
    [
        _failed_event(ResponseError(code="server_error", message="Model failed.")),
        ResponseErrorEvent(
            type="error",
            code="server_error",
            message="An error occurred while processing your request.",
            param=None,
            sequence_number=1,
        ),
    ],
)
async def test_responses_stream_server_error_is_retryable(failure_event: Any) -> None:
    """Server-error failure events are classified like a 5xx and stay `ValueError`."""
    llm = ChatOpenAI(model=MODEL, use_responses_api=True)
    mock_client = MagicMock()

    def mock_create(*args: Any, **kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager([responses_stream[0], failure_event])

    mock_client.responses.create = mock_create

    async def mock_acreate(*args: Any, **kwargs: Any) -> MockAsyncContextManager:
        return MockAsyncContextManager([responses_stream[0], failure_event])

    mock_async_client = MagicMock()
    mock_async_client.responses.create = mock_acreate

    with (
        patch.object(llm, "root_client", mock_client),
        pytest.raises(OpenAIResponsesServerError) as sync_exc,
    ):
        list(llm.stream("test"))
    with (
        patch.object(llm, "root_async_client", mock_async_client),
        pytest.raises(OpenAIResponsesServerError) as async_exc,
    ):
        async for _ in llm.astream("test"):
            pass

    for error in (sync_exc.value, async_exc.value):
        assert isinstance(error, ValueError)
        assert isinstance(error, ModelAPIError)
        assert error.is_retryable is True


def _custom_tool_stream(
    deltas: list[str],
    full_input: str,
    *,
    include_added: bool = True,
    include_input_done: bool = True,
    include_item_done: bool = True,
    incomplete: bool = False,
) -> list[Any]:
    item_id = "ctc_123"
    call_id = "call_ctc_123"
    events: list[Any] = [
        ResponseCreatedEvent(
            response=_function_call_response("in_progress", []),
            sequence_number=0,
            type="response.created",
        )
    ]
    if include_added:
        events.append(
            ResponseOutputItemAddedEvent(
                item=ResponseCustomToolCall(
                    id=item_id,
                    call_id=call_id,
                    name="eval",
                    input="",
                    type="custom_tool_call",
                ),
                output_index=0,
                sequence_number=0,
                type="response.output_item.added",
            )
        )
    for delta in deltas:
        events.append(
            ResponseCustomToolCallInputDeltaEvent(
                delta=delta,
                item_id=item_id,
                output_index=0,
                sequence_number=0,
                type="response.custom_tool_call_input.delta",
            )
        )
    if include_input_done:
        events.append(
            ResponseCustomToolCallInputDoneEvent(
                input=full_input,
                item_id=item_id,
                output_index=0,
                sequence_number=0,
                type="response.custom_tool_call_input.done",
            )
        )
    final_item = ResponseCustomToolCall.model_validate(
        {
            "type": "custom_tool_call",
            "id": item_id,
            "call_id": call_id,
            "name": "eval",
            "input": full_input,
            # The API marks a call cut off by the output limit on the item itself.
            **({"status": "incomplete"} if incomplete else {}),
        }
    )
    if include_item_done:
        events.append(
            ResponseOutputItemDoneEvent(
                item=final_item,
                output_index=0,
                sequence_number=0,
                type="response.output_item.done",
            )
        )
    if incomplete:
        events.append(
            ResponseIncompleteEvent(
                response=_function_call_response("incomplete", [final_item]),
                sequence_number=0,
                type="response.incomplete",
            )
        )
    else:
        events.append(
            ResponseCompletedEvent(
                response=_function_call_response("completed", [final_item]),
                sequence_number=0,
                type="response.completed",
            )
        )
    for seq, event in enumerate(events):
        event.sequence_number = seq
    return events


@pytest.mark.parametrize("output_version", ["responses/v1", "v1"])
@pytest.mark.parametrize(
    ("include_added", "include_input_done", "include_item_done"),
    [
        (True, True, True),
        (True, False, True),
        (True, False, False),
        (False, False, True),
    ],
)
async def test_responses_stream_custom_tool_call_deltas(
    output_version: str,
    include_added: bool,
    include_input_done: bool,
    include_item_done: bool,
) -> None:
    """Custom tool calls stream incremental input deltas and assemble cleanly."""
    deltas = ['console.log("hi\\n', 'there");\n', 'const x = `a"b`;']
    full_input = "".join(deltas)
    stream = _custom_tool_stream(
        deltas if include_added else [],
        full_input,
        include_added=include_added,
        include_input_done=include_input_done,
        include_item_done=include_item_done,
    )

    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version=output_version)
    mock_client = MagicMock()

    def mock_create(*_args: Any, **_kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    async def mock_acreate(*_args: Any, **_kwargs: Any) -> MockAsyncContextManager:
        return MockAsyncContextManager(stream)

    mock_async_client = MagicMock()
    mock_async_client.responses.create = mock_acreate

    with patch.object(llm, "root_client", mock_client):
        sync_chunks = list(llm.stream("test"))
    with patch.object(llm, "root_async_client", mock_async_client):
        async_chunks = [c async for c in llm.astream("test")]

    for chunks in (sync_chunks, async_chunks):
        tool_chunks = [c for c in chunks if c.tool_call_chunks]
        if include_added:
            assert len(tool_chunks) >= len(deltas) + 1
        full: BaseMessageChunk | None = None
        for chunk in chunks:
            full = chunk if full is None else full + chunk
        assert isinstance(full, AIMessageChunk)
        assert not full.invalid_tool_calls
        assert full.tool_calls == [
            {
                "type": "tool_call",
                "name": "eval",
                "args": {"__arg1": full_input},
                "id": "call_ctc_123",
            }
        ]
        if output_version == "responses/v1":
            blocks = [
                b
                for b in full.content
                if isinstance(b, dict) and b.get("type") == "custom_tool_call"
            ]
            assert len(blocks) == 1
            assert blocks[0]["input"] == full_input
            assert blocks[0]["call_id"] == "call_ctc_123"
            assert blocks[0]["name"] == "eval"


@pytest.mark.parametrize(
    "include_done_events",
    [True, False],
    ids=["cut_off_by_output_limit", "stream_ends_before_done_events"],
)
async def test_responses_stream_incomplete_custom_tool_call(
    include_done_events: bool,
) -> None:
    """A truncated custom tool call keeps its partial input and reads as incomplete.

    Cut off by the output limit, the API still sends the call's `input.done` and
    `output_item.done` events, with the item marked `incomplete`, so the wrapper
    closes and the block carries that status. A stream that ends before those
    events leaves the wrapper unclosed.
    """
    deltas = ['console.log("cut']
    stream = _custom_tool_stream(
        deltas,
        deltas[0],
        include_added=True,
        include_input_done=include_done_events,
        include_item_done=include_done_events,
        incomplete=True,
    )
    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version="responses/v1")
    mock_client = MagicMock()

    def mock_create(*_args: Any, **_kwargs: Any) -> MockSyncContextManager:
        return MockSyncContextManager(stream)

    mock_client.responses.create = mock_create

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            full = chunk if full is None else full + chunk

    assert isinstance(full, AIMessageChunk)
    assert full.response_metadata["status"] == "incomplete"
    assert len(full.tool_call_chunks) == 1
    args = full.tool_call_chunks[0]["args"] or ""
    blocks = [
        b
        for b in full.content
        if isinstance(b, dict) and b.get("type") == "custom_tool_call"
    ]
    assert len(blocks) == 1
    assert blocks[0]["input"] == deltas[0]
    if include_done_events:
        assert json.loads(args) == {"__arg1": deltas[0]}
        assert blocks[0]["status"] == "incomplete"
    else:
        with pytest.raises(json.JSONDecodeError):
            json.loads(args)


async def test_responses_stream_custom_tool_call_preserves_metadata_and_status() -> (
    None
):
    """Streaming custom tool calls preserves metadata and reconciles final status."""
    added_item = ResponseCustomToolCall.model_validate(
        {
            "type": "custom_tool_call",
            "id": "ctc_meta_1",
            "call_id": "call_meta_1",
            "name": "execute_code",
            "input": "",
            "namespace": "sandbox",
            "async": True,
            "status": "in_progress",
        }
    )
    done_item = ResponseCustomToolCall.model_validate(
        {
            "type": "custom_tool_call",
            "id": "ctc_meta_1",
            "call_id": "call_meta_1",
            "name": "execute_code",
            "input": "print(1)",
            "namespace": "sandbox",
            "async": True,
            "caller": {"type": "program", "caller_id": "prog_1"},
            "status": "completed",
        }
    )
    events: list[Any] = [
        ResponseCreatedEvent(
            response=_function_call_response("in_progress", []),
            sequence_number=0,
            type="response.created",
        ),
        ResponseOutputItemAddedEvent(
            item=added_item,
            output_index=0,
            sequence_number=1,
            type="response.output_item.added",
        ),
        ResponseCustomToolCallInputDeltaEvent(
            delta="print(1)",
            item_id="ctc_meta_1",
            output_index=0,
            sequence_number=2,
            type="response.custom_tool_call_input.delta",
        ),
        ResponseCustomToolCallInputDoneEvent(
            input="print(1)",
            item_id="ctc_meta_1",
            output_index=0,
            sequence_number=3,
            type="response.custom_tool_call_input.done",
        ),
        ResponseOutputItemDoneEvent(
            item=done_item,
            output_index=0,
            sequence_number=4,
            type="response.output_item.done",
        ),
        ResponseCompletedEvent(
            response=_function_call_response("completed", [done_item]),
            sequence_number=5,
            type="response.completed",
        ),
    ]
    llm = ChatOpenAI(model=MODEL, use_responses_api=True, output_version="responses/v1")
    mock_client = MagicMock()
    mock_client.responses.create = lambda *_a, **_kw: MockSyncContextManager(events)

    full: BaseMessageChunk | None = None
    with patch.object(llm, "root_client", mock_client):
        for chunk in llm.stream("test"):
            full = chunk if full is None else full + chunk

    assert isinstance(full, AIMessageChunk)
    blocks = [
        b
        for b in full.content
        if isinstance(b, dict) and b.get("type") == "custom_tool_call"
    ]
    assert len(blocks) == 1
    assert blocks[0] == {
        "type": "custom_tool_call",
        "id": "ctc_meta_1",
        "call_id": "call_meta_1",
        "name": "execute_code",
        "input": "print(1)",
        "namespace": "sandbox",
        "async": True,
        "caller": {"type": "program", "caller_id": "prog_1"},
        "status": "completed",
        "index": 0,
    }
