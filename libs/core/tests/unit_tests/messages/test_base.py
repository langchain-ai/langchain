import itertools
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from langchain_core.load import dumps, loads
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessageChunk,
    FunctionMessageChunk,
    HumanMessage,
    HumanMessageChunk,
    RemoveMessage,
    ToolMessageChunk,
    convert_to_messages,
)


def test_default_id_is_auto_generated() -> None:
    message = HumanMessage("hi")
    assert message.id is not None
    assert message.id.startswith("lc_")
    assert message.id != HumanMessage("hi").id


def test_fresh_messages_equal() -> None:
    assert HumanMessage("hi") == HumanMessage("hi")
    assert HumanMessage("hi") == HumanMessage("hi", id=None)
    assert HumanMessage("hi") != HumanMessage("bye")
    assert HumanMessage("hi") != AIMessage("hi")


def test_given_ids_compared() -> None:
    assert HumanMessage("hi", id="a") == HumanMessage("hi", id="a")
    assert HumanMessage("hi", id="a") != HumanMessage("hi", id="b")
    assert HumanMessage("hi", id="a") != HumanMessage("hi")
    assert AIMessage("hi", id="lc_run--1") != AIMessage("hi")
    assert AIMessage("hi", id="lc_run--1") != AIMessage("hi", id="lc_run--2")


def test_remove_messages_compare_target_ids() -> None:
    first, second = HumanMessage("first"), HumanMessage("second")
    assert first.id is not None
    assert second.id is not None
    assert RemoveMessage(id=first.id) != RemoveMessage(id=second.id)
    assert RemoveMessage(id=first.id) == RemoveMessage(id=first.id)

    pending = [RemoveMessage(id=first.id), RemoveMessage(id=second.id)]
    pending.remove(RemoveMessage(id=second.id))
    assert [m.id for m in pending] == [first.id]


def test_equality_is_transitive() -> None:
    messages: list[BaseMessage] = [
        HumanMessage("hi"),
        HumanMessage("hi"),
        HumanMessage("hi", id=None),
        HumanMessage("hi", id="a"),
        HumanMessage("hi", id="a"),
        HumanMessage("hi", id="b"),
        AIMessage("hi", id="lc_run--1"),
    ]
    for a, b, c in itertools.permutations(messages, 3):
        if a == b and b == c:
            assert a == c


def test_equality_keeps_ids() -> None:
    message = HumanMessage("hi")
    original_id = message.id
    assert message == HumanMessage("hi")
    assert message.id == original_id


def test_messages_unhashable() -> None:
    with pytest.raises(TypeError):
        hash(HumanMessage("hi"))


def test_timestamp_defaults_to_none() -> None:
    msg = HumanMessage("hi")
    assert msg.timestamp is None
    assert msg == HumanMessage("hi")


def test_timestamp_string_and_datetime_coercion() -> None:
    iso = "2026-12-29T18:59:00Z"
    assert HumanMessage("hi", timestamp=iso).timestamp == iso

    offset_iso = "2026-12-29T10:59:00-08:00"
    assert HumanMessage("hi", timestamp=offset_iso).timestamp == offset_iso

    aware_utc = datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC)
    assert HumanMessage("hi", timestamp=aware_utc).timestamp == "2026-12-29T18:59:00Z"

    aware_offset = datetime(
        2026, 12, 29, 10, 59, 0, 123000, tzinfo=timezone(timedelta(hours=-8))
    )
    assert (
        HumanMessage("hi", timestamp=aware_offset).timestamp
        == "2026-12-29T18:59:00.123000Z"
    )

    naive = datetime(2026, 12, 29, 18, 59, 0)  # noqa: DTZ001
    assert HumanMessage("hi", timestamp=naive).timestamp == "2026-12-29T18:59:00Z"

    with pytest.raises(ValidationError):
        HumanMessage("hi", timestamp=12345)


def test_timestamp_equality() -> None:
    ts1 = "2026-12-29T18:59:00Z"
    ts2 = "2026-12-29T19:00:00Z"
    assert HumanMessage("hi", timestamp=ts1) == HumanMessage("hi", timestamp=ts1)
    assert HumanMessage("hi", timestamp=ts1) != HumanMessage("hi", timestamp=ts2)
    assert HumanMessage("hi", timestamp=ts1) != HumanMessage("hi")


def test_timestamp_chunk_concatenation() -> None:
    ts1 = "2026-12-29T18:59:00Z"
    ts2 = "2026-12-29T18:59:01Z"

    merged_human = HumanMessageChunk(content="a", timestamp=ts1) + HumanMessageChunk(
        content="b", timestamp=ts2
    )
    assert merged_human.timestamp == ts1

    merged_human_fallback = HumanMessageChunk(content="a") + HumanMessageChunk(
        content="b", timestamp=ts2
    )
    assert merged_human_fallback.timestamp == ts2

    extra_chunks = [
        HumanMessageChunk(content="b"),
        HumanMessageChunk(content="c", timestamp=ts2),
    ]
    merged_human_list = HumanMessageChunk(content="a") + extra_chunks
    assert merged_human_list.timestamp == ts2

    merged_ai = AIMessageChunk(content="a", timestamp=ts1) + AIMessageChunk(
        content="b", timestamp=ts2
    )
    assert merged_ai.timestamp == ts1
    assert (
        AIMessageChunk(content="a") + AIMessageChunk(content="b", timestamp=ts2)
    ).timestamp == ts2

    merged_tool = ToolMessageChunk(
        content="a", tool_call_id="1", timestamp=ts1
    ) + ToolMessageChunk(content="b", tool_call_id="1", timestamp=ts2)
    assert merged_tool.timestamp == ts1

    merged_chat = ChatMessageChunk(
        content="a", role="custom", timestamp=ts1
    ) + ChatMessageChunk(content="b", role="custom", timestamp=ts2)
    assert merged_chat.timestamp == ts1

    merged_fn = FunctionMessageChunk(
        content="a", name="fn", timestamp=ts1
    ) + FunctionMessageChunk(content="b", name="fn", timestamp=ts2)
    assert merged_fn.timestamp == ts1


def test_timestamp_convert_to_messages_and_serialization() -> None:
    ts = "2026-12-29T18:59:00Z"
    msgs = convert_to_messages(
        [
            {"role": "user", "content": "hi", "timestamp": ts},
            {"type": "ai", "content": "hello", "timestamp": ts},
            {"role": "user", "content": "no ts"},
        ]
    )
    assert msgs[0].timestamp == ts
    assert msgs[1].timestamp == ts
    assert msgs[2].timestamp is None

    reloaded = loads(dumps(msgs[0]), allowed_objects="messages")
    assert isinstance(reloaded, HumanMessage)
    assert reloaded.timestamp == ts

    reloaded_none = loads(dumps(msgs[2]), allowed_objects="messages")
    assert isinstance(reloaded_none, HumanMessage)
    assert reloaded_none.timestamp is None
