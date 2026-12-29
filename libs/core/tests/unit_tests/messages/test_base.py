import itertools

import pytest

from langchain_core.load import dumps, loads
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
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


@pytest.mark.parametrize(
    "message",
    [
        HumanMessage("hi", response_metadata={"created_at": "2026-12-29T18:59:00Z"}),
        AIMessage("hi", response_metadata={"created_at": 1798570740}),
        ToolMessage(
            "result",
            tool_call_id="call-1",
            response_metadata={"created_at": "2026-12-29T18:59:00Z"},
        ),
        HumanMessage("no timestamp"),
    ],
)
def test_message_creation_metadata_round_trip(message: BaseMessage) -> None:
    assert messages_from_dict([message_to_dict(message)]) == [message]
    assert loads(dumps(message), allowed_objects="messages") == message
