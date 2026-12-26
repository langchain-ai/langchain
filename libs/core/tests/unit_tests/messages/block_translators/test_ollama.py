import pytest

from langchain_core.messages import AIMessage


@pytest.mark.parametrize(
    ("done_reason", "expected"),
    [
        ("stop", "stop"),
        ("length", "length"),
        ("load", "other"),
        (None, None),
    ],
)
def test_normalized_finish_reason(
    done_reason: str | None, expected: str | None
) -> None:
    message = AIMessage(
        content="Hello",
        response_metadata={"model_provider": "ollama", "done_reason": done_reason},
    )
    assert message.normalized_finish_reason == expected


def test_normalized_finish_reason_tool_call_from_stop() -> None:
    message = AIMessage(
        content="",
        tool_calls=[{"name": "f", "args": {}, "id": "call_1", "type": "tool_call"}],
        response_metadata={"model_provider": "ollama", "done_reason": "stop"},
    )
    assert message.normalized_finish_reason == "tool_call"
