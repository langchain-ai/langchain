import pytest

from langchain_core.messages import AIMessage


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [
        ("stop", "stop"),
        ("length", "length"),
        ("model_length", "length"),
        ("tool_calls", "tool_call"),
        ("error", "error"),
        ("something_new", "other"),
        (None, None),
    ],
)
def test_normalized_finish_reason(
    finish_reason: str | None, expected: str | None
) -> None:
    message = AIMessage(
        content="Hello",
        response_metadata={
            "model_provider": "mistralai",
            "finish_reason": finish_reason,
        },
    )
    assert message.normalized_finish_reason == expected
