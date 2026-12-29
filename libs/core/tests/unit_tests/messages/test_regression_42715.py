from langchain_core.messages import AIMessage, HumanMessage, filter_messages


def test_filter_messages_excludes_standard_tool_call_content_blocks() -> None:
    tool_calls = [
        {"name": "search", "id": "call_1", "args": {"q": "a"}, "type": "tool_call"},
        {"name": "search", "id": "call_2", "args": {"q": "b"}, "type": "tool_call"},
    ]
    ai_message = AIMessage(
        content=[
            {"type": "text", "text": "hi"},
            {
                "type": "tool_call",
                "id": "call_1",
                "name": "search",
                "args": {"q": "a"},
            },
            {
                "type": "tool_call",
                "id": "call_2",
                "name": "search",
                "args": {"q": "b"},
            },
        ],
        tool_calls=tool_calls,
    )
    messages = [HumanMessage(content="q"), ai_message]

    filtered = filter_messages(messages, exclude_tool_calls=["call_1"])

    expected_ai_message = ai_message.model_copy(
        update={
            "tool_calls": [tool_calls[1]],
            "content": [
                {"type": "text", "text": "hi"},
                {
                    "type": "tool_call",
                    "id": "call_2",
                    "name": "search",
                    "args": {"q": "b"},
                },
            ],
        }
    )
    assert filtered == [messages[0], expected_ai_message]
