from __future__ import annotations

from typing import cast

from langchain_core.messages import content as types

from langchain_groq._compat import _convert_from_v1_to_groq


def test_server_tool_call_preserves_index_zero() -> None:
    content = cast(
        "list[types.ContentBlock]",
        [
            {
                "type": "server_tool_call",
                "name": "web_search",
                "id": "0",
                "args": {"query": "langchain"},
                "extras": {"index": 0},
            },
            {
                "type": "server_tool_result",
                "tool_call_id": "0",
                "output": "results",
                "status": "success",
            },
        ],
    )

    _, additional_kwargs = _convert_from_v1_to_groq(content, "groq")

    assert additional_kwargs["executed_tools"] == [
        {
            "arguments": '{"query": "langchain"}',
            "index": 0,
            "type": "search",
            "output": "results",
        }
    ]


def test_unpaired_server_tool_call_is_preserved() -> None:
    content = cast(
        "list[types.ContentBlock]",
        [
            {
                "type": "server_tool_call",
                "name": "web_search",
                "id": "0",
                "args": {"query": "langchain"},
                "extras": {"index": 0},
            }
        ],
    )

    _, additional_kwargs = _convert_from_v1_to_groq(content, "groq")

    assert additional_kwargs["executed_tools"] == [
        {
            "arguments": '{"query": "langchain"}',
            "index": 0,
            "type": "search",
        }
    ]
