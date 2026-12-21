"""Output parsers for Anthropic tool calls and structured output."""

from __future__ import annotations

from typing import Any, cast

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, ToolCall
from langchain_core.messages.tool import tool_call
from langchain_core.output_parsers import (
    BaseGenerationOutputParser,
    JsonOutputKeyToolsParser,
    JsonOutputParser,
    PydanticOutputParser,
    PydanticToolsParser,
)
from langchain_core.outputs import ChatGeneration, Generation
from langchain_core.utils.pydantic import TBaseModel
from pydantic import BaseModel, ConfigDict


class ToolsOutputParser(BaseGenerationOutputParser):
    """Output parser for tool calls."""

    first_tool_only: bool = False
    """Whether to return only the first tool call."""
    args_only: bool = False
    """Whether to return only the arguments of the tool calls."""
    pydantic_schemas: list[type[BaseModel]] | None = None
    """Pydantic schemas to parse tool calls into."""

    model_config = ConfigDict(
        extra="forbid",
    )

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        """Parse a list of candidate model Generations into a specific format.

        Args:
            result: A list of `Generation` to be parsed. The Generations are assumed
                to be different candidate outputs for a single model input.
            partial: (Not used) Whether the result is a partial result. If `True`, the
                parser may return a partial result, which may not be complete or valid.

        Returns:
            Structured output.

        """
        if not result or not isinstance(result[0], ChatGeneration):
            return None if self.first_tool_only else []
        message = cast("AIMessage", result[0].message)
        tool_calls: list = [
            dict(tc) for tc in _extract_tool_calls_from_message(message)
        ]
        if isinstance(message.content, list):
            # Map tool call id to index
            id_to_index = {
                block["id"]: i
                for i, block in enumerate(message.content)
                if isinstance(block, dict) and block["type"] == "tool_use"
            }
            tool_calls = [{**tc, "index": id_to_index[tc["id"]]} for tc in tool_calls]
        if self.pydantic_schemas:
            tool_calls = [self._pydantic_parse(tc) for tc in tool_calls]
        elif self.args_only:
            tool_calls = [tc["args"] for tc in tool_calls]
        else:
            pass

        if self.first_tool_only:
            return tool_calls[0] if tool_calls else None
        return list(tool_calls)

    def _pydantic_parse(self, tool_call: dict) -> BaseModel:
        cls_ = {schema.__name__: schema for schema in self.pydantic_schemas or []}[
            tool_call["name"]
        ]
        return cls_(**tool_call["args"])


def _extract_tool_calls_from_message(message: AIMessage) -> list[ToolCall]:
    """Extract tool calls from a list of content blocks."""
    if message.tool_calls:
        return message.tool_calls
    return extract_tool_calls(message.content)


def extract_tool_calls(content: str | list[str | dict[str, Any]]) -> list[ToolCall]:
    """Extract tool calls from a list of content blocks."""
    if isinstance(content, list):
        tool_calls = []
        for block in content:
            if isinstance(block, str):
                continue
            if block["type"] != "tool_use":
                continue
            tool_calls.append(
                tool_call(name=block["name"], args=block["input"], id=block["id"]),
            )
        return tool_calls
    return []


def _raise_if_schema_enforcement_failed(result: list[Generation]) -> None:
    """Raise if the API stopped because output didn't match the requested schema.

    Claude Opus 5.6 and Claude Sonnet 5.6 can end a structured output or strict
    tool response with `stop_reason="schema_enforcement_failed"`. Its JSON or tool
    calls can still parse, so the response must be discarded; sending the same
    request again can succeed. When streaming, the stop reason arrives on the
    last chunk, so partial output is yielded before this raises.
    """
    generation = result[0] if result else None
    if not isinstance(generation, ChatGeneration):
        return
    message = generation.message
    if message.response_metadata.get("stop_reason") == "schema_enforcement_failed":
        msg = (
            "The model's output did not match the requested schema "
            "(`stop_reason='schema_enforcement_failed'`). Discard this response; "
            "retrying the request can succeed."
        )
        raise OutputParserException(msg, llm_output=message.text)


class _SchemaEnforcementCheck:
    """Mixin that checks `stop_reason` before a structured output parser runs."""

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        _raise_if_schema_enforcement_failed(result)
        return super().parse_result(result, partial=partial)  # type: ignore[misc]


def _last_text_block_only(result: list[Generation]) -> list[Generation]:
    """Keep only the last text block of a response with several.

    With server tools, Claude can write text or stale JSON in text blocks before
    the tool call; the structured output is the last text block. Joining the
    blocks, as `message.text` does, would parse the wrong object or fail.
    """
    generation = result[0] if result else None
    if not isinstance(generation, ChatGeneration) or not isinstance(
        generation.message.content, list
    ):
        return result
    texts = [
        block["text"]
        for block in generation.message.content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        and block["text"].strip()
    ]
    if len(texts) < 2:
        return result
    return [Generation(text=texts[-1])]


class _LastTextBlock:
    """Mixin that parses only the last text block of the response."""

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> Any:
        return super().parse_result(  # type: ignore[misc]
            _last_text_block_only(result), partial=partial
        )


class _JsonOutputParser(_SchemaEnforcementCheck, _LastTextBlock, JsonOutputParser):
    """`JsonOutputParser` for Claude's JSON structured output.

    Raises on a schema enforcement failure and parses the last text block.
    """


class _PydanticOutputParser(
    _SchemaEnforcementCheck, _LastTextBlock, PydanticOutputParser[TBaseModel]
):
    """`PydanticOutputParser` for Claude's JSON structured output.

    Raises on a schema enforcement failure and parses the last text block.
    """


class _JsonOutputKeyToolsParser(_SchemaEnforcementCheck, JsonOutputKeyToolsParser):
    """`JsonOutputKeyToolsParser` that raises on a schema enforcement failure."""


class _PydanticToolsParser(_SchemaEnforcementCheck, PydanticToolsParser):
    """`PydanticToolsParser` that raises on a schema enforcement failure."""
