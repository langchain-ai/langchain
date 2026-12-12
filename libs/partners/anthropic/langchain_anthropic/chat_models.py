"""Anthropic chat models."""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import logging
import re
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from functools import cached_property
from operator import itemgetter
from typing import Any, Final, Literal, NotRequired, Self, TypeGuard, cast

import anthropic
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
    OutputParserException,
)
from langchain_core.language_models import (
    LanguageModelInput,
    ModelProfile,
    ModelProfileRegistry,
)
from langchain_core.language_models.chat_models import BaseChatModel, LangSmithParams
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    is_data_content_block,
)
from langchain_core.messages import content as types
from langchain_core.messages.ai import (
    InputTokenDetails,
    OutputTokenDetails,
    UsageMetadata,
)
from langchain_core.messages.tool import tool_call_chunk as create_tool_call_chunk
from langchain_core.output_parsers import (
    JsonOutputKeyToolsParser,
    JsonOutputParser,
    PydanticOutputParser,
    PydanticToolsParser,
)
from langchain_core.output_parsers.base import OutputParserLike
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils import from_env, get_pydantic_field_names
from langchain_core.utils._gateway import (
    GATEWAY_METADATA_RESPONSE_KEY,
    _apply_gateway_config,
    _gateway_headers,
    _langsmith_gateway_active,
    _parse_gateway_metadata,
    _resolve_gateway_base_url,
    _with_gateway_headers,
)
from langchain_core.utils.function_calling import (
    convert_to_json_schema,
    convert_to_openai_tool,
)
from langchain_core.utils.pydantic import is_basemodel_subclass
from langchain_core.utils.utils import _build_model_kwargs
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    field_validator,
    model_validator,
)
from typing_extensions import TypedDict

from langchain_anthropic import __version__
from langchain_anthropic._client_utils import (
    _get_default_async_httpx_client,
    _get_default_httpx_client,
)
from langchain_anthropic._compat import (
    _convert_from_v1_to_anthropic,
    _unwrap_non_standard,
)
from langchain_anthropic._sdk_compat import (
    _aparse,
    _route_unsupported_sampling_params,
)
from langchain_anthropic._stream_timeout import (
    _astream_with_chunk_timeout,
    _await_stream_open,
    _default_stream_chunk_timeout,
    _track_sse_activity,
    _validate_stream_chunk_timeout,
)
from langchain_anthropic.data._profiles import _PROFILES
from langchain_anthropic.output_parsers import extract_tool_calls

logger = logging.getLogger(__name__)

_message_type_lookups = {
    "human": "user",
    "ai": "assistant",
    "AIMessageChunk": "assistant",
    "HumanMessageChunk": "user",
}

_MODEL_PROFILES = cast(ModelProfileRegistry, _PROFILES)

_USER_AGENT: Final[str] = f"langchain-anthropic/{__version__}"
_ANTHROPIC_API_URL: Final[str] = "https://api.anthropic.com"


def _add_gateway_metadata(generation_info: dict[str, Any], raw_response: Any) -> None:
    """Add parsed LangSmith gateway metadata to `generation_info`, if present.

    Args:
        generation_info: Generation info to mutate in place.
        raw_response: The raw provider response, or None.
    """
    headers = getattr(raw_response, "headers", None)
    if headers is None:
        return
    gateway_metadata = _parse_gateway_metadata(headers)
    if gateway_metadata is not None:
        generation_info[GATEWAY_METADATA_RESPONSE_KEY] = gateway_metadata


def _get_default_model_profile(model_name: str) -> ModelProfile:
    """Get the default profile for a model.

    Args:
        model_name: The model identifier.

    Returns:
        The model profile dictionary, or an empty dict if not found.
    """
    default = _MODEL_PROFILES.get(model_name)
    if default:
        return default.copy()
    return {}


_FALLBACK_MAX_OUTPUT_TOKENS: Final[int] = 4096


class AnthropicTool(TypedDict):
    """Anthropic tool definition for custom (user-defined) tools.

    Custom tools use `name` and `input_schema` fields to define the tool's
    interface. These are converted from LangChain tool formats (functions, Pydantic
    models, `BaseTool` objects) via `convert_to_anthropic_tool`.
    """

    name: str

    input_schema: dict[str, Any]

    description: NotRequired[str]

    strict: NotRequired[bool]

    cache_control: NotRequired[dict[str, str]]

    defer_loading: NotRequired[bool]

    input_examples: NotRequired[list[dict[str, Any]]]

    allowed_callers: NotRequired[list[str]]


# ---------------------------------------------------------------------------
# Built-in Tool Support
# ---------------------------------------------------------------------------
# When Anthropic releases new built-in tools, two places may need updating:
#
# 1. _TOOL_TYPE_TO_BETA (below) - Add mapping if the tool requires a beta header.
#     Not all tools need this; only add if the API requires a beta header.
#
# 2. _is_builtin_tool() - Add the tool type prefix to _BUILTIN_TOOL_PREFIXES.
#     This ensures the tool dict is passed through to the API unchanged (instead
#     of being converted via convert_to_anthropic_tool, which may fail).
# ---------------------------------------------------------------------------

_TOOL_TYPE_TO_BETA: dict[str, str] = {
    "web_fetch_20250910": "web-fetch-2025-09-10",
    "code_execution_20250522": "code-execution-2025-05-22",
    "mcp_toolset": "mcp-client-2025-11-20",
    "memory_20250818": "context-management-2025-06-27",
    "computer_20250124": "computer-use-2025-01-24",
    "computer_20251124": "computer-use-2025-11-24",
    "tool_search_tool_regex_20251119": "advanced-tool-use-2025-11-20",
    "tool_search_tool_bm25_20251119": "advanced-tool-use-2025-11-20",
    "advisor_20260301": "advisor-tool-2026-03-01",
}
"""Mapping of tool type to required beta header.

Some tool types require specific beta headers to be enabled.
"""

_BUILTIN_TOOL_PREFIXES = [
    "text_editor_",
    "computer_",
    "bash_",
    "web_search_",
    "web_fetch_",
    "code_execution_",
    "mcp_toolset",
    "memory_",
    "tool_search_",
    "advisor_",
]

_ANTHROPIC_EXTRA_FIELDS: set[str] = {
    "allowed_callers",
    "cache_control",
    "defer_loading",
    "eager_input_streaming",
    "input_examples",
}
"""Valid Anthropic-specific extra fields"""


def _is_builtin_tool(tool: Any) -> TypeGuard[dict[str, Any]]:
    """Check if a tool is a built-in (server-side) Anthropic tool.

    `tool` must be a `dict` and have a `type` key starting with one of the known
    built-in tool prefixes.

    [Claude docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)
    """
    if not isinstance(tool, dict):
        return False

    tool_type = tool.get("type")
    if not tool_type or not isinstance(tool_type, str):
        return False

    return any(tool_type.startswith(prefix) for prefix in _BUILTIN_TOOL_PREFIXES)


def _format_image(url: str) -> dict:
    """Convert part["image_url"]["url"] strings (OpenAI format) to Anthropic format.

    {
        "type": "base64",
        "media_type": "image/jpeg",
        "data": "/9j/4AAQSkZJRg...",
    }

    Or

    {
        "type": "url",
        "url": "https://example.com/image.jpg",
    }
    """
    # Base64 encoded image
    base64_regex = r"^data:(?P<media_type>image/.+);base64,(?P<data>.+)$"
    base64_match = re.match(base64_regex, url)

    if base64_match:
        return {
            "type": "base64",
            "media_type": base64_match.group("media_type"),
            "data": base64_match.group("data"),
        }

    # Url
    url_regex = r"^https?://.*$"
    url_match = re.match(url_regex, url)

    if url_match:
        return {
            "type": "url",
            "url": url,
        }

    msg = (
        "Malformed url parameter."
        " Must be either an image URL (https://example.com/image.jpg)"
        " or base64 encoded string (data:image/png;base64,'/9j/4AAQSk'...)"
    )
    raise ValueError(
        msg,
    )


_TOOL_CALL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
"""Anthropic requires `tool_use`/`tool_result` IDs to match this pattern."""


def _normalize_tool_call_id(tool_call_id: str | None) -> str | None:
    """Map a tool-call ID to an Anthropic-compatible form if needed.

    Anthropic rejects `tool_use`/`tool_result` IDs that don't match
    `^[a-zA-Z0-9_-]+$`. IDs minted by other providers can violate this when a
    thread is replayed across providers (e.g. Fireworks/Kimi emits
    `functions.write_todos:0`, whose `.` and `:` are invalid). Valid IDs are
    returned unchanged; invalid ones are hashed deterministically so that a
    rewritten `tool_use.id` and its paired `tool_use_id` resolve to the same
    value, both within a request and across turns.

    Empty and `None` IDs are passed through unchanged so that a genuinely
    malformed request surfaces as a clear error from Anthropic rather than
    being masked by a synthesized ID.

    Args:
        tool_call_id: The tool-call ID to normalize.

    Returns:
        The original ID if it is empty, `None`, or already valid; otherwise a
            deterministic Anthropic-compatible replacement.
    """
    if not tool_call_id or _TOOL_CALL_ID_PATTERN.match(tool_call_id):
        return tool_call_id
    digest = hashlib.sha256(tool_call_id.encode()).hexdigest()
    return f"toolu_{digest[:24]}"


def _normalize_block_tool_use_id(block: dict) -> dict:
    """Return `block` with its `tool_use_id` normalized, if it carries one.

    Mirrors `_normalize_tool_call_id` for `tool_result`-style content blocks so
    that a `tool_use_id` arriving pre-structured (e.g. on a `ToolMessage` whose
    content is already a list of `tool_result` blocks) stays consistent with its
    paired, normalized `tool_use.id`. A no-op for already-valid IDs.
    """
    if "tool_use_id" in block:
        return {**block, "tool_use_id": _normalize_tool_call_id(block["tool_use_id"])}
    return block


def _merge_messages(
    messages: Sequence[BaseMessage],
) -> list[SystemMessage | AIMessage | HumanMessage]:
    """Merge runs of human/tool messages into single human messages with content blocks."""  # noqa: E501
    merged: list = []
    for curr in messages:
        if isinstance(curr, ToolMessage):
            if (
                isinstance(curr.content, list)
                and curr.content
                and all(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in curr.content
                )
            ):
                curr = HumanMessage(curr.content)  # type: ignore[misc]
            else:
                tool_content = curr.content
                cache_ctrl = None
                # Extract cache_control from content blocks and hoist it
                # to the tool_result level.  Anthropic's API does not
                # support cache_control on tool_result content sub-blocks.
                if isinstance(tool_content, list):
                    cleaned = []
                    for block in tool_content:
                        if isinstance(block, dict) and "cache_control" in block:
                            cache_ctrl = block["cache_control"]
                            block = {
                                k: v for k, v in block.items() if k != "cache_control"
                            }
                        cleaned.append(block)
                    tool_content = cleaned
                tool_result: dict = {
                    "type": "tool_result",
                    "content": tool_content,
                    "tool_use_id": _normalize_tool_call_id(curr.tool_call_id),
                    "is_error": curr.status == "error",
                }
                if cache_ctrl:
                    tool_result["cache_control"] = cache_ctrl
                curr = HumanMessage(  # type: ignore[misc]
                    [tool_result],
                )
        last = merged[-1] if merged else None
        if any(
            all(isinstance(m, c) for m in (curr, last))
            for c in (SystemMessage, HumanMessage)
        ):
            if isinstance(cast("BaseMessage", last).content, str):
                new_content: list = [
                    {"type": "text", "text": cast("BaseMessage", last).content},
                ]
            else:
                new_content = copy.copy(cast("list", cast("BaseMessage", last).content))
            if isinstance(curr.content, str):
                new_content.append({"type": "text", "text": curr.content})
            else:
                new_content.extend(curr.content)
            merged[-1] = curr.model_copy(update={"content": new_content})
        else:
            merged.append(curr)
    return merged


def _format_data_content_block(block: dict) -> dict:
    """Format standard data content block to format expected by Anthropic."""
    if block["type"] == "image":
        if "url" in block:
            if block["url"].startswith("data:"):
                # Data URI
                formatted_block = {
                    "type": "image",
                    "source": _format_image(block["url"]),
                }
            else:
                formatted_block = {
                    "type": "image",
                    "source": {"type": "url", "url": block["url"]},
                }
        elif "base64" in block or block.get("source_type") == "base64":
            formatted_block = {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": block["mime_type"],
                    "data": block.get("base64") or block.get("data", ""),
                },
            }
        elif "file_id" in block:
            formatted_block = {
                "type": "image",
                "source": {
                    "type": "file",
                    "file_id": block["file_id"],
                },
            }
        elif block.get("source_type") == "id":
            formatted_block = {
                "type": "image",
                "source": {
                    "type": "file",
                    "file_id": block["id"],
                },
            }
        else:
            msg = (
                "Anthropic only supports 'url', 'base64', or 'id' keys for image "
                "content blocks."
            )
            raise ValueError(
                msg,
            )

    elif block["type"] == "file":
        if "url" in block:
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "url",
                    "url": block["url"],
                },
            }
        elif "base64" in block or block.get("source_type") == "base64":
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": block.get("mime_type") or "application/pdf",
                    "data": block.get("base64") or block.get("data", ""),
                },
            }
        elif block.get("source_type") == "text":
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": block.get("mime_type") or "text/plain",
                    "data": block["text"],
                },
            }
        elif "file_id" in block:
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "file",
                    "file_id": block["file_id"],
                },
            }
        elif block.get("source_type") == "id":
            formatted_block = {
                "type": "document",
                "source": {
                    "type": "file",
                    "file_id": block["id"],
                },
            }
        else:
            msg = (
                "Anthropic only supports 'url', 'base64', or 'id' keys for file "
                "content blocks."
            )
            raise ValueError(msg)

    elif block["type"] == "text-plain":
        formatted_block = {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": block.get("mime_type") or "text/plain",
                "data": block["text"],
            },
        }

    else:
        msg = f"Block of type {block['type']} is not supported."
        raise ValueError(msg)

    if formatted_block:
        for key in ["cache_control", "citations", "title", "context"]:
            if key in block:
                formatted_block[key] = block[key]
            elif (metadata := block.get("extras")) and key in metadata:
                formatted_block[key] = metadata[key]
            elif (metadata := block.get("metadata")) and key in metadata:
                # Backward compat
                formatted_block[key] = metadata[key]

    return formatted_block


def _format_text_block(block: dict) -> dict:
    """Narrow a text content block to fields supported by Anthropic's API.

    Drops LangChain-internal fields (e.g. the ``id`` minted by
    ``create_text_block``) that Anthropic rejects as extra inputs.
    """
    formatted_block = {
        k: v
        for k, v in block.items()
        if k in ("type", "text", "cache_control", "citations")
    }
    # Clean up citations to remove null file_id fields
    if formatted_block.get("citations"):
        cleaned_citations = []
        for citation in formatted_block["citations"]:
            cleaned_citation = {
                k: v for k, v in citation.items() if not (k == "file_id" and v is None)
            }
            cleaned_citations.append(cleaned_citation)
        formatted_block["citations"] = cleaned_citations
    return formatted_block


_TOOL_CHANGE_BLOCK_TYPES = ("tool_addition", "tool_removal")
"""Anthropic-native system content blocks that change the tool set mid-conversation."""

_MID_CONVERSATION_TOOL_CHANGES_BETA = "mid-conversation-tool-changes-2026-07-01"
"""Beta header required to send `tool_addition` / `tool_removal` blocks."""

_INLINE_TOOLS_BETA = "inline-tools-2026-09-15"
"""Beta header required to define a tool in a `tool_addition` block."""


def _is_tool_change_block(block: object) -> bool:
    """Return whether a content block changes the tool set, in either spelling."""
    return (
        isinstance(block, dict)
        and _unwrap_non_standard(block).get("type") in _TOOL_CHANGE_BLOCK_TYPES
    )


def _has_tool_change_block(content: object) -> bool:
    """Return whether any block in `content` changes the tool set."""
    return isinstance(content, list) and any(_is_tool_change_block(b) for b in content)


def _has_inline_tool_definition(content: object) -> bool:
    """Return whether `content` defines a tool in a `tool_addition` block."""
    if not isinstance(content, list):
        return False
    return any(
        isinstance(block, dict)
        and block.get("type") == "tool_addition"
        and isinstance(tool := block.get("tool"), dict)
        and tool.get("type") == "tool_definition"
        for block in content
    )


def _format_system_content(
    content: str | list[Any],
    *,
    model: str | None = None,
    preserve_tool_changes: bool = False,
    stacklevel: int = 3,
) -> str | list[dict]:
    """Narrow system message content to what Anthropic accepts.

    String content is passed through unchanged; promoting it to a single-element
    block array would invalidate existing callers' prompt caches.

    Anthropic documents a closed set of system content blocks: `text` anywhere, plus
    `tool_addition` / `tool_removal` on a mid-conversation `system` turn. Anything
    else is rejected by the API, so it is dropped with a warning rather than
    forwarded. Blocks wrapped in core's `non_standard` escape hatch are unwrapped
    first, so both spellings behave identically.

    Args:
        content: The system message's content.
        model: The model the request targets, used only in warning text.
        preserve_tool_changes: Whether tool-change blocks should be forwarded instead
            of dropped.
        stacklevel: Frames to skip when attributing a warning, so it points at the
            caller of `_format_messages` rather than at this module. The default
            suits a direct call; a caller reached through a helper adds a frame.

    Returns:
        Content narrowed to the blocks Anthropic accepts in this position.
    """
    if not isinstance(content, list):
        return content

    formatted: list[dict] = []
    for raw_block in content:
        if not isinstance(raw_block, dict):
            formatted.append({"type": "text", "text": raw_block})
            continue

        block = _unwrap_non_standard(raw_block)
        block_type = block.get("type")
        if block_type == "text":
            formatted.append(_format_text_block(block))
        elif block_type in _TOOL_CHANGE_BLOCK_TYPES:
            if preserve_tool_changes:
                formatted.append(block)
            else:
                warnings.warn(
                    f"Tool-change block {block_type!r} was dropped: it is only "
                    "valid on a `SystemMessage` sent in place, and this one was "
                    "hoisted into the top-level `system` field. Use a model whose "
                    "profile sets `mid_conversation_system_messages` and place "
                    "the message after a human or tool message, either last or "
                    f"before an AI message (model: {model!r}).",
                    UserWarning,
                    stacklevel=stacklevel,
                )
        else:
            warnings.warn(
                f"Unrecognized system content block {block_type!r} was dropped. "
                "Anthropic accepts `text` in any system message, plus "
                "`tool_addition` and `tool_removal` on a mid-conversation one.",
                UserWarning,
                stacklevel=stacklevel,
            )
    return formatted


def _warn_system_message_hoisted(model: str | None) -> None:
    """Warn that a non-leading system message was hoisted."""
    warnings.warn(
        "A non-leading `SystemMessage` was moved to the top-level `system` field "
        "and now applies to the entire conversation. To send it in place, use a "
        "model whose profile sets `mid_conversation_system_messages` and place "
        "it after a human or tool message, either last or before an AI message "
        f"(model: {model!r}).",
        UserWarning,
        stacklevel=3,
    )


def _is_server_tool_result_block(block: object) -> bool:
    """Return whether a content block is a server-side tool result."""
    return (
        isinstance(block, dict)
        and isinstance(block.get("type"), str)
        and block["type"].endswith("_tool_result")
    )


def _previous_turn_allows_system(previous_turn: dict | None) -> bool:
    """Return whether a system message may follow the formatted turn."""
    if previous_turn is None:
        return False

    previous_role = previous_turn.get("role")
    previous_content = previous_turn.get("content")
    return previous_role == "user" or (
        previous_role == "assistant"
        and isinstance(previous_content, list)
        and bool(previous_content)
        and _is_server_tool_result_block(previous_content[-1])
    )


def _format_in_place_system_messages(
    pending_system: Sequence[BaseMessage],
    *,
    model: str | None,
) -> list[dict]:
    """Format system messages that keep their position in the message array.

    A message whose content is narrowed away entirely is omitted: Anthropic
    rejects a `system` turn with empty content, and the dropped blocks have
    already been warned about.

    Args:
        pending_system: System messages awaiting emission, in order.
        model: The model the request targets, used only in warning text.

    Returns:
        Formatted `system`-role turns.
    """
    turns: list[dict] = []
    for pending in pending_system:
        content = _format_system_content(
            pending.content,
            model=model,
            preserve_tool_changes=True,
            # This helper sits between `_format_messages` and the warning site.
            stacklevel=4,
        )
        if content == []:
            continue
        turns.append({"role": "system", "content": content})
    return turns


def _format_messages(
    messages: Sequence[BaseMessage],
    *,
    model: str | None,
    mid_conversation_system_messages: bool = False,
) -> tuple[str | list[dict] | None, list[dict]]:
    """Format messages for Anthropic's API.

    Args:
        messages: Messages to format.
        model: The model the request targets, used only in warning text.
        mid_conversation_system_messages: Whether a non-leading system message
            may be sent in place. When `False`, it is hoisted into `system`.
    """
    system: str | list[dict] | None = None
    formatted_messages: list[dict] = []
    toolsets: dict[str, str] = {}
    merged_messages = _merge_messages(messages)
    last_non_system_index = max(
        (i for i, m in enumerate(merged_messages) if m.type != "system"),
        default=-1,
    )
    pending_system: list[BaseMessage] = []
    for _i, message in enumerate(merged_messages):
        if message.type == "system":
            if _i == 0:
                system = _format_system_content(
                    message.content,
                    model=model,
                    preserve_tool_changes=True,
                )
                continue
            if mid_conversation_system_messages and (
                pending_system
                or _previous_turn_allows_system(
                    formatted_messages[-1] if formatted_messages else None
                )
            ):
                pending_system.append(message)
                continue
            if system is not None:
                msg = "Received multiple non-consecutive system messages."
                raise ValueError(msg)
            system = _format_system_content(message.content, model=model)
            _warn_system_message_hoisted(model)
            continue

        role = _message_type_lookups[message.type]
        content: str | list

        if not isinstance(message.content, str):
            # parse as dict
            if not isinstance(message.content, list):
                msg = "Anthropic message content must be str or list of dicts"
                raise ValueError(
                    msg,
                )

            # populate content
            content = []
            for block in message.content:
                if isinstance(block, str):
                    content.append({"type": "text", "text": block})
                elif isinstance(block, dict):
                    if "type" not in block:
                        msg = "Dict content block must have a type key"
                        raise ValueError(msg)
                    if block["type"] in ("reasoning", "function_call") and (
                        not isinstance(message, AIMessage)
                        or message.response_metadata.get("model_provider")
                        != "anthropic"
                    ):
                        continue
                    # The Messages API has no refusal input block.
                    if block["type"] == "refusal":
                        continue
                    if block["type"] == "image_url":
                        # convert format
                        source = _format_image(block["image_url"]["url"])
                        content.append({"type": "image", "source": source})
                    elif is_data_content_block(block):
                        content.append(_format_data_content_block(block))
                    elif block["type"] == "tool_use":
                        # If a tool_call with the same id as a tool_use content block
                        # exists, the tool_call is preferred.
                        if (
                            isinstance(message, AIMessage)
                            and (block["id"] in [tc["id"] for tc in message.tool_calls])
                            and not block.get("caller")
                        ):
                            overlapping = [
                                tc
                                for tc in message.tool_calls
                                if tc["id"] == block["id"]
                            ]
                            tool_blocks = _lc_tool_calls_to_anthropic_tool_use_blocks(
                                overlapping,
                            )
                            if toolset_name := block.get("toolset_name"):
                                for tool_block in tool_blocks:
                                    tool_block["toolset_name"] = toolset_name
                            content.extend(tool_blocks)
                        else:
                            if tool_input := block.get("input"):
                                args = tool_input
                            elif "partial_json" in block:
                                try:
                                    args = json.loads(block["partial_json"] or "{}")
                                except json.JSONDecodeError:
                                    args = {}
                            else:
                                args = {}
                            tool_use_block = _AnthropicToolUse(
                                type="tool_use",
                                name=block["name"],
                                input=args,
                                id=cast("str", _normalize_tool_call_id(block["id"])),
                            )
                            if caller := block.get("caller"):
                                tool_use_block["caller"] = caller
                            if toolset_name := block.get("toolset_name"):
                                tool_use_block["toolset_name"] = toolset_name
                            content.append(tool_use_block)
                    elif block["type"] in ("server_tool_use", "mcp_tool_use"):
                        formatted_block = {
                            k: v
                            for k, v in block.items()
                            if k
                            in (
                                "type",
                                "id",
                                "input",
                                "name",
                                "server_name",  # for mcp_tool_use
                                "cache_control",
                            )
                        }
                        caller = block.get("caller")
                        if caller and caller.get("type") != "direct":
                            formatted_block["caller"] = caller
                        # Attempt to parse streamed output
                        if block.get("input") == {} and "partial_json" in block:
                            try:
                                input_ = json.loads(block["partial_json"])
                                if input_:
                                    formatted_block["input"] = input_
                            except json.JSONDecodeError:
                                pass
                        content.append(formatted_block)
                    elif block["type"] == "text":
                        text = block.get("text", "")
                        # Only add non-empty strings for now as empty ones are not
                        # accepted.
                        # https://github.com/anthropics/anthropic-sdk-python/issues/461
                        if text.strip():
                            content.append(_format_text_block(block))
                    elif block["type"] == "thinking":
                        formatted_thinking = {
                            k: v
                            for k, v in block.items()
                            if k in ("type", "thinking", "cache_control", "signature")
                        }
                        if "signature" in formatted_thinking:
                            formatted_thinking.setdefault("thinking", "")
                        content.append(formatted_thinking)
                    elif block["type"] == "redacted_thinking":
                        content.append(
                            {
                                k: v
                                for k, v in block.items()
                                if k in ("type", "cache_control", "data")
                            },
                        )
                    elif (
                        block["type"] == "tool_result"
                        and isinstance(block.get("content"), list)
                        and any(
                            isinstance(item, dict)
                            and item.get("type") == "tool_reference"
                            for item in block["content"]
                        )
                    ):
                        # Tool search results with tool_reference blocks
                        content.append(
                            _normalize_block_tool_use_id(
                                {
                                    k: v
                                    for k, v in block.items()
                                    if k
                                    in (
                                        "type",
                                        "content",
                                        "tool_use_id",
                                        "cache_control",
                                    )
                                },
                            ),
                        )
                    elif block["type"] == "tool_search_tool_result":
                        # Omit streaming-only fields, such as `index`, from results.
                        content.append(
                            _normalize_block_tool_use_id(
                                {
                                    k: v
                                    for k, v in block.items()
                                    if k
                                    in (
                                        "type",
                                        "content",
                                        "tool_use_id",
                                        "cache_control",
                                    )
                                    or (
                                        k == "caller"
                                        and v
                                        and v.get("type") != "direct"
                                    )
                                },
                            ),
                        )
                    elif block["type"] == "tool_result":
                        # Regular tool results that need content formatting
                        tool_content = _format_messages(
                            [HumanMessage(block["content"])],
                            model=None,
                        )[1][0]["content"]
                        content.append(
                            _normalize_block_tool_use_id(
                                {**block, "content": tool_content},
                            ),
                        )
                    elif block["type"] in (
                        "code_execution_tool_result",
                        "bash_code_execution_tool_result",
                        "text_editor_code_execution_tool_result",
                        "mcp_tool_result",
                        "web_search_tool_result",
                        "web_fetch_tool_result",
                    ):
                        content.append(
                            _normalize_block_tool_use_id(
                                {
                                    k: v
                                    for k, v in block.items()
                                    if k
                                    in (
                                        "type",
                                        "content",
                                        "tool_use_id",
                                        "is_error",  # for mcp_tool_result
                                        "cache_control",
                                        "retrieved_at",  # for web_fetch_tool_result
                                    )
                                    or (
                                        k == "caller"
                                        and v
                                        and v.get("type") != "direct"
                                    )
                                },
                            ),
                        )
                    elif block["type"] in ("advisor_tool_result", "compaction"):
                        content.append({k: v for k, v in block.items() if k != "index"})
                    else:
                        content.append(block)
                else:
                    msg = (
                        f"Content blocks must be str or dict, instead was: "
                        f"{type(block)}"
                    )
                    raise ValueError(
                        msg,
                    )
        else:
            content = message.content

        if isinstance(message, AIMessage) and (
            message.tool_calls or message.invalid_tool_calls
        ):
            content = content or []
            content = (
                [{"type": "text", "text": message.content}]
                if isinstance(content, str) and content
                else content
            )
            tool_use_ids = [
                cast("dict", block)["id"]
                for block in content
                if cast("dict", block)["type"] == "tool_use"
            ]
            # `tool_use_ids` are already normalized via the branches above, so
            # compare against the normalized tool-call ID to avoid emitting a
            # duplicate `tool_use` block when the original ID was rewritten.
            missing_tool_calls = [
                tc
                for tc in message.tool_calls
                if _normalize_tool_call_id(tc["id"]) not in tool_use_ids
            ]
            cast("list", content).extend(
                _lc_tool_calls_to_anthropic_tool_use_blocks(missing_tool_calls),
            )
            tool_use_ids.extend(
                cast("str", _normalize_tool_call_id(tc["id"]))
                for tc in missing_tool_calls
            )
            for invalid_call in message.invalid_tool_calls:
                tool_call_id = invalid_call.get("id")
                tool_name = invalid_call.get("name")
                if not tool_call_id or not tool_name:
                    continue
                normalized_id = _normalize_tool_call_id(tool_call_id)
                if normalized_id in tool_use_ids:
                    continue
                try:
                    args = json.loads(invalid_call.get("args") or "{}")
                except json.JSONDecodeError:
                    args = {}
                cast("list", content).append(
                    _AnthropicToolUse(
                        type="tool_use",
                        name=tool_name,
                        input=args if isinstance(args, dict) else {},
                        id=cast("str", normalized_id),
                    )
                )
                tool_use_ids.append(normalized_id)

        if role == "assistant" and _i == last_non_system_index:
            if isinstance(content, str):
                content = content.rstrip()
            elif (
                isinstance(content, list)
                and content
                and isinstance(content[-1], dict)
                and content[-1].get("type") == "text"
            ):
                content[-1]["text"] = content[-1]["text"].rstrip()

        if not content and role == "assistant" and _i < last_non_system_index:
            # anthropic.BadRequestError: Error code: 400: all messages must have
            # non-empty content except for the optional final assistant message
            continue
        if pending_system:
            if role == "assistant":
                formatted_messages.extend(
                    _format_in_place_system_messages(pending_system, model=model)
                )
            else:
                for pending in pending_system:
                    if system is not None:
                        msg = "Received multiple non-consecutive system messages."
                        raise ValueError(msg)
                    system = _format_system_content(pending.content, model=model)
                    _warn_system_message_hoisted(model)
            pending_system = []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use" and block.get("toolset_name"):
                    toolsets[block["id"]] = block["toolset_name"]
                elif block.get("type") == "tool_result" and (
                    toolset_name := toolsets.get(block.get("tool_use_id", ""))
                ):
                    block.setdefault("toolset_name", toolset_name)
        formatted_messages.append({"role": role, "content": content})

    formatted_messages.extend(
        _format_in_place_system_messages(pending_system, model=model)
    )
    return system, formatted_messages


def _inline_tool_definition_names(content: object) -> set[str]:
    """Return the names of tools defined in `tool_addition` blocks in `content`."""
    if not isinstance(content, list):
        return set()
    return {
        name
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_addition"
        and isinstance(tool := block.get("tool"), dict)
        and tool.get("type") == "tool_definition"
        and isinstance(definition := tool.get("definition"), dict)
        and isinstance(name := definition.get("name"), str)
    }


def _available_tool_names(payload: Mapping[str, Any]) -> frozenset[str] | None:
    """Return the names of every tool a request payload makes available.

    Returns `None` when the set can't be known client-side: an MCP connector
    (`mcp_toolset` or `mcp_servers`) or an unnamed tool entry expands to tools
    whose names only the API sees.
    """
    extra_body = payload.get("extra_body")
    if payload.get("mcp_servers") or (
        isinstance(extra_body, Mapping)
        and ("tools" in extra_body or "mcp_servers" in extra_body)
    ):
        return None
    tools = payload.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        return None
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping) or tool.get("type") == "mcp_toolset":
            return None
        name = tool.get("name")
        if not isinstance(name, str):
            return None
        names.add(name)
    names |= _inline_tool_definition_names(payload.get("system"))
    for message in payload.get("messages") or []:
        if message.get("role") == "system":
            names |= _inline_tool_definition_names(message.get("content"))
    return frozenset(names)


def _is_tool_reference(item: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(item, dict) and item.get("type") == "tool_reference"


def _partition_tool_references(
    items: list, available: frozenset[str]
) -> tuple[list, list[str]]:
    """Split `items` into what to keep and the names of unavailable references."""
    kept: list = []
    dropped: list[str] = []
    for item in items:
        name = item.get("tool_name") if _is_tool_reference(item) else None
        if isinstance(name, str) and name not in available:
            dropped.append(name)
        else:
            kept.append(item)
    return kept, dropped


def _without_unavailable_tool_references(
    block: dict, available: frozenset[str]
) -> tuple[dict, list[str]]:
    """Return `block` minus `tool_reference` entries for unavailable tools.

    The block itself is kept even when every reference is dropped: removing it
    would orphan its paired `server_tool_use` or `tool_use` block. A client-side
    `tool_result` left with no content says which tools went missing, so the
    model doesn't read the result as a search that found nothing.
    """
    content = block.get("content")
    if block.get("type") == "tool_search_tool_result":
        if isinstance(content, dict) and isinstance(
            references := content.get("tool_references"), list
        ):
            kept, dropped = _partition_tool_references(references, available)
            if dropped:
                new_content = {**content, "tool_references": kept}
                return {**block, "content": new_content}, dropped
    elif block.get("type") == "tool_result" and isinstance(content, list):
        kept, dropped = _partition_tool_references(content, available)
        if dropped:
            if not kept:
                names = ", ".join(dict.fromkeys(dropped))
                kept = [
                    {
                        "type": "text",
                        "text": "Tools found by this search are no longer "
                        f"available: {names}.",
                    }
                ]
            return {**block, "content": kept}, dropped
    return block, []


def _drop_unavailable_tool_references(
    formatted_messages: list[dict], available: frozenset[str]
) -> list[dict]:
    """Drop `tool_reference` entries whose tool isn't in the request.

    Anthropic expands every `tool_reference` in the history from the request's
    tools and rejects the whole request when one is missing, so a tool that
    drops out after a tool search would otherwise fail every later turn.

    Messages that need no change are returned as the same objects, so a
    request whose referenced tools are all present is sent unchanged.
    """
    result: list[dict] = []
    all_dropped: list[str] = []
    for message in formatted_messages:
        content = message.get("content")
        if message.get("role") == "system" or not isinstance(content, list):
            result.append(message)
            continue
        new_content: list = []
        for block in content:
            new_block, dropped = (
                _without_unavailable_tool_references(block, available)
                if isinstance(block, dict)
                else (block, [])
            )
            all_dropped.extend(dropped)
            new_content.append(new_block)
        changed = any(
            new is not old for new, old in zip(new_content, content, strict=True)
        )
        result.append({**message, "content": new_content} if changed else message)
    if not all_dropped:
        return formatted_messages
    logger.debug(
        "Dropped tool_reference entries for tools not in the request: %s",
        ", ".join(sorted(set(all_dropped))),
    )
    return result


def _container_id(container: Any) -> str | None:
    """Return the container ID from either accepted `container` shape."""
    if isinstance(container, str):
        return container
    if isinstance(container, dict):
        return container.get("id")
    return None


def _collect_code_execution_tool_ids(formatted_messages: list[dict]) -> set[str]:
    """Collect `tool_use` IDs that were called by `code_execution`.

    These blocks cannot have `cache_control` applied per Anthropic API
    requirements.
    """
    code_execution_tool_ids: set[str] = set()

    for message in formatted_messages:
        if message.get("role") != "assistant":
            continue
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "tool_use":
                continue
            caller = block.get("caller")
            if isinstance(caller, dict):
                caller_type = caller.get("type", "")
                if caller_type.startswith("code_execution"):
                    tool_id = block.get("id")
                    if tool_id:
                        code_execution_tool_ids.add(tool_id)

    return code_execution_tool_ids


def _is_code_execution_related_block(
    block: dict,
    code_execution_tool_ids: set[str],
) -> bool:
    """Return whether a content block is related to `code_execution`.

    Returns `True` for blocks that should NOT have `cache_control` applied.
    """
    if not isinstance(block, dict):
        return False

    block_type = block.get("type")

    if block_type == "tool_use":
        caller = block.get("caller")
        if isinstance(caller, dict):
            caller_type = caller.get("type", "")
            if caller_type.startswith("code_execution"):
                return True

    if block_type == "tool_result":
        tool_use_id = block.get("tool_use_id")
        if tool_use_id and tool_use_id in code_execution_tool_ids:
            return True

    return False


def _reasoning_effort_levels(profile: object) -> tuple[str, ...]:
    """Return the reasoning-effort levels declared in a model's profile, if any.

    Defensive against a missing/malformed profile: an absent `profile`, a
    non-mapping value, or a missing/non-list `reasoning_effort_levels` value is
    treated as "no levels declared" rather than raising.
    """
    if not isinstance(profile, Mapping):
        return ()
    levels = profile.get("reasoning_effort_levels")
    if not isinstance(levels, (list, tuple)):
        return ()
    return tuple(levels)


def _supports_forced_tool_choice(model: str) -> bool:
    """Return whether the model accepts `tool_choice` types `any` and `tool`."""
    return not model.startswith(
        (
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5-2",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
        )
    )


def _is_direct_anthropic_llm_type(llm_type: object) -> bool:
    """Return whether an `_llm_type` reaches Claude via the direct Anthropic API.

    Only the direct API accepts the top-level `cache_control` request param.
    Subclasses that route through other transports (Bedrock, future backends)
    override `_llm_type` and must expand `cache_control` kwargs into
    block-level breakpoints instead.

    Non-string `_llm_type` values return `False` rather than raising, so a
    misbehaving subclass falls through to the safer non-direct branch.
    """
    return llm_type == "anthropic-chat"


def _apply_cache_control_to_last_eligible_block(
    formatted_messages: list[dict],
    cache_control: Any,
    code_execution_tool_ids: set[str],
) -> bool:
    """Place `cache_control` on the last block eligible for a breakpoint.

    Walks messages newest-to-oldest and, within each, blocks newest-to-oldest,
    skipping `code_execution`-related blocks (Anthropic rejects breakpoints
    there). String message content is promoted to a single text block so the
    breakpoint can be attached.

    Returns:
        `True` if a breakpoint was applied, `False` if every candidate was
            `code_execution`-related (caller should warn and drop the kwarg).
    """
    for formatted_message in reversed(formatted_messages):
        content = formatted_message.get("content")
        if isinstance(content, list) and content:
            for block in reversed(content):
                if not isinstance(block, dict):
                    continue
                if _is_code_execution_related_block(block, code_execution_tool_ids):
                    continue
                block["cache_control"] = cache_control
                return True
        elif isinstance(content, str):
            formatted_message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": cache_control,
                }
            ]
            return True
    return False


class AnthropicContextOverflowError(anthropic.BadRequestError, ContextOverflowError):
    """BadRequestError raised when input exceeds Anthropic's context limit."""


class AnthropicAuthenticationError(
    anthropic.AuthenticationError, ModelAuthenticationError
):
    """Anthropic authentication error classified as a LangChain model error."""


class AnthropicPermissionDeniedError(
    anthropic.PermissionDeniedError, ModelPermissionDeniedError
):
    """Anthropic permission error classified as a LangChain model error."""


class AnthropicInvalidRequestError(anthropic.BadRequestError, ModelInvalidRequestError):
    """Anthropic bad-request error classified as a LangChain model error."""


class AnthropicModelNotFoundError(anthropic.NotFoundError, ModelNotFoundError):
    """Anthropic not-found error classified as a LangChain model error."""


class AnthropicRateLimitError(anthropic.RateLimitError, ModelRateLimitError):
    """Anthropic rate-limit error classified as a LangChain model error."""


class AnthropicAPIError(anthropic.InternalServerError, ModelAPIError):
    """Anthropic server error classified as a LangChain model error."""


class AnthropicOverloadedError(anthropic.OverloadedError, ModelAPIError):
    """Anthropic overloaded error (HTTP 529) classified as a LangChain model error."""


class AnthropicConnectionError(anthropic.APIConnectionError, ModelConnectionError):
    """Anthropic connection error classified as a LangChain model error."""


class AnthropicTimeoutError(anthropic.APITimeoutError, ModelTimeoutError):
    """Anthropic timeout error classified as a LangChain model error."""


def _raise_if_authentication_error(e: TypeError) -> None:
    """Re-raise anthropic SDK's missing-credentials `TypeError` with guidance."""
    if "Could not resolve authentication method" in str(e):
        msg = (
            "Anthropic authentication failed: no API key or authorization "
            "credentials were provided. Set the ANTHROPIC_API_KEY environment "
            "variable, pass api_key=..., auth_token=..., or credentials=... to "
            "ChatAnthropic, or configure the anthropic SDK's own credential "
            "resolution (a profile, or the workload identity federation "
            "environment variables). If you are routing through the LangSmith "
            "gateway, set LANGSMITH_GATEWAY and LANGSMITH_GATEWAY_API_KEY."
        )
        raise TypeError(msg) from e


def _handle_anthropic_bad_request(e: anthropic.BadRequestError) -> None:
    """Handle Anthropic BadRequestError."""
    if "prompt is too long" in e.message:
        raise AnthropicContextOverflowError(
            message=e.message, response=e.response, body=e.body
        ) from e
    if ("messages: at least one message is required") in e.message:
        message = "Received only system message(s). "
        warnings.warn(message, stacklevel=2)
    raise AnthropicInvalidRequestError(
        message=e.message, response=e.response, body=e.body
    ) from e


def _handle_anthropic_api_error(e: anthropic.APIError) -> None:
    """Re-raise an Anthropic SDK error as its LangChain-classified equivalent."""
    if isinstance(e, anthropic.AuthenticationError):
        raise AnthropicAuthenticationError(
            message=e.message, response=e.response, body=e.body
        ) from e
    if isinstance(e, anthropic.PermissionDeniedError):
        raise AnthropicPermissionDeniedError(
            message=e.message, response=e.response, body=e.body
        ) from e
    if isinstance(e, anthropic.NotFoundError):
        raise AnthropicModelNotFoundError(
            message=e.message, response=e.response, body=e.body
        ) from e
    if isinstance(e, anthropic.RateLimitError):
        raise AnthropicRateLimitError(
            message=e.message, response=e.response, body=e.body
        ) from e
    if isinstance(e, anthropic.OverloadedError):
        raise AnthropicOverloadedError(
            message=e.message, response=e.response, body=e.body
        ) from e
    if isinstance(e, anthropic.InternalServerError):
        raise AnthropicAPIError(
            message=e.message, response=e.response, body=e.body
        ) from e
    # `APITimeoutError` subclasses `APIConnectionError`, so check it first.
    if isinstance(e, anthropic.APITimeoutError):
        raise AnthropicTimeoutError(e.request) from e
    if isinstance(e, anthropic.APIConnectionError):
        raise AnthropicConnectionError(message=e.message, request=e.request) from e
    raise


class ChatAnthropic(BaseChatModel):
    """Anthropic (Claude) chat models.

    See the [LangChain docs for `ChatAnthropic`](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
    for tutorials, feature walkthroughs, and examples.

    See the [Claude Platform docs](https://platform.claude.com/docs/en/about-claude/models/overview)
    for a list of the latest models, their capabilities, and pricing.

    Example:
        ```python
        # pip install -U langchain-anthropic
        # export ANTHROPIC_API_KEY="your-api-key"

        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(
            model="claude-sonnet-5-5",
            # reasoning_effort=,
            # max_tokens=,
            # timeout=,
            # max_retries=,
            # base_url="...",
            # Refer to API reference for full list of parameters
        )
        ```

    Example: Add a tool mid-conversation
        ```python
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_anthropic import ChatAnthropic

        model = ChatAnthropic(model="claude-opus-5-5")
        model.invoke(
            [
                HumanMessage("What time is it?"),
                SystemMessage(
                    [
                        {
                            "type": "tool_addition",
                            "tool": {
                                "type": "tool_definition",
                                "definition": {
                                    "name": "get_time",
                                    "description": "Get the current time.",
                                    "input_schema": {
                                        "type": "object",
                                        "properties": {},
                                    },
                                },
                            },
                        }
                    ]
                ),
            ]
        )
        ```

    Example: Custom HTTP or SDK clients
        Pass an HTTP client to change how requests are sent (TLS, transports,
        per-request auth) while the model keeps its own connection settings. Pass
        an SDK client to take over the connection entirely, for example to call
        Claude on Bedrock or Vertex AI.

        ```python
        import anthropic
        from langchain_anthropic import ChatAnthropic

        # HTTP layer only: base URL, key, timeout and retries still come from here.
        # anthropic.Default(Async)HttpxClient always matches the HTTP library the
        # installed SDK uses (httpx2 for anthropic>=1, httpx before).
        model = ChatAnthropic(
            model="claude-sonnet-5-5",
            http_client=anthropic.DefaultHttpxClient(verify="/path/to/ca.pem"),
            http_async_client=anthropic.DefaultAsyncHttpxClient(verify="/path/to/ca.pem"),
        )

        # Whole SDK client: connection settings come from the client instead.
        model = ChatAnthropic(
            model="anthropic.claude-sonnet-5-5",
            client=anthropic.AnthropicBedrock(aws_region="us-east-1"),
            async_client=anthropic.AsyncAnthropicBedrock(aws_region="us-east-1"),
        )
        ```

    Note:
        Any param which is not explicitly supported will be passed directly to
        [`Anthropic.messages.create(...)`](https://platform.claude.com/docs/en/api/python/messages/create)
        each time to the model is invoked.
    """

    model_config = ConfigDict(
        populate_by_name=True,
    )

    model: str = Field(alias="model_name")
    """Model name to use."""

    max_tokens: int | None = Field(default=None, alias="max_tokens_to_sample")
    """Denotes the number of tokens to predict per generation.

    If not specified, this is set dynamically using the model's `max_output_tokens`
    from its model profile.

    See docs on [model profiles](https://docs.langchain.com/oss/python/langchain/models#model-profiles)
    for more information.
    """

    temperature: float | None = None
    """A non-negative float that tunes the degree of randomness in generation."""

    top_k: int | None = None
    """Number of most likely tokens to consider at each step."""

    top_p: float | None = None
    """Total probability mass of tokens to consider at each step."""

    default_request_timeout: float | anthropic.Timeout | None = Field(
        None, alias="timeout"
    )
    """Timeout for requests to Claude API, in seconds or as an `anthropic.Timeout`.

    `None` (the default) means no timeout. When left unset and `http_client` /
    `http_async_client` is passed with its own non-default timeout, that client's
    timeout applies. Values `<= 0` are ignored, leaving the SDK default (10 minutes).
    """

    # sdk default = 2: https://github.com/anthropics/anthropic-sdk-python?tab=readme-ov-file#retries
    max_retries: int = 2
    """Number of retries allowed for requests sent to the Claude API."""

    stop_sequences: list[str] | None = Field(None, alias="stop")
    """Default stop sequences."""

    anthropic_api_url: str | None = Field(default=None, alias="base_url")
    """Base URL for API requests. Only specify if using a proxy or service emulator.

    If a value isn't passed in, will attempt to read the value first from
    `ANTHROPIC_API_URL` and if that is not set, `ANTHROPIC_BASE_URL`.

    If `LANGSMITH_GATEWAY` is set, it is used as a fallback after those env vars.
    """

    anthropic_api_key: SecretStr = Field(default=SecretStr(""), alias="api_key")
    """Automatically read from env var `ANTHROPIC_API_KEY` if not provided.

    If `LANGSMITH_GATEWAY` is enabled and the base URL points at the gateway,
    `LANGSMITH_GATEWAY_API_KEY` is used instead.
    """

    anthropic_auth_token: SecretStr | None = Field(default=None, alias="auth_token")
    """Bearer token, forwarded to the anthropic client as `auth_token`.

    For deployments that authenticate with an `Authorization: Bearer`
    credential instead of an API key. Not read from the environment here: when
    no explicit credential is configured on this model, the anthropic SDK's own
    resolution reads `ANTHROPIC_AUTH_TOKEN` (see `credentials`).
    """

    credentials: Any | None = Field(default=None, exclude=True)
    """An anthropic SDK credentials provider (`anthropic.lib.credentials`
    `AccessTokenProvider`), forwarded verbatim to the client.

    Enables authentication modes where no static API key exists, such as
    workload identity federation, where the provider mints short-lived access
    tokens on demand.

    When none of `api_key`, `auth_token`, or `credentials` is set, client
    construction defers to the anthropic SDK's own credential resolution:
    `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` environment variables,
    profiles, and workload identity federation environment variables. If a
    static credential is supplied alongside a provider, the SDK logs a warning
    and the static credential wins.

    Not serialized: a model saved with `dumpd` or `dumps` and loaded again has
    no provider, so pass `credentials` again after loading.
    """

    anthropic_proxy: str | None = Field(
        default_factory=from_env("ANTHROPIC_PROXY", default=None)
    )
    """Proxy to use for the Anthropic clients, will be used for every API call.

    If not provided, will attempt to read from the `ANTHROPIC_PROXY` environment
    variable.
    """

    default_headers: Mapping[str, str] | None = None
    """Headers to pass to the Anthropic clients, will be used for every API call."""

    http_client: Any | None = Field(default=None, exclude=True)
    """HTTP client for sync invocations, passed to the Anthropic SDK as is.

    Use it for custom TLS (`verify=`, CA bundles, mTLS), transports, connection
    limits, or per-request auth through httpx's `auth=` hook. The model's base URL,
    timeout, retries and headers still apply on top of it.

    The client must come from the HTTP library the installed `anthropic` SDK is
    built on: `httpx2` for `anthropic>=1`, `httpx` before that. Passing the other
    one raises a `TypeError` from the SDK. Build it with
    `anthropic.DefaultHttpxClient(...)`, which always matches the installed SDK
    and keeps its default connection limits:

    ```python
    import anthropic

    model = ChatAnthropic(
        model="claude-sonnet-5-5",
        http_client=anthropic.DefaultHttpxClient(verify="/path/to/ca.pem"),
    )
    ```

    Only used for sync invocations; set `http_async_client` for async ones. The
    model does not close it. Cannot be combined with `anthropic_proxy` (set the
    proxy on the client instead) or with `client`.
    """

    http_async_client: Any | None = Field(default=None, exclude=True)
    """HTTP client for async invocations, passed to the Anthropic SDK as is.

    Same rules as `http_client`. Build it with
    `anthropic.DefaultAsyncHttpxClient(...)`. Only used for async invocations; set
    `http_client` for sync ones. Cannot be combined with `anthropic_proxy` or with
    `async_client`.
    """

    client: Any | None = Field(default=None, exclude=True)
    """Anthropic SDK client for sync invocations, used as is.

    For when the HTTP layer isn't enough: another platform (`AnthropicBedrock`,
    `AnthropicBedrockMantle`, `AnthropicVertex`, `AnthropicFoundry`), credentials
    the SDK resolves itself, or a client shared with other code. Pass any client
    with the `anthropic.Anthropic` interface.

    The model sends every request through this client, so its own connection
    settings do not apply: `api_key`, `base_url`, `default_headers`,
    `default_request_timeout`, `max_retries` and `anthropic_proxy` are ignored,
    as are the LangSmith gateway headers. Configure those on the client.

    ```python
    from anthropic import AnthropicBedrock

    model = ChatAnthropic(
        model="anthropic.claude-sonnet-5-5",
        client=AnthropicBedrock(aws_region="us-east-1"),
    )
    ```

    Only used for sync invocations; set `async_client` for async ones. The model
    does not close it. Cannot be combined with `http_client`.
    """

    async_client: Any | None = Field(default=None, exclude=True)
    """Anthropic SDK client for async invocations, used as is.

    Same rules as `client`, for an `anthropic.AsyncAnthropic`-compatible client
    such as `AsyncAnthropicBedrock`. Only used for async invocations; set `client`
    for sync ones. Cannot be combined with `http_async_client`.
    """

    _langsmith_gateway_headers: dict[str, str] | None = PrivateAttr(default=None)
    """Headers from `langsmith_gateway`, sent by the client but never serialized."""

    _base_url_from_gateway: bool = PrivateAttr(default=False)
    """Whether the base URL was set by the LangSmith gateway at construction."""

    betas: list[str] | None = None
    """List of beta features to enable. If specified, invocations will be routed
    through `client.beta.messages.create`.

    Example: `#!python betas=["token-efficient-tools-2025-02-19"]`
    """
    # Can also be passed in w/ model_kwargs, but having it as a param makes better devx
    #
    # Precedence order:
    # 1. Call-time kwargs (e.g., llm.invoke(..., betas=[...]))
    # 2. model_kwargs (e.g., ChatAnthropic(model_kwargs={"betas": [...]}))
    # 3. Direct parameter (e.g., ChatAnthropic(betas=[...]))

    model_kwargs: dict[str, Any] = Field(default_factory=dict)

    streaming: bool = False
    """Whether to use streaming or not."""

    stream_usage: bool = True
    """Whether to include usage metadata in streaming output.

    If `True`, additional message chunks will be generated during the stream including
    usage metadata.
    """

    stream_chunk_timeout: float | None = Field(
        default_factory=_default_stream_chunk_timeout, exclude=True
    )
    """Deadline in seconds for opening an async stream or waiting for an event.

    The opening deadline includes SDK retries and backoff. Once open, the timer
    runs only while waiting for the next event. Keepalive pings reset it so Claude
    can keep thinking without sending text.

    Defaults to 120 seconds. Set `LANGCHAIN_ANTHROPIC_STREAM_CHUNK_TIMEOUT_S`
    to override the default or use `None` or `0` to disable the timeout. Negative
    values fall back to the default with a warning. If the deadline expires,
    raises `StreamChunkTimeoutError` and logs a warning. Sync streaming and
    non-streaming calls are unchanged.
    """

    thinking: dict[str, Any] | None = Field(default=None)
    """Parameters for Claude reasoning.

    Examples:

    - `#!python {"type": "enabled", "budget_tokens": 10_000}` (pre-4.7 models)
    - `#!python {"type": "adaptive"}` (Opus 4.6+, Opus 5, Opus 5.5, Sonnet 5)
    - `#!python {"type": "adaptive", "display": "summarized"}` (Opus 4.7+,
      Opus 5, Opus 5.5, Sonnet 5)
    - `#!python {"type": "disabled"}` (Opus 5 and Sonnet 5, where adaptive
      thinking is on by default)

    !!! note "Claude Opus 4.7+, Opus 5, Opus 5.5, and Sonnet 5"

        `budget_tokens` is removed on these models — use `{"type": "adaptive"}`
        with `output_config.effort` to control reasoning effort. The default
        `display` is `"omitted"`; set it to `"summarized"` to receive
        summarized reasoning in the response. On Opus 5, disabled thinking is
        supported only at `"high"` effort or below. On Opus 5.5, thinking
        can't be disabled; omit `thinking` and use `output_config.effort`.
    """

    output_config: dict[str, Any] | None = None
    """Configuration options for the model's output.

    Supports the following keys:

    - `effort`: Controls how many tokens Claude uses when responding.
      One of `"max"`, `"xhigh"`, `"high"`, `"medium"`, or `"low"`.
    - `format`: Structured output format configuration (typically set via
      `with_structured_output`).
    - `task_budget`: Advisory token budget for an agentic loop (beta).
      E.g., `#!python {"type": "tokens", "total": 128_000}`.

    Example:

    .. code-block:: python

        ChatAnthropic(
            model="claude-opus-4-7",
            output_config={
                "effort": "xhigh",
                "task_budget": {"type": "tokens", "total": 128_000},
            },
        )

    See Anthropic docs on
    [extended output](https://platform.claude.com/docs/en/api/go/beta/messages/create).
    """

    reasoning_effort: Literal["max", "xhigh", "high", "medium", "low"] | None = Field(
        default=None,
        alias="effort",
    )
    """Reasoning effort.

    Configures `output_config.effort`. If `thinking` isn't set explicitly,
    defaults it to `{"type": "adaptive", "display": "summarized"}`. Can also
    be passed at call time (for example,
    `model.invoke(..., reasoning_effort="high")`).

    !!! note "`effort` alias"

        `effort` is also accepted as an alias for this field, at both
        construction and call time. If both `effort` and `reasoning_effort` are
        set, `effort` wins (Pydantic's alias-resolution precedence).

    !!! note

        On most models, setting `reasoning_effort` to `'high'` produces exactly
        the same behavior as omitting the parameter altogether. On Opus 5.5 the
        default is `'medium'`.

    Example: `reasoning_effort="medium"`
    """

    mcp_servers: list[dict[str, Any]] | None = None
    """List of MCP servers to use for the request.

    Example: `#!python mcp_servers=[{"type": "url", "url": "https://mcp.example.com/mcp",
    "name": "example-mcp"}]`
    """

    context_management: dict[str, Any] | None = None
    """Configuration for
    [context management](https://platform.claude.com/docs/en/build-with-claude/context-editing).
    """

    container: dict[str, Any] | str | None = None
    """Code execution container for the request.

    Either a container ID from a previous response, or a dict of container
    parameters — notably
    [skills](https://platform.claude.com/docs/en/build-with-claude/skills-guide)
    to load into the container. Skills require a
    [code execution](https://docs.langchain.com/oss/python/integrations/chat/anthropic#code-execution)
    tool to be bound.

    ```python
    model = ChatAnthropic(
        model="claude-opus-5",
        container={
            "skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]
        },
    ).bind_tools([{"type": "code_execution_20260521", "name": "code_execution"}])
    ```

    Can also be passed at call time, which overrides the value set here.
    """

    reuse_last_container: bool | None = None
    """Automatically reuse container from most recent response (code execution).

    When using the built-in
    [code execution tool](https://docs.langchain.com/oss/python/integrations/chat/anthropic#code-execution),
    model responses will include container metadata. Set `reuse_last_container=True`
    to automatically reuse the container from the most recent response for subsequent
    invocations.
    """

    inference_geo: str | None = None
    """Controls where model inference runs. See Anthropic's
    [data residency](https://platform.claude.com/docs/en/build-with-claude/data-residency)
    docs for more information.
    """

    user_profile_id: str | None = None
    """User profile ID to attribute the request to.

    Use when acting on behalf of a party other than your organization. Setting this
    automatically enables the required `user-profiles` beta, routing the request
    through `client.beta.messages.create`.

    Can also be passed at call time, which overrides the value set here (for example,
    `model.invoke(..., user_profile_id="uprof_...")`).
    """

    @property
    def effort(self) -> Literal["max", "xhigh", "high", "medium", "low"] | None:
        """Alias for `reasoning_effort`."""
        return self.reasoning_effort

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "anthropic-chat"

    @property
    def _uses_gateway(self) -> bool:
        """Whether requests are routed through the LangSmith gateway."""
        return self.anthropic_api_key.get_secret_value().startswith("lsv2_")

    def _requires_finish_signal(self) -> bool:
        """Require a finish signal by default only on Anthropic's own API.

        The Claude API always ends a complete stream with a `message_delta`
        event that carries a `stop_reason`. Servers behind a custom `base_url`,
        a custom SDK client or a subclass with its own client may not.
        """
        if self.require_finish_signal is not None:
            return self.require_finish_signal
        return self._uses_anthropic_api()

    def _uses_anthropic_api(self) -> bool:
        """Whether requests go to Anthropic's own API, directly or via the gateway."""
        if self.client is not None or self.async_client is not None:
            return False
        if any(
            getattr(type(self), name) is not getattr(ChatAnthropic, name)
            for name in ("_client", "_async_client", "_client_params")
        ):
            return False
        url = (self.anthropic_api_url or _ANTHROPIC_API_URL).rstrip("/")
        return url == _ANTHROPIC_API_URL or self._base_url_from_gateway

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Return a mapping of secret keys to environment variables."""
        return {
            "anthropic_api_key": "ANTHROPIC_API_KEY",
            "anthropic_auth_token": "ANTHROPIC_AUTH_TOKEN",
            "mcp_servers": "ANTHROPIC_MCP_SERVERS",
        }

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Whether the class is serializable in langchain."""
        return True

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the LangChain object.

        Returns:
            `["langchain", "chat_models", "anthropic"]`
        """
        return ["langchain", "chat_models", "anthropic"]

    @property
    def _identifying_params(self) -> dict[str, Any]:
        """Get the identifying parameters."""
        output_config = dict(self.output_config or {})
        if self.reasoning_effort:
            output_config["effort"] = self.reasoning_effort
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "model_kwargs": self.model_kwargs,
            "streaming": self.streaming,
            "max_retries": self.max_retries,
            "default_request_timeout": (
                self.default_request_timeout.as_dict()
                if isinstance(self.default_request_timeout, anthropic.Timeout)
                else self.default_request_timeout
            ),
            "thinking": self.thinking,
            "output_config": output_config or self.output_config,
        }

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="anthropic",
            ls_model_name=params.get("model", self.model),
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None):
            ls_params["ls_stop"] = ls_stop
        return ls_params

    @model_validator(mode="before")
    @classmethod
    def set_default_max_tokens(cls, values: dict[str, Any]) -> Any:
        """Set default `max_tokens` from model profile with fallback."""
        if values.get("max_tokens") is None:
            model = values.get("model") or values.get("model_name")
            profile = _get_default_model_profile(model) if model else {}
            values["max_tokens"] = profile.get(
                "max_output_tokens", _FALLBACK_MAX_OUTPUT_TOKENS
            )
        return values

    @field_validator("stream_chunk_timeout", mode="after")
    @classmethod
    def _check_stream_chunk_timeout(cls, value: float | None) -> float | None:
        """Fall back to the default for negative values instead of disabling."""
        return _validate_stream_chunk_timeout(value)

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: dict) -> Any:
        """Build model kwargs."""
        all_required_field_names = get_pydantic_field_names(cls)
        return _build_model_kwargs(values, all_required_field_names)

    @model_validator(mode="after")
    def _set_anthropic_version(self) -> Self:
        """Set package version in metadata."""
        self._add_version("langchain-anthropic", __version__)
        return self

    @model_validator(mode="after")
    def _check_custom_clients(self) -> Self:
        """Reject settings a custom client would silently override."""
        for sdk_field, http_field in (
            ("client", "http_client"),
            ("async_client", "http_async_client"),
        ):
            if getattr(self, sdk_field) is not None and (
                getattr(self, http_field) is not None
            ):
                msg = (
                    f"Cannot specify both '{sdk_field}' and '{http_field}'. Pass the "
                    f"HTTP client to the SDK client instead, e.g. "
                    f"anthropic.Anthropic(http_client=...)."
                )
                raise ValueError(msg)
        if self.anthropic_proxy and (self.http_client or self.http_async_client):
            msg = (
                "Cannot specify 'anthropic_proxy' if one of "
                "'http_client'/'http_async_client' is already specified. Configure "
                "the proxy on the client instead. Received:\n"
                f"anthropic_proxy={self.anthropic_proxy!r}\n"
                f"http_client={self.http_client!r}\n"
                f"http_async_client={self.http_async_client!r}"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _set_langsmith_gateway_headers(self) -> Self:
        """Keep `langsmith_gateway` settings for the lazily built clients."""
        if self._langsmith_gateway_headers is None:
            self._langsmith_gateway_headers = _gateway_headers()
        gateway_url = _resolve_gateway_base_url("anthropic")
        self._base_url_from_gateway = gateway_url is not None and (
            (self.anthropic_api_url or "").rstrip("/") == gateway_url.rstrip("/")
        )
        return self

    @model_validator(mode="before")
    @classmethod
    def _resolve_gateway(cls, values: Any) -> Any:
        """Resolve the base URL and API key, applying LangSmith gateway settings.

        An explicit ``base_url``/``api_key`` always wins. Otherwise the base URL
        falls back to ``ANTHROPIC_API_URL``/``ANTHROPIC_BASE_URL``, then the
        LangSmith gateway, then the Anthropic default. The gateway key is
        preferred only when the base URL came from the gateway; for any other
        endpoint the provider key wins, and the gateway key is a candidate only
        when the gateway is enabled.
        """
        if isinstance(values, dict):
            if _langsmith_gateway_active():
                values["anthropic_proxy"] = None
            _apply_gateway_config(
                values,
                cls,
                base_url_field="anthropic_api_url",
                api_key_field="anthropic_api_key",
                provider_path="anthropic",
                base_url_env=["ANTHROPIC_API_URL", "ANTHROPIC_BASE_URL"],
                api_key_env="ANTHROPIC_API_KEY",
                default_base_url=_ANTHROPIC_API_URL,
            )
        return values

    def _resolve_model_profile(self) -> ModelProfile | None:
        return _get_default_model_profile(self.model) or None

    @cached_property
    def _client_params(self) -> dict[str, Any]:
        # Merge User-Agent with user-provided headers (user headers take precedence)
        default_headers = {
            "User-Agent": _USER_AGENT,
            "anthropic-version": "2023-06-01",
        }
        if self.default_headers:
            default_headers.update(self.default_headers)
        default_headers = dict(
            _with_gateway_headers(
                default_headers, self._langsmith_gateway_headers or {}
            )
            or {}
        )

        client_params: dict[str, Any] = {
            "base_url": self.anthropic_api_url,
            "max_retries": self.max_retries,
            "default_headers": default_headers,
        }
        # Forward credentials only when set. An unset api_key must not reach
        # the client as an empty string: the SDK treats any non-None credential
        # argument as explicit, which disables its own resolution (environment
        # variables, profiles, workload identity federation) and shadows a
        # `credentials` provider.
        if api_key := self.anthropic_api_key.get_secret_value():
            client_params["api_key"] = api_key
        if self.anthropic_auth_token is not None:
            client_params["auth_token"] = self.anthropic_auth_token.get_secret_value()
        if self.credentials is not None:
            client_params["credentials"] = self.credentials
        # value <= 0 indicates the param should be ignored. None is a meaningful value
        # for Anthropic client and treated differently than not specifying the param at
        # all.
        timeout = self.default_request_timeout
        if isinstance(timeout, anthropic.Timeout) or timeout is None or timeout > 0:
            client_params["timeout"] = timeout

        return client_params

    def _custom_http_client_params(self, http_client: Any) -> dict[str, Any]:
        """Client params for a user-supplied http client.

        With `timeout` unset, defer to the custom client's own timeout rather than
        overriding it with `None`. Only when that timeout is non-default, though: the
        SDK maps httpx's default to its own `DEFAULT_TIMEOUT`, which turns on its
        "streaming is required" guard for large `max_tokens` on non-streaming calls.
        """
        client_params = self._client_params
        if "default_request_timeout" in self.model_fields_set:
            return client_params
        client_timeout = getattr(http_client, "timeout", None)
        if client_timeout is None or client_timeout in (
            anthropic.Timeout(5.0),  # httpx's default
            anthropic.DEFAULT_TIMEOUT,
        ):
            return client_params
        return {k: v for k, v in client_params.items() if k != "timeout"}

    @cached_property
    def _client(self) -> anthropic.Client:
        if self.client is not None:
            return self.client
        client_params = self._client_params
        if self.http_client is not None:
            return anthropic.Client(
                **self._custom_http_client_params(self.http_client),
                http_client=self.http_client,
            )
        http_client_params = {"base_url": client_params["base_url"]}
        if "timeout" in client_params:
            http_client_params["timeout"] = client_params["timeout"]
        if self.anthropic_proxy:
            http_client_params["anthropic_proxy"] = self.anthropic_proxy
        http_client = _get_default_httpx_client(**http_client_params)
        params = {
            **client_params,
            "http_client": http_client,
        }
        return anthropic.Client(**params)

    @cached_property
    def _async_client(self) -> anthropic.AsyncClient:
        if self.async_client is not None:
            return self.async_client
        client_params = self._client_params
        if self.http_async_client is not None:
            return anthropic.AsyncClient(
                **self._custom_http_client_params(self.http_async_client),
                http_client=self.http_async_client,
            )
        http_client_params = {"base_url": client_params["base_url"]}
        if "timeout" in client_params:
            http_client_params["timeout"] = client_params["timeout"]
        if self.anthropic_proxy:
            http_client_params["anthropic_proxy"] = self.anthropic_proxy
        http_client = _get_default_async_httpx_client(**http_client_params)
        params = {
            **client_params,
            "http_client": http_client,
        }
        return anthropic.AsyncClient(**params)

    def _assert_valid_model_configuration(self, kwargs: Mapping[str, Any]) -> None:
        """Validate resolved request configuration against model-specific invariants."""
        request_config = {**self.model_kwargs, **kwargs}
        thinking = request_config.get("thinking")
        if self.thinking is not None:
            thinking = self.thinking

        output_config = dict(self.output_config or {})
        if self.reasoning_effort:
            output_config["effort"] = self.reasoning_effort
        request_output_config = request_config.get("output_config")
        if isinstance(request_output_config, dict):
            output_config.update(request_output_config)
        effort = request_config.get("effort")
        if effort is None:
            effort = request_config.get("reasoning_effort")
        if effort:
            output_config["effort"] = effort

        is_fable_model = self.model.startswith(("claude-fable-5", "claude-mythos-5-2"))
        is_sonnet_55 = self.model.startswith("claude-sonnet-5-5")
        if is_fable_model or is_sonnet_55:
            top_k = request_config.get("top_k", self.top_k)
            top_p = request_config.get("top_p", self.top_p)
            temperature = request_config.get("temperature", self.temperature)
            if top_k is not None:
                msg = f"`top_k` is not supported for {self.model}."
                raise ValueError(msg)
            if top_p is not None and top_p != 1:
                msg = (
                    f"`top_p` is not supported for {self.model} at non-default values."
                )
                raise ValueError(msg)
            if temperature is not None and temperature != 1:
                msg = (
                    f"`temperature` is not supported for {self.model} at "
                    "non-default values."
                )
                raise ValueError(msg)
            if isinstance(thinking, Mapping) and thinking.get("type") == "disabled":
                msg = (
                    '`thinking={"type": "disabled"}` is not supported for '
                    f"{self.model}; omit `thinking` to use adaptive thinking."
                )
                raise ValueError(msg)

        if (
            (self.model.startswith("claude-opus-5") or is_fable_model or is_sonnet_55)
            and isinstance(thinking, Mapping)
            and thinking.get("type") == "enabled"
        ):
            msg = (
                '`thinking={"type": "enabled", "budget_tokens": ...}` is not '
                f"supported for {self.model}; use adaptive thinking and "
                "`output_config.effort` instead."
            )
            raise ValueError(msg)

        if (
            self.model.startswith("claude-opus-5")
            and isinstance(thinking, Mapping)
            and thinking.get("type") == "disabled"
            and output_config.get("effort") in {"xhigh", "max"}
        ):
            msg = (
                '`thinking={"type": "disabled"}` is not supported for '
                f"{self.model} with "
                f"`output_config.effort={output_config['effort']!r}`; use adaptive "
                "thinking, omit `thinking`, or set effort to `high` or below."
            )
            raise ValueError(msg)

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        """Get the request payload for the Anthropic API."""
        self._assert_valid_model_configuration(kwargs)
        messages = self._convert_input(input_).to_messages()

        for idx, message in enumerate(messages):
            # Translate v1 content
            if (
                isinstance(message, AIMessage)
                and message.response_metadata.get("output_version") == "v1"
            ):
                tcs: list[types.ToolCall] = [
                    {
                        "type": "tool_call",
                        "name": tool_call["name"],
                        "args": tool_call["args"],
                        "id": tool_call.get("id"),
                    }
                    for tool_call in message.tool_calls
                ]
                messages[idx] = message.model_copy(
                    update={
                        "content": _convert_from_v1_to_anthropic(
                            cast(list[types.ContentBlock], message.content),
                            tcs,
                            message.response_metadata.get("model_provider"),
                        )
                    }
                )

        system, formatted_messages = _format_messages(
            messages,
            model=self.model,
            mid_conversation_system_messages=bool(
                (self.profile or {}).get("mid_conversation_system_messages")
            ),
        )
        if isinstance(system, list) and not system:
            # Every block was narrowed away (or the message was empty to begin
            # with). An empty block array carries no instructions, so drop the
            # field rather than sending it. `_format_messages` has already
            # claimed the slot, so a second hoisted system message still errors.
            system = None

        # Only the direct Anthropic API accepts top-level `cache_control`.
        # Subclasses that route through other transports (e.g. Bedrock) expand
        # `cache_control` kwargs into block-level breakpoints, the only form
        # those transports accept.
        if not _is_direct_anthropic_llm_type(getattr(self, "_llm_type", None)):
            cache_control = kwargs.pop("cache_control", None)
            # Empty `formatted_messages` has nothing to attach a breakpoint to;
            # skip silently. The warning below is reserved for the surprising
            # case where messages exist but every candidate block is ineligible.
            if cache_control and formatted_messages:
                code_execution_tool_ids = _collect_code_execution_tool_ids(
                    formatted_messages
                )
                applied = _apply_cache_control_to_last_eligible_block(
                    formatted_messages, cache_control, code_execution_tool_ids
                )
                if not applied:
                    warnings.warn(
                        "`cache_control` kwarg was dropped: no eligible "
                        "content block found (all candidates are "
                        "`code_execution`-related, which Anthropic forbids "
                        "breakpoints on).",
                        UserWarning,
                        stacklevel=2,
                    )

        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": formatted_messages,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "stop_sequences": stop or self.stop_sequences,
            "betas": self.betas,
            "context_management": self.context_management,
            "mcp_servers": self.mcp_servers,
            "container": self.container,
            "user_profile_id": self.user_profile_id,
            "system": system,
            **self.model_kwargs,
            **kwargs,
        }
        if (available_tool_names := _available_tool_names(payload)) is not None:
            payload["messages"] = _drop_unavailable_tool_references(
                payload["messages"], available_tool_names
            )
        # Captured before `self.thinking` is applied below, so a call-time
        # `thinking` kwarg counts as "explicitly set" too.
        thinking_explicitly_set = "thinking" in payload or self.thinking is not None
        if self.thinking is not None:
            payload["thinking"] = self.thinking
        if self.inference_geo is not None:
            payload["inference_geo"] = self.inference_geo
        if self.model.startswith(("claude-fable-5", "claude-mythos-5-2")):
            payload.pop("temperature", None)
            payload.pop("top_k", None)
            payload.pop("top_p", None)

        # Handle output_config and effort parameter
        # Priority: kwarg `effort`/`reasoning_effort` > kwarg `output_config`
        # > self.reasoning_effort > self.output_config
        output_config: dict[str, Any] = {}
        if self.output_config:
            output_config.update(self.output_config)
        reasoning_effort_applied = False
        if self.reasoning_effort:
            output_config["effort"] = self.reasoning_effort
            reasoning_effort_applied = True
        payload_oc = payload.get("output_config")
        if isinstance(payload_oc, dict):
            output_config.update(payload_oc)

        # Neither `reasoning_effort` nor its `effort` alias are Anthropic API
        # fields. Pop them so they never leak through as top-level keys.
        effort_kwarg = payload.pop("effort", None)
        reasoning_effort_kwarg = payload.pop("reasoning_effort", None)
        # `effort` wins if both are set at call time, matching the
        # construction-time alias-resolution precedence (`Field(alias="effort")`).
        reasoning_effort_override = (
            effort_kwarg if effort_kwarg is not None else reasoning_effort_kwarg
        )
        if reasoning_effort_override:
            output_config["effort"] = reasoning_effort_override
            reasoning_effort_applied = True

        if output_config:
            payload["output_config"] = output_config

        # Default adaptive thinking when `reasoning_effort` is set, unless the
        # caller explicitly provided `thinking`. Gated on `xhigh` support: only
        # Opus 4.7+/Sonnet 5 accept the adaptive+summarized `thinking` shape —
        # sending it to an older model (e.g. Opus 4.5, 4.6) is rejected by the
        # API with "adaptive thinking is not supported on this model".
        if (
            reasoning_effort_applied
            and not thinking_explicitly_set
            and "xhigh" in _reasoning_effort_levels(self.profile)
        ):
            payload["thinking"] = {"type": "adaptive", "display": "summarized"}

        if "response_format" in payload:
            # response_format present when using agents.create_agent's ProviderStrategy
            # ---
            # ProviderStrategy converts to OpenAI-style format, which passes kwargs to
            # ChatAnthropic, ending up in our payload
            response_format = payload.pop("response_format")
            if (
                isinstance(response_format, dict)
                and response_format.get("type") == "json_schema"
                and "schema" in response_format.get("json_schema", {})
            ):
                response_format = cast(dict, response_format["json_schema"]["schema"])
            # Convert OpenAI-style response_format to Anthropic's output_config.format
            output_config = payload.setdefault("output_config", {})
            output_config["format"] = _convert_to_anthropic_output_config_format(
                response_format
            )

        # Handle deprecated output_format parameter for backward compatibility
        if "output_format" in payload:
            warnings.warn(
                "The 'output_format' parameter is deprecated and will be removed in "
                "langchain-anthropic 2.0.0. Use 'output_config={\"format\": ...}' "
                "instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            output_config = payload.setdefault("output_config", {})
            output_config["format"] = payload.pop("output_format")

        container = payload.get("container")

        if self.reuse_last_container and not _container_id(container):
            # Reuse the container from the most recent response (code execution)
            for message in reversed(messages):
                if (
                    isinstance(message, AIMessage)
                    and isinstance(
                        last_container := message.response_metadata.get("container"),
                        dict,
                    )
                    and (container_id := last_container.get("id"))
                ):
                    payload["container"] = (
                        {**container, "id": container_id}
                        if isinstance(container, dict)
                        else container_id
                    )
                    break

        if (
            isinstance(container, dict)
            and container.get("skills")
            and not any(
                isinstance(tool, dict)
                and str(tool.get("type", "")).startswith("code_execution")
                for tool in (payload.get("tools") or [])
            )
        ):
            warnings.warn(
                "Skills require a code execution tool to be bound, e.g. "
                '`bind_tools([{"type": "code_execution_20260521", '
                '"name": "code_execution"}])`.',
                UserWarning,
                stacklevel=2,
            )

        # Note: Beta headers are no longer required for structured outputs
        # (output_config.format or strict tool use) as they are now generally available
        if "tools" in payload and isinstance(payload["tools"], list):
            # Auto-append required betas for specific tool types and input_examples
            has_input_examples = False
            for tool in payload["tools"]:
                if isinstance(tool, dict):
                    tool_type = tool.get("type")
                    if tool_type and tool_type in _TOOL_TYPE_TO_BETA:
                        required_beta = _TOOL_TYPE_TO_BETA[tool_type]
                        if payload["betas"]:
                            if required_beta not in payload["betas"]:
                                payload["betas"] = [
                                    *payload["betas"],
                                    required_beta,
                                ]
                        else:
                            payload["betas"] = [required_beta]
                    # Check for input_examples
                    if tool.get("input_examples"):
                        has_input_examples = True

            # Auto-append header for input_examples
            if has_input_examples:
                required_beta = "advanced-tool-use-2025-11-20"
                if payload["betas"]:
                    if required_beta not in payload["betas"]:
                        payload["betas"] = [*payload["betas"], required_beta]
                else:
                    payload["betas"] = [required_beta]

        # Auto-append required beta for mcp_servers
        if payload.get("mcp_servers"):
            required_beta = "mcp-client-2025-11-20"
            if payload["betas"]:
                # Append to existing betas if not already present
                if required_beta not in payload["betas"]:
                    payload["betas"] = [*payload["betas"], required_beta]
            else:
                payload["betas"] = [required_beta]

        # Auto-append required beta for task_budget
        resolved_oc = payload.get("output_config")
        if isinstance(resolved_oc, dict) and resolved_oc.get("task_budget"):
            required_beta = "task-budgets-2026-03-13"
            if payload.get("betas"):
                if required_beta not in payload["betas"]:
                    payload["betas"] = [*payload["betas"], required_beta]
            else:
                payload["betas"] = [required_beta]

        # Auto-append required beta for the `updates` thinking display mode
        thinking = payload.get("thinking")
        if isinstance(thinking, dict) and thinking.get("display") == "updates":
            required_beta = "thinking-display-updates-2026-08-18"
            if payload.get("betas"):
                if required_beta not in payload["betas"]:
                    payload["betas"] = [*payload["betas"], required_beta]
            else:
                payload["betas"] = [required_beta]

        system_contents = [
            message.get("content")
            for message in (payload.get("messages") or [])
            if message.get("role") == "system"
        ]
        has_tool_change = any(_has_tool_change_block(c) for c in system_contents)
        has_inline_definition = any(
            _has_inline_tool_definition(c) for c in system_contents
        )
        explicit_betas = payload.get("betas") or []
        tool_change_beta = (
            _INLINE_TOOLS_BETA
            if has_inline_definition
            else (
                _MID_CONVERSATION_TOOL_CHANGES_BETA
                if has_tool_change and _INLINE_TOOLS_BETA not in explicit_betas
                else None
            )
        )
        if tool_change_beta and tool_change_beta not in explicit_betas:
            payload["betas"] = [*explicit_betas, tool_change_beta]

        # Auto-append required beta for user_profile_id
        if payload.get("user_profile_id"):
            required_beta = "user-profiles-2026-03-24"
            if payload.get("betas"):
                if required_beta not in payload["betas"]:
                    payload["betas"] = [*payload["betas"], required_beta]
            else:
                payload["betas"] = [required_beta]

        return _route_unsupported_sampling_params(
            self._filter_gateway_headers(
                {k: v for k, v in payload.items() if v is not None}
            )
        )

    def _filter_gateway_headers(self, params: dict[str, Any]) -> dict[str, Any]:
        if self._langsmith_gateway_headers and isinstance(
            params.get("extra_headers"), Mapping
        ):
            protected = {name.lower() for name in self._langsmith_gateway_headers}
            params["extra_headers"] = {
                name: value
                for name, value in params["extra_headers"].items()
                if name.lower() not in protected
            }
        return params

    def _create(self, payload: dict) -> Any:
        try:
            if "betas" in payload:
                return self._client.beta.messages.with_raw_response.create(**payload)
            return self._client.messages.with_raw_response.create(**payload)
        except TypeError as e:
            _raise_if_authentication_error(e)
            raise

    async def _acreate(self, payload: dict) -> Any:
        try:
            if "betas" in payload:
                return await self._async_client.beta.messages.with_raw_response.create(
                    **payload
                )
            return await self._async_client.messages.with_raw_response.create(**payload)
        except TypeError as e:
            _raise_if_authentication_error(e)
            raise

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        if stream_usage is None:
            stream_usage = self.stream_usage
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            raw_response = self._create(payload)
            base_generation_info: dict[str, Any] = {}
            if self._uses_gateway:
                _add_gateway_metadata(base_generation_info, raw_response)
            stream = raw_response.parse()
            coerce_content_to_string = (
                not _tools_in_params(payload)
                and not _documents_in_params(payload)
                and not _thinking_in_params(payload)
                and not self.model.startswith(("claude-fable-5", "claude-mythos-5-2"))
                and not _compact_in_params(payload)
            )
            block_start_event = None
            is_first_chunk = True
            for event in stream:
                msg, block_start_event = self._make_message_chunk_from_anthropic_event(
                    event,
                    stream_usage=stream_usage,
                    coerce_content_to_string=coerce_content_to_string,
                    block_start_event=block_start_event,
                )
                if msg is not None:
                    chunk = ChatGenerationChunk(
                        message=msg,
                        generation_info=base_generation_info
                        if is_first_chunk
                        else None,
                    )
                    is_first_chunk = False
                    if run_manager:
                        run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    yield chunk
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)
        except anthropic.APIError as e:
            _handle_anthropic_api_error(e)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        *,
        stream_usage: bool | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        if stream_usage is None:
            stream_usage = self.stream_usage
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            raw_response = await _await_stream_open(
                self._acreate(payload),
                self.stream_chunk_timeout,
                model_name=self.model,
            )
            base_generation_info: dict[str, Any] = {}
            if self._uses_gateway:
                _add_gateway_metadata(base_generation_info, raw_response)
            stream = await _aparse(raw_response)
            if self.stream_chunk_timeout:
                stream = _astream_with_chunk_timeout(
                    stream,
                    self.stream_chunk_timeout,
                    model_name=self.model,
                    last_activity=_track_sse_activity(stream),
                )
            coerce_content_to_string = (
                not _tools_in_params(payload)
                and not _documents_in_params(payload)
                and not _thinking_in_params(payload)
                and not self.model.startswith(("claude-fable-5", "claude-mythos-5-2"))
                and not _compact_in_params(payload)
            )
            block_start_event = None
            is_first_chunk = True
            async for event in stream:
                msg, block_start_event = self._make_message_chunk_from_anthropic_event(
                    event,
                    stream_usage=stream_usage,
                    coerce_content_to_string=coerce_content_to_string,
                    block_start_event=block_start_event,
                )
                if msg is not None:
                    chunk = ChatGenerationChunk(
                        message=msg,
                        generation_info=base_generation_info
                        if is_first_chunk
                        else None,
                    )
                    is_first_chunk = False
                    if run_manager:
                        await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
                    yield chunk
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)
        except anthropic.APIError as e:
            _handle_anthropic_api_error(e)

    def _make_message_chunk_from_anthropic_event(
        self,
        event: anthropic.types.RawMessageStreamEvent,
        *,
        stream_usage: bool = True,
        coerce_content_to_string: bool,
        block_start_event: anthropic.types.RawMessageStreamEvent | None = None,
    ) -> tuple[AIMessageChunk | None, anthropic.types.RawMessageStreamEvent | None]:
        """Convert Anthropic streaming event to `AIMessageChunk`.

        Args:
            event: Raw streaming event from Anthropic SDK
            stream_usage: Whether to include usage metadata in the output chunks.
            coerce_content_to_string: Whether to convert structured content to plain
                text strings.

                When `True`, only text content is preserved; when `False`, structured
                content like tool calls and citations are maintained.
            block_start_event: Previous content block start event, used for tracking
                tool use blocks and maintaining context across related events.

        Returns:
            Tuple with
                - `AIMessageChunk`: Converted message chunk with appropriate content and
                    metadata, or `None` if the event doesn't produce a chunk
                - `RawMessageStreamEvent`: Updated `block_start_event` for tracking
                    content blocks across sequential events, or `None` if not applicable

        Note:
            Not all Anthropic events result in message chunks. Events like internal
            state changes return `None` for the message chunk while potentially
            updating the `block_start_event` for context tracking.
        """
        message_chunk: AIMessageChunk | None = None
        # Reference: Anthropic SDK streaming implementation
        # https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/lib/streaming/_messages.py  # noqa: E501
        if event.type == "message_start" and stream_usage:
            # Capture model name, but don't include usage_metadata yet
            # as it will be properly reported in message_delta with complete info
            if hasattr(event.message, "model"):
                response_metadata: dict[str, Any] = {"model_name": event.message.model}
            else:
                response_metadata = {}

            message_chunk = AIMessageChunk(
                content="" if coerce_content_to_string else [],
                response_metadata=response_metadata,
            )

        elif (
            event.type == "content_block_start"
            and event.content_block is not None
            and (
                "tool_result" in event.content_block.type
                or "tool_use" in event.content_block.type
                or "document" in event.content_block.type
                or "redacted_thinking" in event.content_block.type
            )
        ):
            if coerce_content_to_string:
                warnings.warn("Received unexpected tool content block.", stacklevel=2)

            content_block = event.content_block.model_dump()
            if event.content_block.type == "advisor_tool_result":
                content_block = {
                    key: content_block[key]
                    for key in ("type", "tool_use_id", "content", "cache_control")
                    if key in content_block
                }
            if "caller" in content_block and content_block["caller"] is None:
                content_block.pop("caller")
            content_block["index"] = event.index
            if event.content_block.type == "tool_use":
                if (
                    parsed_args := getattr(event.content_block, "input", None)
                ) and isinstance(parsed_args, dict):
                    # In some cases parsed args are represented in start event, with no
                    # following input_json_delta events
                    args = json.dumps(parsed_args)
                else:
                    args = ""
                tool_call_chunk = create_tool_call_chunk(
                    index=event.index,
                    id=event.content_block.id,
                    name=event.content_block.name,
                    args=args,
                )
                tool_call_chunks = [tool_call_chunk]
            else:
                tool_call_chunks = []
            message_chunk = AIMessageChunk(
                content=[content_block],
                tool_call_chunks=tool_call_chunks,
            )
            block_start_event = event

        elif (
            event.type == "content_block_start"
            and event.content_block is not None
            and event.content_block.type in ("text", "thinking")
        ):
            # Anthropic can place the opening content of a text or thinking block
            # directly on the `content_block_start` event instead of in a
            # following delta. This is common for the assistant turn that follows
            # a tool result. Emit that initial content here so it is not dropped
            # from the aggregated message. The deltas that follow are emitted as
            # separate chunks sharing this block's `index`; chunk addition
            # (`AIMessageChunk.__add__`) later coalesces them into one block.
            block_start_event = event
            if event.content_block.type == "text":
                text = getattr(event.content_block, "text", "") or ""
                if text:
                    if coerce_content_to_string:
                        message_chunk = AIMessageChunk(content=text)
                    else:
                        content_block = event.content_block.model_dump()
                        content_block["index"] = event.index
                        if content_block.get("citations") is None:
                            content_block.pop("citations", None)
                        message_chunk = AIMessageChunk(content=[content_block])
            else:  # thinking
                # Emitted even when empty: under `display: "omitted"` no thinking
                # text streams, so this start is the first sign of reasoning.
                content_block = event.content_block.model_dump()
                if not content_block.get("signature"):
                    content_block.pop("signature", None)
                content_block["index"] = event.index
                content_block["type"] = "thinking"
                message_chunk = AIMessageChunk(content=[content_block])

        # Process incremental content updates
        elif event.type == "content_block_delta":
            # Text and citation deltas (incremental text content)
            if event.delta.type in ("text_delta", "citations_delta"):
                if coerce_content_to_string and hasattr(event.delta, "text"):
                    text = getattr(event.delta, "text", "")
                    message_chunk = AIMessageChunk(content=text)
                else:
                    content_block = event.delta.model_dump()
                    content_block["index"] = event.index

                    # All citation deltas are part of a text block
                    content_block["type"] = "text"
                    if "citation" in content_block:
                        # Assign citations to a list if present
                        content_block["citations"] = [content_block.pop("citation")]
                    message_chunk = AIMessageChunk(content=[content_block])

            # Reasoning
            elif event.delta.type in {"thinking_delta", "signature_delta"}:
                content_block = event.delta.model_dump()
                content_block["index"] = event.index
                content_block["type"] = "thinking"
                if event.delta.type == "signature_delta":
                    content_block.setdefault("thinking", "")
                message_chunk = AIMessageChunk(content=[content_block])

            # Tool input JSON (streaming tool arguments)
            elif event.delta.type == "input_json_delta":
                content_block = event.delta.model_dump()
                content_block["index"] = event.index
                start_event_block = (
                    getattr(block_start_event, "content_block", None)
                    if block_start_event
                    else None
                )
                if (
                    start_event_block is not None
                    and getattr(start_event_block, "type", None) == "tool_use"
                ):
                    tool_call_chunk = create_tool_call_chunk(
                        index=event.index,
                        id=None,
                        name=None,
                        args=event.delta.partial_json,
                    )
                    tool_call_chunks = [tool_call_chunk]
                else:
                    tool_call_chunks = []
                message_chunk = AIMessageChunk(
                    content=[content_block],
                    tool_call_chunks=tool_call_chunks,
                )

            # Compaction block
            elif event.delta.type == "compaction_delta":
                content_block = event.delta.model_dump()
                content_block["index"] = event.index
                content_block["type"] = "compaction"
                if (
                    "encrypted_content" in content_block
                    and content_block["encrypted_content"] is None
                ):
                    content_block.pop("encrypted_content")
                message_chunk = AIMessageChunk(content=[content_block])

        # Process final usage metadata and completion info
        elif event.type == "message_delta":
            usage_metadata = (
                _create_usage_metadata(event.usage) if stream_usage else None
            )
            response_metadata = {
                "stop_reason": event.delta.stop_reason,
                "stop_sequence": event.delta.stop_sequence,
                **_finish_reason_fields(event.delta.stop_reason),
            }
            if stop_details := event.delta.model_dump().get("stop_details"):
                response_metadata["stop_details"] = stop_details
            if context_management := getattr(event, "context_management", None):
                response_metadata["context_management"] = (
                    context_management.model_dump()
                )
            message_delta = getattr(event, "delta", None)
            if message_delta and (
                container := getattr(message_delta, "container", None)
            ):
                response_metadata["container"] = container.model_dump(mode="json")
            message_chunk = AIMessageChunk(
                content="" if coerce_content_to_string else [],
                usage_metadata=usage_metadata,
                response_metadata=response_metadata,
            )
            if message_chunk.response_metadata.get("stop_reason"):
                # Mark final Anthropic stream chunk
                message_chunk.chunk_position = "last"
        # Unhandled event types (e.g., `content_block_stop`, `ping` events)
        # https://platform.claude.com/docs/en/build-with-claude/streaming#other-events
        else:
            pass

        if message_chunk:
            message_chunk.response_metadata["model_provider"] = "anthropic"
        return message_chunk, block_start_event

    def _format_output(
        self,
        data: Any,
        *,
        generation_info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Format the output from the Anthropic API to LC."""
        data_dict = data.model_dump()
        content = data_dict["content"]

        # Remove citations if they are None - introduced in anthropic sdk 0.45
        for block in content:
            if isinstance(block, dict):
                if "citations" in block and block["citations"] is None:
                    block.pop("citations")
                if "caller" in block and block["caller"] is None:
                    block.pop("caller")
                if "encrypted_content" in block and block["encrypted_content"] is None:
                    block.pop("encrypted_content")
                if (
                    block.get("type") == "thinking"
                    and "text" in block
                    and block["text"] is None
                ):
                    block.pop("text")

        llm_output = {
            k: v for k, v in data_dict.items() if k not in ("content", "role", "type")
        }
        if (
            (container := llm_output.get("container"))
            and isinstance(container, dict)
            and (expires_at := container.get("expires_at"))
            and isinstance(expires_at, datetime.datetime)
        ):
            # TODO: dump all `data` with `mode="json"`
            llm_output["container"]["expires_at"] = expires_at.isoformat()
        response_metadata: dict[str, Any] = {
            "model_provider": "anthropic",
            **_finish_reason_fields(llm_output.get("stop_reason")),
        }
        if llm_output.get("stop_reason") == "refusal":
            # Needed on the message itself so `output_version="v1"` content, which
            # is built before `llm_output` is merged, includes the refusal block.
            response_metadata["stop_reason"] = "refusal"
            if stop_details := llm_output.get("stop_details"):
                response_metadata["stop_details"] = stop_details
        if "model" in llm_output and "model_name" not in llm_output:
            llm_output["model_name"] = llm_output["model"]
        if (
            len(content) == 1
            and content[0]["type"] == "text"
            and not content[0].get("citations")
        ):
            msg = AIMessage(
                content=content[0]["text"], response_metadata=response_metadata
            )
        elif any(block["type"] == "tool_use" for block in content):
            tool_calls = extract_tool_calls(content)
            msg = AIMessage(
                content=content,
                tool_calls=tool_calls,
                response_metadata=response_metadata,
            )
        else:
            msg = AIMessage(content=content, response_metadata=response_metadata)
        msg.usage_metadata = _create_usage_metadata(data.usage)
        return ChatResult(
            generations=[
                ChatGeneration(message=msg, generation_info=generation_info or None)
            ],
            llm_output=llm_output,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            raw_response = self._create(payload)
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)
        except anthropic.APIError as e:
            _handle_anthropic_api_error(e)
        generation_info: dict[str, Any] = {}
        if self._uses_gateway:
            _add_gateway_metadata(generation_info, raw_response)
        return self._format_output(
            raw_response.parse(), generation_info=generation_info, **kwargs
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        try:
            raw_response = await self._acreate(payload)
        except anthropic.BadRequestError as e:
            _handle_anthropic_bad_request(e)
        except anthropic.APIError as e:
            _handle_anthropic_api_error(e)
        generation_info: dict[str, Any] = {}
        if self._uses_gateway:
            _add_gateway_metadata(generation_info, raw_response)
        return self._format_output(
            await _aparse(raw_response), generation_info=generation_info, **kwargs
        )

    def _get_llm_for_structured_output_when_thinking_is_enabled(
        self,
        schema: dict | type,
        formatted_tool: AnthropicTool,
    ) -> Runnable[LanguageModelInput, BaseMessage]:
        thinking_admonition = (
            "You are attempting to use structured output via forced tool calling, "
            "which is not supported when `thinking` is enabled or on "
            f"{self.model}. This method will raise an OutputParserException if tool "
            "calls are not generated. Consider `method='json_schema'`, disabling "
            "`thinking` where supported, or adjusting your prompt to ensure the "
            "tool is called."
        )
        warnings.warn(thinking_admonition, stacklevel=2)
        llm = self.bind_tools(
            [schema],
            # We don't specify tool_choice here since the API will reject attempts to
            # force tool calls when thinking=true
            ls_structured_output_format={
                "kwargs": {"method": "function_calling"},
                "schema": formatted_tool,
            },
        )

        def _raise_if_no_tool_calls(message: AIMessage) -> AIMessage:
            refused = message.response_metadata.get("stop_reason") == "refusal"
            if not message.tool_calls and not refused:
                raise OutputParserException(thinking_admonition)
            return message

        return llm | _raise_if_no_tool_calls

    def bind_tools(
        self,
        tools: Sequence[Mapping[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: dict[str, str] | str | None = None,
        parallel_tool_calls: bool | None = None,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        r"""Bind tool-like objects to `ChatAnthropic`.

        Args:
            tools: A list of tool definitions to bind to this chat model.

                Supports Anthropic format tool schemas and any tool definition handled
                by [`convert_to_openai_tool`][langchain_core.utils.function_calling.convert_to_openai_tool].
            tool_choice: Which tool to require the model to call. Options are:

                - Name of the tool as a string or as dict `{"type": "tool", "name": "<<tool_name>>"}`: calls corresponding tool
                - `'auto'`, `{"type: "auto"}`, or `None`: automatically selects a tool (including no tool)
                - `'any'` or `{"type: "any"}`: force at least one tool to be called
            parallel_tool_calls: Set to `False` to disable parallel tool use.

                Defaults to `None` (no specification, which allows parallel tool use).

                !!! version-added "Added in `langchain-anthropic` 0.3.2"
            strict: If `True`, Claude's schema adherence is applied to tool calls.

                See the [docs](https://docs.langchain.com/oss/python/integrations/chat/anthropic#strict-tool-use) for more info.
            kwargs: Any additional parameters are passed directly to `bind`.

        Raises:
            ValueError: If every tool in `tools` was dropped for using top-level
                schema composition, leaving the model with no callable tool.
            ValueError: If `tool_choice` forces tool use (a specific tool, or
                `'any'`) while any tool was dropped, since the forced tool may be
                unreachable. Does not apply when `thinking` is enabled, as the
                forced choice is discarded before the request is sent.
            ValueError: If `tool_choice` is neither a `dict`, a `str`, nor `None`.

        Example:
            ```python
            from langchain_anthropic import ChatAnthropic
            from pydantic import BaseModel, Field


            class GetWeather(BaseModel):
                '''Get the current weather in a given location'''

                location: str = Field(..., description="The city and state, e.g. San Francisco, CA")


            class GetPrice(BaseModel):
                '''Get the price of a specific product.'''

                product: str = Field(..., description="The product to look up.")


            model = ChatAnthropic(model="claude-sonnet-5-5")
            model_with_tools = model.bind_tools([GetWeather, GetPrice])
            model_with_tools.invoke(
                "What is the weather like in San Francisco",
            )
            # -> AIMessage(
            #     content=[
            #         {'type': 'thinking', 'thinking': '', 'signature': '...'},
            #         {'type': 'tool_use', 'id': 'toolu_01SCgExKzQ7eqSkMHfygvYuu', 'name': 'GetWeather', 'input': {'location': 'San Francisco, CA'}}
            #     ],
            #     response_metadata={'id': 'msg_01GM3zQtoFv8jGQMW7abLnhi', 'model': 'claude-sonnet-5-5', 'stop_reason': 'tool_use', 'stop_sequence': None, 'usage': {'input_tokens': 487, 'output_tokens': 145}},
            #     id='run-87b1331e-9251-4a68-acef-f0a018b639cc-0'
            # )
            ```
        """  # noqa: E501
        # Allows built-in tools either by their:
        # - Raw `dict` format
        # - Extracting extras["provider_tool_definition"] if provided on a BaseTool
        formatted_tools: list[Mapping[str, Any]] = [
            tool
            if _is_builtin_tool(tool)
            else convert_to_anthropic_tool(tool, strict=strict)
            for tool in tools
        ]
        formatted_tools, dropped_tool_names = _drop_unsupported_root_composition_tools(
            formatted_tools
        )

        # Dropping salvages a request when usable tools remain. If every tool was
        # dropped there is nothing to salvage: the caller asked for a model with
        # tools and would get one that cannot call any, so fail loudly instead of
        # letting it surface later as a tool call that never happens.
        if tools and not formatted_tools:
            msg = (
                f"All {len(tools)} bound tool(s) use a top-level "
                f"{'/'.join(_TOP_LEVEL_SCHEMA_COMPOSITION_KEYS)} in their "
                f"input_schema, which the Anthropic API rejects: "
                f"{sorted(dropped_tool_names)}. No tool is left for the model to "
                "call. If you control the schema, move the combinator under "
                "`properties`; for structured output, `with_structured_output(..., "
                "method='json_schema')` accepts these schemas directly. Otherwise "
                "these tools cannot be used with Anthropic -- bind a subset that "
                "excludes them, or raise it with the tool's author."
            )
            raise ValueError(msg)

        # Reconcile tool_choice with the filtered list: forcing a tool that was
        # dropped, or forcing tool use at all when the set the caller depends on
        # has silently shrunk, still produces a 400 or a stuck agent loop.
        if tool_choice and dropped_tool_names:
            choice_type: str | None = None
            choice_name: str | None = None
            if isinstance(tool_choice, dict):
                choice_type = tool_choice.get("type")
                choice_name = tool_choice.get("name")
            elif isinstance(tool_choice, str):
                if tool_choice in ("any", "auto"):
                    choice_type = tool_choice
                else:
                    choice_type, choice_name = "tool", tool_choice
            # Thinking discards forced choices before the request is sent, so
            # they need not refer to a tool that remains after filtering.
            thinking_discards_forced_choice = (
                self.thinking is not None
                and self.thinking.get("type") in ("enabled", "adaptive")
                and choice_type in ("any", "tool")
            )
            if not thinking_discards_forced_choice:
                if choice_type == "tool" and choice_name in dropped_tool_names:
                    msg = (
                        f"tool_choice forces {choice_name!r}, but that tool was "
                        "dropped because its input_schema uses a top-level "
                        f"{'/'.join(_TOP_LEVEL_SCHEMA_COMPOSITION_KEYS)}, which "
                        "the Anthropic API rejects. Stop forcing it, or -- if you "
                        "control the schema -- move the combinator under "
                        "`properties`. For structured output, "
                        "`with_structured_output(..., method='json_schema')` "
                        "accepts these schemas directly."
                    )
                    raise ValueError(msg)
                if choice_type == "any":
                    # Forcing tool use means the caller depends on a specific
                    # reachable tool set, so losing any member of it is fatal --
                    # not just losing all of them.
                    msg = (
                        "tool_choice='any' forces the model to call a tool, but "
                        f"{sorted(dropped_tool_names)} were dropped because their "
                        "input_schema uses a top-level "
                        f"{'/'.join(_TOP_LEVEL_SCHEMA_COMPOSITION_KEYS)}, which "
                        "the Anthropic API rejects, so the model can no longer "
                        "call them. Use tool_choice='auto' to proceed with the "
                        "remaining tools, or -- if you control the schema -- move "
                        "the combinator under `properties`."
                    )
                    raise ValueError(msg)

        if not tool_choice:
            pass
        elif isinstance(tool_choice, dict):
            kwargs["tool_choice"] = tool_choice.copy()
        elif isinstance(tool_choice, str) and tool_choice in ("any", "auto"):
            kwargs["tool_choice"] = {"type": tool_choice}
        elif isinstance(tool_choice, str):
            kwargs["tool_choice"] = {"type": "tool", "name": tool_choice}
        else:
            msg = (
                f"Unrecognized 'tool_choice' type {tool_choice=}. Expected dict, "
                f"str, or None."
            )
            raise ValueError(
                msg,
            )

        # Anthropic API rejects forced tool use when thinking is enabled:
        # "Thinking may not be enabled when tool_choice forces tool use."
        # Drop forced tool_choice and warn, matching the behavior in
        # _get_llm_for_structured_output_when_thinking_is_enabled.
        if (
            self.thinking is not None
            and self.thinking.get("type") in ("enabled", "adaptive")
            and "tool_choice" in kwargs
            and kwargs["tool_choice"].get("type") in ("any", "tool")
        ):
            warnings.warn(
                "tool_choice is forced but thinking is enabled. The Anthropic "
                "API does not support forced tool use with thinking. "
                "Dropping tool_choice to avoid an API error. Tool calls are "
                "not guaranteed. Consider disabling thinking or adjusting "
                "your prompt to ensure the tool is called.",
                stacklevel=2,
            )
            del kwargs["tool_choice"]

        if parallel_tool_calls is not None:
            disable_parallel_tool_use = not parallel_tool_calls
            if "tool_choice" in kwargs:
                kwargs["tool_choice"]["disable_parallel_tool_use"] = (
                    disable_parallel_tool_use
                )
            else:
                kwargs["tool_choice"] = {
                    "type": "auto",
                    "disable_parallel_tool_use": disable_parallel_tool_use,
                }

        return self.bind(tools=formatted_tools, **kwargs)

    def with_structured_output(
        self,
        schema: dict | type,
        *,
        include_raw: bool = False,
        method: Literal["function_calling", "json_schema"] = "function_calling",
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict | BaseModel]:
        """Model wrapper that returns outputs formatted to match the given schema.

        See the [LangChain docs](https://docs.langchain.com/oss/python/integrations/chat/anthropic#structured-output)
        for more details and examples.

        Args:
            schema: The output schema. Can be passed in as:

                - An Anthropic tool schema,
                - An OpenAI function/tool schema,
                - A JSON Schema,
                - A `TypedDict` class,
                - Or a Pydantic class.

                If `schema` is a Pydantic class then the model output will be a
                Pydantic instance of that class, and the model-generated fields will be
                validated by the Pydantic class. Otherwise the model output will be a
                dict and will not be validated.

                See `langchain_core.utils.function_calling.convert_to_openai_tool` for
                more on how to properly specify types and descriptions of schema fields
                when specifying a Pydantic or `TypedDict` class.
            include_raw:
                If `False` then only the parsed structured output is returned.

                If an error occurs during model output parsing it will be raised.

                If `True` then both the raw model response (a `BaseMessage`) and the
                parsed model response will be returned.

                If an error occurs during output parsing it will be caught and returned
                as well.

                The final output is always a `dict` with keys `'raw'`, `'parsed'`, and
                `'parsing_error'`.

                If the model refuses, `ModelRefusalError` is raised, or returned as
                `'parsing_error'` when `include_raw` is `True`.
            method: The structured output method to use. Options are:

                - `'function_calling'` (default): Use forced tool calling to get
                    structured output. When `thinking` is enabled, or on models
                    that don't support forced tool use (Claude Opus 5.5, Claude
                    Fable 5.1, Claude Sonnet 5.5), the tool call isn't forced,
                    and a missing tool call raises `OutputParserException`
                    (`ModelRefusalError` if the model refused).
                - `'json_schema'`: Use Claude's dedicated
                    [structured output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
                    feature.

            kwargs: Additional keyword arguments are ignored.

        Returns:
            A `Runnable` that takes same inputs as a
                `langchain_core.language_models.chat.BaseChatModel`.

                If `include_raw` is `False` and `schema` is a Pydantic class, `Runnable`
                outputs an instance of `schema` (i.e., a Pydantic object). Otherwise, if
                `include_raw` is `False` then `Runnable` outputs a `dict`.

                If `include_raw` is `True`, then `Runnable` outputs a `dict` with keys:

                - `'raw'`: `BaseMessage`
                - `'parsed'`: `None` if there was a parsing error, otherwise the type
                    depends on the `schema` as described above.
                - `'parsing_error'`: `BaseException | None`

        Example:
            ```python hl_lines="13"
            from langchain_anthropic import ChatAnthropic
            from pydantic import BaseModel, Field

            model = ChatAnthropic(model="claude-sonnet-5-5")

            class Movie(BaseModel):
                \"\"\"A movie with details.\"\"\"
                title: str = Field(..., description="The title of the movie")
                year: int = Field(..., description="The year the movie was released")
                director: str = Field(..., description="The director of the movie")
                rating: float = Field(..., description="The movie's rating out of 10")

            model_with_structure = model.with_structured_output(Movie, method="json_schema")
            response = model_with_structure.invoke("Provide details about the movie Inception")
            print(response)
            # -> Movie(title="Inception", year=2010, director="Christopher Nolan", rating=8.8)
            ```
        """  # noqa: E501
        if method == "json_mode":
            warning_message = (
                "Unrecognized structured output method 'json_mode'. Defaulting to "
                "'json_schema' method."
            )
            warnings.warn(warning_message, stacklevel=2)
            method = "json_schema"

        # TODO: make `method="json_schema"` the default in a future release.
        if method == "function_calling":
            formatted_tool = cast(AnthropicTool, convert_to_anthropic_tool(schema))
            # The result of convert_to_anthropic_tool for 'method=function_calling' will
            # always be an AnthropicTool
            tool_name = formatted_tool["name"]
            if (
                self.thinking is not None
                and self.thinking.get("type") in ("enabled", "adaptive")
            ) or not _supports_forced_tool_choice(self.model):
                llm = self._get_llm_for_structured_output_when_thinking_is_enabled(
                    schema,
                    formatted_tool,
                )
            else:
                llm = self.bind_tools(
                    [schema],
                    tool_choice=tool_name,  # Force tool call
                    ls_structured_output_format={
                        "kwargs": {"method": "function_calling"},
                        "schema": formatted_tool,
                    },
                )

            if isinstance(schema, type) and is_basemodel_subclass(schema):
                output_parser: OutputParserLike = PydanticToolsParser(
                    tools=[schema],
                    first_tool_only=True,
                )
            else:
                output_parser = JsonOutputKeyToolsParser(
                    key_name=tool_name,
                    first_tool_only=True,
                )
        elif method == "json_schema":
            llm = self.bind(
                output_config={
                    "format": _convert_to_anthropic_output_config_format(schema)
                },
                ls_structured_output_format={
                    "kwargs": {"method": "json_schema"},
                    "schema": convert_to_openai_tool(schema),
                },
            )
            if isinstance(schema, type) and is_basemodel_subclass(schema):
                output_parser = PydanticOutputParser(pydantic_object=schema)
            else:
                output_parser = JsonOutputParser()
        else:
            error_message = (
                f"Unrecognized structured output method '{method}'. "
                f"Expected 'function_calling' or 'json_schema'."
            )
            raise ValueError(error_message)

        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser,
                parsing_error=lambda _: None,
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none],
                exception_key="parsing_error",
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        return llm | output_parser

    def get_num_tokens_from_messages(
        self,
        messages: list[BaseMessage],
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool] | None = None,
        **kwargs: Any,
    ) -> int:
        """Count tokens in a sequence of input messages.

        This uses Anthropic's official [token counting API](https://platform.claude.com/docs/en/build-with-claude/token-counting).

        Args:
            messages: The message inputs to tokenize.
            tools: If provided, sequence of `dict`, `BaseModel`, function, or `BaseTool`
                objects to be converted to tool schemas.
            kwargs: Additional keyword arguments are passed to the Anthropic
                `messages.count_tokens` method.

        ???+ example "Basic usage"

            ```python
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage, SystemMessage

            model = ChatAnthropic(model="claude-sonnet-5-5")

            messages = [
                SystemMessage(content="You are a scientist"),
                HumanMessage(content="Hello, Claude"),
            ]
            model.get_num_tokens_from_messages(messages)
            ```

            ```txt
            14
            ```

        ??? example "Pass tool schemas"

            ```python
            from langchain_anthropic import ChatAnthropic
            from langchain_core.messages import HumanMessage
            from langchain_core.tools import tool

            model = ChatAnthropic(model="claude-sonnet-5-5")

            @tool(parse_docstring=True)
            def get_weather(location: str) -> str:
                \"\"\"Get the current weather in a given location

                Args:
                    location: The city and state, e.g. San Francisco, CA
                \"\"\"
                return "Sunny"

            messages = [
                HumanMessage(content="What's the weather like in San Francisco?"),
            ]
            model.get_num_tokens_from_messages(messages, tools=[get_weather])
            ```

            ```txt
            403
            ```
        """  # noqa: D214
        formatted_system, formatted_messages = _format_messages(
            messages,
            model=self.model,
            mid_conversation_system_messages=bool(
                (self.profile or {}).get("mid_conversation_system_messages")
            ),
        )
        if formatted_system is not None:
            kwargs["system"] = formatted_system
        if tools:
            # Filter the same schemas `bind_tools` drops, so counting tokens and
            # sending a request agree on which tools the API will accept.
            kwargs["tools"], _ = _drop_unsupported_root_composition_tools(
                [convert_to_anthropic_tool(tool) for tool in tools]
            )
        if self.context_management is not None:
            kwargs["context_management"] = self.context_management
        if (
            available_tool_names := _available_tool_names(
                {**kwargs, "messages": formatted_messages}
            )
        ) is not None:
            formatted_messages = _drop_unavailable_tool_references(
                formatted_messages, available_tool_names
            )

        kwargs = self._filter_gateway_headers(kwargs)
        if self.betas is not None:
            beta_response = self._client.beta.messages.count_tokens(
                betas=self.betas,
                model=self.model,
                messages=formatted_messages,  # type: ignore[arg-type]
                **kwargs,
            )
            return beta_response.input_tokens
        response = self._client.messages.count_tokens(
            model=self.model,
            messages=formatted_messages,  # type: ignore[arg-type]
            **kwargs,
        )
        return response.input_tokens


_TOP_LEVEL_SCHEMA_COMPOSITION_KEYS = ("oneOf", "anyOf")


def _drop_unsupported_root_composition_tools(
    tools: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], set[str]]:
    """Drop tools whose root `input_schema` uses `oneOf`/`anyOf`.

    The Anthropic API rejects these at request validation, failing the entire
    request. A tool is dropped only if its `input_schema` is a mapping carrying
    a root combinator, so built-in (server-side) tools -- which have no
    `input_schema` -- and tools whose combinators are nested under `properties`
    are passed through as the same objects, unmodified.

    A `UserWarning` is emitted per dropped tool.

    Args:
        tools: Already-formatted tool definitions, as built by `bind_tools`.

    Returns:
        The retained tools, and the names of the dropped tools. A dropped tool
        with no string `name` contributes no entry to the name set.
    """
    kept: list[Mapping[str, Any]] = []
    dropped_tool_names: set[str] = set()
    for tool in tools:
        input_schema = tool.get("input_schema")
        offending_keys = (
            [k for k in _TOP_LEVEL_SCHEMA_COMPOSITION_KEYS if k in input_schema]
            if isinstance(input_schema, Mapping)
            else []
        )
        if not offending_keys:
            kept.append(tool)
            continue
        tool_name = tool.get("name")
        if isinstance(tool_name, str):
            dropped_tool_names.add(tool_name)
            described = repr(tool_name)
        else:
            described = "with no name"
        warnings.warn(
            f"Dropping tool {described}: its input_schema has a "
            f"top-level {'/'.join(offending_keys)}, which the Anthropic API does "
            "not support. The tool will not be available to the model.",
            stacklevel=3,
        )
    return kept, dropped_tool_names


def convert_to_anthropic_tool(
    tool: Mapping[str, Any] | type | Callable | BaseTool,
    *,
    strict: bool | None = None,
) -> AnthropicTool:
    """Convert a tool-like object to an Anthropic tool definition.

    Args:
        tool: A tool-like object to convert. Can be an Anthropic tool dict,
            a Pydantic model, a function, or a `BaseTool`.
        strict: If `True`, enables strict schema adherence for the tool.

            !!! note

                Requires Claude Sonnet 4.5 or Opus 4.1.

    Returns:
        `AnthropicTool` for custom/user-defined tools
    """
    if (
        isinstance(tool, BaseTool)
        and hasattr(tool, "extras")
        and isinstance(tool.extras, dict)
        and "provider_tool_definition" in tool.extras
    ):
        # Pass through built-in tool definitions
        return tool.extras["provider_tool_definition"]  # type: ignore[return-value]

    if isinstance(tool, dict) and all(
        k in tool for k in ("name", "description", "input_schema")
    ):
        # Anthropic tool format
        anthropic_formatted = AnthropicTool(tool)  # type: ignore[misc]
    else:
        oai_formatted = convert_to_openai_tool(tool, strict=strict)["function"]
        anthropic_formatted = AnthropicTool(
            name=oai_formatted["name"],
            input_schema=oai_formatted["parameters"],
        )
        if "description" in oai_formatted:
            anthropic_formatted["description"] = oai_formatted["description"]
        if "strict" in oai_formatted and isinstance(strict, bool):
            anthropic_formatted["strict"] = oai_formatted["strict"]
        # Select params from tool.extras
        if (
            isinstance(tool, BaseTool)
            and hasattr(tool, "extras")
            and isinstance(tool.extras, dict)
        ):
            for key, value in tool.extras.items():
                if key in _ANTHROPIC_EXTRA_FIELDS:
                    # all are populated top-level
                    anthropic_formatted[key] = value  # type: ignore[literal-required]
    return anthropic_formatted


def _tools_in_params(params: dict) -> bool:
    return (
        "tools" in params
        or ("extra_body" in params and params["extra_body"].get("tools"))
        or "mcp_servers" in params
    )


def _thinking_in_params(params: dict) -> bool:
    return params.get("thinking", {}).get("type") in ("enabled", "adaptive")


def _documents_in_params(params: dict) -> bool:
    for message in params.get("messages", []):
        if isinstance(message.get("content"), list):
            for block in message["content"]:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "document"
                    and block.get("citations", {}).get("enabled")
                ):
                    return True
    return False


def _compact_in_params(params: dict) -> bool:
    edits = params.get("context_management", {}).get("edits") or []

    return any("compact" in (edit.get("type") or "") for edit in edits)


class _AnthropicToolUse(TypedDict):
    type: Literal["tool_use"]
    name: str
    input: dict
    id: str
    caller: NotRequired[dict[str, Any]]
    toolset_name: NotRequired[str]


def _lc_tool_calls_to_anthropic_tool_use_blocks(
    tool_calls: list[ToolCall],
) -> list[_AnthropicToolUse]:
    return [
        _AnthropicToolUse(
            type="tool_use",
            name=tool_call["name"],
            input=tool_call["args"],
            id=cast("str", _normalize_tool_call_id(tool_call["id"])),
        )
        for tool_call in tool_calls
    ]


def _convert_to_anthropic_output_config_format(schema: dict | type) -> dict[str, Any]:
    """Convert JSON schema, Pydantic model, or `TypedDict` into `output_config.format`.

    See Claude docs on [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).

    Args:
        schema: A JSON schema dict, Pydantic model class, or TypedDict.

    Returns:
        A dict with `type` and `schema` keys suitable for `output_config.format`.
    """
    from anthropic import transform_schema

    is_pydantic_class = isinstance(schema, type) and is_basemodel_subclass(schema)
    if is_pydantic_class or isinstance(schema, dict):
        json_schema = transform_schema(schema)
    else:
        # TypedDict
        json_schema = transform_schema(convert_to_json_schema(schema))
    return {"type": "json_schema", "schema": json_schema}


_FINISH_REASONS: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_call",
    "refusal": "refusal",
    "model_context_window_exceeded": "context_exceeded",
}


def _finish_reason_fields(stop_reason: str | None) -> dict[str, str]:
    """Map `stop_reason` onto the shared finish fields in `response_metadata`."""
    if not stop_reason:
        return {}
    return {
        "finish_reason": stop_reason,
        "normalized_finish_reason": _FINISH_REASONS.get(stop_reason, "other"),
        # `pause_turn` means the caller must send another request to finish.
        "finish_state": "suspended" if stop_reason == "pause_turn" else "complete",
    }


def _create_usage_metadata(anthropic_usage: BaseModel) -> UsageMetadata:
    """Create LangChain `UsageMetadata` from Anthropic `Usage` data.

    Note:
        Anthropic's `input_tokens` excludes cached tokens, so we manually add
        `cache_read` and `cache_creation` tokens to get the true total.
    """
    input_token_details: dict = {
        "cache_read": getattr(anthropic_usage, "cache_read_input_tokens", None),
        "cache_creation": getattr(anthropic_usage, "cache_creation_input_tokens", None),
    }

    # Add cache TTL information if provided (5-minute and 1-hour ephemeral cache)
    cache_creation = getattr(anthropic_usage, "cache_creation", None)

    # Currently just copying over the 5m and 1h keys, but if more are added in the
    # future we'll need to expand this tuple
    cache_creation_keys = ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    specific_cache_creation_tokens = 0
    if cache_creation:
        if isinstance(cache_creation, BaseModel):
            cache_creation = cache_creation.model_dump()
        for k in cache_creation_keys:
            specific_cache_creation_tokens += cache_creation.get(k) or 0
            input_token_details[k] = cache_creation.get(k)
        if not isinstance(specific_cache_creation_tokens, int):
            specific_cache_creation_tokens = 0
        if specific_cache_creation_tokens > 0:
            # Remove generic key to avoid double counting cache creation tokens
            input_token_details["cache_creation"] = 0

    # Calculate total input tokens: Anthropic's `input_tokens` excludes cached tokens,
    # so we need to add them back to get the true total input token count
    input_tokens = (
        (getattr(anthropic_usage, "input_tokens", 0) or 0)  # Base input tokens
        + (input_token_details["cache_read"] or 0)  # Tokens read from cache
        + (
            specific_cache_creation_tokens or input_token_details["cache_creation"] or 0
        )  # Tokens used to create cache
    )
    output_tokens = getattr(anthropic_usage, "output_tokens", 0) or 0

    # Reasoning (thinking) tokens are a decomposition of `output_tokens` (not
    # additive), reported by Anthropic via `output_tokens_details.thinking_tokens`.
    # Older models omit `output_tokens_details` entirely, so guard with `getattr`.
    output_token_details: dict = {
        "reasoning": getattr(
            getattr(anthropic_usage, "output_tokens_details", None),
            "thinking_tokens",
            None,
        ),
    }

    usage_metadata = UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_token_details=InputTokenDetails(
            **{k: v for k, v in input_token_details.items() if v is not None},
        ),
    )

    filtered_output_token_details = {
        k: v for k, v in output_token_details.items() if v is not None
    }
    if filtered_output_token_details:
        usage_metadata["output_token_details"] = OutputTokenDetails(
            **filtered_output_token_details,
        )

    return usage_metadata
