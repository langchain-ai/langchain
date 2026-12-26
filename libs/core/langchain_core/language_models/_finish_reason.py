"""Read the finish fields on `response_metadata`.

Integrations set `finish_reason` (raw), `normalized_finish_reason` and, when
relevant, `finish_state`. When `normalized_finish_reason` is missing, the block
translator for `model_provider` derives it from the raw reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langchain_protocol.protocol import FinishReason

_FINISH_KEYS = ("finish_reason", "normalized_finish_reason", "finish_state")


def _finish_fields(
    response_metadata: dict[str, Any] | None,
    *,
    has_tool_calls: bool = False,
    has_refusal: bool = False,
) -> dict[str, Any]:
    """Return the finish fields a provider set, with generic corrections.

    Args:
        response_metadata: The message's response metadata.
        has_tool_calls: Whether the message carries tool calls. A normalized
            `"stop"` becomes `"tool_call"` when `True`.
        has_refusal: Whether the message carries a `refusal` content block.
            The normalized value becomes `"refusal"` when `True`.

    Returns:
        The finish fields present in `response_metadata`, with
        `normalized_finish_reason` derived when missing. Empty when the provider
        gave no reason.
    """
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        _derive_finish_reason,
    )

    metadata = response_metadata or {}
    fields = {key: metadata[key] for key in _FINISH_KEYS if metadata.get(key)}
    normalized = fields.get("normalized_finish_reason")
    if not isinstance(normalized, str):
        normalized = _derive_finish_reason(metadata)
    if normalized is None:
        fields.pop("normalized_finish_reason", None)
        return fields
    fields["normalized_finish_reason"] = _correct_finish_reason(
        normalized, has_tool_calls=has_tool_calls, has_refusal=has_refusal
    )
    return fields


def _correct_finish_reason(
    normalized: str, *, has_tool_calls: bool, has_refusal: bool
) -> str:
    # Refusals and tool calls can arrive in earlier stream chunks than the finish
    # reason, and OpenAI (forced `tool_choice`) and Gemini end tool calls on stop.
    if has_refusal:
        return "refusal"
    if normalized == "stop" and has_tool_calls:
        return "tool_call"
    return normalized


def _map_finish_reason(
    raw: object, table: Mapping[str, FinishReason]
) -> FinishReason | None:
    """Look up a provider's raw reason, ignoring missing or non-string values."""
    if not isinstance(raw, str) or not raw:
        return None
    return table.get(raw, "other")


def _has_finish_signal(response_metadata: dict[str, Any] | None) -> bool:
    """Return whether a provider set any finish field.

    Args:
        response_metadata: Response metadata of a message or stream chunk, or
            the data of a `message-finish` event.

    Returns:
        `True` when at least one finish field is set.
    """
    metadata = response_metadata or {}
    return any(metadata.get(key) for key in _FINISH_KEYS)
