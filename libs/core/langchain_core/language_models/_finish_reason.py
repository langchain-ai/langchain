"""Read the finish fields that provider integrations set on `response_metadata`.

Providers own the mapping from their raw values: they set `finish_reason` (raw),
`normalized_finish_reason` and, when relevant, `finish_state`. Core only reads
them and applies two provider-agnostic corrections.
"""

from __future__ import annotations

from typing import Any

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
        The finish fields present in `response_metadata`, empty when the
        provider set none.
    """
    metadata = response_metadata or {}
    fields = {key: metadata[key] for key in _FINISH_KEYS if metadata.get(key)}
    normalized = fields.get("normalized_finish_reason")
    if normalized is None:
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
