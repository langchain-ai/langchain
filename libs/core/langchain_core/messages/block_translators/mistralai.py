"""Derivation of the standard finish reason from Mistral responses."""

from langchain_protocol.protocol import FinishReason

from langchain_core.messages import AIMessage

_FINISH_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "model_length": "length",
    "tool_calls": "tool_call",
    "error": "error",
}


def _translate_finish_reason(message: AIMessage) -> FinishReason | None:
    """Map Mistral's `finish_reason` onto the standard finish reason."""
    finish_reason = message.response_metadata.get("finish_reason")
    if not finish_reason:
        return None
    return _FINISH_REASONS.get(finish_reason, "other")


def _register_mistralai_translator() -> None:
    """Register the Mistral finish reason translator with the central registry.

    Content blocks use best-effort parsing, so there is no content translator.
    """
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        _register_finish_reason_translator,
    )

    _register_finish_reason_translator("mistralai", _translate_finish_reason)


_register_mistralai_translator()
