"""Derivation of the standard finish reason from Ollama responses."""

from typing import Any

from langchain_protocol.protocol import FinishReason

from langchain_core.language_models._finish_reason import _map_finish_reason

_FINISH_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
}


def _translate_finish_reason(
    response_metadata: dict[str, Any],
) -> FinishReason | None:
    """Map Ollama's `done_reason` onto the standard finish reason."""
    return _map_finish_reason(response_metadata.get("done_reason"), _FINISH_REASONS)


def _register_ollama_translator() -> None:
    """Register the Ollama finish reason translator with the central registry.

    Content blocks use best-effort parsing, so there is no content translator.
    """
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        _register_finish_reason_translator,
    )

    _register_finish_reason_translator("ollama", _translate_finish_reason)


_register_ollama_translator()
