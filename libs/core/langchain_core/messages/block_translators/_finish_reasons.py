"""Finish reason translators for providers without a content block translator."""

from langchain_protocol.protocol import FinishReason

from langchain_core.messages import AIMessage

_MISTRAL_FINISH_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "model_length": "length",
    "tool_calls": "tool_call",
    "error": "error",
}

_OLLAMA_DONE_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
}


def _translate_mistral_finish_reason(message: AIMessage) -> FinishReason | None:
    finish_reason = message.response_metadata.get("finish_reason")
    if not finish_reason:
        return None
    return _MISTRAL_FINISH_REASONS.get(finish_reason, "other")


def _translate_ollama_finish_reason(message: AIMessage) -> FinishReason | None:
    done_reason = message.response_metadata.get("done_reason")
    if not done_reason:
        return None
    return _OLLAMA_DONE_REASONS.get(done_reason, "other")


def _register_finish_reason_translators() -> None:
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        _register_finish_reason_translator,
    )

    _register_finish_reason_translator("mistralai", _translate_mistral_finish_reason)
    _register_finish_reason_translator("ollama", _translate_ollama_finish_reason)
