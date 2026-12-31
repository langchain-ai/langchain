"""Derivations of standard content blocks from Google (VertexAI) content."""

from langchain_core.messages.block_translators.google_genai import (
    _translate_finish_reason,
    translate_content,
    translate_content_chunk,
)


def _register_google_vertexai_translator() -> None:
    """Register the Google (VertexAI) translator with the central registry.

    Run automatically when the module is imported.
    """
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        _register_finish_reason_translator,
        register_translator,
    )

    register_translator("google_vertexai", translate_content, translate_content_chunk)
    _register_finish_reason_translator("google_vertexai", _translate_finish_reason)


_register_google_vertexai_translator()
