"""Derivations of standard content blocks from provider content.

`AIMessage` will first attempt to use a provider-specific translator if
`model_provider` is set in `response_metadata` on the message. Consequently, each
provider translator must handle all possible content response types from the provider,
including text.

If no provider is set, or if the provider does not have a registered translator,
`AIMessage` will fall back to best-effort parsing of the content into blocks using
the implementation in `BaseMessage`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_protocol.protocol import FinishReason

    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.messages import content as types

# Provider to translator mapping
PROVIDER_TRANSLATORS: dict[str, dict[str, Callable[..., list[types.ContentBlock]]]] = {}
"""Map model provider names to translator functions.

The dictionary maps provider names (e.g. `'openai'`, `'anthropic'`) to another
dictionary with two keys:
- `'translate_content'`: Function to translate `AIMessage` content.
- `'translate_content_chunk'`: Function to translate `AIMessageChunk` content.

When calling `content_blocks` on an `AIMessage` or `AIMessageChunk`, if
`model_provider` is set in `response_metadata`, the corresponding translator
functions will be used to parse the content into blocks. Otherwise, best-effort parsing
in `BaseMessage` will be used.
"""


def register_translator(
    provider: str,
    translate_content: Callable[[AIMessage], list[types.ContentBlock]],
    translate_content_chunk: Callable[[AIMessageChunk], list[types.ContentBlock]],
) -> None:
    """Register content translators for a provider in `PROVIDER_TRANSLATORS`.

    Args:
        provider: The model provider name (e.g. `'openai'`, `'anthropic'`).
        translate_content: Function to translate `AIMessage` content.
        translate_content_chunk: Function to translate `AIMessageChunk` content.
    """
    PROVIDER_TRANSLATORS[provider] = {
        "translate_content": translate_content,
        "translate_content_chunk": translate_content_chunk,
    }


def get_translator(
    provider: str,
) -> dict[str, Callable[..., list[types.ContentBlock]]] | None:
    """Get the translator functions for a provider.

    Hyphens in `provider` also match underscores, so messages labeled with the
    hyphenated provider names LangChain.js uses (e.g. `'google-genai'`) resolve to the
    same translator as `'google_genai'`.

    Args:
        provider: The model provider name.

    Returns:
        Dictionary with `'translate_content'` and `'translate_content_chunk'`
        functions, or None if no translator is registered for the provider. In such
        case, best-effort parsing in `BaseMessage` will be used.
    """
    translator = PROVIDER_TRANSLATORS.get(provider)
    if translator is None and "-" in provider:
        translator = PROVIDER_TRANSLATORS.get(provider.replace("-", "_"))
    return translator


_FINISH_REASON_TRANSLATORS: dict[
    str, Callable[[dict[str, Any]], FinishReason | None]
] = {}
"""Map model provider names to a function reading the raw finish reason.

Each reads `response_metadata`. Corrections that depend on content (tool calls,
refusals) happen in `_finish_fields`.
"""


def _register_finish_reason_translator(
    provider: str, translate: Callable[[dict[str, Any]], FinishReason | None]
) -> None:
    _FINISH_REASON_TRANSLATORS[provider] = translate


def _get_finish_reason_translator(
    provider: str,
) -> Callable[[dict[str, Any]], FinishReason | None]:
    """Hyphens in `provider` also match underscores, as in `get_translator`."""
    translate = _FINISH_REASON_TRANSLATORS.get(provider)
    if translate is None and "-" in provider:
        translate = _FINISH_REASON_TRANSLATORS.get(provider.replace("-", "_"))
    return translate or _translate_finish_reason_fallback


def _derive_finish_reason(response_metadata: dict[str, Any]) -> FinishReason | None:
    provider = response_metadata.get("model_provider")
    translate = _get_finish_reason_translator(
        provider if isinstance(provider, str) else ""
    )
    return translate(response_metadata)


def _translate_finish_reason_fallback(
    response_metadata: dict[str, Any],
) -> FinishReason | None:
    """Try each provider's shape, for messages stored without `model_provider`."""
    from langchain_core.messages.block_translators import (  # noqa: PLC0415
        anthropic,
        bedrock_converse,
        google_genai,
        ollama,
        openai,
    )

    finish_reason = response_metadata.get("finish_reason")
    # Gemini's are upper-case enum names; OpenAI-compatible providers' are not.
    if isinstance(finish_reason, str) and finish_reason.isupper():
        return google_genai._translate_finish_reason(response_metadata)  # noqa: SLF001
    for translate in (
        openai._translate_chat_completions_finish_reason,  # noqa: SLF001
        anthropic._translate_finish_reason,  # noqa: SLF001
        bedrock_converse._translate_finish_reason,  # noqa: SLF001
        ollama._translate_finish_reason,  # noqa: SLF001
    ):
        if (reason := translate(response_metadata)) is not None:
            return reason
    return None


def _register_translators() -> None:
    """Register all translators in langchain-core.

    A unit test ensures all modules in `block_translators` are represented here.

    For translators implemented outside langchain-core, they can be registered by
    calling `register_translator` from within the integration package.
    """
    from langchain_core.messages.block_translators.anthropic import (  # noqa: PLC0415
        _register_anthropic_translator,
    )
    from langchain_core.messages.block_translators.bedrock import (  # noqa: PLC0415
        _register_bedrock_translator,
    )
    from langchain_core.messages.block_translators.bedrock_converse import (  # noqa: PLC0415
        _register_bedrock_converse_translator,
    )
    from langchain_core.messages.block_translators.google_genai import (  # noqa: PLC0415
        _register_google_genai_translator,
    )
    from langchain_core.messages.block_translators.google_vertexai import (  # noqa: PLC0415
        _register_google_vertexai_translator,
    )
    from langchain_core.messages.block_translators.groq import (  # noqa: PLC0415
        _register_groq_translator,
    )
    from langchain_core.messages.block_translators.mistralai import (  # noqa: PLC0415
        _register_mistralai_translator,
    )
    from langchain_core.messages.block_translators.ollama import (  # noqa: PLC0415
        _register_ollama_translator,
    )
    from langchain_core.messages.block_translators.openai import (  # noqa: PLC0415
        _register_openai_translator,
    )

    _register_bedrock_translator()
    _register_bedrock_converse_translator()
    _register_anthropic_translator()
    _register_google_genai_translator()
    _register_google_vertexai_translator()
    _register_groq_translator()
    _register_mistralai_translator()
    _register_ollama_translator()
    _register_openai_translator()


_register_translators()
