import pkgutil
from pathlib import Path

import pytest

from langchain_core.messages import AIMessage
from langchain_core.messages.block_translators import (
    _FINISH_REASON_TRANSLATORS,
    PROVIDER_TRANSLATORS,
    _get_finish_reason_translator,
    get_translator,
)


def test_all_providers_registered() -> None:
    """Test that all block translators implemented in langchain-core are registered.

    If this test fails, it is likely that a block translator is implemented but not
    registered on import. Check that the provider is included in
    `langchain_core.messages.block_translators.__init__._register_translators`.
    """
    package_path = (
        Path(__file__).parents[4] / "langchain_core" / "messages" / "block_translators"
    )

    for module_info in pkgutil.iter_modules([str(package_path)]):
        module_name = module_info.name

        # Skip the __init__ module, any private modules, and `langchain_v0`, which is
        # only used to parse v0 multimodal inputs.
        if module_name.startswith("_") or module_name == "langchain_v0":
            continue

        # Some providers only derive a finish reason (e.g. `ollama`).
        if (
            module_name not in PROVIDER_TRANSLATORS
            and module_name not in _FINISH_REASON_TRANSLATORS
        ):
            pytest.fail(f"Block translator not registered: {module_name}")


@pytest.mark.parametrize(
    ("js_name", "python_name"),
    [
        ("google-genai", "google_genai"),
        ("google-vertexai", "google_vertexai"),
        ("bedrock-converse", "bedrock_converse"),
    ],
)
def test_hyphenated_provider_names_resolve(js_name: str, python_name: str) -> None:
    """LangChain.js provider names use hyphens where Python uses underscores."""
    assert get_translator(js_name) is PROVIDER_TRANSLATORS[python_name]


def test_unknown_provider_has_no_translator() -> None:
    assert get_translator("not-a-provider") is None


def test_content_blocks_from_js_labeled_message() -> None:
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Let me think", "signature": "abc"},
            {"type": "text", "text": "42"},
        ],
        response_metadata={"model_provider": "google-genai"},
    )

    assert [block["type"] for block in message.content_blocks] == ["reasoning", "text"]


def test_all_translators_derive_finish_reason() -> None:
    assert set(_FINISH_REASON_TRANSLATORS) >= set(PROVIDER_TRANSLATORS)


@pytest.mark.parametrize(
    ("js_name", "python_name"),
    [
        ("google-genai", "google_genai"),
        ("google-vertexai", "google_vertexai"),
        ("bedrock-converse", "bedrock_converse"),
    ],
)
def test_hyphenated_provider_names_resolve_finish_reason(
    js_name: str, python_name: str
) -> None:
    assert (
        _get_finish_reason_translator(js_name)
        is _FINISH_REASON_TRANSLATORS[python_name]
    )
