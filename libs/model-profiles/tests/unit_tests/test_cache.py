"""Tests for experimental cache metadata normalization."""

import warnings

import pytest
from langchain_core.language_models.model_profile import ModelProfile

from langchain_model_profiles._cache import _normalize_cache


@pytest.mark.parametrize(
    ("cache", "expected", "warns"),
    [
        (None, None, False),
        (False, False, False),
        (True, None, True),
        ("unsupported", None, True),
        ({}, None, False),
        (
            {"implicit": False, "explicit": True},
            {"implicit": False, "explicit": True},
            False,
        ),
        ({"implicit": []}, None, True),
        ({"future_mechanism": True}, None, True),
        (
            {"implicit": {"ttl": ["5m", "1h", "30s", "10ms", "1d"], "min_tokens": 0}},
            {"implicit": {"ttl": ["5m", "1h", "30s", "10ms", "1d"], "min_tokens": 0}},
            False,
        ),
        (
            {"explicit": {"targets": ["tool_results"], "max_breakpoints": 4}},
            {"explicit": {"targets": ["tool_results"], "max_breakpoints": 4}},
            False,
        ),
        (
            {
                "explicit": {
                    "ttl": ["5m", "forever"],
                    "targets": [1],
                    "min_tokens": True,
                    "max_breakpoints": 0,
                }
            },
            {"explicit": {}},
            True,
        ),
        (
            {
                "implicit": {
                    "ttl": "5m",
                    "min_tokens": -1,
                    "targets": ["tools"],
                    "future": True,
                }
            },
            {"implicit": {}},
            True,
        ),
    ],
)
def test_normalize_cache(cache: object, expected: object, *, warns: bool) -> None:
    """Malformed metadata cannot produce a schema-incompatible cache policy."""
    from pydantic import TypeAdapter

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        normalized = _normalize_cache(cache, model_id="test-model")
    assert normalized == expected
    assert bool(caught) is warns
    if caught:
        assert "test-model" in str(caught[0].message)
    if normalized is not None:
        assert TypeAdapter(ModelProfile).validate_python({"cache": normalized}) == {
            "cache": expected
        }
