"""Tests for experimental reasoning display metadata."""

import warnings
from typing import Any

import pytest

from langchain_model_profiles._reasoning import _reasoning_display_profile


@pytest.mark.parametrize(
    ("display", "expected", "warns"),
    [
        (None, {}, False),
        (
            {"values": ["summarized", "omitted"], "default": "omitted"},
            {
                "reasoning_display_values": ["summarized", "omitted"],
                "reasoning_display_default": "omitted",
            },
            False,
        ),
        (
            {"values": ["summarized"]},
            {"reasoning_display_values": ["summarized"]},
            False,
        ),
        (
            {"values": ["summarized"], "default": "omitted"},
            {"reasoning_display_values": ["summarized"]},
            True,
        ),
        ({"values": []}, {}, True),
        ({"values": "summarized"}, {}, True),
        ("summarized", {}, True),
    ],
)
def test_reasoning_display_profile(
    display: object, expected: dict[str, Any], *, warns: bool
) -> None:
    """Valid display metadata maps to flat keys; malformed data warns and is omitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _reasoning_display_profile(display, model_id="m") == expected
    assert bool(caught) is warns
