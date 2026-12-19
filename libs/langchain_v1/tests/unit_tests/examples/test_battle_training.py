"""Tests for the battle.training MCP example's read-only tool boundary."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


EXAMPLE_PATH = Path(__file__).parents[3] / "examples" / "mcp" / "battle_training.py"
SPEC = importlib.util.spec_from_file_location("battle_training_example", EXAMPLE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
EXPECTED_READ_ONLY_TOOLS = {
    "get_ladder",
    "get_bot",
    "list_matches",
    "get_match",
    "get_live",
    "list_ladders",
}


def test_select_read_only_tools_keeps_only_public_scouting_tools() -> None:
    assert MODULE.READ_ONLY_TOOLS == EXPECTED_READ_ONLY_TOOLS
    tools = [
        *(SimpleNamespace(name=name) for name in sorted(EXPECTED_READ_ONLY_TOOLS)),
        SimpleNamespace(name="upload_version"),
        SimpleNamespace(name="create_account"),
        SimpleNamespace(name="create_bot"),
        SimpleNamespace(name="enrol_ladder"),
        SimpleNamespace(name="scrimmage"),
        SimpleNamespace(name="get_started"),
        SimpleNamespace(name="get_cup"),
    ]

    selected = MODULE.select_read_only_tools(tools)

    assert {tool.name for tool in selected} == EXPECTED_READ_ONLY_TOOLS
    MODULE.validate_read_only_tools(selected)


def test_select_read_only_tools_ignores_objects_without_names() -> None:
    selected = MODULE.select_read_only_tools([SimpleNamespace(), object()])

    assert selected == []


def test_validate_read_only_tools_reports_missing_tools() -> None:
    selected = [SimpleNamespace(name=name) for name in sorted(EXPECTED_READ_ONLY_TOOLS)]
    selected.pop()

    with pytest.raises(RuntimeError, match="missing required scouting tools"):
        MODULE.validate_read_only_tools(selected)


def test_validate_read_only_tools_rejects_duplicate_tools() -> None:
    selected = [SimpleNamespace(name=name) for name in sorted(EXPECTED_READ_ONLY_TOOLS)]
    selected.append(SimpleNamespace(name=next(iter(EXPECTED_READ_ONLY_TOOLS))))

    with pytest.raises(RuntimeError, match="duplicate scouting tools"):
        MODULE.validate_read_only_tools(selected)
