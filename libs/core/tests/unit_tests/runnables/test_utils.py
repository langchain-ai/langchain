import asyncio
from collections.abc import Callable
from contextvars import Context, ContextVar
from typing import Any

import pytest

from langchain_core._api import LangChainDeprecationWarning
from langchain_core.runnables.base import RunnableLambda
from langchain_core.runnables.utils import (
    AddableDict,
    asyncio_accepts_context,
    coro_with_context,
    get_function_nonlocals,
    get_lambda_source,
    indent_lines_after_first,
)


def test_asyncio_accepts_context_deprecated() -> None:
    with pytest.warns(LangChainDeprecationWarning, match=r"removed in 2\.0\.0"):
        assert asyncio_accepts_context()


async def test_coro_with_context_deprecated() -> None:
    value = ContextVar("value", default="outside")
    context = Context()
    context.run(value.set, "inside")

    async def read_value() -> str:
        return value.get()

    with pytest.warns(LangChainDeprecationWarning, match=r"removed in 2\.0\.0"):
        task = coro_with_context(read_value(), context, create_task=True)

    assert isinstance(task, asyncio.Task)
    assert await task == "inside"
    assert value.get() == "outside"


@pytest.mark.parametrize(
    ("func", "expected_source"),
    [
        (lambda x: x * 2, "lambda x: x * 2"),
        (lambda a, b: a + b, "lambda a, b: a + b"),
        (lambda x: x if x > 0 else 0, "lambda x: x if x > 0 else 0"),  # noqa: FURB136
    ],
)
def test_get_lambda_source(func: Callable[..., Any], expected_source: str) -> None:
    """Test get_lambda_source function."""
    source = get_lambda_source(func)
    assert source == expected_source


@pytest.mark.parametrize(
    ("text", "prefix", "expected_output"),
    [
        ("line 1\nline 2\nline 3", "1", "line 1\n line 2\n line 3"),
        ("line 1\nline 2\nline 3", "ax", "line 1\n  line 2\n  line 3"),
    ],
)
def test_indent_lines_after_first(text: str, prefix: str, expected_output: str) -> None:
    """Test indent_lines_after_first function."""
    indented_text = indent_lines_after_first(text, prefix)
    assert indented_text == expected_output


global_agent = RunnableLambda[str, str](lambda x: x * 3)


def test_nonlocals() -> None:
    agent = RunnableLambda[str, str](lambda x: x * 2)

    def my_func(value: str, agent: dict[str, str]) -> str:
        return agent.get("agent_name", value)

    def my_func2(value: str) -> str:
        return str(agent.get("agent_name", value))  # type: ignore[attr-defined]

    def my_func3(value: str) -> str:
        return agent.invoke(value)

    def my_func4(value: str) -> str:
        return global_agent.invoke(value)

    def my_func5() -> tuple[Callable[[str], str], RunnableLambda[str, str]]:
        global_agent = RunnableLambda[str, str](lambda x: x * 3)

        def my_func6(value: str) -> str:
            return global_agent.invoke(value)

        return my_func6, global_agent

    assert get_function_nonlocals(my_func) == []
    assert get_function_nonlocals(my_func2) == []
    assert get_function_nonlocals(my_func3) == [agent.invoke]
    assert get_function_nonlocals(my_func4) == [global_agent.invoke]
    func, nl = my_func5()
    assert get_function_nonlocals(func) == [nl.invoke]
    assert RunnableLambda(my_func3).deps == [agent]
    assert RunnableLambda(my_func4).deps == [global_agent]
    assert RunnableLambda(func).deps == [nl]


def test_addable_dict_add_incompatible_types_raises() -> None:
    left = AddableDict({"count": 1})
    right = AddableDict({"count": "some_string"})
    with pytest.raises(
        TypeError,
        match=r"Cannot add incompatible types for key 'count': 'int' and 'str'\.",
    ):
        left + right


def test_addable_dict_radd_incompatible_types_raises() -> None:
    left = AddableDict({"count": 1})
    right = AddableDict({"count": "some_string"})
    with pytest.raises(
        TypeError,
        match=r"Cannot add incompatible types for key 'count': 'int' and 'str'\.",
    ):
        right.__radd__(left)


def test_addable_dict_add_none_seeded_key_is_unaffected() -> None:
    left = AddableDict({"data": None})
    right = AddableDict({"data": {"a": 1}})
    assert (left + right) == AddableDict({"data": {"a": 1}})
