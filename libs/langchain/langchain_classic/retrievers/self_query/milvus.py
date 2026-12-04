"""Logic for converting internal query language to a valid Milvus query."""

from __future__ import annotations

import math
import re
from typing import Any

from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)
from typing_extensions import override

COMPARATOR_TO_BER: dict[Comparator, str] = {
    Comparator.EQ: "==",
    Comparator.GT: ">",
    Comparator.GTE: ">=",
    Comparator.LT: "<",
    Comparator.LTE: "<=",
    Comparator.IN: "in",
    Comparator.LIKE: "like",
}

UNARY_OPERATORS: list[Operator] = [Operator.NOT]

_ASCII_CONTROL_LIMIT = 0x20
_ASCII_DEL = 0x7F

_CONTROL_CHAR_ESCAPES: dict[str, str] = {
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}

_RESERVED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "and",
        "exists",
        "false",
        "in",
        "is",
        "like",
        "not",
        "null",
        "or",
        "true",
    }
)

# Standard Milvus scalar field identifiers, plus optional integer/string subscripts
# on scalar/JSON/$meta fields without allowing quotes, backslashes, or operators.
_ATTRIBUTE_PATTERN = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9_]*|\$meta)"
    r'(?:\[(?:0|[1-9][0-9]*|"[A-Za-z0-9_.:/ -]+"|\'[A-Za-z0-9_.:/ -]+\')\])*$'
)


def _format_string_literal(value: str, quote_char: str = '"') -> str:
    """Format a string as an escaped Milvus string literal."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as err:
        msg = "String value must be valid UTF-8 for Milvus filter expression."
        raise ValueError(msg) from err

    out: list[str] = [quote_char]
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == quote_char:
            out.append(f"\\{quote_char}")
        elif ch in _CONTROL_CHAR_ESCAPES:
            out.append(_CONTROL_CHAR_ESCAPES[ch])
        elif ord(ch) < _ASCII_CONTROL_LIMIT or ord(ch) == _ASCII_DEL:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append(quote_char)
    return "".join(out)


def _escape_like_pattern(value: str) -> str:
    """Escape Milvus `like` wildcards and escape characters in literal prefix text."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _format_scalar(value: Any, *, quote_char: str = '"') -> str:
    """Format a scalar value safely as a Milvus expression literal."""
    if isinstance(value, str):
        return _format_string_literal(value, quote_char=quote_char)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = (
                f"Non-finite float value {value!r} is not supported in Milvus filters."
            )
            raise ValueError(msg)
        return str(value)
    msg = (
        f"Unsupported filter value type {type(value).__name__!r} for Milvus expression."
    )
    raise ValueError(msg)


def _validate_attribute(attribute: str) -> str:
    """Validate that an attribute is a safe Milvus field or JSON path."""
    if not isinstance(attribute, str) or not _ATTRIBUTE_PATTERN.fullmatch(attribute):
        msg = f"Invalid Milvus filter attribute name: {attribute!r}"
        raise ValueError(msg)
    if attribute == "$meta" or attribute.lower() in _RESERVED_IDENTIFIERS:
        msg = f"Reserved or incomplete Milvus filter attribute name: {attribute!r}"
        raise ValueError(msg)
    return attribute


def process_value(value: Any, comparator: Comparator) -> str:
    """Convert a filter value into an escaped Milvus expression literal.

    Accepts scalar values (`str`, `bool`, `int`, finite `float`), or a `list` / `tuple`
    of those scalar types when `comparator` is `Comparator.IN`.

    Args:
        value: The value to convert.
        comparator: The comparison operator applied to the value.

    Returns:
        The safely escaped Milvus literal string.

    Raises:
        ValueError: If `value` has an unsupported type or non-finite float for
            `comparator`.
    """
    if comparator is Comparator.IN:
        if not isinstance(value, (list, tuple)):
            msg = (
                "Milvus `in` comparator requires a list or tuple value, "
                f"got {type(value).__name__!r}."
            )
            raise ValueError(msg)
        items = [_format_scalar(item, quote_char="'") for item in value]
        return f"[{', '.join(items)}]"

    if comparator is Comparator.LIKE:
        if not isinstance(value, str):
            msg = (
                "Milvus `like` comparator requires a string value, "
                f"got {type(value).__name__!r}."
            )
            raise ValueError(msg)
        pattern = f"{_escape_like_pattern(value)}%"
        return _format_string_literal(pattern, quote_char='"')

    return _format_scalar(value, quote_char='"')


class MilvusTranslator(Visitor):
    """Translate Milvus internal query language elements to valid filters."""

    allowed_operators = [Operator.AND, Operator.NOT, Operator.OR]
    """Subset of allowed logical operators."""

    allowed_comparators = [
        Comparator.EQ,
        Comparator.GT,
        Comparator.GTE,
        Comparator.LT,
        Comparator.LTE,
        Comparator.IN,
        Comparator.LIKE,
    ]
    """Subset of allowed logical comparators."""

    def _format_func(self, func: Operator | Comparator) -> str:
        self._validate_func(func)
        value = func.value
        if isinstance(func, Comparator):
            value = COMPARATOR_TO_BER[func]
        return f"{value}"

    @override
    def visit_operation(self, operation: Operation) -> str:
        """Translate a logical operation into a parenthesized Milvus expression."""
        if operation.operator in UNARY_OPERATORS:
            if len(operation.arguments) != 1:
                msg = (
                    f'"{operation.operator.value}" can have only one argument in Milvus'
                )
                raise ValueError(msg)
            operator = self._format_func(operation.operator)
            return f"{operator}({operation.arguments[0].accept(self)})"

        if not operation.arguments:
            msg = (
                f'"{operation.operator.value}" must have at least one argument '
                "in Milvus"
            )
            raise ValueError(msg)

        args = [arg.accept(self) for arg in operation.arguments]
        operator = self._format_func(operation.operator)
        return "(" + f" {operator} ".join(args) + ")"

    @override
    def visit_comparison(self, comparison: Comparison) -> str:
        """Translate a comparison into a Milvus filter clause."""
        comparator = self._format_func(comparison.comparator)
        processed_value = process_value(comparison.value, comparison.comparator)
        attribute = _validate_attribute(comparison.attribute)
        return f"( {attribute} {comparator} {processed_value} )"

    @override
    def visit_structured_query(
        self, structured_query: StructuredQuery
    ) -> tuple[str, dict[str, Any]]:
        """Translate a structured query into a search string and Milvus kwargs."""
        if structured_query.filter is None:
            kwargs: dict[str, Any] = {}
        else:
            kwargs = {"expr": structured_query.filter.accept(self)}
        return structured_query.query, kwargs


__all__ = ["MilvusTranslator", "process_value"]
