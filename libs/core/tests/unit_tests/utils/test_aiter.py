from collections.abc import AsyncIterator
from typing import Any

import pytest

from langchain_core.utils.aiter import Tee, abatch_iterate


@pytest.mark.parametrize(
    ("input_size", "input_iterable", "expected_output"),
    [
        (2, [1, 2, 3, 4, 5], [[1, 2], [3, 4], [5]]),
        (3, [10, 20, 30, 40, 50], [[10, 20, 30], [40, 50]]),
        (1, [100, 200, 300], [[100], [200], [300]]),
        (4, [], []),
        (None, [1, 2, 3], [[1, 2, 3]]),
        (None, [], []),
    ],
)
async def test_abatch_iterate(
    input_size: int | None,
    input_iterable: list[str],
    expected_output: list[list[str]],
) -> None:
    """Test batching function."""

    async def _to_async_iterable(iterable: list[str]) -> AsyncIterator[str]:
        for item in iterable:
            yield item

    iterator_ = abatch_iterate(input_size, _to_async_iterable(input_iterable))

    assert isinstance(iterator_, AsyncIterator)

    output = [el async for el in iterator_]
    assert output == expected_output


@pytest.mark.parametrize("input_size", [0, -1, 2.5, True, "3"])
async def test_abatch_iterate_invalid_size(input_size: Any) -> None:
    """Sizes that are not positive integers should raise a `ValueError`."""

    async def _to_async_iterable(iterable: list[int]) -> AsyncIterator[int]:
        for item in iterable:
            yield item

    with pytest.raises(ValueError, match="positive integer"):
        _ = [el async for el in abatch_iterate(input_size, _to_async_iterable([1, 2]))]


async def _numbers() -> AsyncIterator[int]:
    for number in (1, 2):
        yield number


@pytest.mark.parametrize("n", [0, 1, 3])
async def test_tee_creates_n_children(n: int) -> None:
    tee = Tee(_numbers(), n)
    assert len(tee) == n
    for child in tee:
        assert [el async for el in child] == [1, 2]


@pytest.mark.parametrize("n", [-1, 2.5, True, "2"])
def test_tee_invalid_n(n: Any) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        Tee(_numbers(), n)
