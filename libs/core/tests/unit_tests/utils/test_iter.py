from typing import Any

import pytest

from langchain_core.utils.iter import Tee, batch_iterate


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
def test_batch_iterate(
    input_size: int | None,
    input_iterable: list[str],
    expected_output: list[list[str]],
) -> None:
    """Test batching function."""
    assert list(batch_iterate(input_size, input_iterable)) == expected_output


@pytest.mark.parametrize("input_size", [0, -1, 2.5, True, "3"])
def test_batch_iterate_invalid_size(input_size: Any) -> None:
    """Sizes that are not positive integers should raise a `ValueError`."""
    with pytest.raises(ValueError, match="positive integer"):
        list(batch_iterate(input_size, [1, 2, 3]))


@pytest.mark.parametrize("n", [0, 1, 3])
def test_tee_creates_n_children(n: int) -> None:
    tee = Tee(iter([1, 2]), n)
    assert len(tee) == n
    assert all(list(child) == [1, 2] for child in tee)


@pytest.mark.parametrize("n", [-1, 2.5, True, "2"])
def test_tee_invalid_n(n: Any) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        Tee(iter([1, 2]), n)
