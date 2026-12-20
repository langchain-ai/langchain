"""Tests for caching and fallback behavior in `_signature_parameters`."""

from unittest.mock import patch

from langchain_core.utils._signature import (
    _cached_signature_parameters,
    _signature_parameters,
)


def test_signature_parameters_caches_hashable_callables() -> None:
    def sample(x: int, config: dict | None = None) -> int:
        return x

    _cached_signature_parameters.cache_clear()
    with patch(
        "langchain_core.utils._signature.inspect.signature",
        wraps=__import__("inspect").signature,
    ) as spy:
        first = _signature_parameters(sample)
        second = _signature_parameters(sample)

    assert first is second
    assert list(first) == ["x", "config"]
    assert spy.call_count == 1


def test_signature_parameters_handles_unhashable_callables() -> None:
    class UnhashableCallable:
        __hash__ = None  # type: ignore[assignment]

        def __call__(self, x: int, run_manager: object = None) -> int:
            return x

    obj = UnhashableCallable()
    params = _signature_parameters(obj)
    assert list(params) == ["x", "run_manager"]
