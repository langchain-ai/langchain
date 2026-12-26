"""Make a model run's OpenTelemetry span current while its provider is called.

`langsmith` can keep a run's span open while the run executes. Entering that span around
provider calls makes instrumented HTTP requests children of the model run. Each helper
returns its input unchanged when the run has no such span, which is the default.
"""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Coroutine, Iterator
    from contextlib import AbstractContextManager

    from langchain_core.callbacks.manager import BaseRunManager

T = TypeVar("T")


def _get_run_span_context(
    run_manager: BaseRunManager | None,
) -> AbstractContextManager[None] | None:
    """Return a reusable context for the run's span, or `None` if it has none."""
    if run_manager is None:
        return None
    # Deferred to avoid importing langsmith at module level (~132ms).
    from langsmith import run_helpers  # noqa: PLC0415

    from langchain_core.tracers.langchain import LangChainTracer  # noqa: PLC0415

    # Older `langsmith` versions do not have it.
    run_span_context = getattr(run_helpers, "RunSpanContext", None)
    if run_span_context is None:
        return None
    for handler in run_manager.handlers:
        if isinstance(handler, LangChainTracer) and (
            run := handler.run_map.get(str(run_manager.run_id))
        ):
            context: Any = run_span_context(run)
            if context.active:
                return cast("AbstractContextManager[None]", context)
    return None


def run_span(run_manager: BaseRunManager | None) -> AbstractContextManager[None]:
    """Return a context in which the run's span is current."""
    return _get_run_span_context(run_manager) or nullcontext()


def await_in_run_span(
    run_manager: BaseRunManager | None, coro: Coroutine[Any, Any, T]
) -> Coroutine[Any, Any, T]:
    """Return a coroutine that awaits `coro` with the run's span current."""
    context = _get_run_span_context(run_manager)
    return coro if context is None else _await_in(context, coro)


def iter_in_run_span(
    run_manager: BaseRunManager | None, items: Iterator[T]
) -> Iterator[T]:
    """Iterate with the run's span current only while each item is produced."""
    context = _get_run_span_context(run_manager)
    return items if context is None else _iter_in(context, items)


def aiter_in_run_span(
    run_manager: BaseRunManager | None, items: AsyncIterator[T]
) -> AsyncIterator[T]:
    """Async version of `iter_in_run_span`."""
    context = _get_run_span_context(run_manager)
    return items if context is None else _aiter_in(context, items)


async def _await_in(
    context: AbstractContextManager[None], coro: Coroutine[Any, Any, T]
) -> T:
    with context:
        return await coro


def _iter_in(context: AbstractContextManager[None], items: Iterator[T]) -> Iterator[T]:
    iterator = iter(items)
    try:
        while True:
            with context:
                try:
                    item = next(iterator)
                except StopIteration:
                    return
            yield item
    finally:
        # Spans the provider left open must end in the context they started in.
        if inspect.isgenerator(iterator):
            with context:
                iterator.close()


async def _aiter_in(
    context: AbstractContextManager[None], items: AsyncIterator[T]
) -> AsyncIterator[T]:
    iterator = aiter(items)
    try:
        while True:
            with context:
                try:
                    item = await anext(iterator)
                except StopAsyncIteration:
                    return
            yield item
    finally:
        # Spans the provider left open must end in the context they started in.
        if inspect.isasyncgen(iterator):
            with context:
                await iterator.aclose()
