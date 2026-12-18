"""Run a chat model's provider call with the model's own run as the tracing parent.

`set_config_context` makes a runnable's run the LangSmith tracing parent while its
body executes, but a chat model calls its provider (`_generate`, `_stream`, ...)
without doing the same for the model run. Anything traced during that call, such
as an instrumented HTTP request, therefore nests under the enclosing runnable
instead of under the model run that made it.

These helpers run the provider call inside a copied context where the model run
is the tracing parent. LangSmith versions that make the parent run the current
OpenTelemetry span (`LANGSMITH_OTEL_RUN_CONTEXT`) pick this up, so outgoing
`traceparent` headers name the model run. When there is no LangChain tracer, they
call straight through.
"""

from __future__ import annotations

import asyncio
from contextvars import Context, copy_context
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

    from langchain_core.callbacks import (
        AsyncCallbackManagerForLLMRun,
        CallbackManagerForLLMRun,
    )

_T = TypeVar("_T")


def model_run_context(
    run_manager: CallbackManagerForLLMRun | AsyncCallbackManagerForLLMRun | None,
) -> Context | None:
    """Return a copied context whose tracing parent is the model's run.

    Args:
        run_manager: The run manager for the model run.

    Returns:
        The context, or `None` if the run isn't traced by a `LangChainTracer`.
    """
    if run_manager is None:
        return None
    # Deferred to avoid importing langsmith at module level.
    from langchain_core.tracers.langchain import LangChainTracer  # noqa: PLC0415

    tracer = next(
        (h for h in run_manager.handlers if isinstance(h, LangChainTracer)), None
    )
    if tracer is None:
        return None
    run = tracer.run_map.get(str(run_manager.run_id))
    if run is None:
        return None

    from langsmith.run_helpers import _set_tracing_context  # noqa: PLC0415

    context = copy_context()
    context.run(_set_tracing_context, {"parent": run})
    return context


def call_in_context(
    context: Context | None, func: Callable[..., _T], *args: Any, **kwargs: Any
) -> _T:
    """Call `func` inside `context`, or directly if `context` is `None`."""
    if context is None:
        return func(*args, **kwargs)
    return context.run(func, *args, **kwargs)


async def acall_in_context(context: Context | None, coro: Awaitable[_T]) -> _T:
    """Await `coro` inside `context`, or directly if `context` is `None`."""
    if context is None:
        return await coro
    return await asyncio.create_task(coro, context=context)  # type: ignore[arg-type]


def iter_in_context(
    context: Context | None,
    factory: Callable[..., Iterator[_T]],
    *args: Any,
    **kwargs: Any,
) -> Iterator[_T]:
    """Create and advance an iterator inside `context`.

    Only the iterator's own code runs in `context`. The consumer's code between
    chunks keeps the caller's context, so the model run doesn't leak into it.
    """
    if context is None:
        yield from factory(*args, **kwargs)
        return
    iterator = context.run(factory, *args, **kwargs)
    try:
        while True:
            try:
                chunk = context.run(next, iterator)
            except StopIteration:
                return
            yield chunk
    finally:
        if (close := getattr(iterator, "close", None)) is not None:
            context.run(close)


async def aiter_in_context(
    context: Context | None,
    factory: Callable[..., AsyncIterator[_T]],
    *args: Any,
    **kwargs: Any,
) -> AsyncIterator[_T]:
    """Async counterpart to `iter_in_context`."""
    if context is None:
        async for chunk in factory(*args, **kwargs):
            yield chunk
        return
    iterator = context.run(factory, *args, **kwargs)
    try:
        while True:
            try:
                chunk = await asyncio.create_task(
                    anext(iterator),  # type: ignore[arg-type]
                    context=context,
                )
            except StopAsyncIteration:
                return
            yield chunk
    finally:
        if (aclose := getattr(iterator, "aclose", None)) is not None:
            await asyncio.create_task(aclose(), context=context)
