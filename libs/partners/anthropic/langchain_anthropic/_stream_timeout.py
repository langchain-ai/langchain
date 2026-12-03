"""Wall-clock bound on async streams that go silent.

`ChatAnthropic.stream_chunk_timeout` bounds two waits on the async streaming
path:

1. The wait for the stream to open (the awaited `messages.create(stream=True)`
    call, which returns once response headers arrive).
2. Each wait for the next server-sent event once the stream is open.

Anthropic sends `ping` SSE events while the model works. The SDK consumes them
internally, so this module observes them by wrapping the stream's raw SSE
iterator: any event (`ping` included) counts as liveness. This matters because
on current models thinking defaults to `display: "omitted"`, which emits no
deltas while the model thinks, so a healthy stream can go minutes between
content events with only pings in between.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any, Literal, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

STREAM_CHUNK_TIMEOUT_ENV_VAR = "LANGCHAIN_ANTHROPIC_STREAM_CHUNK_TIMEOUT_S"
DEFAULT_STREAM_CHUNK_TIMEOUT_S = 120.0


def _float_env(name: str, default: float) -> float:
    """Read a non-negative float env var, falling back to `default` with a warning.

    Negative values are rejected so a typo like `-10` can't silently disable the
    timeout it was meant to configure.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid value for %s=%r (not a float); falling back to %s.",
            name,
            raw,
            default,
        )
        return default
    if value < 0:
        logger.warning(
            "Invalid value for %s=%r (negative); falling back to %s.",
            name,
            raw,
            default,
        )
        return default
    return value


def _default_stream_chunk_timeout() -> float:
    return _float_env(STREAM_CHUNK_TIMEOUT_ENV_VAR, DEFAULT_STREAM_CHUNK_TIMEOUT_S)


def _validate_stream_chunk_timeout(value: float | None) -> float | None:
    """Replace a negative timeout with the env-driven default, with a warning.

    `None` and `0` are the documented off switches; a negative value (e.g. from
    a YAML/JSON config) is treated as a typo rather than silently disabling the
    timeout.
    """
    if value is not None and value < 0:
        fallback = _default_stream_chunk_timeout()
        logger.warning(
            "Invalid `stream_chunk_timeout=%r` (negative); falling back to %s. "
            "Pass `None` or `0` to disable.",
            value,
            fallback,
        )
        return fallback
    return value


class StreamChunkTimeoutError(TimeoutError):
    """Raised when an async stream sends nothing for `stream_chunk_timeout` seconds.

    Subclasses `TimeoutError` (which is `asyncio.TimeoutError` on Python 3.11+),
    so existing `except TimeoutError:` handlers keep catching it.

    Attributes mirror the WARNING log's `extra=` payload:

    - `timeout_s`: the configured timeout.
    - `model_name`: the model that was called.
    - `chunks_received`: stream events received before the stall.
    - `phase`: `"stream_open"` if the stream never opened (no response
        headers), `"stream"` if it went silent after opening.
    """

    def __init__(
        self,
        timeout_s: float,
        *,
        model_name: str | None = None,
        chunks_received: int = 0,
        phase: Literal["stream_open", "stream"] = "stream",
    ) -> None:
        """Build the error and its self-describing message."""
        self.timeout_s = timeout_s
        self.model_name = model_name
        self.chunks_received = chunks_received
        self.phase = phase
        context = [f"model={model_name}"] if model_name else []
        context.append(f"chunks_received={chunks_received}")
        what = (
            "Stream did not open (no response headers)"
            if phase == "stream_open"
            else "No streaming event received"
        )
        super().__init__(
            f"{what} for {timeout_s:.1f}s ({', '.join(context)}). The "
            f"connection may be open, but Anthropic sent no events (keepalive "
            f"pings count as events). Tune or disable via the `stream_chunk_timeout` "
            f"constructor kwarg (set to None or 0 to disable) or the "
            f"`{STREAM_CHUNK_TIMEOUT_ENV_VAR}` env var."
        )


def _log_timeout(
    timeout: float,
    model_name: str | None,
    chunks_received: int,
    phase: str,
) -> None:
    logger.warning(
        "langchain_anthropic.stream_chunk_timeout fired",
        extra={
            "source": "stream_chunk_timeout",
            "timeout_s": timeout,
            "model_name": model_name,
            "chunks_received": chunks_received,
            "phase": phase,
        },
    )


async def _await_stream_open(
    awaitable: Awaitable[T],
    timeout_s: float | None,
    *,
    model_name: str | None = None,
) -> T:
    """Await `awaitable` (the stream-open request), bounded by `timeout_s`.

    The bound covers the whole SDK call, including its internal retries.
    """
    if not timeout_s or timeout_s <= 0:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=timeout_s)
    except TimeoutError as e:
        _log_timeout(timeout_s, model_name, 0, "stream_open")
        raise StreamChunkTimeoutError(
            timeout_s, model_name=model_name, phase="stream_open"
        ) from e


def _track_sse_activity(stream: Any) -> Callable[[], float] | None:
    """Record when `stream` last received any SSE event, `ping` included.

    The anthropic SDK's `AsyncStream` drops `ping` events before yielding, so
    this wraps its raw SSE iterator (`_iter_events`, read lazily on the first
    `__anext__`) to see them. Returns a callable giving the loop time of the
    last event, or `None` if the stream doesn't have that hook, in which case
    only yielded events count as liveness.
    """
    iter_events = getattr(stream, "_iter_events", None)
    if not callable(iter_events):
        return None
    loop = asyncio.get_running_loop()
    last_event = loop.time()

    async def _tracked_iter_events() -> AsyncIterator[Any]:
        nonlocal last_event
        async for sse in iter_events():
            last_event = loop.time()
            yield sse

    try:
        stream._iter_events = _tracked_iter_events  # noqa: SLF001
    except AttributeError:
        return None
    return lambda: last_event


async def _astream_with_chunk_timeout(
    source: AsyncIterator[T],
    timeout_s: float | None,
    *,
    model_name: str | None = None,
    last_activity: Callable[[], float] | None = None,
) -> AsyncGenerator[T, None]:
    """Yield from `source`, raising if it goes silent for `timeout_s` seconds.

    If `timeout_s` is `None` or `<= 0`, yields directly with no bound.

    Otherwise the deadline for each item is `timeout_s` seconds after the later
    of the last yielded item and `last_activity()` (when given), so events the
    source consumes internally (keepalive pings) also keep the stream alive.
    On timeout, raises `StreamChunkTimeoutError` and logs a WARNING.

    When the timeout is active, the source is closed on any early exit
    (timeout, consumer break, exception) so the HTTP connection is released
    promptly.
    """
    if not timeout_s or timeout_s <= 0:
        async for item in source:
            yield item
        return

    loop = asyncio.get_running_loop()
    chunks_received = 0
    last_item = loop.time()
    it = source.__aiter__()
    try:
        while True:
            next_item = asyncio.ensure_future(it.__anext__())
            try:
                while True:
                    last_seen = last_item
                    if last_activity is not None:
                        last_seen = max(last_seen, last_activity())
                    remaining = last_seen + timeout_s - loop.time()
                    if remaining <= 0:
                        break
                    done, _ = await asyncio.wait({next_item}, timeout=remaining)
                    if done:
                        break
            finally:
                if not next_item.done():
                    next_item.cancel()
                    with contextlib.suppress(BaseException):
                        await next_item
            if next_item.cancelled():
                _log_timeout(timeout_s, model_name, chunks_received, "stream")
                raise StreamChunkTimeoutError(
                    timeout_s,
                    model_name=model_name,
                    chunks_received=chunks_received,
                    phase="stream",
                )
            try:
                item = next_item.result()
            except StopAsyncIteration:
                return
            chunks_received += 1
            last_item = loop.time()
            yield item
    finally:
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception as cleanup_exc:
                # Best-effort cleanup; don't mask the original exception.
                logger.debug(
                    "aclose() during _astream_with_chunk_timeout cleanup raised; "
                    "ignoring",
                    exc_info=cleanup_exc,
                )
