"""Deadlines for opening and reading async Anthropic streams."""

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


def _default_stream_chunk_timeout() -> float:
    """Read the timeout from the environment, falling back on invalid values."""
    raw = os.environ.get(STREAM_CHUNK_TIMEOUT_ENV_VAR)
    if raw is not None:
        try:
            value = float(raw)
        except ValueError:
            reason = "not a float"
        else:
            if value < 0:
                reason = "negative"
            else:
                return value
        logger.warning(
            "Invalid value for %s=%r (%s); falling back to %s.",
            STREAM_CHUNK_TIMEOUT_ENV_VAR,
            raw,
            reason,
            DEFAULT_STREAM_CHUNK_TIMEOUT_S,
        )
    return DEFAULT_STREAM_CHUNK_TIMEOUT_S


def _validate_stream_chunk_timeout(value: float | None) -> float | None:
    """Replace a negative timeout with the env-driven default, with a warning."""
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
    """Raised when an async stream does not open in time or goes silent.

    Attributes:
    - `timeout_s`: the configured timeout.
    - `model_name`: the model that was called.
    - `chunks_received`: stream events received before the stall.
    - `phase`: `"stream_open"` if the stream did not open before the deadline,
        `"stream"` if it went silent after opening.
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
        if phase == "stream_open":
            detail = (
                f"Stream did not open within {timeout_s:.1f}s, "
                "including SDK retries and backoff."
            )
        else:
            detail = (
                f"No streaming event received for {timeout_s:.1f}s. "
                "Keepalive pings count as events."
            )
        super().__init__(
            f"{detail} ({', '.join(context)}). "
            f"Tune or disable via the `stream_chunk_timeout` "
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
    """Bound stream setup, including SDK retries and backoff."""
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
    """Track raw SSE activity because the SDK drops keepalive pings."""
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
    """Time each read, excluding caller pauses and extending the deadline on pings."""
    if not timeout_s or timeout_s <= 0:
        async for item in source:
            yield item
        return

    loop = asyncio.get_running_loop()
    chunks_received = 0
    it = source.__aiter__()
    try:
        while True:
            wait_started = loop.time()
            next_item = asyncio.ensure_future(it.__anext__())
            try:
                while True:
                    last_seen = wait_started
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
            yield item
    finally:
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception as cleanup_exc:
                logger.debug(
                    "aclose() during _astream_with_chunk_timeout cleanup raised; "
                    "ignoring",
                    exc_info=cleanup_exc,
                )
