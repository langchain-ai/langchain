"""Helpers for creating Anthropic API clients.

The sync httpx client is cached so instances of ChatAnthropic share it. The async
client is not: its connections belong to the event loop that opened them, so it
must not be shared between models that may run in different event loops.

Logic is largely replicated from anthropic._base_client.
"""

from __future__ import annotations

import asyncio
import os
from functools import lru_cache
from typing import Any

import anthropic

_NOT_GIVEN: Any = object()


class _SyncHttpxClientWrapper(anthropic.DefaultHttpxClient):
    """Borrowed from anthropic._base_client."""

    def __del__(self) -> None:
        try:
            if self.is_closed:
                return
            self.close()
        except Exception:  # noqa: S110
            pass


class _AsyncHttpxClientWrapper(anthropic.DefaultAsyncHttpxClient):
    """Borrowed from anthropic._base_client."""

    def __del__(self) -> None:
        try:
            if self.is_closed:
                return
            # TODO(someday): support non asyncio runtimes here
            asyncio.get_running_loop().create_task(self.aclose())
        except Exception:  # noqa: S110
            pass


def _get_default_httpx_client(
    *,
    base_url: str | None,
    timeout: Any = _NOT_GIVEN,
    anthropic_proxy: str | None = None,
) -> _SyncHttpxClientWrapper:
    # `anthropic.Timeout` is unhashable, so key the cache on its fields instead.
    if isinstance(timeout, anthropic.Timeout):
        timeout = tuple(timeout.as_dict().items())
    return _get_cached_httpx_client(
        base_url=base_url, timeout=timeout, anthropic_proxy=anthropic_proxy
    )


@lru_cache
def _get_cached_httpx_client(
    *,
    base_url: str | None,
    timeout: Any,
    anthropic_proxy: str | None,
) -> _SyncHttpxClientWrapper:
    kwargs: dict[str, Any] = {
        "base_url": base_url
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "https://api.anthropic.com",
    }
    if isinstance(timeout, tuple):
        kwargs["timeout"] = anthropic.Timeout(**dict(timeout))
    elif timeout is not _NOT_GIVEN:
        kwargs["timeout"] = timeout
    if anthropic_proxy is not None:
        kwargs["proxy"] = anthropic_proxy
    return _SyncHttpxClientWrapper(**kwargs)


def _get_default_async_httpx_client(
    *,
    base_url: str | None,
    timeout: Any = _NOT_GIVEN,
    anthropic_proxy: str | None = None,
) -> _AsyncHttpxClientWrapper:
    """Build a new async httpx client for one model.

    Not cached, unlike the sync client: sharing one between models lets a model
    in a new event loop pick up a connection opened in an earlier, closed loop
    (`RuntimeError: Event loop is closed`). The SDK hides this today by retrying
    on a fresh connection, at the cost of a failed attempt and a backoff delay.
    """
    kwargs: dict[str, Any] = {
        "base_url": base_url
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "https://api.anthropic.com",
    }
    if timeout is not _NOT_GIVEN:
        kwargs["timeout"] = timeout
    if anthropic_proxy is not None:
        kwargs["proxy"] = anthropic_proxy
    return _AsyncHttpxClientWrapper(**kwargs)
