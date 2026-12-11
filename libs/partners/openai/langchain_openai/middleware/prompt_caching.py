"""Opportunistic cache affinity for OpenAI-format requests."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from langchain.agents.middleware.types import AgentMiddleware
from typing_extensions import override

from langchain_openai.chat_models.base import _PROMPT_CACHE_KEY

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from langchain.agents.middleware.types import (
        ModelCallResult,
        ModelRequest,
        ModelResponse,
    )


class OpenAIPromptCachingMiddleware(AgentMiddleware):
    """Supply a default cache key to OpenAI and LangSmith Gateway model calls.

    OpenAI uses the key for cache routing. LangSmith Gateway uses its presence
    to opt Anthropic models in to automatic caching. Explicit request or model
    keys take precedence. Other OpenAI-compatible hosts are left unchanged.
    """

    def __init__(self, *, prompt_cache_key: str) -> None:
        """Set a stable, non-sensitive key for requests that share a prefix."""
        super().__init__()
        if not prompt_cache_key.strip():
            msg = "prompt_cache_key must not be blank."
            raise ValueError(msg)
        self.prompt_cache_key = prompt_cache_key

    @contextmanager
    def _cache_scope(self) -> Iterator[None]:
        """Limit the default to this model call and its fallback attempts."""
        token = _PROMPT_CACHE_KEY.set(self.prompt_cache_key)
        try:
            yield
        finally:
            _PROMPT_CACHE_KEY.reset(token)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Supply the cache key during a synchronous model call."""
        with self._cache_scope():
            return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Supply the cache key during an asynchronous model call."""
        with self._cache_scope():
            return await handler(request)
