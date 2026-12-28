"""Opportunistic cache affinity for OpenAI-format requests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from langchain.agents.middleware.types import AgentMiddleware, TracePolicy, omit_payload
from typing_extensions import override

from langchain_openai.chat_models import ChatOpenAI

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import (
        ModelCallResult,
        ModelRequest,
        ModelResponse,
    )

_PROMPT_CACHE_HOSTS = {"api.openai.com", "gateway.smith.langchain.com"}


def _supports_prompt_cache_key(model: ChatOpenAI) -> bool:
    """Check the actual SDK endpoints, including environment overrides."""
    clients = [
        client
        for client in (model.root_client, model.root_async_client)
        if client is not None
    ]
    urls = (urlparse(str(client.base_url)) for client in clients)
    return bool(clients) and all(
        url.scheme == "https" and url.hostname in _PROMPT_CACHE_HOSTS for url in urls
    )


class OpenAIPromptCachingMiddleware(AgentMiddleware):
    """Supply a default cache key to OpenAI and LangSmith Gateway model calls.

    OpenAI uses the key for cache routing. LangSmith Gateway uses its presence
    to opt Anthropic models in to automatic caching. Explicit request or model
    keys take precedence. Other OpenAI-compatible hosts are left unchanged.

    List this middleware after `ModelFallbackMiddleware` or other middleware
    that selects a model, so it checks the actual endpoint for each attempt.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(
        self, *, prompt_cache_key: Callable[[ModelRequest], str | None] | None = None
    ) -> None:
        """Configure an optional cache-key callback.

        Args:
            prompt_cache_key: Return a stable, non-sensitive key for the selected
                request, or `None` to leave the request unchanged.

        Raises:
            TypeError: If `prompt_cache_key` is neither callable nor `None`.
        """
        super().__init__()
        if prompt_cache_key is not None and not callable(prompt_cache_key):
            msg = "prompt_cache_key must be a callable or None, not a literal key."
            raise TypeError(msg)
        self.prompt_cache_key = prompt_cache_key

    def _with_cache_key(self, request: ModelRequest) -> ModelRequest:
        """Add the default as a call kwarg without replacing an explicit key."""
        model = request.model
        if (
            self.prompt_cache_key is None
            or not isinstance(model, ChatOpenAI)
            or not _supports_prompt_cache_key(model)
        ):
            return request
        settings = request.model_settings
        if "prompt_cache_key" in settings or "prompt_cache_key" in model.model_kwargs:
            return request
        extra_body = settings.get(
            "extra_body", model.model_kwargs.get("extra_body", model.extra_body)
        )
        if isinstance(extra_body, Mapping) and "prompt_cache_key" in extra_body:
            return request
        key = self.prompt_cache_key(request)
        if key is None:
            return request
        if not key.strip():
            msg = "prompt_cache_key must not be blank."
            raise ValueError(msg)
        return request.override(model_settings={**settings, "prompt_cache_key": key})

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Supply the cache key during a synchronous model call."""
        return handler(self._with_cache_key(request))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Supply the cache key during an asynchronous model call."""
        return await handler(self._with_cache_key(request))
