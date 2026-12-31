"""Provider-agnostic prompt caching middleware."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Literal

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ModelRequest,
    ModelResponse,
    ResponseT,
    TracePolicy,
    omit_payload,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain_core.language_models.chat_models import BaseChatModel

    from langchain.agents.middleware.types import ModelCallResult

# Chat model class (the model's own class or a base class) -> the provider
# package's prompt caching middleware, and whether it takes a `ttl`.
_PROVIDER_MIDDLEWARE: dict[str, tuple[str, str, bool]] = {
    "langchain_anthropic.chat_models.ChatAnthropic": (
        "langchain_anthropic.middleware",
        "AnthropicPromptCachingMiddleware",
        True,
    ),
    "langchain_aws.chat_models.bedrock.ChatBedrock": (
        "langchain_aws.middleware",
        "BedrockPromptCachingMiddleware",
        True,
    ),
    "langchain_aws.chat_models.bedrock_converse.ChatBedrockConverse": (
        "langchain_aws.middleware",
        "BedrockPromptCachingMiddleware",
        True,
    ),
    "langchain_fireworks.chat_models.ChatFireworks": (
        "langchain_fireworks.middleware",
        "FireworksPromptCachingMiddleware",
        False,
    ),
}


class PromptCachingMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Turn on prompt caching for whichever provider the request's model belongs to.

    Delegates each model call to the provider package's own caching middleware:

    - `ChatAnthropic` (including `ChatAnthropicBedrock`):
        `langchain_anthropic.middleware.AnthropicPromptCachingMiddleware`
    - `ChatBedrock` and `ChatBedrockConverse`:
        `langchain_aws.middleware.BedrockPromptCachingMiddleware`
    - `ChatFireworks`: `langchain_fireworks.middleware.FireworksPromptCachingMiddleware`

    Requests to any other model pass through unchanged, so the same agent can
    switch models without reconfiguring caching.

    Example:
        ```python
        from langchain.agents import create_agent
        from langchain.agents.middleware import PromptCachingMiddleware

        agent = create_agent("anthropic:claude-sonnet-5", middleware=[PromptCachingMiddleware()])
        ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(self, *, ttl: Literal["5m", "1h"] = "5m") -> None:
        """Initialize the middleware.

        Args:
            ttl: Cache lifetime, for providers whose caches take one (Anthropic and Bedrock).
        """
        super().__init__()
        self.ttl = ttl
        self._delegates: dict[str, AgentMiddleware[Any, Any, Any]] = {}

    def _delegate(self, model: BaseChatModel) -> AgentMiddleware[Any, Any, Any] | None:
        """Return the provider middleware for `model`, or `None` if it has none."""
        key = next(
            (
                path
                for cls in type(model).__mro__
                if (path := f"{cls.__module__}.{cls.__qualname__}") in _PROVIDER_MIDDLEWARE
            ),
            None,
        )
        if key is None:
            return None
        module, name, takes_ttl = _PROVIDER_MIDDLEWARE[key]
        if name not in self._delegates:
            kwargs: dict[str, Any] = {"unsupported_model_behavior": "ignore"}
            if takes_ttl:
                kwargs["ttl"] = self.ttl
            self._delegates[name] = getattr(importlib.import_module(module), name)(**kwargs)
        return self._delegates[name]

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelCallResult[ResponseT]:
        """Apply the provider's prompt caching to the model call."""
        delegate = self._delegate(request.model)
        if delegate is None:
            return handler(request)
        return delegate.wrap_model_call(request, handler)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelCallResult[ResponseT]:
        """Apply the provider's prompt caching to the model call (async version)."""
        delegate = self._delegate(request.model)
        if delegate is None:
            return await handler(request)
        return await delegate.awrap_model_call(request, handler)
