"""Unit tests for the provider-agnostic prompt caching middleware."""

from __future__ import annotations

import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    PromptCachingMiddleware,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain_core.language_models.chat_models import BaseChatModel


class _RecordingMiddleware(AgentMiddleware):
    """Stands in for a provider middleware and records how it was built."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.kwargs = kwargs

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(request.override(model_settings={"cached_by": type(self).__name__}))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(request.override(model_settings={"cached_by": type(self).__name__}))


class AnthropicPromptCachingMiddleware(_RecordingMiddleware):
    pass


class FireworksPromptCachingMiddleware(_RecordingMiddleware):
    pass


class ChatAnthropic:
    pass


ChatAnthropic.__module__ = "langchain_anthropic.chat_models"


class ChatAnthropicBedrock(ChatAnthropic):
    pass


ChatAnthropicBedrock.__module__ = "langchain_aws.chat_models.anthropic"


class ChatFireworks:
    pass


ChatFireworks.__module__ = "langchain_fireworks.chat_models"


class ChatOther:
    pass


@pytest.fixture(autouse=True)
def provider_middleware(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, middleware in (
        ("langchain_anthropic.middleware", AnthropicPromptCachingMiddleware),
        ("langchain_fireworks.middleware", FireworksPromptCachingMiddleware),
    ):
        module = ModuleType(name)
        setattr(module, middleware.__name__, middleware)
        monkeypatch.setitem(sys.modules, name, module)


def _request(model: object) -> ModelRequest:
    return ModelRequest(model=cast("BaseChatModel", model), messages=[HumanMessage("hi")])


def _invoke(middleware: PromptCachingMiddleware, model: object) -> ModelRequest:
    seen: list[ModelRequest] = []

    def handler(request: ModelRequest) -> ModelResponse:
        seen.append(request)
        return ModelResponse(result=[AIMessage("ok")])

    middleware.wrap_model_call(_request(model), handler)
    return seen[0]


def test_delegates_to_provider_middleware() -> None:
    middleware = PromptCachingMiddleware(ttl="1h")

    assert _invoke(middleware, ChatAnthropic()).model_settings == {
        "cached_by": "AnthropicPromptCachingMiddleware"
    }
    assert _invoke(middleware, ChatFireworks()).model_settings == {
        "cached_by": "FireworksPromptCachingMiddleware"
    }

    anthropic = middleware._delegates["AnthropicPromptCachingMiddleware"]
    fireworks = middleware._delegates["FireworksPromptCachingMiddleware"]
    assert cast("_RecordingMiddleware", anthropic).kwargs == {
        "unsupported_model_behavior": "ignore",
        "ttl": "1h",
    }
    assert cast("_RecordingMiddleware", fireworks).kwargs == {
        "unsupported_model_behavior": "ignore"
    }


def test_matches_base_class_from_another_package() -> None:
    """`ChatAnthropicBedrock` subclasses `ChatAnthropic`, so Anthropic caching applies."""
    request = _invoke(PromptCachingMiddleware(), ChatAnthropicBedrock())

    assert request.model_settings == {"cached_by": "AnthropicPromptCachingMiddleware"}


def test_reuses_provider_middleware() -> None:
    middleware = PromptCachingMiddleware()
    _invoke(middleware, ChatAnthropic())
    delegate = middleware._delegates["AnthropicPromptCachingMiddleware"]

    _invoke(middleware, ChatAnthropic())

    assert middleware._delegates["AnthropicPromptCachingMiddleware"] is delegate


def test_passes_through_other_models() -> None:
    middleware = PromptCachingMiddleware()
    request = _request(ChatOther())
    seen: list[ModelRequest] = []

    def handler(model_request: ModelRequest) -> ModelResponse:
        seen.append(model_request)
        return ModelResponse(result=[AIMessage("ok")])

    middleware.wrap_model_call(request, handler)

    assert seen == [request]
    assert middleware._delegates == {}


async def test_async_delegates_to_provider_middleware() -> None:
    seen: list[ModelRequest] = []

    async def handler(request: ModelRequest) -> ModelResponse:
        seen.append(request)
        return ModelResponse(result=[AIMessage("ok")])

    await PromptCachingMiddleware().awrap_model_call(_request(ChatAnthropic()), handler)

    assert seen[0].model_settings == {"cached_by": "AnthropicPromptCachingMiddleware"}
