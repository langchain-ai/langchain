"""Wire-level tests for `OpenAIPromptCachingMiddleware`."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain.agents.middleware.types import InputAgentState, ModelRequest
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from langchain_openai import ChatOpenAI
from langchain_openai._compat import httpx
from langchain_openai.middleware import OpenAIPromptCachingMiddleware


def test_trace_policy_omits_hook_inputs() -> None:
    policy = OpenAIPromptCachingMiddleware.trace_policy
    assert policy.process_inputs is not None
    assert policy.process_inputs({"messages": [HumanMessage("hi")]}) == {}


def test_constructor_rejects_string_prompt_cache_key() -> None:
    with pytest.raises(TypeError, match="prompt_cache_key must be a callable or None"):
        OpenAIPromptCachingMiddleware(prompt_cache_key="shared-prefix")  # type: ignore[arg-type]


def cache_key(request: ModelRequest) -> str | None:
    return "shared-prefix" if request.messages[-1].content == "hi" else None


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    ("base_url", "responses", "settings", "callback", "expected"),
    [
        (
            "https://gateway.smith.langchain.com/v1",
            True,
            {},
            cache_key,
            "shared-prefix",
        ),
        ("https://api.openai.com/v1", False, {}, cache_key, "shared-prefix"),
        ("https://compatible.example/v1", True, {}, cache_key, None),
        ("https://api.openai.com/v1", False, {}, None, None),
        ("https://api.openai.com/v1", False, {}, lambda _: None, None),
        (
            "https://gateway.smith.langchain.com/v1",
            True,
            {"model_kwargs": {"prompt_cache_key": "explicit"}},
            cache_key,
            "explicit",
        ),
        (
            "https://gateway.smith.langchain.com/v1",
            True,
            {"extra_body": {"prompt_cache_key": "explicit"}},
            cache_key,
            "explicit",
        ),
    ],
)
async def test_prompt_cache_key_at_request_boundary(
    base_url: str,
    responses: bool,
    settings: dict[str, Any],
    callback: Callable[[ModelRequest], str | None] | None,
    expected: str | None,
    *,
    async_call: bool,
) -> None:
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if responses:
            assert request.url.path == "/v1/responses"
            return httpx.Response(
                200,
                json={"id": "resp_1", "model": "test-model", "output": []},
            )
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"role": "assistant", "content": "done"}}],
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            model = ChatOpenAI(
                model="test-model",
                base_url=base_url,
                api_key=SecretStr("test-key"),
                use_responses_api=responses,
                http_client=sync_client,
                http_async_client=async_client,
                **settings,
            )
            middleware = OpenAIPromptCachingMiddleware(prompt_cache_key=callback)
            agent = create_agent(model, middleware=[middleware])
            state = InputAgentState(messages=[HumanMessage("hi")])
            if async_call:
                await agent.ainvoke(state)
                await model.ainvoke("outside the agent")
            else:
                agent.invoke(state)
                model.invoke("outside the agent")

    agent_body, standalone_body = bodies
    if expected is None:
        assert "prompt_cache_key" not in agent_body
    else:
        assert agent_body["prompt_cache_key"] == expected
    if settings:
        assert standalone_body["prompt_cache_key"] == "explicit"
    else:
        assert "prompt_cache_key" not in standalone_body


@pytest.mark.parametrize("async_call", [False, True])
async def test_fallback_checks_the_selected_endpoint(*, async_call: bool) -> None:
    keys: list[str | None] = []

    def respond(request: httpx.Request) -> httpx.Response:
        keys.append(json.loads(request.content).get("prompt_cache_key"))
        if request.url.host == "gateway.smith.langchain.com":
            return httpx.Response(500, json={"error": {"message": "unavailable"}})
        return httpx.Response(
            200, json={"id": "resp_1", "model": "test-model", "output": []}
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            models = [
                ChatOpenAI(
                    model="test-model",
                    base_url=base_url,
                    api_key=SecretStr("test-key"),
                    max_retries=0,
                    use_responses_api=True,
                    http_client=sync_client,
                    http_async_client=async_client,
                )
                for base_url in (
                    "https://gateway.smith.langchain.com/v1",
                    "https://compatible.example/v1",
                )
            ]
            agent = create_agent(
                models[0],
                middleware=[
                    ModelFallbackMiddleware(models[1]),
                    OpenAIPromptCachingMiddleware(prompt_cache_key=cache_key),
                ],
            )
            state = InputAgentState(messages=[HumanMessage("hi")])
            if async_call:
                await agent.ainvoke(state)
            else:
                agent.invoke(state)

    assert keys == ["shared-prefix", None]
