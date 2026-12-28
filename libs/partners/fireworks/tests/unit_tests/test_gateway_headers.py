"""Tests for construction-time gateway headers on Fireworks requests."""

import json
from contextlib import nullcontext
from typing import Any

import fireworks
import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.load import dumpd
from langchain_core.utils._gateway import langsmith_gateway
from pydantic import BaseModel, SecretStr

from langchain_fireworks import ChatFireworks

MODEL_NAME = "accounts/fireworks/models/test-model"


class _CaptureStart(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls: list[tuple[Any, Any]] = []

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, **kwargs: Any
    ) -> None:
        self.calls.append((serialized, kwargs))


def _response(request: httpx.Request) -> httpx.Response:
    message = {"role": "assistant", "content": "hello"}
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    if json.loads(request.content).get("stream"):
        events = [
            {"choices": [{"index": 0, "delta": message, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
        ]
        content = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(
            200,
            text=content + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(
        200,
        json={
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": usage,
        },
    )


@pytest.fixture
def outbound_requests(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Route SDK clients built by `ChatFireworks` through a mock transport."""
    requests: list[Any] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(request)

    transport = httpx.MockTransport(handle)

    def sync_client(**kwargs: Any) -> fireworks.Fireworks:
        return fireworks.Fireworks(
            **kwargs, http_client=httpx.Client(transport=transport)
        )

    def async_client(**kwargs: Any) -> fireworks.AsyncFireworks:
        return fireworks.AsyncFireworks(
            **kwargs, http_client=httpx.AsyncClient(transport=transport)
        )

    monkeypatch.setattr("langchain_fireworks.chat_models.Fireworks", sync_client)
    monkeypatch.setattr("langchain_fireworks.chat_models.AsyncFireworks", async_client)
    return requests


@pytest.mark.parametrize("initial_gateway", ["none", "empty", "headers"])
@pytest.mark.parametrize("async_call", [False, True])
async def test_gateway_headers_captured_at_construction(
    initial_gateway: str, outbound_requests: list[Any], *, async_call: bool
) -> None:
    context = (
        langsmith_gateway(
            api_key="original-api-secret",
            base_url="https://original-gateway.test",
            headers={"X-Service-Key": "original-header-secret"}
            if initial_gateway == "headers"
            else {},
        )
        if initial_gateway != "none"
        else nullcontext()
    )
    with context:
        llm = ChatFireworks(
            model=MODEL_NAME,
            api_key=SecretStr("provider-key"),
            base_url="https://provider.test/v1",
        )
    with langsmith_gateway(
        api_key="other-api-secret",
        base_url="https://other-gateway.test",
        headers={"X-Service-Key": "other-secret", "X-Other-Key": "other-secret"},
    ):

        class Wrapper(BaseModel):
            model: ChatFireworks

        assert Wrapper(model=llm).model is llm
        if async_call:
            await llm.ainvoke("hello")
        else:
            llm.invoke("hello")
    if async_call:
        await llm.ainvoke("hello")
    else:
        llm.invoke("hello")

    assert len(outbound_requests) == 2
    for request in outbound_requests:
        assert request.headers.get("x-service-key") == (
            "original-header-secret" if initial_gateway == "headers" else None
        )
        assert "x-other-key" not in request.headers
        assert "other-secret" not in json.dumps(dict(request.headers))


@pytest.mark.parametrize("gateway", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("header_source", ["model", "invoke"])
async def test_gateway_headers_at_request_boundary(
    outbound_requests: list[Any],
    header_source: str,
    *,
    gateway: bool,
    stream: bool,
    async_call: bool,
) -> None:
    headers: dict[str, Any] = {"x-service-key": "forged", "X-CUSTOM": "kept"}
    original_headers = headers.copy()
    capture = _CaptureStart()
    context = (
        langsmith_gateway(
            api_key="gateway-api-secret",
            headers={"X-Service-Key": "gateway-header-secret"},
        )
        if gateway
        else nullcontext()
    )
    with context:
        llm = ChatFireworks(
            model=MODEL_NAME,
            api_key=SecretStr("provider-key"),
            model_kwargs={"extra_headers": headers} if header_source == "model" else {},
        )
    kwargs: dict[str, Any] = (
        {"extra_headers": headers} if header_source == "invoke" else {}
    )
    config: Any = {"callbacks": [capture]}
    result: Any
    if async_call and stream:
        result = [chunk async for chunk in llm.astream("hello", config, **kwargs)]
    elif async_call:
        result = await llm.ainvoke("hello", config, **kwargs)
    elif stream:
        result = list(llm.stream("hello", config, **kwargs))
    else:
        result = llm.invoke("hello", config, **kwargs)

    assert result
    assert len(outbound_requests) == 1
    request = outbound_requests[0]
    assert request.headers.get_list("x-service-key") == [
        "gateway-header-secret" if gateway else "forged"
    ]
    assert request.headers["x-custom"] == "kept"
    assert headers == original_headers
    assert capture.calls
    for secret in ("gateway-header-secret", "gateway-api-secret"):
        assert secret not in request.content.decode()
        assert secret not in json.dumps(dumpd(llm))
        assert secret not in str(llm.model_dump())
        assert secret not in str(capture.calls)


def test_no_gateway_headers_outside_context(outbound_requests: list[Any]) -> None:
    with langsmith_gateway(
        api_key="gateway-api-secret", headers={"X-Service-Key": "secret"}
    ):
        pass
    llm = ChatFireworks(model=MODEL_NAME, api_key=SecretStr("provider-key"))
    llm.invoke("hello")

    assert len(outbound_requests) == 1
    assert "x-service-key" not in outbound_requests[0].headers
