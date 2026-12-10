"""Tests for opt-in handling of failed model generations."""

import pytest
from langchain_core.exceptions import ModelError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from langchain.agents import create_agent
from langchain.agents.middleware import (
    InputAgentState,
    ModelErrorMiddleware,
    ModelFallbackMiddleware,
)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_failed_generation_is_reported_only_when_enabled(*, asynchronous: bool) -> None:
    failure = AIMessage(
        "Starting the operation", response_metadata={"normalized_finish_reason": "error"}
    )
    inputs: InputAgentState = {"messages": [HumanMessage("Run the operation")]}
    agent = create_agent(GenericFakeChatModel(messages=iter([failure])))
    result = await agent.ainvoke(inputs) if asynchronous else agent.invoke(inputs)
    assert result["messages"][-1].content == failure.content

    guarded = create_agent(
        GenericFakeChatModel(messages=iter([failure])), middleware=[ModelErrorMiddleware()]
    )
    with pytest.raises(ModelError, match="ended the generation with an error"):
        await guarded.ainvoke(inputs) if asynchronous else guarded.invoke(inputs)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_failed_generation_can_use_fallback(*, asynchronous: bool) -> None:
    primary = GenericFakeChatModel(
        messages=iter([AIMessage("", response_metadata={"normalized_finish_reason": "error"})])
    )
    fallback = GenericFakeChatModel(messages=iter([AIMessage("fallback answer")]))
    agent = create_agent(
        primary, middleware=[ModelFallbackMiddleware(fallback), ModelErrorMiddleware()]
    )
    inputs: InputAgentState = {"messages": [HumanMessage("request")]}
    result = await agent.ainvoke(inputs) if asynchronous else agent.invoke(inputs)
    assert result["messages"][-1].content == "fallback answer"
