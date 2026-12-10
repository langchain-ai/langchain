"""Opt-in error handling for failed model generations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.exceptions import ModelError
from langchain_core.messages import AIMessage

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
from langchain.agents.structured_output import StructuredOutputValidationError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain_core.messages import BaseMessage


class ModelErrorMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Raise `ModelError` when the provider marks a generation as failed and returns no tool calls.

    Add this after `ModelFallbackMiddleware` to let a fallback handle the error.
    It does not retry calls or change model responses without an explicit error finish reason.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    @staticmethod
    def _raise_if_failed(message: BaseMessage) -> None:
        if (
            isinstance(message, AIMessage)
            and message.response_metadata.get("normalized_finish_reason") == "error"
            and not message.tool_calls
        ):
            msg = "The model provider ended the generation with an error"
            raise ModelError(msg)

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Check the completed synchronous model response for an error."""
        try:
            response = handler(request)
        except StructuredOutputValidationError as exc:
            self._raise_if_failed(exc.ai_message)
            raise
        if response.result:
            self._raise_if_failed(response.result[-1])
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        """Check the completed asynchronous model response for an error."""
        try:
            response = await handler(request)
        except StructuredOutputValidationError as exc:
            self._raise_if_failed(exc.ai_message)
            raise
        if response.result:
            self._raise_if_failed(response.result[-1])
        return response
