"""Model fallback middleware for agents.

When an outer caching middleware modifies a request, those changes happen before
the fallback loop runs. Provider-specific cache settings can cause API errors if
the loop reuses them with a different provider. This middleware therefore strips
unsupported Anthropic `cache_control` markers, Fireworks cache settings, shared
`prompt_cache_key` values, and OpenAI `prompt_cache_breakpoint` markers from each
fallback attempt, while preserving settings accepted by the selected fallback.

This provider knowledge lives here because an outer caching middleware never
re-runs during fallback and therefore cannot clean up after itself.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ModelRequest,
    ModelResponse,
    ResponseT,
)
from langchain.chat_models import init_chat_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AnyMessage, SystemMessage

logger = logging.getLogger(__name__)

_FIREWORKS_LLM_TYPE = "fireworks-chat"
_FIREWORKS_SESSION_AFFINITY_HEADER = "x-session-affinity"
_CACHE_CONTROL = "cache_control"
_PROMPT_CACHE_BREAKPOINT = "prompt_cache_breakpoint"


def _sanitize_content_blocks(
    content: str | list[str | dict[str, Any]],
    keys_to_strip: tuple[str, ...],
) -> str | list[str | dict[str, Any]]:
    """Remove unsupported cache markers from message content blocks."""
    if not isinstance(content, list):
        return content

    sanitized_content: list[str | dict[str, Any]] = []
    changed = False

    for block in content:
        if not isinstance(block, dict):
            sanitized_content.append(block)
            continue

        sanitized_block, block_changed = _without_cache_markers_from_content_block(
            block, keys_to_strip
        )
        changed = changed or block_changed
        sanitized_content.append(sanitized_block)

    return sanitized_content if changed else content


def _sanitize_system_message(
    system_message: SystemMessage | None,
    keys_to_strip: tuple[str, ...],
) -> SystemMessage | None:
    """Remove unsupported cache markers from a system message."""
    if system_message is None:
        return None

    sanitized_content = _sanitize_content_blocks(system_message.content, keys_to_strip)
    if sanitized_content is system_message.content:
        return system_message

    return system_message.model_copy(update={"content": sanitized_content})


def _sanitize_messages(
    messages: list[AnyMessage],
    keys_to_strip: tuple[str, ...],
) -> list[AnyMessage]:
    """Remove unsupported cache markers from request messages."""
    sanitized_messages: list[AnyMessage] = []
    changed = False

    for message in messages:
        sanitized_message, message_changed = _sanitize_message(message, keys_to_strip)
        changed = changed or message_changed
        sanitized_messages.append(sanitized_message)

    return sanitized_messages if changed else messages


def _sanitize_tools(
    tools: list[BaseTool | dict[str, Any]],
) -> list[BaseTool | dict[str, Any]]:
    """Remove Anthropic cache markers from tool payloads."""
    sanitized_tools: list[BaseTool | dict[str, Any]] = []
    changed = False

    for tool in tools:
        sanitized_tool: BaseTool | dict[str, Any]
        if isinstance(tool, BaseTool):
            sanitized_tool, tool_changed = _sanitize_base_tool(tool)
        else:
            sanitized_tool, tool_changed = _sanitize_dict_tool(tool)

        changed = changed or tool_changed
        sanitized_tools.append(sanitized_tool)

    return sanitized_tools if changed else tools


def _sanitize_request_for_fallback(
    request: ModelRequest[ContextT],
    fallback_model: BaseChatModel | None = None,
) -> ModelRequest[ContextT]:
    """Sanitize provider-specific cache settings before a fallback attempt."""
    overrides: dict[str, Any] = {}
    supports_anthropic_cache = _supports_anthropic_cache_control(fallback_model)
    supports_prompt_cache_breakpoints = _supports_prompt_cache_breakpoints(fallback_model)

    block_keys_to_strip: list[str] = []
    if not supports_anthropic_cache:
        block_keys_to_strip.append(_CACHE_CONTROL)
    if not supports_prompt_cache_breakpoints:
        block_keys_to_strip.append(_PROMPT_CACHE_BREAKPOINT)
    block_keys = tuple(block_keys_to_strip)

    model_settings = request.model_settings
    model_settings_changed = False

    if not supports_anthropic_cache:
        model_settings, cache_control_changed = _without_cache_control(model_settings)
        model_settings_changed = model_settings_changed or cache_control_changed

    if not _supports_fireworks_prompt_cache(fallback_model):
        model_settings, fireworks_cache_changed = _without_fireworks_session_affinity(
            model_settings
        )
        model_settings_changed = model_settings_changed or fireworks_cache_changed

    if not _supports_prompt_cache_key(fallback_model) and "prompt_cache_key" in model_settings:
        model_settings = {
            key: value for key, value in model_settings.items() if key != "prompt_cache_key"
        }
        model_settings_changed = True

    if model_settings_changed:
        overrides["model_settings"] = model_settings

    if block_keys:
        system_message = _sanitize_system_message(request.system_message, block_keys)
        if system_message is not request.system_message:
            overrides["system_message"] = system_message

        messages = _sanitize_messages(request.messages, block_keys)
        if messages is not request.messages:
            overrides["messages"] = messages

    if not supports_anthropic_cache:
        tools = _sanitize_tools(request.tools)
        if tools is not request.tools:
            overrides["tools"] = tools

    if not overrides:
        return request

    # Log only the field names that changed, never request content (may contain
    # prompt data or PII).
    logger.debug(
        "Stripped provider-specific cache settings from %s before fallback attempt",
        sorted(overrides),
    )

    return request.override(**overrides)


def _sanitize_message(
    message: AnyMessage,
    keys_to_strip: tuple[str, ...],
) -> tuple[AnyMessage, bool]:
    """Remove unsupported cache markers from a single message.

    Returns:
        The sanitized message (the original instance when unchanged) and whether
            any marker was removed.
    """
    sanitized_content = _sanitize_content_blocks(message.content, keys_to_strip)
    if sanitized_content is message.content:
        return message, False

    return message.model_copy(update={"content": sanitized_content}), True


def _sanitize_base_tool(tool: BaseTool) -> tuple[BaseTool, bool]:
    """Remove Anthropic cache markers from a `BaseTool` payload.

    Returns:
        The sanitized tool (the original instance when unchanged) and whether any
            marker was removed.

            Emptied `extras` collapse back to `None`.
    """
    if not tool.extras:
        return tool, False

    sanitized_extras, changed = _without_cache_control(tool.extras)
    if not changed:
        return tool, False

    return tool.model_copy(update={"extras": sanitized_extras or None}), True


def _sanitize_dict_tool(tool: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Remove Anthropic cache markers from a dict-style tool payload.

    Returns:
        The sanitized tool (the original instance when unchanged) and whether any
            marker was removed.

            Emptied `extras` collapse back to `None`.
    """
    sanitized_tool, changed = _without_cache_control(tool)

    extras = sanitized_tool.get("extras")
    if not isinstance(extras, dict):
        return sanitized_tool, changed

    sanitized_extras, extras_changed = _without_cache_control(extras)
    if not extras_changed:
        return sanitized_tool, changed

    return {**sanitized_tool, "extras": sanitized_extras or None}, True


def _without_keys(
    payload: dict[str, Any],
    keys: tuple[str, ...],
) -> tuple[dict[str, Any], bool]:
    """Return payload without `keys`, plus whether anything changed."""
    if not any(key in payload for key in keys):
        return payload, False

    return (
        {key: value for key, value in payload.items() if key not in keys},
        True,
    )


def _without_cache_control(payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return payload without `cache_control`, plus whether anything changed."""
    return _without_keys(payload, (_CACHE_CONTROL,))


def _without_fireworks_session_affinity(
    model_settings: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Return model settings without the Fireworks-specific affinity header."""
    extra_headers = model_settings.get("extra_headers")
    if not isinstance(extra_headers, Mapping):
        return model_settings, False

    sanitized_headers = {
        key: value
        for key, value in extra_headers.items()
        if not (isinstance(key, str) and key.lower() == _FIREWORKS_SESSION_AFFINITY_HEADER)
    }
    if len(sanitized_headers) == len(extra_headers):
        return model_settings, False

    sanitized_settings = dict(model_settings)
    if sanitized_headers:
        sanitized_settings["extra_headers"] = sanitized_headers
    else:
        sanitized_settings.pop("extra_headers")
    return sanitized_settings, True


def _without_cache_markers_from_content_block(
    block: dict[str, Any],
    keys_to_strip: tuple[str, ...],
) -> tuple[dict[str, Any], bool]:
    """Return a content block without the given cache markers.

    Strips the markers from the block itself and from its nested `extras` and
    `metadata` payloads.

    Returns:
        The sanitized block (the original instance when unchanged) and whether any
            marker was removed.
    """
    sanitized_block, changed = _without_keys(block, keys_to_strip)

    for nested_key in ("extras", "metadata"):
        nested_payload = sanitized_block.get(nested_key)
        if not isinstance(nested_payload, dict):
            continue

        sanitized_payload, nested_changed = _without_keys(nested_payload, keys_to_strip)
        if not nested_changed:
            continue

        if sanitized_block is block:
            sanitized_block = dict(block)
        sanitized_block[nested_key] = sanitized_payload
        changed = True

    return sanitized_block, changed


# `_llm_type` values that indicate a model speaks an Anthropic-compatible API
# and therefore accepts `cache_control` markers. Direct Anthropic models
# (`ChatAnthropic`) report `"anthropic-chat"`; Bedrock-hosted Claude
# (`ChatAnthropicBedrock`, a `ChatAnthropic` subclass in `langchain-aws`) reports
# `"anthropic-bedrock-chat"` and translates the top-level kwarg into block-level
# breakpoints inside the inherited `ChatAnthropic._get_request_payload`, while
# content-block and tool `cache_control` markers pass through unchanged.
# Vertex-hosted Claude (`ChatAnthropicVertex` in `langchain-google`) reports
# `"anthropic-chat-vertexai"` and nests the same marker shape through its own
# request builder — not the shared `ChatAnthropic` method. All three keep prompt
# caching intact on fallback.
#
# Keep this set in sync with those classes' `_llm_type` values, which live in
# separate repositories. If a value drifts or a new Anthropic transport ships,
# the failure mode is silent loss of prompt caching (markers stripped from a
# model that supports them), not a hard error — so CI here will not catch it.
_ANTHROPIC_LLM_TYPES: frozenset[str] = frozenset(
    {
        "anthropic-chat",
        "anthropic-bedrock-chat",
        "anthropic-chat-vertexai",
    }
)


def _supports_anthropic_cache_control(model: BaseChatModel | None) -> bool:
    """Return whether `model` accepts Anthropic `cache_control` markers.

    Checked via `_llm_type` so the decision is provider-based rather than
    model-name-based: any Anthropic-compatible model (including future model IDs
    we have not seen) keeps its cache markers on fallback, while OpenAI, Gemini,
    and other non-Anthropic providers get a sanitized request.
    """
    llm_type = getattr(model, "_llm_type", None)
    return isinstance(llm_type, str) and llm_type in _ANTHROPIC_LLM_TYPES


def _supports_fireworks_prompt_cache(model: BaseChatModel | None) -> bool:
    """Return whether `model` accepts the Fireworks session-affinity header."""
    return getattr(model, "_llm_type", None) == _FIREWORKS_LLM_TYPE


def _supports_prompt_cache_key(model: BaseChatModel | None) -> bool:
    """Return whether `model` accepts the shared `prompt_cache_key` parameter."""
    llm_type = getattr(model, "_llm_type", None)
    return isinstance(llm_type, str) and llm_type in {
        _FIREWORKS_LLM_TYPE,
        "openai-chat",
        "azure-openai-chat",
    }


def _supports_prompt_cache_breakpoints(model: BaseChatModel | None) -> bool:
    """Return whether `model` accepts OpenAI `prompt_cache_breakpoint` markers.

    Reads the capability from `model.profile`, so aliases, Azure deployment
    names, and proxy model names resolve without parsing the model ID. A missing
    profile or capability means unknown, which is treated as unsupported.
    """
    profile = getattr(model, "profile", None)
    if not isinstance(profile, Mapping):
        return False
    return profile.get("prompt_cache_breakpoints") is True


class ModelFallbackMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Automatic fallback to alternative models on errors.

    Retries failed model calls with alternative models in sequence until
    success or all models exhausted. Primary model specified in `create_agent`.

    Example:
        ```python
        from langchain.agents.middleware import ModelFallbackMiddleware
        from langchain.agents import create_agent

        fallback = ModelFallbackMiddleware(
            "openai:gpt-5.5",  # Try first on error
            "anthropic:claude-sonnet-5-5",  # Then this
        )

        agent = create_agent(
            model="openai:gpt-5.5",  # Primary model
            middleware=[fallback],
        )

        # If primary fails: tries gpt-5.5, then claude-sonnet-5-5
        result = await agent.invoke({"messages": [HumanMessage("Hello")]})
        ```
    """

    def __init__(
        self,
        first_model: str | BaseChatModel,
        *additional_models: str | BaseChatModel,
    ) -> None:
        """Initialize model fallback middleware.

        Args:
            first_model: First fallback model (string name or instance).
            *additional_models: Additional fallbacks in order.
        """
        super().__init__()

        # Initialize all fallback models
        all_models = (first_model, *additional_models)
        self.models: list[BaseChatModel] = []
        for model in all_models:
            if isinstance(model, str):
                self.models.append(init_chat_model(model))
            else:
                self.models.append(model)

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Try fallback models in sequence on errors.

        Args:
            request: Initial model request.
            handler: Callback to execute the model.

        Returns:
            AIMessage from successful model call.

        Raises:
            Exception: If all models fail, re-raises last exception.
        """
        # Try primary model first
        last_exception: Exception
        try:
            return handler(request)
        except GraphBubbleUp:
            raise
        except Exception as e:
            last_exception = e

        # Try fallback models — sanitize provider-specific cache settings that
        # the selected fallback cannot accept.
        # The request is derived outside the try so a sanitizer or `_llm_type`
        # bug surfaces directly instead of being masked as a model failure.
        for fallback_model in self.models:
            fallback_request = _sanitize_request_for_fallback(request, fallback_model)
            try:
                return handler(fallback_request.override(model=fallback_model))
            except GraphBubbleUp:
                raise
            except Exception as e:
                last_exception = e
                continue

        raise last_exception

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT] | AIMessage:
        """Try fallback models in sequence on errors (async version).

        Args:
            request: Initial model request.
            handler: Async callback to execute the model.

        Returns:
            AIMessage from successful model call.

        Raises:
            Exception: If all models fail, re-raises last exception.
        """
        # Try primary model first
        last_exception: Exception
        try:
            return await handler(request)
        except GraphBubbleUp:
            raise
        except Exception as e:
            last_exception = e

        # Try fallback models — sanitize provider-specific cache settings that
        # the selected fallback cannot accept.
        # The request is derived outside the try so a sanitizer or `_llm_type`
        # bug surfaces directly instead of being masked as a model failure.
        for fallback_model in self.models:
            fallback_request = _sanitize_request_for_fallback(request, fallback_model)
            try:
                return await handler(fallback_request.override(model=fallback_model))
            except GraphBubbleUp:
                raise
            except Exception as e:
                last_exception = e
                continue

        raise last_exception
