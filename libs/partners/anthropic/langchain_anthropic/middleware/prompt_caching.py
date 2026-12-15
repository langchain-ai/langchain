"""Anthropic prompt caching middleware.

Requires:
    - `langchain`: For agent middleware framework
    - `langchain-anthropic`: For `ChatAnthropic` model (already a dependency)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal
from warnings import warn

from langchain_core.messages import SystemMessage
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import BaseTool

from langchain_anthropic.chat_models import ChatAnthropic

try:
    from langchain.agents.middleware.types import (
        AgentMiddleware,
        ModelCallResult,
        ModelRequest,
        ModelResponse,
    )
except ImportError as e:
    msg = (
        "AnthropicPromptCachingMiddleware requires 'langchain' to be installed. "
        "This middleware is designed for use with LangChain agents. "
        "Install it with: pip install langchain"
    )
    raise ImportError(msg) from e


def _get_trace_policy() -> Any:
    """Use tracing optimizations when supported by the installed LangChain."""
    try:
        from langchain.agents.middleware.types import TracePolicy, omit_payload
    except ImportError:
        return None
    return TracePolicy(process_inputs=omit_payload)


_TRACE_POLICY = _get_trace_policy()


class AnthropicPromptCachingMiddleware(AgentMiddleware):
    """Prompt Caching Middleware.

    Optimizes API usage by caching conversation prefixes for Anthropic models.

    Requires both `langchain` and `langchain-anthropic` packages to be installed.

    The middleware tags stable agent content and passes `cache_control` through
    `model_settings`:

    - **System message**: Tags the last content block of the system message
        with `cache_control` so static system prompt content is cached.
    - **Tools**: Tags the last tool definition with `cache_control`. Because
        tool definitions are sent as one contiguous block, a single trailing
        breakpoint caches the entire tool set across turns.
    - **`model_settings`**: Passes `cache_control` to the chat model. The chat
        model/provider then applies the correct message-tail and
        provider-specific behavior at request time.

    When `ttl="auto"`, the middleware selects `"1h"` for top-level runs with
    a non-empty `thread_id`, and `"5m"` otherwise (runs without a `thread_id`
    or nested subgraph / tool-invoked subagent runs).

    To keep a prefix warm while an agent sits idle beyond its TTL, issue a
    lightweight pre-warm call with `max_tokens=0`:

    ```python
    model = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=0)
    model.invoke(
        [{"role": "system", "content": system_prompt}],
        cache_control={"type": "ephemeral", "ttl": "5m"},
    )
    ```

    Learn more about Anthropic prompt caching
    [here](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).
    """

    trace_policy = _TRACE_POLICY

    def __init__(
        self,
        type: Literal["ephemeral"] = "ephemeral",  # noqa: A002
        ttl: Literal["5m", "1h", "auto"] = "5m",
        min_messages_to_cache: int = 0,
        unsupported_model_behavior: Literal["ignore", "warn", "raise"] = "warn",
    ) -> None:
        """Initialize the middleware with cache control settings.

        Args:
            type: The type of cache to use, only `'ephemeral'` is supported.
            ttl: The time to live for the cache: `'5m'`, `'1h'`, or `'auto'`
                (`'1h'` for top-level runs with a `thread_id`, `'5m'`
                otherwise).
            min_messages_to_cache: The minimum number of messages until the
                cache is used.
            unsupported_model_behavior: The behavior to take when an
                unsupported model is used.

                `'ignore'` will ignore the unsupported model and continue without
                caching.

                `'warn'` will warn the user and continue without caching.

                `'raise'` will raise an error and stop the agent.
        """
        self.type = type
        self.ttl: Literal["5m", "1h", "auto"] = ttl
        self.min_messages_to_cache = min_messages_to_cache
        self.unsupported_model_behavior = unsupported_model_behavior

    @property
    def _cache_control(self) -> dict[str, str]:
        resolved_ttl: Literal["5m", "1h"] = "5m" if self.ttl == "auto" else self.ttl
        return {"type": self.type, "ttl": resolved_ttl}

    def _resolve_ttl(self, request: ModelRequest) -> Literal["5m", "1h"]:
        """Resolve the cache TTL for the given model request."""
        if self.ttl != "auto":
            return self.ttl

        thread_id, checkpoint_ns = _get_run_context(request)
        if not thread_id or not thread_id.strip():
            return "5m"
        if checkpoint_ns and "|" in checkpoint_ns:
            return "5m"
        return "1h"

    def _get_cache_control(self, request: ModelRequest) -> dict[str, str]:
        """Build the `cache_control` dict for a specific model request."""
        return {"type": self.type, "ttl": self._resolve_ttl(request)}

    def _should_apply_caching(self, request: ModelRequest) -> bool:
        """Check if caching should be applied to the request.

        Args:
            request: The model request to check.

        Returns:
            `True` if caching should be applied, `False` otherwise.

        Raises:
            ValueError: If model is unsupported and behavior is set to `'raise'`.
        """
        if not isinstance(request.model, ChatAnthropic):
            msg = (
                "AnthropicPromptCachingMiddleware caching middleware only supports "
                f"Anthropic models, not instances of {type(request.model)}"
            )
            if self.unsupported_model_behavior == "raise":
                raise ValueError(msg)
            if self.unsupported_model_behavior == "warn":
                warn(msg, stacklevel=3)
            return False

        messages_count = (
            len(request.messages) + 1
            if request.system_message
            else len(request.messages)
        )
        return messages_count >= self.min_messages_to_cache

    def _apply_caching(self, request: ModelRequest) -> ModelRequest:
        """Apply cache control to system message, tools, and model settings.

        Args:
            request: The model request to modify.

        Returns:
            New request with cache control applied.
        """
        overrides: dict[str, Any] = {}
        cache_control = self._get_cache_control(request)

        # Always set top-level `cache_control` on model settings. The Anthropic
        # chat model translates the kwarg to the correct wire format for the
        # active transport: direct API receives it as-is, while Bedrock has it
        # expanded into a block-level breakpoint by `_get_request_payload`.
        overrides["model_settings"] = {
            **request.model_settings,
            "cache_control": cache_control,
        }

        system_message = _tag_system_message(request.system_message, cache_control)
        if system_message is not request.system_message:
            overrides["system_message"] = system_message

        tools = _tag_tools(request.tools, cache_control)
        if tools is not request.tools:
            overrides["tools"] = tools

        return request.override(**overrides)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Modify the model request to add cache control blocks.

        Args:
            request: The model request to potentially modify.
            handler: The handler to execute the model request.

        Returns:
            The model response from the handler.
        """
        if not self._should_apply_caching(request):
            return handler(request)

        return handler(self._apply_caching(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Modify the model request to add cache control blocks (async version).

        Args:
            request: The model request to potentially modify.
            handler: The async handler to execute the model request.

        Returns:
            The model response from the handler.
        """
        if not self._should_apply_caching(request):
            return await handler(request)

        return await handler(self._apply_caching(request))


def _get_run_context(request: ModelRequest) -> tuple[str | None, str | None]:
    """Read `(thread_id, checkpoint_ns)` from `request.runtime` or runnable config."""
    thread_id: str | None = None
    checkpoint_ns: str | None = None

    execution_info = getattr(request.runtime, "execution_info", None)
    if execution_info is not None:
        rt_tid = getattr(execution_info, "thread_id", None)
        rt_ns = getattr(execution_info, "checkpoint_ns", None)
        if isinstance(rt_tid, str):
            thread_id = rt_tid
        if isinstance(rt_ns, str):
            checkpoint_ns = rt_ns

    if thread_id is None or checkpoint_ns is None:
        config = var_child_runnable_config.get()
        if isinstance(config, dict):
            configurable = config.get("configurable")
            if isinstance(configurable, dict):
                if thread_id is None:
                    cfg_tid = configurable.get("thread_id")
                    if isinstance(cfg_tid, str):
                        thread_id = cfg_tid
                if checkpoint_ns is None:
                    cfg_ns = configurable.get("checkpoint_ns")
                    if isinstance(cfg_ns, str):
                        checkpoint_ns = cfg_ns
            if checkpoint_ns is None:
                metadata = config.get("metadata")
                if isinstance(metadata, dict):
                    meta_ns = metadata.get("langgraph_checkpoint_ns")
                    if isinstance(meta_ns, str):
                        checkpoint_ns = meta_ns

    return thread_id, checkpoint_ns


def _tag_system_message(
    system_message: Any,
    cache_control: dict[str, str],
) -> Any:
    """Tag the last content block of a system message with cache_control.

    Returns the original system_message unchanged if there are no blocks
    to tag.

    Args:
        system_message: The system message to tag.
        cache_control: The cache control dict to apply.

    Returns:
        A new SystemMessage with cache_control on the last block, or the
        original if no modification was needed.
    """
    if system_message is None:
        return system_message

    content = system_message.content
    if isinstance(content, str):
        if not content:
            return system_message
        new_content: list[str | dict[str, Any]] = [
            {"type": "text", "text": content, "cache_control": cache_control}
        ]
    elif isinstance(content, list):
        if not content:
            return system_message
        new_content = list(content)
        last = new_content[-1]
        base = last if isinstance(last, dict) else {}
        new_content[-1] = {**base, "cache_control": cache_control}
    else:
        return system_message

    return SystemMessage(content=new_content)


def _tag_tools(
    tools: list[Any] | None,
    cache_control: dict[str, str],
) -> list[Any] | None:
    """Tag the last tool with cache_control via its extras dict.

    Only the last tool is tagged to minimize the number of explicit cache
    breakpoints (Anthropic limits these to 4 per request). Since tool
    definitions are sent as a contiguous block, a single breakpoint on the
    last tool caches the entire set.

    Creates a copy of the last tool with cache_control added to extras,
    without mutating the original.

    Args:
        tools: The list of tools to tag.
        cache_control: The cache control dict to apply.

    Returns:
        A new list with cache_control on the last tool's extras, or the
        original if no tools are present.
    """
    if not tools:
        return tools

    last = tools[-1]
    if not isinstance(last, BaseTool):
        return tools

    new_extras = {**(last.extras or {}), "cache_control": cache_control}
    return [*tools[:-1], last.model_copy(update={"extras": new_extras})]
