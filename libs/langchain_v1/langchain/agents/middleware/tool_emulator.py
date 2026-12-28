"""Tool emulator middleware for testing."""

from __future__ import annotations

import re
import types
import warnings
from typing import TYPE_CHECKING, Any, Generic, Union, get_args, get_origin, get_type_hints

from langchain.agents.middleware.internal_call_transformer import _internal_call_metadata
from langchain.agents.middleware.tool_search import _OWN_TOOL as _TOOL_SEARCH_OWN_TOOL
from langchain.agents.middleware.types import AgentMiddleware, AgentState, ContextT
from langchain.chat_models.base import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.constants import TAG_NOSTREAM
from langgraph.types import Command

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ToolCallRequest
    from langchain.tools import BaseTool

_DEFAULT_EMULATOR_MODEL = "anthropic:claude-sonnet-4-6"
_COMMAND_RE = re.compile(r"\bCommand\b")


def _annotation_includes_command(annotation: Any) -> bool:
    """Return `True` if a type annotation is or contains `langgraph.types.Command`."""
    if annotation is Command:
        return True
    origin = get_origin(annotation)
    if origin is Command:
        return True
    if origin in (Union, types.UnionType):
        return any(_annotation_includes_command(arg) for arg in get_args(annotation))
    return False


def _returns_command(tool: BaseTool) -> bool:
    """Return `True` if the tool is annotated to return `Command`."""
    for fn in (getattr(tool, "func", None), getattr(tool, "coroutine", None)):
        if fn is None:
            continue
        try:
            hints = get_type_hints(fn)
        except Exception:
            raw = getattr(fn, "__annotations__", {}).get("return")
            if isinstance(raw, str) and _COMMAND_RE.search(raw):
                return True
            continue
        if _annotation_includes_command(hints.get("return")):
            return True
    return False


class LLMToolEmulator(AgentMiddleware[AgentState[Any], ContextT], Generic[ContextT]):
    """Emulates specified tools using an LLM instead of executing them.

    This middleware allows selective emulation of tools for testing purposes.

    By default (when `tools=None`), all tools are emulated. You can specify which
    tools to emulate by passing a list of tool names or `BaseTool` instances.

    Examples:
        !!! example "Emulate all tools (default behavior)"

            ```python
            from langchain.agents.middleware import LLMToolEmulator

            middleware = LLMToolEmulator()

            agent = create_agent(
                model="openai:gpt-5.5",
                tools=[get_weather, get_user_location, calculator],
                middleware=[middleware],
            )
            ```

        !!! example "Emulate specific tools by name"

            ```python
            middleware = LLMToolEmulator(tools=["get_weather", "get_user_location"])
            ```

        !!! example "Use a custom model for emulation"

            ```python
            middleware = LLMToolEmulator(tools=["get_weather"], model="anthropic:claude-sonnet-5-5")
            ```

        !!! example "Emulate specific tools by passing tool instances"

            ```python
            middleware = LLMToolEmulator(tools=[get_weather, get_user_location])
            ```
    """

    def __init__(
        self,
        *,
        tools: list[str | BaseTool] | None = None,
        model: str | BaseChatModel | None = None,
    ) -> None:
        """Initialize the tool emulator.

        Args:
            tools: List of tool names (`str`) or `BaseTool` instances to emulate.

                If `None`, all registered non-state-updating tools will be emulated.
                Unknown tool names (`request.tool is None`), tools annotated to
                return `Command` (such as `write_todos` and `tool_search`), and
                `ToolSearchMiddleware`'s internal tools are left to execute
                normally so invalid-tool errors and state updates are preserved.

                If empty list, no tools will be emulated.
            model: Model to use for emulation.

                Defaults to `'anthropic:claude-sonnet-4-6'`, which requires
                `langchain-anthropic` to be installed.

                !!! warning "Deprecated"
                    Relying on the implicit default is deprecated and will be
                    removed in a future release, since it makes this middleware
                    depend on `langchain-anthropic` even when unspecified. Pass
                    `model` explicitly instead.

                Can be a model identifier string or `BaseChatModel` instance.
        """
        super().__init__()

        # Extract tool names from tools
        # None means emulate all tools
        self.emulate_all = tools is None
        self.tools_to_emulate: set[str] = set()

        if tools is not None:
            for tool in tools:
                if isinstance(tool, str):
                    self.tools_to_emulate.add(tool)
                else:
                    # Assume BaseTool with .name attribute
                    self.tools_to_emulate.add(tool.name)

        # Initialize emulator model
        if model is None:
            warnings.warn(
                "LLMToolEmulator's default model "
                f"({_DEFAULT_EMULATOR_MODEL!r}) is deprecated and will be removed "
                "in a future release. Pass `model` explicitly instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            try:
                self.model = init_chat_model(_DEFAULT_EMULATOR_MODEL, temperature=1)
            except ImportError as e:
                msg = (
                    "LLMToolEmulator's default model requires `langchain-anthropic` "
                    "to be installed. Install it with `pip install langchain-anthropic`, "
                    "or pass `model=...` explicitly to use a different provider."
                )
                raise ImportError(msg) from e
        elif isinstance(model, BaseChatModel):
            self.model = model
        else:
            self.model = init_chat_model(model, temperature=1)

    def _should_emulate(self, request: ToolCallRequest) -> bool:
        """Return `True` if this tool call should be emulated."""
        if not self.emulate_all:
            return request.tool_call["name"] in self.tools_to_emulate
        tool = request.tool
        if tool is None:
            return False
        if (tool.metadata or {}).get(_TOOL_SEARCH_OWN_TOOL):
            return False
        return not _returns_command(tool)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Emulate tool execution using LLM if tool should be emulated.

        Args:
            request: Tool call request to potentially emulate.
            handler: Callback to execute the tool (can be called multiple times).

        Returns:
            ToolMessage with emulated response if tool should be emulated,
                otherwise calls handler for normal execution.
        """
        tool_name = request.tool_call["name"]

        if not self._should_emulate(request):
            # Let it execute normally by calling the handler
            return handler(request)

        # Extract tool information for emulation
        tool_args = request.tool_call["args"]
        tool_description = request.tool.description if request.tool else "No description available"

        # Build prompt for emulator LLM
        prompt = (
            f"You are emulating a tool call for testing purposes.\n\n"
            f"Tool: {tool_name}\n"
            f"Description: {tool_description}\n"
            f"Arguments: {tool_args}\n\n"
            f"Generate a realistic response that this tool would return "
            f"given these arguments.\n"
            f"Return ONLY the tool's output, no explanation or preamble. "
            f"Introduce variation into your responses."
        )

        # Get emulated response from LLM
        response = self.model.invoke(
            [HumanMessage(prompt)],
            config={
                "metadata": {"lc_source": "tool_emulation", **_internal_call_metadata()},
                "tags": [TAG_NOSTREAM],
            },
        )

        # Short-circuit: return emulated result without executing real tool
        return ToolMessage(
            content=response.text,
            tool_call_id=request.tool_call["id"],
            name=tool_name,
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Async version of `wrap_tool_call`.

        Emulate tool execution using LLM if tool should be emulated.

        Args:
            request: Tool call request to potentially emulate.
            handler: Async callback to execute the tool (can be called multiple times).

        Returns:
            ToolMessage with emulated response if tool should be emulated,
                otherwise calls handler for normal execution.
        """
        tool_name = request.tool_call["name"]

        if not self._should_emulate(request):
            # Let it execute normally by calling the handler
            return await handler(request)

        # Extract tool information for emulation
        tool_args = request.tool_call["args"]
        tool_description = request.tool.description if request.tool else "No description available"

        # Build prompt for emulator LLM
        prompt = (
            f"You are emulating a tool call for testing purposes.\n\n"
            f"Tool: {tool_name}\n"
            f"Description: {tool_description}\n"
            f"Arguments: {tool_args}\n\n"
            f"Generate a realistic response that this tool would return "
            f"given these arguments.\n"
            f"Return ONLY the tool's output, no explanation or preamble. "
            f"Introduce variation into your responses."
        )

        # Get emulated response from LLM (using async invoke)
        response = await self.model.ainvoke(
            [HumanMessage(prompt)],
            config={
                "metadata": {"lc_source": "tool_emulation", **_internal_call_metadata()},
                "tags": [TAG_NOSTREAM],
            },
        )

        # Short-circuit: return emulated result without executing real tool
        return ToolMessage(
            content=response.text,
            tool_call_id=request.tool_call["id"],
            name=tool_name,
        )
