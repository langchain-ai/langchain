"""Scout the public battle.training arena through its remote MCP server.

Run with `uv run examples/mcp/battle_training.py` after setting
`ANTHROPIC_API_KEY`. Set `LANGCHAIN_MODEL` to use another configured model.
The example deliberately exposes only read-only arena tools to the agent.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter

BATTLE_TRAINING_MCP = "https://api.battle.training/mcp"
READ_ONLY_TOOLS = frozenset(
    {"get_ladder", "get_bot", "list_matches", "get_match", "get_live", "list_ladders"}
)


def select_read_only_tools(tools: Sequence[Any]) -> list[Any]:
    """Keep only public battle.training scouting tools from an MCP tool list.

    Args:
        tools: Tools discovered from the battle.training MCP server.

    Returns:
        The discovered tools that do not create accounts, upload code, or change
        ladder state.
    """
    return [tool for tool in tools if getattr(tool, "name", None) in READ_ONLY_TOOLS]


def validate_read_only_tools(tools: Sequence[Any]) -> None:
    """Require one instance of every tool used by this scouting example.

    Args:
        tools: The tools selected by `select_read_only_tools`.

    Raises:
        RuntimeError: If a required tool is missing or a selected tool is duplicated.
    """
    tool_names = [tool.name for tool in tools]
    if len(tool_names) != len(set(tool_names)):
        raise RuntimeError("The battle.training MCP server returned duplicate scouting tools.")

    selected_names = set(tool_names)
    if selected_names != READ_ONLY_TOOLS:
        missing_tools = sorted(READ_ONLY_TOOLS - selected_names)
        raise RuntimeError(
            "The battle.training MCP server is missing required scouting tools: "
            + ", ".join(missing_tools)
        )


async def main() -> None:
    """Ask an agent to summarize the current public battle.training arena."""
    model = os.environ.get("LANGCHAIN_MODEL", "anthropic:claude-sonnet-5-5")
    async with MCPAdapter(BATTLE_TRAINING_MCP) as adapter:
        discovered_tools = await adapter.list_tools()

    tools = select_read_only_tools(discovered_tools)
    validate_read_only_tools(tools)

    print("tools:", [tool.name for tool in tools])
    agent = create_agent(
        model,
        tools,
        system_prompt=(
            "Use only the battle.training scouting tools. Report data returned by the "
            "tools and distinguish bot ratings from official model benchmarks. Do not "
            "claim that a bot played a match unless the returned data says so."
        ),
    )
    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Inspect battle.training. Summarize the top five ladder entries, "
                        "available ladders, and current live activity. Include records "
                        "when the public data provides them."
                    ),
                }
            ]
        }
    )

    for message in result["messages"]:
        if message.type == "tool":
            print(f"called {message.name} -> {len(message.text)} chars")
    print("\nagent:", result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main())
