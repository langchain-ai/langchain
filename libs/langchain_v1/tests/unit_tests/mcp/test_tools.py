"""Tests for converting MCP tools and tool results into LangChain values."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Literal, cast
from unittest.mock import AsyncMock

import anyio
import httpx2
import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.exceptions import ToolError
from langchain_core.messages import HumanMessage
from mcp import MCPError, UrlElicitationRequiredError
from mcp.types import (
    INVALID_PARAMS,
    AudioContent,
    BlobResourceContents,
    ElicitRequestURLParams,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool,
    ToolAnnotations,
)

from langchain.agents import create_agent
from langchain.mcp import as_langchain_tool
from langchain.mcp.elicitation import _arm_for_interrupts
from langchain.mcp.tools import _convert_call_tool_result, _convert_content_block
from tests.unit_tests.agents.model import FakeToolCallingModel


class _VideoContent:
    """Stand-in for an MCP content type newer than this adapter."""


class _VideoResource:
    """Stand-in for an embedded resource kind newer than this adapter."""


def _blocks_without_ids(content: Any) -> list[dict[str, Any]]:
    """Drop the generated block ids so content can be compared literally."""
    return [{key: value for key, value in block.items() if key != "id"} for block in content]


async def _one_tool(
    server: FastMCP[None],
    *,
    elicitation: Literal["interrupt"] | None = None,
    client_timeout: float | None = None,
) -> tuple[Any, Client[Any]]:
    """Convert the single tool an in-process server exposes.

    Routing is read off the client, so `elicitation='interrupt'` is exercised by
    arming the client the way the adapter would and converting while connected,
    since the route depends on the negotiated protocol version.
    """
    client: Client[Any] = Client(server, timeout=client_timeout)
    if elicitation == "interrupt":
        _arm_for_interrupts(client)
    async with client:
        [mcp_tool] = await client.list_tools()
        return await as_langchain_tool(mcp_tool, client), client


@pytest.mark.asyncio
async def test_text_result_becomes_content_blocks_and_structured_artifact() -> None:
    server: FastMCP[None] = FastMCP("calc")

    @server.tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tool, _ = await _one_tool(server)

    assert tool.name == "add"
    assert tool.description == "Add two numbers."
    assert tool.args_schema["properties"] == {
        "a": {"type": "integer"},
        "b": {"type": "integer"},
    }

    message = await tool.ainvoke(
        {"name": "add", "args": {"a": 1, "b": 2}, "id": "call-1", "type": "tool_call"}
    )

    assert _blocks_without_ids(message.content) == [{"type": "text", "text": "3"}]
    assert message.artifact == {"structured_content": {"result": 3}}
    assert message.status == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("elicitation", [None, "interrupt"], ids=["fastmcp", "interrupt"])
async def test_tool_error_reaches_the_model_as_failed_output(
    elicitation: Literal["interrupt"] | None,
) -> None:
    """An MCP `isError` result is model-visible rather than ending the run."""
    server: FastMCP[None] = FastMCP("flaky")

    @server.tool
    def explode() -> str:
        """Fail on purpose."""
        msg = "the widget is jammed"
        raise ToolError(msg)

    tool, _ = await _one_tool(server, elicitation=elicitation)

    message = await tool.ainvoke(
        {"name": "explode", "args": {}, "id": "call-1", "type": "tool_call"}
    )

    assert message.status == "error"
    [block] = _blocks_without_ids(message.content)
    assert block["type"] == "text"
    assert "the widget is jammed" in block["text"]


@pytest.mark.asyncio
async def test_unrecognized_client_failure_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only connection and protocol failures become tool output; others raise."""
    server: FastMCP[None] = FastMCP("unavailable")

    @server.tool
    def ping() -> str:
        """Return a response."""
        return "pong"

    tool, client = await _one_tool(server)
    msg = "malformed resume"
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=ValueError(msg)))

    with pytest.raises(ValueError, match=msg):
        await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})


def _ping_server() -> FastMCP[None]:
    server: FastMCP[None] = FastMCP("ping")

    @server.tool
    def ping() -> str:
        """Return a response."""
        return "pong"

    return server


@pytest.mark.parametrize("elicitation", [None, "interrupt"], ids=["fastmcp", "interrupt"])
async def test_call_over_the_client_time_limit_reaches_the_model_as_failed_output(
    elicitation: Literal["interrupt"] | None,
) -> None:
    server: FastMCP[None] = FastMCP("slow")

    @server.tool
    async def wait(seconds: float) -> str:
        """Sleep, then answer."""
        await asyncio.sleep(seconds)
        return "done"

    tool, _ = await _one_tool(server, elicitation=elicitation, client_timeout=0.2)

    started = time.monotonic()
    message = await tool.ainvoke(
        {"name": "wait", "args": {"seconds": 30}, "id": "call-1", "type": "tool_call"}
    )

    assert time.monotonic() - started < 10
    assert message.status == "error"
    [block] = _blocks_without_ids(message.content)
    assert "MCP tool 'wait' timed out." in block["text"]

    # The cut-off call leaves the client usable for the next one.
    message = await tool.ainvoke(
        {"name": "wait", "args": {"seconds": 0}, "id": "call-2", "type": "tool_call"}
    )
    assert message.status == "success"
    assert _blocks_without_ids(message.content) == [{"type": "text", "text": "done"}]


async def test_transport_failure_reaches_the_model_without_its_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model learns the failure's type, never text that may hold credentials."""
    tool, client = await _one_tool(_ping_server())
    url = "https://mcp.example.com/sse?token=sk-secret"
    failure = MCPError(-32000, f"SSE stream failed at {url}")
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=failure))

    message = await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})

    assert message.status == "error"
    [block] = _blocks_without_ids(message.content)
    assert "MCP tool 'ping' failed with MCPError" in block["text"]
    assert "sk-secret" not in block["text"]


async def test_unreachable_server_reaches_the_model_as_failed_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastMCP wraps a refused connection in a `RuntimeError`; its cause is reported."""
    tool, client = await _one_tool(_ping_server())
    failure = RuntimeError("Client failed to connect: All connection attempts failed")
    failure.__cause__ = httpx2.ConnectError("All connection attempts failed")
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=failure))

    message = await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})

    assert message.status == "error"
    [block] = _blocks_without_ids(message.content)
    assert "MCP tool 'ping' failed with ConnectError" in block["text"]


@pytest.mark.parametrize("status", [401, 403])
async def test_refused_credentials_reach_the_model_without_retry_advice(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """An SSE server that rejects the key fails the same way on retry."""
    tool, client = await _one_tool(_ping_server())
    request = httpx2.Request("GET", "https://mcp.example.com/sse?token=sk-secret")
    response = httpx2.Response(status, request=request)
    failure = httpx2.HTTPStatusError("refused", request=request, response=response)
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=failure))

    message = await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})

    assert message.status == "error"
    [block] = _blocks_without_ids(message.content)
    assert f"refused access by the server (HTTP {status})" in block["text"]
    assert "Retrying will not help" in block["text"]
    assert "sk-secret" not in block["text"]


async def test_json_rpc_error_reaches_the_model_by_code_without_retry_advice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A protocol rejection fails the same way on retry, so the model is not told to."""
    tool, client = await _one_tool(_ping_server())
    failure = MCPError(INVALID_PARAMS, "argument 'x' must be positive")
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=failure))

    message = await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})

    assert message.status == "error"
    [block] = _blocks_without_ids(message.content)
    assert f"MCP tool 'ping' failed with JSON-RPC error {INVALID_PARAMS}." in block["text"]
    assert "retry" not in block["text"].lower()
    assert "must be positive" not in block["text"]


async def test_configuration_error_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """FastMCP wraps a missing stdio command the way it wraps a refused connection."""
    tool, client = await _one_tool(_ping_server())
    failure = RuntimeError("Client failed to connect: No such file or directory")
    failure.__cause__ = FileNotFoundError("/nonexistent/mcp-server")
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=failure))

    with pytest.raises(RuntimeError, match="Client failed to connect"):
        await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})


async def test_url_elicitation_request_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a human can complete a URL elicitation, so it is not handed to the model."""
    tool, client = await _one_tool(_ping_server())
    failure = UrlElicitationRequiredError(
        [
            ElicitRequestURLParams(
                mode="url",
                message="Authorize access.",
                url="https://auth.example.com/authorize",
                elicitation_id="auth-1",
            )
        ]
    )
    monkeypatch.setattr(client, "call_tool", AsyncMock(side_effect=failure))

    with pytest.raises(UrlElicitationRequiredError):
        await tool.ainvoke({"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"})


def test_result_without_structured_content_has_no_artifact() -> None:
    content, artifact = _convert_call_tool_result(
        CallToolResult(
            content=[TextContent(type="text", text="hello")],
            structured_content=None,
            meta=None,
        )
    )

    assert [block["text"] for block in content if block["type"] == "text"] == ["hello"]
    assert artifact is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_cancel_scope_stops_the_tool_on_the_server(mode: Literal["legacy", "auto"]) -> None:
    """A disconnected client stops the server's tool, not only the agent run.

    Starlette cancels a dropped request through an `anyio` scope, and LangGraph
    awaits the tool from inside it.
    """
    server: FastMCP[None] = FastMCP("bookings")
    started = asyncio.Event()
    stopped = asyncio.Event()

    @server.tool
    async def book() -> str:
        """Book a seat."""
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            stopped.set()
            raise
        return "booked"

    client: Client[Any] = Client(server, mode=mode)
    async with client:
        [mcp_tool] = await client.list_tools()
        tool = await as_langchain_tool(mcp_tool, client)
        agent = create_agent(
            FakeToolCallingModel(tool_calls=[[{"name": "book", "args": {}, "id": "call-1"}], []]),
            [tool],
        )

        with anyio.fail_after(5):
            async with anyio.create_task_group() as group:

                async def disconnect() -> None:
                    await started.wait()
                    group.cancel_scope.cancel()

                group.start_soon(disconnect)
                await agent.ainvoke({"messages": [HumanMessage("Book a seat")]})

            assert group.cancel_scope.cancelled_caught
            await stopped.wait()
        assert [t.name for t in await client.list_tools()] == ["book"]


@pytest.mark.asyncio
async def test_cancelled_caller_exits_before_mcp_cleanup_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling an MCP tool call lets the caller unwind while cleanup is blocked."""
    started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleaned_up = asyncio.Event()
    cancel_count = 0

    async def slow_cleanup_call(*_args: Any, **_kwargs: Any) -> CallToolResult:
        nonlocal cancel_count
        started.set()
        try:
            await asyncio.Future[None]()
        except asyncio.CancelledError:
            cancel_count += 1
            await release_cleanup.wait()
            cleaned_up.set()
            raise
        return CallToolResult(content=[], structured_content=None, meta=None)

    client: Client[Any] = Client(_ping_server())
    async with client:
        [mcp_tool] = await client.list_tools()
        tool = await as_langchain_tool(mcp_tool, client)
        monkeypatch.setattr(client, "call_tool", slow_cleanup_call)

        async def invoke() -> None:
            async with anyio.create_task_group() as group:

                async def disconnect() -> None:
                    await started.wait()
                    group.cancel_scope.cancel()

                group.start_soon(disconnect)
                await tool.ainvoke(
                    {"name": "ping", "args": {}, "id": "call-1", "type": "tool_call"}
                )
            assert group.cancel_scope.cancelled_caught

        caller = asyncio.create_task(invoke())
        try:
            finished, _ = await asyncio.wait({caller}, timeout=1)
            assert caller in finished
            caller.result()
            assert not cleaned_up.is_set()
        finally:
            release_cleanup.set()
            with anyio.fail_after(5):
                await caller
                await cleaned_up.wait()
        assert cancel_count == 1


@pytest.mark.asyncio
async def test_tool_stays_callable_after_its_client_context_exits() -> None:
    """FastMCP clients are reentrant, so a converted tool reconnects on demand."""
    server: FastMCP[None] = FastMCP("calc")

    @server.tool
    def double(a: int) -> int:
        """Double a number."""
        return a * 2

    tool, client = await _one_tool(server)
    assert not client.is_connected()

    message = await tool.ainvoke(
        {"name": "double", "args": {"a": 4}, "id": "c1", "type": "tool_call"}
    )

    assert _blocks_without_ids(message.content) == [{"type": "text", "text": "8"}]


@pytest.mark.asyncio
async def test_annotations_and_meta_are_kept_under_the_mcp_namespace() -> None:
    mcp_tool = Tool(
        name="delete",
        inputSchema={"type": "object", "properties": {}},
        annotations=ToolAnnotations(destructiveHint=True),
        _meta={"origin": "crm"},
    )

    tool = await as_langchain_tool(mcp_tool, Client("https://example.com/mcp"))

    # Annotations are snake_case (no wire aliases) and grouped under `mcp.tool`.
    assert tool.metadata == {
        "mcp": {"tool": {"annotations": {"destructive_hint": True}, "_meta": {"origin": "crm"}}}
    }


@pytest.mark.asyncio
async def test_tool_without_annotations_or_meta_has_no_metadata() -> None:
    mcp_tool = Tool(name="noop", inputSchema={"type": "object", "properties": {}})

    tool = await as_langchain_tool(mcp_tool, Client("https://example.com/mcp"))

    assert tool.metadata is None
    assert tool.description == ""


@pytest.mark.asyncio
async def test_server_identity_is_kept_under_the_mcp_namespace() -> None:
    server: FastMCP[None] = FastMCP("crm", version="2.1.0")

    @server.tool
    def noop() -> str:
        """Do nothing."""
        return "ok"

    # Convert while connected, as the adapter does: `server_info` is only
    # populated for the life of the client's context.
    client: Client[Any] = Client(server)
    async with client:
        [mcp_tool] = await client.list_tools()
        tool = await as_langchain_tool(mcp_tool, client)

    assert tool.metadata is not None
    assert tool.metadata["mcp"]["server"]["name"] == "crm"
    assert tool.metadata["mcp"]["server"]["version"] == "2.1.0"


def test_image_content_becomes_an_image_block() -> None:
    block = _convert_content_block(ImageContent(type="image", data="AAAA", mimeType="image/png"))

    assert block["type"] == "image"
    assert block["base64"] == "AAAA"
    assert block["mime_type"] == "image/png"


def test_text_content_becomes_a_text_block() -> None:
    block = _convert_content_block(TextContent(type="text", text="hi"))

    assert block["type"] == "text"
    assert block["text"] == "hi"


@pytest.mark.parametrize(
    ("mime_type", "expected_type"),
    [("image/png", "image"), ("application/pdf", "file"), (None, "file")],
)
def test_resource_link_type_follows_its_mime_type(
    mime_type: str | None, expected_type: str
) -> None:
    block = _convert_content_block(
        ResourceLink(
            type="resource_link",
            uri="https://example.com/report",
            name="report",
            mimeType=mime_type,
        )
    )

    assert block["type"] == expected_type
    assert block["type"] != "text"  # narrows to the blocks that carry a URL
    assert block["url"] == "https://example.com/report"


def test_embedded_text_resource_becomes_a_text_block() -> None:
    block = _convert_content_block(
        EmbeddedResource(
            type="resource",
            resource=TextResourceContents(
                uri="file:///notes.txt", text="notes", mimeType="text/plain"
            ),
        )
    )

    assert block["type"] == "text"
    assert block["text"] == "notes"


@pytest.mark.parametrize(
    ("mime_type", "expected_type"),
    [("image/png", "image"), ("application/pdf", "file")],
)
def test_embedded_blob_resource_type_follows_its_mime_type(
    mime_type: str, expected_type: str
) -> None:
    block = _convert_content_block(
        EmbeddedResource(
            type="resource",
            resource=BlobResourceContents(uri="file:///blob", blob="AAAA", mimeType=mime_type),
        )
    )

    assert block["type"] == expected_type
    assert block["type"] != "text"  # narrows to the blocks that carry base64
    assert block["base64"] == "AAAA"


def test_audio_content_is_not_yet_supported() -> None:
    with pytest.raises(NotImplementedError, match="audio"):
        _convert_content_block(AudioContent(type="audio", data="AAAA", mimeType="audio/wav"))


def test_an_unknown_content_type_names_itself_rather_than_asserting() -> None:
    """A content type the conversion has not been taught names itself.

    `ContentBlock` is closed at type-check time, but only as closed at runtime as
    the installed `mcp`. A caller on a newer SDK should learn which type arrived,
    not catch a bare `AssertionError`.
    """
    with pytest.raises(ValueError, match="Unknown MCP content type: _VideoContent"):
        _convert_content_block(cast("Any", _VideoContent()))


def test_an_unknown_embedded_resource_type_names_itself() -> None:
    """An embedded resource that is neither text nor blob raises rather than guessing."""
    embedded = EmbeddedResource(
        type="resource",
        resource=TextResourceContents(uri="file:///notes.txt", text="notes"),
    )
    # Bypass validation to stand in for a resource kind the SDK might add later.
    object.__setattr__(embedded, "resource", cast("Any", _VideoResource()))

    with pytest.raises(ValueError, match="Unknown embedded resource type: _VideoResource"):
        _convert_content_block(embedded)
