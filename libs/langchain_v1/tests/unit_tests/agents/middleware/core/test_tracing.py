"""End-to-end tests for how agent middleware hooks are traced.

Covers `AgentMiddleware.trace_policy`, `AgentMiddleware.trace_wrap_hooks` and their
process-wide defaults.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage, ToolCall, ToolMessage
from langchain_core.tools import tool
from langchain_core.tracers import BaseTracer, Run
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.runtime import Runtime
from langgraph.types import Command
from langsmith import Client
from langsmith.run_helpers import tracing_context
from typing_extensions import override

from langchain.agents.factory import _trace_wrap_hook, _wrap_trace_kwargs, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    TracePolicy,
    configure_trace_policy,
    configure_trace_wrap_hooks,
    omit_payload,
)
from langchain.agents.middleware.types import (
    AgentState,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from tests.unit_tests.agents.model import FakeToolCallingModel


@pytest.fixture(autouse=True)
def _reset_global_trace_defaults() -> Iterator[None]:
    """Keep the process-global defaults from leaking across tests."""
    configure_trace_policy(None)
    configure_trace_wrap_hooks(enabled=True)
    yield
    configure_trace_policy(None)
    configure_trace_wrap_hooks(enabled=True)


class _CaptureInputs(BaseTracer):
    """Tracer that records the inputs each run reports, keyed by run name.

    A real tracer (not a plain callback) so `TracePolicy` processors, which run only
    when a tracer is attached, actually fire.
    """

    def __init__(self) -> None:
        super().__init__()
        self.inputs_by_name: dict[str, Any] = {}

    def _persist_run(self, run: Run) -> None:
        pass

    def _on_chain_start(self, run: Run) -> None:
        self.inputs_by_name.setdefault(run.name, run.inputs)


def _recorded_before_model_inputs(middleware: AgentMiddleware) -> Any:
    """Run the agent and return what the middleware's before_model node recorded."""
    agent = create_agent(model=FakeToolCallingModel(), middleware=[middleware])
    capture = _CaptureInputs()
    agent.invoke({"messages": [HumanMessage("hi")]}, {"callbacks": [capture]})
    return capture.inputs_by_name[f"{middleware.name}.before_model"]


class _NoopBeforeModel(AgentMiddleware):
    """Middleware with a before_model hook and no `trace_policy`."""

    @override
    def before_model(self, state: AgentState[Any], runtime: Runtime) -> None:
        return None


def test_tracing_records_hook_inputs_by_default() -> None:
    # no `trace_policy`, no global -> hooks trace normally; real state is recorded
    recorded = _recorded_before_model_inputs(_NoopBeforeModel())
    assert "messages" in recorded
    assert [m.content for m in recorded["messages"]] == ["hi"]


def test_tracing_omits_hook_inputs_with_omit_payload() -> None:
    class Scrubbed(AgentMiddleware):
        trace_policy = TracePolicy(process_inputs=omit_payload)

        @override
        def before_model(self, state: AgentState[Any], runtime: Runtime) -> None:
            return None

    # opt in via omit_payload -> the before_model node records an empty payload
    assert _recorded_before_model_inputs(Scrubbed()) == {}


def test_global_default_applies_when_middleware_unset() -> None:
    configure_trace_policy(TracePolicy(process_inputs=omit_payload))

    # middleware leaves trace_policy=None -> inherits the global default
    assert _recorded_before_model_inputs(_NoopBeforeModel()) == {}


def test_middleware_overrides_global_no_merge() -> None:
    configure_trace_policy(TracePolicy(process_inputs=omit_payload))

    class Override(AgentMiddleware):
        # sets only process_outputs; per override-not-merge this replaces the global
        # wholesale, so the global's input scrub does NOT apply -> inputs recorded raw
        trace_policy = TracePolicy(process_outputs=omit_payload)

        @override
        def before_model(self, state: AgentState[Any], runtime: Runtime) -> None:
            return None

    recorded = _recorded_before_model_inputs(Override())
    assert "messages" in recorded


def test_configure_after_create_agent_applies() -> None:
    mw = _NoopBeforeModel()
    agent = create_agent(model=FakeToolCallingModel(), middleware=[mw])
    # configure AFTER the graph is built; the resolver reads the global at trace time
    configure_trace_policy(TracePolicy(process_inputs=omit_payload))
    capture = _CaptureInputs()
    agent.invoke({"messages": [HumanMessage("hi")]}, {"callbacks": [capture]})
    assert capture.inputs_by_name[f"{mw.name}.before_model"] == {}


def test_configure_none_clears_global() -> None:
    configure_trace_policy(TracePolicy(process_inputs=omit_payload))
    configure_trace_policy(None)

    recorded = _recorded_before_model_inputs(_NoopBeforeModel())
    assert "messages" in recorded


def test_wrap_trace_kwargs_composes_scrub_baseline() -> None:
    seen: dict[str, Any] = {}

    def process_inputs(inp: Any) -> Any:
        seen["inputs"] = inp
        return inp

    class MW(AgentMiddleware):
        trace_policy = TracePolicy(process_inputs=process_inputs)

    process = _wrap_trace_kwargs(MW())["process_inputs"]
    result = process({"request": {"x": 1}, "handler": lambda: None})
    # the baseline (`_scrub_inputs`) strips `handler` before the policy callable runs
    assert "handler" not in seen["inputs"]
    assert seen["inputs"] == {"request": {"x": 1}}
    assert result == {"request": {"x": 1}}


def test_wrap_trace_kwargs_omit_drops_everything() -> None:
    class MW(AgentMiddleware):
        trace_policy = TracePolicy(process_inputs=omit_payload)

    process = _wrap_trace_kwargs(MW())["process_inputs"]
    assert process({"request": {"x": 1}, "handler": lambda: None}) == {}


def test_wrap_trace_kwargs_inherits_global() -> None:
    configure_trace_policy(TracePolicy(process_inputs=omit_payload))

    class MW(AgentMiddleware):
        pass

    # no middleware policy -> wrap hook inherits the global, still after the baseline
    process = _wrap_trace_kwargs(MW())["process_inputs"]
    assert process({"request": {"x": 1}, "handler": lambda: None}) == {}


class _Layer(AgentMiddleware):
    """Middleware that passes model and tool calls through, noting which hooks ran."""

    def __init__(self, name: str, *, trace_wrap_hooks: bool | None = None) -> None:
        super().__init__()
        self._name = name
        self.trace_wrap_hooks = trace_wrap_hooks
        self.ran: set[str] = set()

    @property
    @override
    def name(self) -> str:
        return self._name

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        self.ran.add("wrap_model_call")
        return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        self.ran.add("awrap_model_call")
        return await handler(request)

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        self.ran.add("wrap_tool_call")
        return handler(request)

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        self.ran.add("awrap_tool_call")
        return await handler(request)


@tool
def ping(text: str) -> str:
    """Echo the text back."""
    return text


def _agent_calling_ping(*middleware: AgentMiddleware) -> Any:
    """An agent whose model calls `ping` once and then answers."""
    model = FakeToolCallingModel(
        tool_calls=[[ToolCall(name="ping", args={"text": "hi"}, id="call_1")], []]
    )
    return create_agent(model=model, tools=[ping], middleware=middleware, name="agent")


def _recorded_paths(agent: Any, prefix: str) -> set[str]:
    """Run the agent under a LangSmith tracer and return every run it recorded.

    Each run is given as the names of the runs from the root down to it, joined by `/`,
    so a path shows which span a run is nested under. `prefix` is `a` to run the agent
    (and so its hooks) async, and empty to run it sync.
    """
    session = MagicMock()
    tracer = LangChainTracer(
        client=Client(session=session, api_key="test", auto_batch_tracing=False)
    )
    inputs = {"messages": [HumanMessage("hi")]}
    with tracing_context(enabled=True):
        if prefix:
            asyncio.run(agent.ainvoke(inputs, {"callbacks": [tracer]}))
        else:
            agent.invoke(inputs, {"callbacks": [tracer]})
    runs = [
        json.loads(call.kwargs["data"])
        for call in session.request.call_args_list
        if call.args[0] == "POST"
    ]
    by_id = {run["id"]: run for run in runs}

    def path(run: dict[str, Any]) -> str:
        parent = by_id.get(run.get("parent_run_id"))
        return f"{path(parent)}/{run['name']}" if parent else run["name"]

    return {path(run) for run in runs}


SYNC_AND_ASYNC = pytest.mark.parametrize("prefix", ["", "a"], ids=["sync", "async"])


@SYNC_AND_ASYNC
def test_wrap_hooks_get_a_span_each_by_default(prefix: str) -> None:
    paths = _recorded_paths(_agent_calling_ping(_Layer("A"), _Layer("B")), prefix)

    assert (
        f"agent/model/A.{prefix}wrap_model_call/B.{prefix}wrap_model_call/FakeToolCallingModel"
        in paths
    )
    assert f"agent/tools/A.{prefix}wrap_tool_call/B.{prefix}wrap_tool_call/ping" in paths


@SYNC_AND_ASYNC
def test_trace_wrap_hooks_false_drops_only_that_middlewares_spans(prefix: str) -> None:
    untraced = _Layer("B", trace_wrap_hooks=False)
    agent = _agent_calling_ping(_Layer("A"), untraced, _Layer("C"))

    paths = _recorded_paths(agent, prefix)

    # the hooks still wrap the calls; they only stop being recorded
    assert untraced.ran == {f"{prefix}wrap_model_call", f"{prefix}wrap_tool_call"}
    assert not any("B." in path for path in paths)
    # what ran inside them is recorded under the nearest span that is left
    assert (
        f"agent/model/A.{prefix}wrap_model_call/C.{prefix}wrap_model_call/FakeToolCallingModel"
        in paths
    )
    assert f"agent/tools/A.{prefix}wrap_tool_call/C.{prefix}wrap_tool_call/ping" in paths


@SYNC_AND_ASYNC
def test_configure_trace_wrap_hooks_sets_the_default(prefix: str) -> None:
    configure_trace_wrap_hooks(enabled=False)
    inherits = _Layer("A")
    agent = _agent_calling_ping(inherits, _Layer("B", trace_wrap_hooks=True))

    paths = _recorded_paths(agent, prefix)

    assert inherits.ran == {f"{prefix}wrap_model_call", f"{prefix}wrap_tool_call"}
    assert not any("A." in path for path in paths)
    # a middleware that asks for its spans keeps them
    assert f"agent/model/B.{prefix}wrap_model_call/FakeToolCallingModel" in paths
    assert f"agent/tools/B.{prefix}wrap_tool_call/ping" in paths


@SYNC_AND_ASYNC
def test_configure_trace_wrap_hooks_applies_to_built_agents(prefix: str) -> None:
    # both are built while the default is on; a run uses up the fake model, so one each
    first = _agent_calling_ping(_Layer("A"), _Layer("B"))
    second = _agent_calling_ping(_Layer("A"), _Layer("B"))

    configure_trace_wrap_hooks(enabled=False)
    paths = _recorded_paths(first, prefix)
    assert not any("wrap_" in path for path in paths)
    assert "agent/model/FakeToolCallingModel" in paths
    assert "agent/tools/ping" in paths

    configure_trace_wrap_hooks(enabled=True)
    paths = _recorded_paths(second, prefix)
    assert f"agent/tools/A.{prefix}wrap_tool_call/B.{prefix}wrap_tool_call/ping" in paths


@pytest.mark.parametrize(
    "hook_name", ["wrap_model_call", "awrap_model_call", "wrap_tool_call", "awrap_tool_call"]
)
def test_untraced_wrap_hook_is_used_as_is(hook_name: str) -> None:
    layer = _Layer("A", trace_wrap_hooks=False)

    # nothing is put around a hook that is never traced, so it costs nothing extra
    assert _trace_wrap_hook(layer, hook_name) == getattr(layer, hook_name)
