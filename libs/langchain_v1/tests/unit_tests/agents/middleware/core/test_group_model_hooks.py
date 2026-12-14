"""State, tracing and checkpoint behavior of opt-in model hook grouping."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_core.tracers import BaseTracer, Run
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, interrupt
from typing_extensions import override

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    TracePolicy,
    hook_config,
    omit_payload,
)
from tests.unit_tests.agents.model import FakeToolCallingModel

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime

    from langchain.agents.middleware import InputAgentState


class _Observe(AgentMiddleware):
    def __init__(self, name: str, calls: list[str]) -> None:
        self._name = name
        self.calls = calls

    @property
    @override
    def name(self) -> str:
        return self._name

    @override
    def before_model(self, state: AgentState[Any], runtime: Runtime) -> dict[str, Any] | None:
        self.calls.append(f"{self.name}: {state['messages'][-1].text}")
        return None

    @override
    def after_model(self, state: AgentState[Any], runtime: Runtime) -> None:
        self.calls.append(f"after {self.name}")


class _Write(_Observe):
    trace_policy = TracePolicy(process_inputs=omit_payload, process_outputs=omit_payload)

    @override
    def before_model(self, state: AgentState[Any], runtime: Runtime) -> dict[str, Any]:
        super().before_model(state, runtime)
        return {"messages": [HumanMessage("updated", id="same")]}


class _Capture(BaseTracer):
    def __init__(self) -> None:
        super().__init__()
        self.hooks: list[Run] = []

    @override
    def _persist_run(self, run: Run) -> None:
        pass

    @override
    def _on_chain_start(self, run: Run) -> None:
        if run.name.endswith((".before_model", ".after_model")):
            self.hooks.append(run)


_NAMES = [f"{name}.{phase}" for phase in ("before_model", "after_model") for name in "ABC"]
_INPUT: InputAgentState = {"messages": [HumanMessage("original", id="same")]}


@pytest.mark.parametrize("grouped", [True, False])
def test_consecutive_hooks_keep_order_and_individual_traces(*, grouped: bool) -> None:
    calls: list[str] = []
    capture = _Capture()
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[_Observe(name, calls) for name in "ABC"],
        group_model_hooks=_NAMES if grouped else (),
    )
    steps = list(agent.stream(_INPUT, {"callbacks": [capture]}, stream_mode="updates"))
    assert calls == ["A: original", "B: original", "C: original", "after C", "after B", "after A"]
    assert [hook.name for hook in capture.hooks] == [
        "A.before_model",
        "B.before_model",
        "C.before_model",
        "C.after_model",
        "B.after_model",
        "A.after_model",
    ]
    assert len(steps) == (4 if grouped else 7)


def test_update_is_reduced_once_and_only_traced_under_the_writing_hook() -> None:
    calls: list[str] = []
    capture = _Capture()
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[_Observe("A", calls), _Write("B", calls), _Observe("C", calls)],
        group_model_hooks=_NAMES,
    )
    result = agent.invoke(_INPUT, {"callbacks": [capture]})
    assert [m.text for m in result["messages"]] == ["updated", "updated"]
    assert calls[:3] == ["A: original", "B: original", "C: updated"]
    first, second, third = capture.hooks[:3]
    assert first.name == "A.before_model"
    assert "updated" not in str(first.outputs)
    assert second.name == "B.before_model"
    assert second.inputs == {}
    assert second.outputs == {}
    assert third.name == "C.before_model"
    assert "updated" in str(third.inputs)


async def test_async_hook_keeps_runtime_and_sync_successor_sees_update() -> None:
    store = InMemoryStore()

    class WriteAsync(AgentMiddleware):
        @override
        async def abefore_model(self, state: AgentState[Any], runtime: Runtime) -> dict[str, Any]:
            assert runtime.store is store
            return {"messages": [HumanMessage("new", id="same")]}

    calls: list[str] = []
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[_Observe("A", calls), WriteAsync(), _Observe("C", calls)],
        group_model_hooks=[*_NAMES, "WriteAsync.before_model"],
        store=store,
    )
    result = await agent.ainvoke(_INPUT)
    assert result["messages"][-1].text == "new"
    assert calls[:2] == ["A: original", "C: new"]


def test_jump_ends_the_chain_before_the_next_hook_and_the_model() -> None:
    class End(_Observe):
        @hook_config(can_jump_to=["end"])
        @override
        def before_model(self, state: AgentState[Any], runtime: Runtime) -> dict[str, Any]:
            return {"jump_to": "end"}

    calls: list[str] = []
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[_Observe("A", calls), End("B", calls), _Observe("C", calls)],
        group_model_hooks=_NAMES,
    )
    assert agent.invoke(_INPUT)["messages"] == _INPUT["messages"]
    assert calls == ["A: original"]


@pytest.mark.parametrize("upgrade", [True, False])
def test_checkpoint_resumes_on_either_graph_without_repeating_previous_hooks(
    *, upgrade: bool
) -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    calls: list[str] = []
    hooks = [_Observe(name, calls) for name in "ABC"]
    paused = create_agent(
        FakeToolCallingModel(),
        middleware=hooks,
        checkpointer=saver,
        interrupt_before=["B.before_model"],
        group_model_hooks=() if upgrade else _NAMES,
    )
    paused.invoke(_INPUT, config)
    assert paused.get_state(config).next == ("B.before_model",)
    assert calls == ["A: original"]
    resumed = create_agent(
        FakeToolCallingModel(),
        middleware=hooks,
        checkpointer=saver,
        group_model_hooks=_NAMES if upgrade else (),
    )
    assert resumed.invoke(None, config)["messages"][-1].text == "original"
    assert calls == ["A: original", "B: original", "C: original", "after C", "after B", "after A"]


def test_unselected_interrupt_replays_only_its_own_hook() -> None:
    class Pause(_Observe):
        @override
        def before_model(self, state: AgentState[Any], runtime: Runtime) -> None:
            self.calls.append(self.name)
            interrupt("approve")

    calls: list[str] = []
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[_Observe("A", calls), _Observe("B", calls), Pause("Pause", calls)],
        group_model_hooks=_NAMES,
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    agent.invoke(_INPUT, config)
    assert agent.get_state(config).next == ("Pause.before_model",)
    agent.invoke(Command(resume=True), config)
    assert calls[:4] == ["A: original", "B: original", "Pause", "Pause"]


def test_ephemeral_value_expires_before_the_next_hook() -> None:
    class Seed(AgentMiddleware):
        @override
        def before_agent(self, state: AgentState[Any], runtime: Runtime) -> dict[str, Any]:
            return {"jump_to": None}

    class Check(_Observe):
        @override
        def before_model(self, state: AgentState[Any], runtime: Runtime) -> None:
            self.calls.append(f"{self.name}: {'jump_to' in state}")

    calls: list[str] = []
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[Seed(), Check("A", calls), Check("B", calls), Check("C", calls)],
        group_model_hooks=_NAMES,
    )
    agent.invoke(_INPUT)
    assert calls[:3] == ["A: True", "B: False", "C: False"]


def test_interrupt_after_preserves_the_selected_hook_boundary() -> None:
    calls: list[str] = []
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[_Observe(name, calls) for name in "ABC"],
        group_model_hooks=_NAMES,
        interrupt_after=["B.before_model"],
        checkpointer=InMemorySaver(),
    )
    agent.invoke(_INPUT, config)
    assert calls == ["A: original", "B: original"]
    assert agent.get_state(config).next == ("C.before_model",)
    agent.invoke(None, config)
    assert calls[2:] == ["C: original", "after C", "after B", "after A"]


def test_failing_trace_processor_cannot_record_another_hooks_update() -> None:
    def fail(_value: Any) -> Any:
        msg = "broken trace processor"
        raise ValueError(msg)

    calls: list[str] = []
    first = _Observe("A", calls)
    first.trace_policy = TracePolicy(process_outputs=fail)
    capture = _Capture()
    agent = create_agent(
        FakeToolCallingModel(),
        middleware=[first, _Write("B", calls)],
        group_model_hooks=["A.before_model", "B.before_model"],
    )
    result = agent.invoke(_INPUT, {"callbacks": [capture]})
    assert result["messages"][-1].text == "updated"
    assert "updated" not in str(capture.hooks[0].outputs)
    assert capture.hooks[1].outputs == {}


def test_tool_call_runs_both_groups_again_before_finishing() -> None:
    @tool
    def lookup() -> str:
        """Look up a value."""
        return "found"

    model = FakeToolCallingModel(tool_calls=[[{"name": "lookup", "args": {}, "id": "1"}], []])
    calls: list[str] = []
    agent = create_agent(
        model,
        tools=[lookup],
        middleware=[_Observe(name, calls) for name in "ABC"],
        group_model_hooks=_NAMES,
    )
    result = agent.invoke(_INPUT)
    assert result["messages"][-1].text == "original-original-found"
    assert calls == [
        "A: original",
        "B: original",
        "C: original",
        "after C",
        "after B",
        "after A",
        "A: found",
        "B: found",
        "C: found",
        "after C",
        "after B",
        "after A",
    ]
