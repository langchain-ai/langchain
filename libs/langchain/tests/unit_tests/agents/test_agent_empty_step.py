"""Regression tests for AgentExecutor with an empty agent step."""

from typing import Any

from langchain_core.agents import AgentAction, AgentFinish

from langchain_classic.agents.agent import AgentExecutor, BaseMultiActionAgent


class EmptyStepAgent(BaseMultiActionAgent):
    """Agent that emits no actions on its first step, then finishes."""

    calls: int = 0

    @property
    def input_keys(self) -> list[str]:
        return ["input"]

    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Any = None,
        **kwargs: Any,
    ) -> list[AgentAction] | AgentFinish:
        self.calls += 1
        if self.calls == 1:
            return []
        return AgentFinish(return_values={"output": "done"}, log="")

    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Any = None,
        **kwargs: Any,
    ) -> list[AgentAction] | AgentFinish:
        return self.plan(intermediate_steps, callbacks=callbacks, **kwargs)


def test_empty_step_returns_empty_list() -> None:
    executor = AgentExecutor(agent=EmptyStepAgent(), tools=[])
    assert executor._consume_next_step([]) == []


def test_invoke_empty_step_then_finish() -> None:
    executor = AgentExecutor(agent=EmptyStepAgent(), tools=[])
    assert executor.invoke({"input": "hello"}) == {"output": "done"}


async def test_ainvoke_empty_step_then_finish() -> None:
    executor = AgentExecutor(agent=EmptyStepAgent(), tools=[])
    assert await executor.ainvoke({"input": "hello"}) == {"output": "done"}
