"""Run selected consecutive model hooks in one step while state stays unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langgraph._internal._runnable import RunnableCallable, RunnableSeq, _trace_payload
from langgraph.types import Command, TracePolicy

from langchain.agents.middleware._trace_policy import _node_trace_policy
from langchain.agents.middleware.types import AgentMiddleware

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.runnables import RunnableConfig


@dataclass
class _ModelHook:
    name: str
    action: RunnableCallable
    policy: TracePolicy
    destinations: tuple[str, ...] | None = None

    @classmethod
    def of(cls, middleware: AgentMiddleware[Any, Any], phase: str) -> _ModelHook:
        sync = (
            getattr(middleware, phase)
            if getattr(type(middleware), phase) is not getattr(AgentMiddleware, phase)
            else None
        )
        async_phase = f"a{phase}"
        async_fn = (
            getattr(middleware, async_phase)
            if getattr(type(middleware), async_phase) is not getattr(AgentMiddleware, async_phase)
            else None
        )
        return cls(
            f"{middleware.name}.{phase}",
            RunnableCallable(sync, async_fn, trace=False),
            _node_trace_policy(middleware.trace_policy),
        )

    def as_child(self) -> RunnableSeq:
        # Use the same callback and per-hook trace policy as a standalone graph
        # node. The pass-through takes the place of the graph's channel writer.
        return RunnableSeq(
            self.action,
            RunnableCallable(lambda value: value, trace=False),
            name=self.name,
            trace_policy=self.policy,
        )


@dataclass
class _HookGroup:
    first: _ModelHook
    rest: tuple[RunnableSeq, ...]
    destinations: tuple[str, ...]
    ephemeral: frozenset[str]

    def node(self) -> _ModelHook:
        return _ModelHook(
            self.first.name,
            RunnableCallable(self.run, self.arun, trace=False),
            TracePolicy(
                process_inputs=self.first.policy.process_inputs,
                process_outputs=self._first_output,
            ),
            self.destinations,
        )

    def _first_output(self, result: Command[str]) -> Any:
        # The graph's span belongs to the first hook. Never record a later
        # hook's update under the first one's trace policy.
        output = result.update if result.goto == self.destinations[0] else None
        # If a processor raises, fall back to that hook's own output, never
        # the routing Command (which may hold a different hook's update).
        return _trace_payload(output, self.first.policy.process_outputs)

    def run(self, state: dict[str, Any], config: RunnableConfig) -> Command[str]:
        update = self.first.action.invoke(state.copy(), config)
        index = 0
        # Even a step without writes expires ephemeral channels. Let the
        # graph perform that transition before any other hook reads state.
        if self.ephemeral.isdisjoint(state):
            for child in self.rest:
                if update is not None:
                    break
                update = child.invoke(state.copy(), config)
                index += 1
        return Command(update=update, goto=self.destinations[index])

    async def arun(self, state: dict[str, Any], config: RunnableConfig) -> Command[str]:
        update = await self.first.action.ainvoke(state.copy(), config)
        index = 0
        if self.ephemeral.isdisjoint(state):
            for child in self.rest:
                if update is not None:
                    break
                update = await child.ainvoke(state.copy(), config)
                index += 1
        return Command(update=update, goto=self.destinations[index])


def _model_hook_nodes(
    middleware: Sequence[AgentMiddleware[Any, Any]],
    phase: str,
    selected: set[str],
    ephemeral: frozenset[str],
    jumps: set[str],
) -> dict[str, _ModelHook]:
    """Keep every original node addressable by a checkpoint or an earlier writer."""
    hooks = [_ModelHook.of(m, phase) for m in middleware]
    nodes = {hook.name: hook for hook in hooks}
    if not selected:
        return nodes

    # Walk backwards so every possible resume point gets the correct suffix.
    # The final after-model hook owns the graph's tool/structured output router.
    children: tuple[RunnableSeq, ...] = ()
    destinations: tuple[str, ...] = ()
    following = "model" if phase == "before_model" else None
    for m, hook in reversed(list(zip(middleware, hooks, strict=True))):
        if following is None or hook.name not in selected or m.name in jumps:
            children = ()
            destinations = ()
        else:
            destinations = (following, *destinations)
            if children:
                nodes[hook.name] = _HookGroup(hook, children, destinations, ephemeral).node()
            children = (hook.as_child(), *children)
        following = hook.name
    return nodes
