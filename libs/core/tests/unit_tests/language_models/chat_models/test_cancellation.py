"""Test that cancelling a chat model call still ends its callback runs."""

import asyncio
import contextlib
import itertools
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

import pytest
from pydantic import PrivateAttr
from typing_extensions import override

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    BaseCallbackHandler,
    CallbackManagerForLLMRun,
)
from langchain_core.exceptions import ExpectedCancellation
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
    LLMResult,
)
from langchain_core.tracers.core import _run_status_from_error

_SLEEP_SECONDS = 10
_TIMEOUT_SECONDS = 0.05


class _SlowChatModel(BaseChatModel):
    """Chat model that hangs until cancelled, unless the prompt is `fast` or `fail`."""

    streaming: bool = False
    _entered: int = PrivateAttr(default=0)
    _entered_changed: asyncio.Condition = PrivateAttr(default_factory=asyncio.Condition)
    _fast_done: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _fail_done: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    async def wait_until_entered(self, count: int = 1) -> None:
        """Wait until `count` generations are in flight."""
        async with self._entered_changed:
            await self._entered_changed.wait_for(lambda: self._entered >= count)

    async def _enter(self) -> None:
        async with self._entered_changed:
            self._entered += 1
            self._entered_changed.notify_all()

    @property
    @override
    def _llm_type(self) -> str:
        return "slow-chat-model"

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = "This model only supports async generation"
        raise NotImplementedError(msg)

    @override
    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if messages[0].content == "fail":
            self._fail_done.set()
            msg = "provider failure"
            raise ValueError(msg)
        if messages[0].content != "fast":
            await self._enter()
            await asyncio.sleep(_SLEEP_SECONDS)
        else:
            self._fast_done.set()
        return ChatResult(generations=[ChatGeneration(message=AIMessage("done"))])

    @override
    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        await self._enter()
        await asyncio.sleep(_SLEEP_SECONDS)
        yield ChatGenerationChunk(message=AIMessageChunk(content="done"))


@contextlib.asynccontextmanager
async def _timeout_once_entered(
    model: _SlowChatModel, count: int = 1
) -> AsyncIterator[None]:
    """Like `asyncio.timeout`, but the deadline starts once `count` calls are in flight.

    This keeps the timeout from firing while the start callbacks are still running,
    which would make the tests depend on scheduler timing.
    """
    async with asyncio.timeout(None) as timeout:

        async def arm() -> None:
            await model.wait_until_entered(count)
            loop = asyncio.get_running_loop()
            timeout.reschedule(loop.time() + _TIMEOUT_SECONDS)

        arm_task = asyncio.create_task(arm())
        try:
            yield
        finally:
            arm_task.cancel()


class _RecordingHandler(BaseCallbackHandler):
    """Record the start, end, and error callbacks of each run."""

    def __init__(self) -> None:
        self.events: list[tuple[str, uuid.UUID]] = []
        self.errors: list[BaseException] = []
        self.prompts: dict[uuid.UUID, str] = {}
        # Sync callbacks run in an executor thread, so signal the test's loop safely.
        self._loop = asyncio.get_running_loop()
        self._recorded = asyncio.Event()

    def _record(self, name: str, run_id: uuid.UUID) -> None:
        self.events.append((name, run_id))
        self._loop.call_soon_threadsafe(self._recorded.set)

    async def wait_for_events(self, count: int) -> None:
        """Wait until `count` callbacks have been recorded."""
        async with asyncio.timeout(5):
            while len(self.events) < count:
                await self._recorded.wait()
                self._recorded.clear()

    @override
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        self._record("start", run_id)
        self.prompts[run_id] = str(messages[0][0].content)

    @override
    def on_llm_end(
        self, response: LLMResult, *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        self._record("end", run_id)

    @override
    def on_llm_error(
        self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any
    ) -> None:
        self._record("error", run_id)
        self.errors.append(error)

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.events]


@pytest.mark.parametrize("streaming", [False, True])
async def test_ainvoke_timeout_ends_run_with_error(*, streaming: bool) -> None:
    """`asyncio.timeout` cancelling `ainvoke` ends the run with the cancellation."""
    model = _SlowChatModel(streaming=streaming)
    handler = _RecordingHandler()

    with pytest.raises(TimeoutError):
        async with _timeout_once_entered(model):
            await model.ainvoke("hello", config={"callbacks": [handler]})

    assert handler.names == ["start", "error"]
    assert isinstance(handler.errors[0], asyncio.CancelledError)


@pytest.mark.parametrize("streaming", [False, True])
async def test_ainvoke_task_cancel_ends_run_with_error(*, streaming: bool) -> None:
    """`task.cancel()` on `ainvoke` ends the run and still cancels the caller."""
    model = _SlowChatModel(streaming=streaming)
    handler = _RecordingHandler()

    task = asyncio.create_task(model.ainvoke("hello", config={"callbacks": [handler]}))
    await model.wait_until_entered()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert handler.names == ["start", "error"]
    assert isinstance(handler.errors[0], asyncio.CancelledError)


@pytest.mark.parametrize("streaming", [False, True])
async def test_ainvoke_expected_cancellation_is_traced_as_cancelled(
    *, streaming: bool
) -> None:
    """The error callback gets the caller's `CancelledError`, message included.

    Tracers mark a run as cancelled (not errored) based on that message.
    """
    model = _SlowChatModel(streaming=streaming)
    handler = _RecordingHandler()

    task = asyncio.create_task(model.ainvoke("hello", config={"callbacks": [handler]}))
    await model.wait_until_entered()
    task.cancel(msg=ExpectedCancellation("user stopped the agent"))
    with pytest.raises(asyncio.CancelledError):
        await task

    assert handler.names == ["start", "error"]
    error = handler.errors[0]
    assert isinstance(error, asyncio.CancelledError)
    assert isinstance(error.args[0], ExpectedCancellation)
    assert _run_status_from_error(error) == "cancelled"


@pytest.mark.parametrize("cancel_mode", ["timeout", "task_cancel"])
async def test_abatch_cancel_ends_every_run(
    cancel_mode: Literal["timeout", "task_cancel"],
) -> None:
    """Cancelling `abatch` ends the run of every prompt in the batch."""
    model = _SlowChatModel()
    handler = _RecordingHandler()
    inputs: list[LanguageModelInput] = ["one", "two", "three"]

    if cancel_mode == "timeout":
        with pytest.raises(TimeoutError):
            async with _timeout_once_entered(model, len(inputs)):
                await model.abatch(inputs, config={"callbacks": [handler]})
    else:
        task = asyncio.create_task(
            model.abatch(inputs, config={"callbacks": [handler]})
        )
        await model.wait_until_entered(len(inputs))
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    # `abatch` re-raises as soon as one prompt's call is cancelled; the others end
    # their runs a moment later, in the executor that runs sync callbacks.
    await handler.wait_for_events(len(inputs) * 2)
    assert sorted(handler.names) == ["error"] * 3 + ["start"] * 3
    assert all(isinstance(e, asyncio.CancelledError) for e in handler.errors)


async def test_agenerate_cancel_ends_each_run_with_its_outcome() -> None:
    """Cancelling a multi-prompt `agenerate` ends every run exactly once.

    A prompt that already finished ends normally; the rest end with the
    cancellation.
    """
    model = _SlowChatModel()
    handler = _RecordingHandler()
    messages: list[list[BaseMessage]] = [
        [HumanMessage("slow")],
        [HumanMessage("fast")],
        [HumanMessage("slow")],
    ]

    task = asyncio.create_task(model.agenerate(messages, callbacks=[handler]))
    await model.wait_until_entered(2)
    await model._fast_done.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    ended = [
        handler.prompts[run_id] for name, run_id in handler.events if name == "end"
    ]
    errored = [
        handler.prompts[run_id] for name, run_id in handler.events if name == "error"
    ]
    assert handler.names.count("start") == 3
    assert ended == ["fast"]
    assert errored == ["slow", "slow"]
    assert all(isinstance(e, asyncio.CancelledError) for e in handler.errors)


@pytest.mark.parametrize(
    "prompts", list(itertools.permutations(["fast", "fail", "slow"]))
)
async def test_agenerate_expected_cancellation_survives_any_prompt_order(
    prompts: tuple[str, ...],
) -> None:
    """An unfinished prompt is traced as cancelled whatever the prompt order.

    `asyncio.gather` can drop the caller's cancel message depending on the
    order its tasks finish in, so the message must come from the cancelled
    task itself.
    """
    model = _SlowChatModel()
    handler = _RecordingHandler()
    messages: list[list[BaseMessage]] = [[HumanMessage(p)] for p in prompts]

    task = asyncio.create_task(model.agenerate(messages, callbacks=[handler]))
    await model.wait_until_entered()
    await model._fast_done.wait()
    await model._fail_done.wait()
    task.cancel(msg=ExpectedCancellation("user stopped the agent"))
    with pytest.raises(asyncio.CancelledError):
        await task

    outcomes = {
        handler.prompts[run_id]: name
        for name, run_id in handler.events
        if name != "start"
    }
    assert outcomes == {"fast": "end", "fail": "error", "slow": "error"}
    cancelled = [e for e in handler.errors if isinstance(e, asyncio.CancelledError)]
    failed = [e for e in handler.errors if isinstance(e, ValueError)]
    assert len(cancelled) == len(failed) == 1
    assert _run_status_from_error(cancelled[0]) == "cancelled"
