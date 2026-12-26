"""Unit tests for `EvaluatorCallbackHandler`."""

import gc
import weakref
from unittest.mock import MagicMock

from langchain_core.tracers.evaluation import EvaluatorCallbackHandler


def test_evaluator_callback_handler_shuts_down_executor_on_gc() -> None:
    """Verify `max_concurrency > 0` does not leak the handler or worker threads."""
    handler = EvaluatorCallbackHandler(
        evaluators=[],
        client=MagicMock(),
        max_concurrency=2,
    )
    executor = handler.executor
    assert executor is not None

    # Spawn a worker thread so the executor actually has active thread state.
    executor.submit(lambda: None).result()
    assert len(executor._threads) > 0

    handler_ref = weakref.ref(handler)
    del handler
    gc.collect()

    assert handler_ref() is None
    assert executor._shutdown is True
