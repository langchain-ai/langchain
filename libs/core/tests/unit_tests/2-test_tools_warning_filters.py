"""Tool schema creation must not touch the process-global warning filters."""

import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from pydantic import PydanticDeprecationWarning

from langchain_core.tools import create_schema_from_function


def test_create_schema_from_function_leaves_warning_filters_alone() -> None:
    """Building a tool schema must not change the warning filters of other threads.

    ``warnings.filters`` is process-global, so a schema built on one thread while another thread
    relies on its own filters (a test suite running with warnings as errors, for example) used to
    drop those filters for the duration of the call and discard any filter set in the meantime when
    the block exited.
    """
    entered = threading.Event()
    release = threading.Event()

    class PausingType:
        @classmethod
        def __get_pydantic_core_schema__(cls, _source: Any, _handler: Any) -> Any:
            from pydantic_core import core_schema

            entered.set()
            assert release.wait(timeout=10)
            return core_schema.int_schema()

    def sample_tool(value: PausingType) -> str:
        """Sample tool."""
        return str(value)

    with warnings.catch_warnings():
        warnings.simplefilter("error", PydanticDeprecationWarning)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(create_schema_from_function, "SampleTool", sample_tool)
            try:
                assert entered.wait(timeout=10)
                with pytest.raises(PydanticDeprecationWarning):
                    warnings.warn(
                        PydanticDeprecationWarning("unrelated deprecation", since=(2, 0)),
                        stacklevel=1,
                    )
                warnings.simplefilter("error", UserWarning)
            finally:
                release.set()
                future.result(timeout=10)
            with pytest.raises(UserWarning):
                warnings.warn("concurrent filter update", stacklevel=1)
