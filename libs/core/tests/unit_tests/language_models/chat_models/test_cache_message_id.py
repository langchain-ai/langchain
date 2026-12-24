"""Cached chat replies must get a fresh core-assigned message id per run."""

import pytest

from langchain_core.caches import InMemoryCache
from langchain_core.language_models import FakeListChatModel


def test_sync_cache_hit_uses_current_run_id() -> None:
    cache = InMemoryCache()
    model = FakeListChatModel(responses=["Hello!", "unused"], cache=cache)
    first = model.invoke("hi")
    second = model.invoke("hi")
    third = model.invoke("hi")

    assert first.id is not None and first.id.startswith("lc_run--")
    assert second.id is not None and second.id.startswith("lc_run--")
    assert first.id != second.id
    assert second.id != third.id
    assert first.content == second.content == "Hello!"
    assert second.usage_metadata == {"total_cost": 0}


@pytest.mark.asyncio
async def test_async_cache_hit_uses_current_run_id() -> None:
    cache = InMemoryCache()
    model = FakeListChatModel(responses=["Hello!", "unused"], cache=cache)
    first = await model.ainvoke("hi")
    second = await model.ainvoke("hi")

    assert first.id is not None and first.id.startswith("lc_run--")
    assert second.id is not None and second.id.startswith("lc_run--")
    assert first.id != second.id
    assert first.content == second.content == "Hello!"
