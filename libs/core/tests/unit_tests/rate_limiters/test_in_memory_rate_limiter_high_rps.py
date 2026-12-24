"""Regression tests for high requests_per_second with the default bucket size."""

import asyncio
from types import SimpleNamespace

import pytest

from langchain_core import rate_limiters
from langchain_core.rate_limiters import InMemoryRateLimiter


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    fake = _FakeClock()
    monkeypatch.setattr(
        rate_limiters,
        "time",
        SimpleNamespace(monotonic=fake.monotonic, sleep=fake.sleep),
    )
    monkeypatch.setattr(
        rate_limiters, "asyncio", SimpleNamespace(sleep=fake.async_sleep)
    )
    return fake


def test_sync_acquire_does_not_cap_rate_to_check_interval(clock: _FakeClock) -> None:
    limiter = InMemoryRateLimiter(requests_per_second=100)
    for _ in range(20):
        assert limiter.acquire()
    # 20 requests at 100 req/s take ~0.2s, not 20 * 0.1s = 2s.
    assert clock.now - 1000.0 == pytest.approx(0.2, abs=0.02)
    assert max(clock.sleeps) == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_async_acquire_does_not_cap_rate_to_check_interval(
    clock: _FakeClock,
) -> None:
    limiter = InMemoryRateLimiter(requests_per_second=100)
    for _ in range(20):
        assert await limiter.aacquire()
    assert clock.now - 1000.0 == pytest.approx(0.2, abs=0.02)
    assert max(clock.sleeps) == pytest.approx(0.01)


def test_check_interval_still_caps_slow_configurations(clock: _FakeClock) -> None:
    limiter = InMemoryRateLimiter(
        requests_per_second=2, check_every_n_seconds=0.1, max_bucket_size=2
    )
    for _ in range(2):
        assert limiter.acquire()
    # Bucket of 2 tokens refills in 1s, so 0.1s checks stay intact.
    assert clock.now - 1000.0 == pytest.approx(1.0, abs=0.01)
    assert all(s == pytest.approx(0.1) for s in clock.sleeps)
