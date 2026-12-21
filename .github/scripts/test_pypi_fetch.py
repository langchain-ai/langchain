"""Tests for the release workflow's retrying PyPI fetch."""

import io
import socket
import urllib.error
from email.message import Message
from typing import Any

import pytest
from pypi_fetch import fetch_pypi_bytes

URL = "https://pypi.org/pypi/langchain-core/1.0.0/json"


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(URL, code, "error", headers, io.BytesIO())


class _Opener:
    """Raise each queued error in turn, then return `body`."""

    def __init__(self, *errors: BaseException, body: bytes = b"{}") -> None:
        self.errors = list(errors)
        self.body = body
        self.calls = 0

    def __call__(self, url: str, *, timeout: float) -> Any:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return io.BytesIO(self.body)


def test_retries_timeouts_and_transient_statuses() -> None:
    opener = _Opener(
        socket.timeout("read timed out"),
        urllib.error.URLError("connection reset"),
        _http_error(503, retry_after="1"),
        body=b'{"ok": true}',
    )
    delays: list[float] = []
    assert fetch_pypi_bytes(URL, opener=opener, sleep=delays.append) == b'{"ok": true}'
    assert opener.calls == 4
    assert delays == [1.0, 2.0, 1.0]  # backoff, backoff, then Retry-After


@pytest.mark.parametrize("code", [404, 403, 400])
def test_non_transient_status_is_not_retried(code: int) -> None:
    """A 404 means "version not published"; retrying it would only add delay."""
    opener = _Opener(_http_error(code))
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        fetch_pypi_bytes(URL, opener=opener, sleep=lambda _: None)
    assert exc_info.value.code == code
    assert opener.calls == 1


def test_persistent_outage_reraises_last_error() -> None:
    """Callers fail closed on this, so exhaustion must raise, never return."""
    opener = _Opener(*(socket.timeout("read timed out") for _ in range(4)))
    with pytest.raises(OSError, match="read timed out"):
        fetch_pypi_bytes(URL, opener=opener, sleep=lambda _: None)
    assert opener.calls == 4


def test_persistent_transient_status_reraises_http_error() -> None:
    opener = _Opener(*(_http_error(502) for _ in range(4)))
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        fetch_pypi_bytes(URL, opener=opener, sleep=lambda _: None)
    assert exc_info.value.code == 502
    assert opener.calls == 4
