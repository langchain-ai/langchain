"""Fetch PyPI JSON with bounded retries, for release workflow steps.

Release steps run on a bare runner Python, so this uses only the standard
library. Callers keep their own fail-closed handling: a non-transient HTTP error
(including 404) is raised on the first attempt, and a transient failure that
outlasts every retry re-raises the last error.
"""

import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
DEFAULT_ATTEMPTS = 4
DEFAULT_TIMEOUT = 10.0
MAX_DELAY = 10.0


def _retry_delay(err: Exception, attempt: int) -> float:
    if isinstance(err, urllib.error.HTTPError) and err.headers:
        retry_after = err.headers.get("Retry-After")
        if retry_after:
            try:
                return min(MAX_DELAY, max(0.0, float(retry_after)))
            except ValueError:
                pass
    return min(MAX_DELAY, 2.0**attempt)


def fetch_pypi_bytes(
    url: str,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    timeout: float = DEFAULT_TIMEOUT,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Return the body of a PyPI GET, retrying only transient failures.

    Args:
        url: PyPI JSON API URL.
        attempts: Maximum number of requests.
        timeout: Per-request timeout in seconds.
        opener: `urlopen`-compatible callable, injectable for tests.
        sleep: Delay function, injectable for tests.

    Returns:
        The response body.

    Raises:
        urllib.error.HTTPError: On a non-transient status (such as 404), or a
            transient one that persists through every attempt.
        OSError: If PyPI stays unreachable or keeps timing out. `URLError` and
            socket timeouts are both `OSError` subclasses.
    """
    for attempt in range(attempts):
        try:
            with opener(url, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code not in TRANSIENT_STATUSES or attempt == attempts - 1:
                raise
            delay = _retry_delay(err, attempt)
        except OSError as err:
            if attempt == attempts - 1:
                raise
            delay = _retry_delay(err, attempt)
        # stderr: some callers capture stdout as the step's result.
        print(
            f"::warning::PyPI request to {url} failed; retrying in {delay:.0f}s",
            file=sys.stderr,
        )
        sleep(delay)
    msg = "attempts must be at least 1"
    raise ValueError(msg)
