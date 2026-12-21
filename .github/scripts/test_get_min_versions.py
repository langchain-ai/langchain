"""Regression tests for release minimum dependency selection."""

from pathlib import Path
from unittest.mock import patch

import pytest
from get_min_versions import get_min_version_from_toml


@pytest.mark.parametrize(
    ("versions_for", "expected"),
    [
        ("release", {"langchain-core": "1.4.7", "langchain-openai": "1.1.0"}),
        ("pull_request", {}),
    ],
)
def test_openai_partner_minimum_versions(
    tmp_path: Path, versions_for: str, expected: dict[str, str]
) -> None:
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(
        '[project]\ndependencies = ["langchain-core>=1.4.7,<2.0.0", '
        '"langchain-openai>=1.1.0,<2.0.0"]\n'
    )
    versions = {
        "langchain-core": ["1.6.4", "1.4.7", "1.1.0"],
        "langchain-openai": ["1.6.3", "1.1.0", "1.0.0"],
    }
    with patch("get_min_versions.get_pypi_versions", side_effect=versions.__getitem__):
        assert (
            get_min_version_from_toml(str(manifest), versions_for, "3.11") == expected
        )


@pytest.mark.parametrize(
    ("versions_for", "expected"),
    [
        ("release", {"langchain-core": "1.6.2", "langchain": "1.3.15"}),
        ("pull_request", {}),
    ],
)
def test_optional_dependency_minimum_versions(
    tmp_path: Path, versions_for: str, expected: dict[str, str]
) -> None:
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(
        '[project]\ndependencies = ["langchain-core>=1.6.2,<2.0.0"]\n'
        "[project.optional-dependencies]\n"
        'experimental = ["langchain>=1.3.15,<2.0.0"]\n'
        'openai = ["langchain-openai"]\n'
        'core = ["langchain-core>=1.7.0"]\n'
    )
    versions = {
        "langchain-core": ["1.7.4", "1.7.0", "1.6.2", "1.0.0"],
        "langchain": ["1.4.8", "1.3.15", "1.0.0"],
    }
    with patch("get_min_versions.get_pypi_versions", side_effect=versions.__getitem__):
        assert (
            get_min_version_from_toml(str(manifest), versions_for, "3.11") == expected
        )


def test_pypi_session_retries_transient_failures() -> None:
    """A PyPI 503 or read timeout is retried instead of failing CI outright."""
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import get_min_versions
    from requests.adapters import HTTPAdapter

    calls: list[str] = []

    class FlakyPyPI(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            calls.append(self.path)
            if len(calls) == 1:
                self.send_response(503)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            if len(calls) == 2:
                time.sleep(0.5)  # longer than the client's read timeout
            body = b'{"releases": {"1.0.0": [], "1.1.0": []}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyPyPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    retry = get_min_versions._PYPI_RETRY.new(backoff_factor=0)
    session = get_min_versions._PYPI_SESSION
    original_http_adapter = session.get_adapter("http://")
    session.mount("http://", HTTPAdapter(max_retries=retry))
    try:
        url = f"http://127.0.0.1:{server.server_port}/pypi/pkg/json"
        response = session.get(url, timeout=0.2)
        assert response.status_code == 200
        assert list(response.json()["releases"]) == ["1.0.0", "1.1.0"]
        assert len(calls) == 3
    finally:
        session.mount("http://", original_http_adapter)
        server.shutdown()
